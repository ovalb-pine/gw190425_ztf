"""Stage-3 images from full-frame ZTF difference images, cut out locally.

The per-candidate route asks IRSA (a) which exposures cover every candidate and
(b) for one cutout per candidate and exposure: thousands of small requests.  Here
the network work is done per *area* and per *exposure* instead:

1. one grid of query points over the candidates' bounding box -> the metadata of all
   exposures in the pre/post-trigger windows (a handful of requests);
2. a local point-in-footprint test (ra1..ra4 / dec1..dec4) decides which exposure
   covers which candidate;
3. every exposure that covers at least one candidate is downloaded once (frames already
   on disk, e.g. in ``diff_root``, are reused);
4. each frame is opened once and all its candidates are cut out with Cutout2D.

The cutouts get exactly the names the IRSA cutout route produced, so everything
downstream (parse_diff_name, _norm_key_name, the stage-1 significance reuse) is unchanged.

Measurement (``cfg.measure``): the light-curve points are NOT measured on the cutouts but on the
full frame, with the very statistic the blind search uses to detect (matched-filter SNR map,
``blind_detect.matched_filter_snr``), evaluated at the candidate's fixed position.  So one threshold
(``snr_threshold``) means the same thing at every epoch, and non-detections come with a 3-sigma
upper limit from the same maps.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.utils.exceptions import AstropyWarning
from astropy.wcs import WCS
from photutils.aperture import CircularAperture, aperture_photometry
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

FRAME_SUFFIX = "scimrefdiffimg.fits.fz"
FRAME_KEY = ["filefracday", "field", "ccdid", "qid", "filtercode"]
_CORNER_COLS = [f"ra{i}" for i in range(1, 5)] + [f"dec{i}" for i in range(1, 5)]
_EST_MB_PER_FRAME = 40.0  # upper bound (full-frame sciimg is ~40 MB); diff images are usually smaller


@dataclass
class FullFrameConfig:
    frame_cache: Path                      # where missing full frames are downloaded
    cutout_root: Path                      # where the cutouts are written (<row_label>/<name>)
    local_roots: list[Path] = field(default_factory=list)  # existing full frames to reuse
    size_arcsec: float = 240.0             # same as the IRSA cutouts
    grid_step_deg: float = 0.05            # spacing of the metadata query points
    max_grid_positions: int = 4000
    max_frames: int = 3000                 # safety stop: raise it on purpose
    download_workers: int = 4
    cutout_workers: int = 4
    metadata_timeout: int = 300
    metadata_batch_size: int = 100
    # Stamps (cutout FITS files) are only for looking at; nothing downstream reads their pixels, and at
    # hundreds of thousands of (candidate, exposure) pairs they are too big. Off by default.
    write_stamps: bool = False
    # --- measurement on the full frame (see module docstring)
    measure: bool = True
    snr_threshold: float = 3.0             # detection threshold: the same number the blind search uses
    upper_limit_sigma: float | None = None  # None -> snr_threshold
    bkg_box: int = 64
    min_valid_pixel: float = -4000.0
    min_valid_frac: float = 0.9


# --------------------------------------------------------------------------- #
# 1. Metadata for the area (not per candidate)
# --------------------------------------------------------------------------- #
def build_query_grid(ra, dec, step_deg: float, max_positions: int = 4000) -> list[tuple[float, float]]:
    """Grid of (ra, dec) query points covering the bounding box of the targets.

    Every quadrant that overlaps the box contains at least one point, apart from
    slivers thinner than ``step_deg`` (candidates there sit within ``step_deg`` of
    the frame edge anyway).
    """
    ra = np.asarray(ra, float)
    dec = np.asarray(dec, float)
    ok = np.isfinite(ra) & np.isfinite(dec)
    ra, dec = ra[ok], dec[ok]
    if ra.size == 0:
        return []
    ra_ref = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(ra))))) % 360.0)  # wrap-safe centre
    dra = (ra - ra_ref + 180.0) % 360.0 - 180.0
    ny = int(np.ceil((dec.max() - dec.min()) / step_deg)) + 1
    ys = np.linspace(dec.min(), dec.max(), ny)
    # RA spacing is step/cos(dec) per row, so the on-sky spacing stays <= step and the RA edges are exact.
    nx_row = [int(np.ceil((dra.max() - dra.min()) * np.cos(np.radians(d)) / step_deg)) + 1 for d in ys]
    if sum(nx_row) > max_positions:
        raise ValueError(
            f"Query grid would have {sum(nx_row)} points (> {max_positions}); the candidates span too large an area. "
            "Raise full_frame_grid_step_deg or max_grid_positions."
        )
    g_ra, g_dec = [], []
    for d, n in zip(ys, nx_row):
        g_ra.extend(((ra_ref + np.linspace(dra.min(), dra.max(), n)) % 360.0).tolist())
        g_dec.extend([float(d)] * n)
    return list(zip(g_ra, g_dec))


def fetch_region_metadata(
    grid,
    work_dir: Path,
    date_start: str,
    date_end: str,
    cfg: FullFrameConfig,
    search_fn: Callable | None = None,
) -> pd.DataFrame:
    """Exposure metadata for the grid; one row per exposure/quadrant.

    The on-disk cache is only reused for identical settings (grid, dates): a changed grid
    or window starts a fresh cache instead of silently mixing results.
    """
    if search_fn is None:
        from ztf_downloads.ztf_search import metadata_search_resumable as search_fn  # noqa: N813

    work_dir.mkdir(parents=True, exist_ok=True)
    csv_path = work_dir / "full_frame_region_meta.csv"
    progress = work_dir / "full_frame_region_meta.progress.json"
    sig_path = work_dir / "full_frame_region_meta.settings.json"
    settings = {
        "n_positions": len(grid),
        "grid_hash": hashlib.sha1(np.round(np.asarray(grid, float), 6).tobytes()).hexdigest(),
        "date_start": date_start,
        "date_end": date_end,
        "batch_size": int(cfg.metadata_batch_size),
    }
    if sig_path.exists() and json.loads(sig_path.read_text()) != settings:
        logging.info("Region metadata settings changed: discarding the old metadata cache")
        for p in (csv_path, progress):
            p.unlink(missing_ok=True)
    sig_path.write_text(json.dumps(settings, indent=1))

    df = search_fn(
        positions=grid,
        output_csv=str(csv_path),
        progress_json=str(progress),
        batch_size=int(cfg.metadata_batch_size),
        size_deg=0.01,
        date_start=date_start,
        date_end=date_end,
        timeout=int(cfg.metadata_timeout),
    )
    if df is None or len(df) == 0:
        return pd.DataFrame()
    df = df.copy()
    if "imgtypecode" in df.columns:
        df = df[df["imgtypecode"].astype(str).str.lower() == "o"]
    missing = [c for c in FRAME_KEY + _CORNER_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Region metadata lacks columns {missing}; cannot decide which frame covers a candidate")
    df["filefracday"] = pd.to_numeric(df["filefracday"], errors="coerce")
    df = df.dropna(subset=["filefracday"])
    df["filefracday"] = df["filefracday"].astype("int64")
    return df.drop_duplicates(subset=FRAME_KEY).reset_index(drop=True)


def frame_name(row) -> str:
    from ztf_downloads.ztf_download import build_sci_url

    return Path(urlparse(build_sci_url(row, suffix=FRAME_SUFFIX)).path).name


# --------------------------------------------------------------------------- #
# 2. Which frame covers which candidate (local)
# --------------------------------------------------------------------------- #
def quad_contains(corner_ra, corner_dec, ra, dec) -> np.ndarray:
    """Points inside the (convex) quadrilateral given by 4 corners; vectorised."""
    corner_ra = np.asarray(corner_ra, float)
    corner_dec = np.asarray(corner_dec, float)
    ra = np.asarray(ra, float)
    dec = np.asarray(dec, float)
    ra0, dec0 = corner_ra[0], corner_dec.mean()
    cosd = np.cos(np.radians(dec0))
    cx = ((corner_ra - ra0 + 180.0) % 360.0 - 180.0) * cosd
    cy = corner_dec - dec0
    px = ((ra - ra0 + 180.0) % 360.0 - 180.0) * cosd
    py = dec - dec0
    order = np.argsort(np.arctan2(cy - cy.mean(), cx - cx.mean()))      # counter-clockwise
    cx, cy = cx[order], cy[order]
    inside = np.ones(px.shape, bool)
    for i in range(4):
        j = (i + 1) % 4
        cross = (cx[j] - cx[i]) * (py - cy[i]) - (cy[j] - cy[i]) * (px - cx[i])
        inside &= cross >= 0
    return inside & np.isfinite(px) & np.isfinite(py)


def plan_pairs(
    targets: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    pre_window,
    post_window,
    post_filters: Iterable[str],
    parse_filefracday: Callable,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(target, frame) pairs to cut, using the same window rules as the per-candidate route.

    targets: object_id, row_label, ra, dec, need_pre, need_post
    pre_window = (start, trigger)  -> start <= t < trigger   (needs need_pre)
    post_window = (trigger, end)   -> trigger <= t <= end, filter in post_filters (needs need_post)
    Returns (pairs, frames_used); pairs has one row per cutout.
    """
    post_filters = {str(f).lower() for f in post_filters}
    f = frames.copy()
    f["obs_dt"] = f["filefracday"].map(lambda v: parse_filefracday(str(int(v)).zfill(14)))
    f = f.dropna(subset=["obs_dt"]).reset_index(drop=True)
    f["is_pre"] = (f["obs_dt"] >= pre_window[0]) & (f["obs_dt"] < pre_window[1])
    f["is_post"] = (
        (f["obs_dt"] >= post_window[0])
        & (f["obs_dt"] <= post_window[1])
        & f["filtercode"].astype(str).str.lower().isin(post_filters)
    )
    t_ra = targets["ra"].to_numpy(float)
    t_dec = targets["dec"].to_numpy(float)
    need_pre = targets["need_pre"].to_numpy(bool)
    need_post = targets["need_post"].to_numpy(bool)

    chunks = []
    for k, fr in f.iterrows():
        eligible = (need_pre & bool(fr["is_pre"])) | (need_post & bool(fr["is_post"]))
        if not eligible.any():
            continue
        idx = np.flatnonzero(eligible)
        inside = quad_contains(
            [fr[f"ra{i}"] for i in range(1, 5)], [fr[f"dec{i}"] for i in range(1, 5)], t_ra[idx], t_dec[idx]
        )
        hit = idx[inside]
        if hit.size:
            part = targets.iloc[hit][["object_id", "row_label", "ra", "dec"]].copy()
            part["frame_idx"] = k
            chunks.append(part)
    if not chunks:
        return pd.DataFrame(columns=["object_id", "row_label", "ra", "dec", "frame_idx"]), f.iloc[0:0]
    pairs = pd.concat(chunks, ignore_index=True)
    return pairs, f.loc[sorted(pairs["frame_idx"].unique())]


# --------------------------------------------------------------------------- #
# 3. Frames: reuse what is on disk, download the rest once
# --------------------------------------------------------------------------- #
def locate_local_frames(roots: Iterable[Path]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for p in root.rglob("ztf_*scimrefdiffimg.fits*"):
            if p.is_file() and "__" not in p.name and p.stat().st_size > 0:
                found.setdefault(p.name, p)
    return found


def ensure_frames(frames: pd.DataFrame, cfg: FullFrameConfig, download_fn: Callable | None = None) -> dict[str, Path]:
    """Return {frame_name: path} for every frame that exists locally after downloading the missing ones."""
    from ztf_downloads.ztf_download import batch_download_resumable, build_sci_url

    if download_fn is None:
        download_fn = batch_download_resumable
    names = {frame_name(r): r for _, r in frames.iterrows()}
    local = locate_local_frames([cfg.frame_cache, *cfg.local_roots])
    todo = {n: r for n, r in names.items() if n not in local}
    logging.info(
        "Full frames: %s needed, %s already on disk, %s to download (<= ~%.1f GB)",
        len(names), len(names) - len(todo), len(todo), len(todo) * _EST_MB_PER_FRAME / 1024.0,
    )
    if len(names) > cfg.max_frames:
        raise RuntimeError(
            f"{len(names)} full frames needed (> full_frame_max_frames={cfg.max_frames}). "
            "Check the candidate list / windows, or raise the limit on purpose."
        )
    if todo:
        items = [
            (build_sci_url(r, suffix=FRAME_SUFFIX), n, str(int(r["filefracday"]))[:8]) for n, r in todo.items()
        ]
        # The progress file is tied to this exact item list: chunk indices of a different list would be skipped.
        tag = hashlib.sha1("|".join(sorted(n for n, _, _ in items)).encode()).hexdigest()[:12]
        download_fn(
            items,
            out_dir=str(cfg.frame_cache),
            progress_json=str(cfg.frame_cache / f"full_frames_{tag}.progress.json"),
            max_workers=int(cfg.download_workers),
            chunk_size=50,
        )
        local = locate_local_frames([cfg.frame_cache, *cfg.local_roots])
    missing = [n for n in names if n not in local]
    if missing:
        logging.warning("%s frames are not available (no difference image at IRSA?); their cutouts are skipped", len(missing))
    return {n: local[n] for n in names if n in local}


# --------------------------------------------------------------------------- #
# 3b. Forced measurement on the full frame: the blind-search statistic at a fixed position
# --------------------------------------------------------------------------- #
def filter_maps(data: np.ndarray, valid: np.ndarray, fwhm_px: float, box: int = 64):
    """Matched-filter map, its background and rms, and the validity mask.

    Same computation as ``blind_detect.matched_filter_snr`` (snr = (filt - bkg) / rms), but
    the pieces are returned so that flux and flux error can be derived as well.
    """
    from ztf_downloads.blind_detect import FWHM_TO_SIGMA, _background_and_rms

    sigma = float(fwhm_px) * FWHM_TO_SIGMA
    weight = gaussian_filter(valid.astype(np.float32), sigma, mode="constant")
    flux = gaussian_filter(np.where(valid, data, 0.0).astype(np.float32), sigma, mode="constant")
    ok = weight > 0.5
    filt = np.full(data.shape, np.nan, dtype=np.float32)
    filt[ok] = flux[ok] / weight[ok]
    bkg, rms = _background_and_rms(filt, ok, box)
    return filt, bkg, rms, ok


def matched_filter_at(data: np.ndarray, valid: np.ndarray, x: float, y: float, sigma: float):
    """The matched filter evaluated exactly at a sub-pixel position (x, y).

    Identical to the filter map at pixel centres (same kernel radius and normalisation), but not
    degraded by rounding the position to a pixel.  Returns (filtered value, valid kernel weight).
    """
    radius = int(4.0 * sigma + 0.5)                      # scipy's gaussian_filter truncation
    x0, y0 = int(round(x)), int(round(y))
    xs = np.arange(x0 - radius, x0 + radius + 1)
    ys = np.arange(y0 - radius, y0 + radius + 1)
    w = np.outer(np.exp(-0.5 * ((ys - y) / sigma) ** 2), np.exp(-0.5 * ((xs - x) / sigma) ** 2))
    ny, nx = data.shape
    in_x, in_y = (xs >= 0) & (xs < nx), (ys >= 0) & (ys < ny)
    sub = np.zeros(w.shape)
    sub_valid = np.zeros(w.shape, bool)
    if in_x.any() and in_y.any():
        grid = np.ix_(in_y, in_x)
        sub[grid] = data[np.ix_(ys[in_y], xs[in_x])]
        sub_valid[grid] = valid[np.ix_(ys[in_y], xs[in_x])]
    wv = w * sub_valid
    weight = float(wv.sum() / w.sum())
    if weight <= 0.5:
        return np.nan, weight
    return float((wv * sub).sum() / wv.sum()), weight


class _FrameMaps:
    """Everything measured once per frame and reused for all candidates on it."""

    def __init__(self, data, header, name, mcfg):
        from ztf_downloads.blind_detect import FWHM_TO_SIGMA, _background_and_rms, parse_full_diff_name
        from ztf_downloads.snr_photometry_quadratic import _extract_fwhm_px, _extract_zero_point, pixel_scale_arcsec

        self.mcfg = mcfg
        self.data = data
        self.valid = np.isfinite(data) & (data > float(mcfg["min_valid_pixel"]))
        self.fwhm_px, self.fwhm_key = _extract_fwhm_px(header)
        self.sigma = float(self.fwhm_px) * FWHM_TO_SIGMA
        self.zp = _extract_zero_point(header)
        self.pixscale = float(pixel_scale_arcsec(header))
        self.ap_r = 2.0 * self.fwhm_px                                   # same aperture as the blind search
        # built ONCE per frame (a per-candidate np.where on a 3072x3080 frame costs ~30 ms each)
        self.filled = np.where(self.valid, data, 0.0).astype(np.float32)
        self.valid_f = self.valid.astype(np.float32)
        self.filt, self.bkg_f, self.rms_f, _ = filter_maps(data, self.valid, self.fwhm_px, int(mcfg["bkg_box"]))
        self.bkg_d, self.rms_d = _background_and_rms(data, self.valid, int(mcfg["bkg_box"]))
        self.parsed = parse_full_diff_name(name) or {}

    def measure(self, x: float, y: float) -> dict:
        m = self.mcfg
        ny, nx = self.data.shape
        ix = int(np.clip(round(x), 0, nx - 1))
        iy = int(np.clip(round(y), 0, ny - 1))
        thr = float(m["snr_threshold"])
        ul_sigma = float(m["upper_limit_sigma"]) if m.get("upper_limit_sigma") is not None else thr

        filt_at, _ = matched_filter_at(self.data, self.valid, x, y, self.sigma)
        rms_f, bkg_f = float(self.rms_f[iy, ix]), float(self.bkg_f[iy, ix])
        with np.errstate(invalid="ignore", divide="ignore"):
            snr_at = (filt_at - bkg_f) / rms_f if rms_f > 0 else np.nan
        # point-source flux for the Gaussian matched filter: F = (filt - bkg) * 4 pi sigma^2
        psf_norm = 4.0 * np.pi * self.sigma ** 2
        flux_mf = (filt_at - bkg_f) * psf_norm
        flux_err_mf = rms_f * psf_norm

        # aperture photometry in a small window around the position (identical to doing it on the whole frame:
        # the window is clipped at the image border exactly like the frame is)
        area = float(np.pi * self.ap_r ** 2)
        half = int(np.ceil(self.ap_r)) + 2
        wx0, wy0 = max(int(np.floor(x)) - half, 0), max(int(np.floor(y)) - half, 0)
        wx1, wy1 = min(int(np.floor(x)) + half + 2, nx), min(int(np.floor(y)) + half + 2, ny)
        if wx1 > wx0 and wy1 > wy0:
            aper = CircularAperture([(x - wx0, y - wy0)], r=self.ap_r)
            ap_sum = float(aperture_photometry(self.filled[wy0:wy1, wx0:wx1].astype(np.float64), aper)["aperture_sum"][0])
            valid_frac = float(aperture_photometry(self.valid_f[wy0:wy1, wx0:wx1].astype(np.float64), aper)["aperture_sum"][0]) / area
        else:
            ap_sum, valid_frac = 0.0, 0.0
        bkg_at, rms_at = float(self.bkg_d[iy, ix]), float(self.rms_d[iy, ix])
        net = ap_sum - bkg_at * area
        flux_err = float(np.sqrt(area) * rms_at)
        snr_ap = net / flux_err if flux_err > 0 else np.nan

        measurable = (
            np.isfinite(snr_at) and valid_frac >= float(m["min_valid_frac"]) and np.isfinite(flux_err_mf) and flux_err_mf > 0
        )
        detection = bool(measurable and snr_at >= thr)
        mag = mag_err = upper_limit = np.nan
        if detection and np.isfinite(self.zp) and net > 0:
            mag = float(self.zp - 2.5 * np.log10(net))
            mag_err = float(1.0857362047581294 * flux_err / net)
        elif measurable and not detection and np.isfinite(self.zp):
            upper_limit = float(self.zp - 2.5 * np.log10(ul_sigma * flux_err_mf))
        tier = "not_significant"
        if np.isfinite(snr_at):
            tier = "secure" if snr_at >= 5.0 else ("marginal" if snr_at >= thr else "not_significant")
        return {
            "fwhm_px": float(self.fwhm_px), "fwhm_header_key": self.fwhm_key, "aperture_radius_px": float(self.ap_r),
            "aperture_sum": ap_sum, "background_mean": bkg_at, "background_median": bkg_at, "background_std": rms_at,
            "aperture_area_px": area, "net_flux": float(net), "flux_err": flux_err, "snr": float(snr_ap),
            "null_flux_median": np.nan, "null_flux_std": np.nan, "n_null_apertures": 0,
            "snr_empirical": float(snr_at) if np.isfinite(snr_at) else np.nan,   # matched-filter SNR at the position
            "p_value_empirical": np.nan, "significance_tier": tier,
            "mag": mag, "mag_err": mag_err, "upper_limit": upper_limit, "detection": detection,
            "zero_point": float(self.zp) if np.isfinite(self.zp) else np.nan,
            "pixel_scale_arcsec_per_px": self.pixscale,
            "flux_mf": float(flux_mf) if np.isfinite(flux_mf) else np.nan, "flux_err_mf": float(flux_err_mf),
            "valid_aperture_frac": valid_frac,
            "status": "ok" if measurable else "not_measurable",
            "measurement_source": "full_frame_matched_filter",
        }


# --------------------------------------------------------------------------- #
# 4. Cut out
# --------------------------------------------------------------------------- #
_WCS_KEY = re.compile(r"^(A|B|AP|BP)_(ORDER|\d+_\d+)$|^(PV|CD|PC|CDELT|CRPIX|CRVAL|CTYPE|CUNIT)\d*(_\d+)?$")
_STRUCT_KEYS = ("SIMPLE", "XTENSION", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "PCOUNT", "GCOUNT",
                "BZERO", "BSCALE", "CHECKSUM", "DATASUM", "LONPOLE", "LATPOLE")


def cutout_path(cfg: FullFrameConfig, row_label: str, ra: float, dec: float, filtercode: str, filefracday: int, fname: str) -> Path:
    name = f"{row_label}_RA{ra:.4f}_DEC{dec:.4f}_{filtercode}_{int(filefracday):014d}__{fname}"
    return Path(cfg.cutout_root) / str(row_label) / name


def _first_2d(path: Path):
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            data = getattr(hdu, "data", None)
            if isinstance(data, np.ndarray) and data.ndim == 2:
                return np.asarray(data, dtype=np.float32), hdu.header.copy()
    raise ValueError(f"No 2D image in {path}")


def _cutout_header(header, cut: Cutout2D, src_name: str, ra: float, dec: float, size_arcsec: float):
    hdr = header.copy()
    for key in list(hdr.keys()):
        if key in _STRUCT_KEYS or _WCS_KEY.match(key) or key in ("RADESYS", "EQUINOX", "WCSAXES"):
            hdr.remove(key, ignore_missing=True, remove_all=True)
    wcs_hdr = cut.wcs.to_header(relax=True)
    if "CDELT1" in wcs_hdr:   # astropy writes PC + CDELT; ZTF headers (and pixel_scale_arcsec) use the CD matrix
        cd = np.asarray(cut.wcs.pixel_scale_matrix, float)
        for key in ("PC1_1", "PC1_2", "PC2_1", "PC2_2", "CDELT1", "CDELT2"):
            wcs_hdr.remove(key, ignore_missing=True)
        for (i, j), val in np.ndenumerate(cd):
            wcs_hdr[f"CD{i + 1}_{j + 1}"] = (float(val), "[deg/px] linear WCS matrix")
    hdr.update(wcs_hdr)
    hdr["CUTSRC"] = (src_name[:68], "full frame this cutout was taken from")
    hdr["CUTRA"] = (float(ra), "[deg] requested cutout centre")
    hdr["CUTDEC"] = (float(dec), "[deg] requested cutout centre")
    hdr["CUTSIZE"] = (float(size_arcsec), "[arcsec] requested cutout size")
    return hdr


def _cut_one_frame(task):
    """Open one frame once; measure and cut out all its candidates.

    jobs: (ra, dec, out_path, object_id, need_cut, need_measure).
    Returns a list of (status, out_path, record or None).
    """
    frame_path, src_name, jobs, size_arcsec, mcfg, stamps = task
    out: list[tuple[str, str, dict | None]] = []
    todo = [j for j in jobs if j[4] or j[5]]
    out += [("exists", j[2], None) for j in jobs if not (j[4] or j[5])]
    if not todo:
        return out
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AstropyWarning)
            data, header = _first_2d(Path(frame_path))
            wcs = WCS(header)
            wcs = wcs.celestial if getattr(wcs, "naxis", 2) > 2 else wcs
            ny, nx = data.shape
            maps = _FrameMaps(data, header, src_name, mcfg) if any(j[5] for j in todo) else None
            for ra, dec, op, object_id, need_cut, need_measure in todo:
                x, y = wcs.all_world2pix(float(ra), float(dec), 0)
                if not (np.isfinite(x) and np.isfinite(y) and -0.5 <= x < nx - 0.5 and -0.5 <= y < ny - 0.5):
                    out.append(("off_frame", op, None))
                    continue
                cut = None
                if stamps:
                    cut = Cutout2D(
                        data,
                        SkyCoord(float(ra) * u.deg, float(dec) * u.deg),
                        size=(size_arcsec * u.arcsec, size_arcsec * u.arcsec),
                        wcs=wcs,
                        mode="trim",
                    )
                record = None
                if need_measure:
                    record = maps.measure(float(x), float(y))
                    # pixel position: inside the stamp if there is one, else on the full frame
                    cx, cy = cut.to_cutout_position((float(x), float(y))) if cut is not None else (x, y)
                    record.update(
                        image_path=str(op), source_x_px=float(cx), source_y_px=float(cy), object_id=str(object_id),
                        ra=float(ra), dec=float(dec), filter=str(maps.parsed.get("filter", "")),
                        filefracday=str(maps.parsed.get("filefracday", "")), field=int(maps.parsed.get("field", -1)),
                        ccdid=int(maps.parsed.get("ccdid", -1)), qid=int(maps.parsed.get("qid", -1)),
                    )
                if need_cut:
                    hdr = _cutout_header(header, cut, src_name, ra, dec, size_arcsec)
                    opath = Path(op)
                    opath.parent.mkdir(parents=True, exist_ok=True)
                    tmp = opath.with_name(opath.name + ".part")
                    fits.PrimaryHDU(data=np.ascontiguousarray(cut.data, dtype=np.float32), header=hdr).writeto(tmp, overwrite=True)
                    tmp.replace(opath)   # plain FITS under the original ".fits.fz" name, like the IRSA cutout service delivered
                out.append(("written" if need_cut else "measured", op, record))
    except Exception as exc:  # one broken frame must not stop the others
        out += [("error:" + str(exc)[:120], j[2], None) for j in todo]
    return out


def _measure_settings(cfg: FullFrameConfig) -> dict:
    return {
        "snr_threshold": float(cfg.snr_threshold),
        "upper_limit_sigma": None if cfg.upper_limit_sigma is None else float(cfg.upper_limit_sigma),
        "bkg_box": int(cfg.bkg_box),
        "min_valid_pixel": float(cfg.min_valid_pixel),
        "min_valid_frac": float(cfg.min_valid_frac),
        "size_arcsec": float(cfg.size_arcsec),
    }


_RECORD_DTYPES = {"object_id": str, "filefracday": str, "filter": str, "image_path": str, "fwhm_header_key": str}


def load_records(records_csv: Path, settings: dict) -> pd.DataFrame:
    """Cached forced measurements; discarded when the measurement settings changed."""
    sig = Path(str(records_csv) + ".settings.json")
    if sig.exists() and json.loads(sig.read_text()) != settings:
        logging.info("Measurement settings changed: discarding cached forced measurements")
        records_csv.unlink(missing_ok=True)
    sig.write_text(json.dumps(settings, indent=1))
    if not records_csv.exists() or records_csv.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(records_csv, dtype=_RECORD_DTYPES, low_memory=False)


def cut_out_all(
    pairs: pd.DataFrame,
    frames: pd.DataFrame,
    paths: dict[str, Path],
    cfg: FullFrameConfig,
    records_csv: Path | None = None,
) -> dict:
    """Cut every pair out of its frame and (cfg.measure) measure it on the full frame."""
    measure = bool(cfg.measure) and records_csv is not None
    settings = _measure_settings(cfg)
    known = set()
    if measure:
        cached = load_records(records_csv, settings)
        known = set(cached["image_path"]) if not cached.empty else set()

    tasks = []
    for k, grp in pairs.groupby("frame_idx", sort=False):
        fr = frames.loc[k]
        fname = frame_name(fr)
        if fname not in paths:
            continue
        jobs = []
        for r in grp.itertuples():
            op = str(cutout_path(cfg, r.row_label, r.ra, r.dec, str(fr["filtercode"]), int(fr["filefracday"]), fname))
            need_cut = bool(cfg.write_stamps) and not (Path(op).exists() and Path(op).stat().st_size > 0)
            jobs.append((float(r.ra), float(r.dec), op, str(r.object_id), need_cut, measure and op not in known))
        tasks.append((str(paths[fname]), fname, jobs, float(cfg.size_arcsec), settings if measure else None, bool(cfg.write_stamps)))

    counts: dict[str, int] = {}
    errors: list[str] = []

    def _tally(results):
        rows = []
        for status, op, record in results:
            key = "error" if status.startswith("error") else status
            counts[key] = counts.get(key, 0) + 1
            if key == "error":
                errors.append(f"{Path(op).name}: {status}")
            if record is not None:
                rows.append(record)
        if rows and records_csv is not None:                     # saved per frame: an interrupted run keeps its work
            df = pd.DataFrame(rows)
            df.to_csv(records_csv, mode="a", header=not (records_csv.exists() and records_csv.stat().st_size > 0), index=False)

    if cfg.cutout_workers <= 1 or len(tasks) <= 1:
        for t in tqdm(tasks, desc="Measuring candidates on full frames", unit="frame", dynamic_ncols=True):
            _tally(_cut_one_frame(t))
    else:
        with ProcessPoolExecutor(max_workers=int(cfg.cutout_workers)) as ex:
            futs = [ex.submit(_cut_one_frame, t) for t in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Measuring candidates on full frames", unit="frame", dynamic_ncols=True):
                _tally(fut.result())
    if errors:
        logging.warning("%s cutouts/measurements failed, e.g. %s", len(errors), errors[:3])
    return counts


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_full_frame_cutouts(
    targets: pd.DataFrame,
    *,
    pre_window,
    post_window,
    post_filters=("zg", "zr", "zi"),
    cfg: FullFrameConfig,
    work_dir: Path,
    parse_filefracday: Callable,
    search_fn: Callable | None = None,
    download_fn: Callable | None = None,
) -> dict:
    """Make every missing pre/post-trigger cutout of ``targets`` from full frames.

    targets: object_id, row_label, ra, dec, need_pre, need_post (bool).
    pre_window = (start, trigger), post_window = (trigger, end): pandas Timestamps.
    """
    targets = targets.dropna(subset=["ra", "dec"]).reset_index(drop=True)
    targets = targets[targets["need_pre"] | targets["need_post"]].reset_index(drop=True)
    if targets.empty:
        return {"targets": 0, "records": pd.DataFrame()}

    starts, ends = [], []
    if targets["need_pre"].any():
        starts.append(pre_window[0]); ends.append(pre_window[1])
    if targets["need_post"].any():
        starts.append(post_window[0]); ends.append(post_window[1])
    # IRSA's lower date bound is exclusive: start one day early; the exact cut is done below.
    date_start = (min(starts) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    date_end = (max(ends) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    grid = build_query_grid(targets["ra"], targets["dec"], cfg.grid_step_deg, cfg.max_grid_positions)
    logging.info("Full-frame route: %s targets, %s metadata query points, %s..%s", len(targets), len(grid), date_start, date_end)
    meta = fetch_region_metadata(grid, Path(work_dir), date_start, date_end, cfg, search_fn=search_fn)
    if meta.empty:
        logging.warning("No exposures found for the area/window")
        return {"targets": len(targets), "frames_in_area": 0, "cutouts": 0, "records": pd.DataFrame()}

    pairs, frames = plan_pairs(
        targets, meta, pre_window=pre_window, post_window=post_window,
        post_filters=post_filters, parse_filefracday=parse_filefracday,
    )
    logging.info("%s exposures in the area -> %s (target, exposure) pairs on %s frames", len(meta), len(pairs), len(frames))
    if pairs.empty:
        return {"targets": len(targets), "frames_in_area": int(len(meta)), "cutouts": 0, "records": pd.DataFrame()}

    paths = ensure_frames(frames, cfg, download_fn=download_fn)
    records_csv = Path(work_dir) / "forced_measurements.csv"
    counts = cut_out_all(pairs, frames, paths, cfg, records_csv=records_csv if cfg.measure else None)
    logging.info("Measurements / stamps: %s", counts)
    records = pd.DataFrame()
    if cfg.measure:
        cached = load_records(records_csv, _measure_settings(cfg))
        if not cached.empty:
            # only the pairs of THIS run (the file may hold earlier runs' candidates / windows)
            wanted = set()
            for k, grp in pairs.groupby("frame_idx", sort=False):
                fr = frames.loc[k]
                fname = frame_name(fr)
                wanted.update(
                    str(cutout_path(cfg, r.row_label, r.ra, r.dec, str(fr["filtercode"]), int(fr["filefracday"]), fname))
                    for r in grp.itertuples()
                )
            records = cached[cached["image_path"].isin(wanted)].reset_index(drop=True)
    return {"targets": len(targets), "frames_in_area": int(len(meta)), "pairs": int(len(pairs)),
            "frames_used": int(len(frames)), "frames_available": len(paths), "records": records,
            "stamps_written": bool(cfg.write_stamps), **counts}
