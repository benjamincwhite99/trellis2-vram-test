"""Stages 3, 4 and 6: frame scoring, tier-1 coverage pool, tier-2 conditioning
views.

Scoring metrics (LapVar/Tenengrad/pHash/ORB) are lifted pure from the
photogrammetry scorer; NEW here is the consecutive-pair LK optical flow at
640px whose per-frame median horizontal component acts as a rotation proxy —
its cumulative sum is the azimuth coordinate used for viewpoint-diversity
binning (tier 1) and farthest-point sampling (tier 2). Photos skip flow.

Two-tier design: 24-40 coverage pool feeds *selection*; only 4-16 canonical
views feed TRELLIS conditioning.
"""
import shutil
from pathlib import Path

import numpy as np

from ..shared.io_utils import StageError, jread, jwrite

# Flow smaller than this total sweep (px @640) means the capture shows no
# usable orbital motion — the azimuth axis would be noise, so selection falls
# back to uniform temporal thinning. ~24px is under 1px/frame on a typical
# 30+-frame capture, i.e. indistinguishable from tracker jitter.
DEGENERATE_AZIMUTH_RANGE_PX = 24.0
MIN_FLOW_TRACKS = 8          # fewer tracked points -> flow unusable for that pair
FLOW_WIDTH = 640
PHASH_DISTINCT = 6           # Hamming distance floor for "distinct view" (lifted)


# --------------------------------------------------------------------------- #
# Stage 3 — ScoreFrames
# --------------------------------------------------------------------------- #

def score_frame(bgr) -> dict:
    """Pure per-frame quality metrics (lifted verbatim from the photogrammetry
    scorer): sharpness (LapVar), contrast-normalized sharpness, Tenengrad,
    luminance/clipping, pHash, ORB keypoint count."""
    import cv2
    import imagehash
    from PIL import Image

    img = bgr
    h, w = img.shape[:2]
    scale = 1280.0 / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_var = float(gray.var())
    return {
        "sharpness": lap_var,
        "sharpness_norm": float(lap_var / max(contrast_var, 1.0)),
        "tenengrad": float((gx ** 2 + gy ** 2).mean()),
        "mean_lum": float(gray.mean()),
        "clip_hi": float((gray > 250).mean()),
        "clip_lo": float((gray < 5).mean()),
        "phash": str(imagehash.phash(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))),
        "keypoints": len(cv2.ORB_create(2000).detect(gray)),
    }


def pair_flow_dx(prev_gray, gray) -> float | None:
    """Median horizontal LK flow between two consecutive 640px grayscale
    frames. Positive = scene moving right (camera orbiting left). None when
    too few points track — that pair contributes no azimuth information."""
    import cv2
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01,
                                  minDistance=10)
    if pts is None or len(pts) < MIN_FLOW_TRACKS:
        return None
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None)
    ok = status.ravel() == 1
    if ok.sum() < MIN_FLOW_TRACKS:
        return None
    dx = (nxt[ok, 0, 0] - pts[ok, 0, 0])
    return float(np.median(dx))


def score_frames(ctx):
    import cv2

    from .ingest import ingest_photos_as_frames

    frames = ctx.d("frames")
    if ctx.input_type == "photos" and not list(frames.glob("*.jpg")):
        ingest_photos_as_frames(ctx)

    files = sorted(frames.glob("*.jpg"))
    scores, prev_gray = {}, None
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            ctx.warn(f"Skipped one unreadable frame ({f.name}).")
            continue
        s = score_frame(img)
        if ctx.input_type == "video":
            h, w = img.shape[:2]
            scale = FLOW_WIDTH / w
            small = cv2.cvtColor(
                cv2.resize(img, (FLOW_WIDTH, max(int(h * scale), 1))), cv2.COLOR_BGR2GRAY)
            s["flow_dx"] = pair_flow_dx(prev_gray, small) if prev_gray is not None else 0.0
            prev_gray = small
        scores[f.name] = s

    if not scores:
        raise StageError("A102", "No readable frames were produced from your upload.")
    jwrite(ctx.job_dir / "metadata" / "frame_scores.json", scores)
    sharp = [s["sharpness"] for s in scores.values()]
    flows = [s.get("flow_dx") for s in scores.values() if s.get("flow_dx") is not None]
    return {"outputs": ["metadata/frame_scores.json"], "n_scored": len(scores),
            "median_sharpness": float(np.median(sharp)) if sharp else 0,
            "flow_frames": len(flows),
            "median_abs_flow_px": float(np.median(np.abs(flows))) if flows else 0.0}


# --------------------------------------------------------------------------- #
# Stage 4 — SelectCoveragePool (tier 1 -> 24-40)
# --------------------------------------------------------------------------- #

def estimate_azimuth_track(names: list, scores: dict) -> tuple:
    """Cumulative signed horizontal flow as an azimuth coordinate per frame
    (temporal order). Returns (azimuth dict name->float, degenerate bool)."""
    az, cum, valid = {}, 0.0, 0
    for n in names:
        dx = scores[n].get("flow_dx")
        if dx is not None:
            cum += dx
            valid += 1
        az[n] = cum
    vals = np.array(list(az.values()))
    span = float(vals.max() - vals.min()) if len(vals) else 0.0
    valid_frac = valid / max(len(names) - 1, 1)
    degenerate = span < DEGENERATE_AZIMUTH_RANGE_PX or valid_frac < 0.5
    return az, degenerate


def _uniform_thin(names: list, cap: int) -> list:
    if len(names) <= cap:
        return list(names)
    idx = np.linspace(0, len(names) - 1, cap).round().astype(int)
    return [names[i] for i in sorted(set(idx))]


def select_coverage_pool_core(scores: dict, input_type: str, *, pool_min=24,
                              pool_max=40, flow_bins=32) -> tuple:
    """Pure tier-1 selection: sharpness/clip floor (A201), pHash dedup,
    azimuth binning (video) or temporal thinning (photos / degenerate flow),
    distinct-view floor (A202). Returns (kept names, report dict)."""
    import imagehash

    names = sorted(scores)
    sharp = np.array([scores[n]["sharpness"] for n in names])

    # Sharpness floor: relative p35 capped at LapVar 100, absolute floor 25
    # (lifted rationale: shed blur-prone video's soft frames without deleting
    # a uniformly sharp capture's coverage). clip_hi<0.10 rejects blowouts.
    floor = max(25.0, min(float(np.percentile(sharp, 35)), 100.0))
    ok = [n for n in names
          if scores[n]["sharpness"] >= floor and scores[n].get("clip_hi", 0.0) < 0.10]
    blur_reject_pct = 1.0 - len(ok) / max(len(names), 1)
    if blur_reject_pct > 0.70:
        raise StageError("A201", "Your capture was too blurry to use. Move slower and "
                         "keep the subject in focus.",
                         dev=f"blur_reject={blur_reject_pct:.0%}, floor={floor:.0f}")

    # pHash dedup, Hamming >= 6 (lifted).
    kept, hashes = [], []
    for n in ok:
        h = imagehash.hex_to_hash(scores[n]["phash"])
        if all(h - h2 >= PHASH_DISTINCT for h2 in hashes):
            kept.append(n)
            hashes.append(h)

    azimuth, degenerate = ({}, True)
    if input_type == "video":
        azimuth, degenerate = estimate_azimuth_track(names, scores)

    bins = {}
    if input_type == "video" and not degenerate:
        # Viewpoint-diversity binning: cumulative flow -> uniform bins ->
        # sharpest frame per bin.
        az_vals = np.array([azimuth[n] for n in kept])
        lo, hi = float(az_vals.min()), float(az_vals.max())
        edges = np.linspace(lo, hi, flow_bins + 1)
        which = np.clip(np.digitize(az_vals, edges[1:-1]), 0, flow_bins - 1)
        selected = []
        for b in range(flow_bins):
            members = [kept[i] for i in range(len(kept)) if which[i] == b]
            if members:
                best = max(members, key=lambda n: scores[n]["sharpness"])
                selected.append(best)
                bins[best] = b
        # Top up to pool_min with the sharpest unselected deduped frames so a
        # clustered azimuth histogram doesn't starve the pool.
        if len(selected) < pool_min:
            rest = sorted((n for n in kept if n not in bins),
                          key=lambda n: -scores[n]["sharpness"])
            for n in rest[:pool_min - len(selected)]:
                selected.append(n)
                bins[n] = int(which[kept.index(n)])
        pool = sorted(selected)
        mode = "flow_bins"
    else:
        # Photos, or video whose flow track is degenerate: uniform temporal
        # thinning over the deduped survivors.
        pool = _uniform_thin(kept, pool_max)
        mode = "temporal_thin" if input_type == "video" else "photos"

    pool = _uniform_thin(pool, pool_max)
    # TRELLIS supports one or more still photos. The four-view floor is a
    # capture-quality gate for video, not a reason to make the advertised
    # single-image path impossible.
    min_distinct = 4 if input_type == "video" else 1
    if len(pool) < min_distinct:
        raise StageError("A202", "Not enough distinct viewpoints. Move around the "
                         "subject while capturing, keeping it centered.",
                         dev=f"kept={len(pool)} after dedup/binning, min={min_distinct}")

    report = {"kept": len(pool), "candidates": len(names),
              "sharpness_floor": floor, "blur_reject_pct": blur_reject_pct,
              "selection_mode": mode, "flow_degenerate": bool(degenerate),
              "frames": pool,
              "azimuth": {n: azimuth.get(n) for n in pool} if azimuth else {},
              "bins": {n: bins.get(n) for n in pool} if bins else {}}
    return pool, report


def select_coverage_pool(ctx):
    scores = jread(ctx.job_dir / "metadata" / "frame_scores.json")
    p = ctx.params
    pool, report = select_coverage_pool_core(
        scores, ctx.input_type, pool_min=p.pool_min, pool_max=p.pool_max,
        flow_bins=p.flow_bins)
    if len(pool) < p.pool_min:
        ctx.warn("Few usable frames — coverage may be incomplete. A slow orbit with "
                 "24+ sharp, distinct views works best.")
    selected = ctx.d("selected")
    for n in pool:
        shutil.copy2(ctx.job_dir / "frames" / n, selected / n)
    jwrite(ctx.job_dir / "metadata" / "selection_report.json", report)
    return {"outputs": ["selected/", "metadata/selection_report.json"],
            "kept": report["kept"], "blur_reject_pct": report["blur_reject_pct"],
            "selection_mode": report["selection_mode"],
            "flow_degenerate": report["flow_degenerate"]}


# --------------------------------------------------------------------------- #
# Stage 6 — SelectCondViews (tier 2 -> n_cond, 4-16)
# --------------------------------------------------------------------------- #

def farthest_point_order(dist: np.ndarray, seed: int) -> list:
    """Greedy farthest-point ordering over a (N, N) distance matrix, starting
    at seed. Returns index order (seed first)."""
    n = dist.shape[0]
    chosen = [seed]
    d = dist[seed].copy()
    for _ in range(n - 1):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, dist[nxt])
    return chosen


def select_cond_views_core(candidates: list, scores: dict, azimuth: dict,
                           input_type: str, n_cond: int) -> list:
    """Pure tier-2 selection from mask-QA survivors: seed = sharpest, then
    farthest-point sampling on azimuth (video) / pHash distance (photos)."""
    import imagehash

    if len(candidates) <= n_cond:
        return list(candidates)
    seed = int(np.argmax([scores[n]["sharpness"] for n in candidates]))
    if input_type == "video" and azimuth:
        az = np.array([azimuth.get(n) or 0.0 for n in candidates], dtype=float)
        dist = np.abs(az[:, None] - az[None, :])
    else:
        hashes = [imagehash.hex_to_hash(scores[n]["phash"]) for n in candidates]
        dist = np.array([[float(a - b) for b in hashes] for a in hashes])
    order = farthest_point_order(dist, seed)
    picked = sorted(order[:n_cond])
    return [candidates[i] for i in picked]


def select_cond_views(ctx):
    matting = jread(ctx.job_dir / "metadata" / "matting.json")
    survivors = [v["frame"] for v in matting["views"] if v["qa_pass"]]
    scores = jread(ctx.job_dir / "metadata" / "frame_scores.json")
    selection = jread(ctx.job_dir / "metadata" / "selection_report.json")

    chosen = select_cond_views_core(survivors, scores, selection.get("azimuth", {}),
                                    ctx.input_type, ctx.params.n_cond)
    if len(chosen) < ctx.params.n_cond:
        ctx.warn(f"Only {len(chosen)} clean view(s) available for conditioning "
                 f"(target {ctx.params.n_cond}).")

    cond = ctx.d("cond_views")
    outputs = []
    for n in chosen:
        src = ctx.job_dir / "selected" / "matted" / f"{Path(n).stem}.png"
        dst = cond / f"{Path(n).stem}.png"
        shutil.copy2(src, dst)
        outputs.append(f"cond_views/{dst.name}")
    jwrite(ctx.job_dir / "metadata" / "cond_views.json",
           {"n_cond": len(chosen), "frames": chosen,
            "files": outputs, "azimuth": {n: selection.get("azimuth", {}).get(n)
                                          for n in chosen}})
    return {"outputs": outputs + ["metadata/cond_views.json"], "n_cond": len(chosen)}
