"""Stage 5 — MatteViews: BiRefNet background removal + mask QA.

Mattes only min(2*n_cond, 16) sharpest bin-stratified frames from the tier-1
pool (TRELLIS consumes n_cond; never matte all 40). Mask edge = geometry edge,
so QA rejects occluded/cropped/fragmented masks before they can poison the
DINOv3 fusion. onnxruntime GPU EP with CPU fallback; provider recorded.
"""
import numpy as np

from ..shared.io_utils import StageError, jread, jwrite

MATTE_CAP = 16
ALPHA_THRESHOLD = 128

# QA rejection thresholds (plan-locked)
AREA_FRAC_RANGE = (0.02, 0.85)
BORDER_TOUCH_MAX = 0.05
SOLIDITY_MIN = 0.5
MULTI_BLOB_FRAC = 0.20      # 2nd blob >20% of largest => fragmented / occluded


class MattingSession:
    """Process-level birefnet-general session (loads once, reused across jobs)."""
    _session = None
    _provider = None

    def __init__(self, model: str = "birefnet-general"):
        if MattingSession._session is None:
            # onnxruntime-gpu does not automatically discover the CUDA/cuDNN
            # shared libraries bundled with modern PyTorch wheels. Its loader
            # helper resolves them before rembg creates the session.
            try:
                import onnxruntime as ort
                if hasattr(ort, "preload_dlls"):
                    ort.preload_dlls()
            except Exception:
                pass
            from rembg import new_session
            try:
                MattingSession._session = new_session(
                    model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            except Exception:
                MattingSession._session = new_session(
                    model, providers=["CPUExecutionProvider"])
            try:
                MattingSession._provider = \
                    MattingSession._session.inner_session.get_providers()[0]
            except Exception:
                MattingSession._provider = "unrecorded"
        self.session = MattingSession._session
        self.provider = MattingSession._provider

    def matte(self, pil_img):
        from rembg import remove
        return remove(pil_img.convert("RGBA"), session=self.session)


def clean_mask(alpha: np.ndarray) -> np.ndarray:
    """Alpha post-processing: threshold 128 -> largest blob -> morphological
    close -> fill holes. Returns uint8 {0, 255}."""
    import cv2
    m = (np.asarray(alpha) >= ALPHA_THRESHOLD).astype(np.uint8)
    if m.sum() == 0:
        return m * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (labels == largest).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
    # Fill holes: flood the background from the border; unflooded zeros are holes.
    flood = m.copy()
    ff_mask = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 1)
    m = m | (1 - flood)
    return (m * 255).astype(np.uint8)


def mask_qa(mask: np.ndarray) -> dict:
    """Pure occlusion/crop QA on a binary mask. Returns metrics + reject
    reasons; ok=True when the mask is usable as a geometry edge."""
    import cv2
    m = (np.asarray(mask) > 0).astype(np.uint8)
    h, w = m.shape
    area_frac = float(m.mean())
    border = np.concatenate([m[0, :], m[-1, :], m[:, 0], m[:, -1]])
    border_touch = float(border.mean())

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    blob_areas = sorted(stats[1:, cv2.CC_STAT_AREA].tolist(), reverse=True) if n > 1 else []
    multi_blob = len(blob_areas) > 1 and blob_areas[1] > MULTI_BLOB_FRAC * blob_areas[0]

    solidity = 1.0
    if blob_areas:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        blob = (labels == largest).astype(np.uint8)
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            hull_area = cv2.contourArea(cv2.convexHull(c))
            if hull_area > 0:
                solidity = float(cv2.contourArea(c) / hull_area)

    reasons = []
    if not AREA_FRAC_RANGE[0] <= area_frac <= AREA_FRAC_RANGE[1]:
        reasons.append(f"area_frac={area_frac:.3f}")
    if border_touch > BORDER_TOUCH_MAX:
        reasons.append(f"border_touch={border_touch:.3f}")
    if solidity < SOLIDITY_MIN:
        reasons.append(f"solidity={solidity:.2f}")
    if multi_blob:
        reasons.append("multi_blob")
    return {"ok": not reasons, "area_frac": round(area_frac, 4),
            "border_touch": round(border_touch, 4), "solidity": round(solidity, 3),
            "blobs": len(blob_areas), "reasons": reasons}


def _stratified_matte_set(pool: list, scores: dict, bins: dict, quota: int) -> list:
    """Sharpest-per-bin round robin until quota (falls back to temporal chunks
    when no bins exist — photos / degenerate flow)."""
    if not bins:
        chunks = np.array_split(np.array(pool), min(quota, len(pool)))
        return [max(c.tolist(), key=lambda n: scores[n]["sharpness"]) for c in chunks if len(c)]
    by_bin = {}
    for n in pool:
        by_bin.setdefault(bins.get(n), []).append(n)
    for b in by_bin:
        by_bin[b].sort(key=lambda n: -scores[n]["sharpness"])
    chosen, rank = [], 0
    while len(chosen) < min(quota, len(pool)):
        added = False
        for b in sorted(by_bin, key=lambda x: (x is None, x)):
            if rank < len(by_bin[b]) and len(chosen) < quota:
                chosen.append(by_bin[b][rank])
                added = True
        if not added:
            break
        rank += 1
    return sorted(chosen)


def matte_views(ctx):
    from PIL import Image

    scores = jread(ctx.job_dir / "metadata" / "frame_scores.json")
    selection = jread(ctx.job_dir / "metadata" / "selection_report.json")
    pool = selection["frames"]
    quota = min(2 * ctx.params.n_cond, MATTE_CAP)
    targets = _stratified_matte_set(pool, scores, selection.get("bins", {}), quota)

    session = MattingSession()
    matted_dir = ctx.d("selected", "matted")
    views, survivors = [], 0
    for name in targets:
        img = Image.open(ctx.job_dir / "frames" / name)
        rgba = session.matte(img)
        alpha = np.asarray(rgba)[:, :, 3]
        # QA the uncollapsed prediction so the multi-blob check can actually
        # detect fragmented masks. clean_mask intentionally keeps only the
        # largest blob for the conditioning image.
        qa = mask_qa(alpha >= ALPHA_THRESHOLD)
        cleaned = clean_mask(alpha)
        rec = {"frame": name, "qa_pass": qa["ok"], **qa}
        if qa["ok"]:
            arr = np.asarray(rgba).copy()
            arr[:, :, 3] = cleaned
            out = matted_dir / f"{name.rsplit('.', 1)[0]}.png"
            Image.fromarray(arr, "RGBA").save(out)
            rec["file"] = f"selected/matted/{out.name}"
            survivors += 1
        views.append(rec)

    jwrite(ctx.job_dir / "metadata" / "matting.json",
           {"model": "birefnet-general", "provider": session.provider,
            "quota": quota, "views": views})
    if survivors == 0:
        raise StageError("A301", "We couldn't isolate the object cleanly in any frame. "
                         "Try a plain background and keep the whole object in frame.",
                         dev=f"0/{len(targets)} passed mask QA")
    return {"outputs": ["selected/matted/", "metadata/matting.json"],
            "matted": len(targets), "qa_passed": survivors,
            "provider": session.provider}
