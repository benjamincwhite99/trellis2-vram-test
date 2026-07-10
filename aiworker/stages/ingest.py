"""Stage 1-2: input validation and frame extraction.

Same accept set / ffprobe flow as the photogrammetry intake (lifted), with the
AI-worker differences: photo floor drops to 1 (TRELLIS.2 works single-image;
warn below 4 views), and the video frame floor drops to 4 (conditioning needs
4-16 views, not SfM's 20+).
"""
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np

from ..shared.io_utils import StageError, jwrite, sh

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff", ".webp", ".bmp"}
MAX_ZIP_FILES = 1000
MAX_ZIP_UNCOMPRESSED_BYTES = 2 * 1024 ** 3


def _extract_photo_zip(zip_path: Path, destination: Path) -> None:
    """Extract regular files without permitting path traversal or zip bombs."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            members = [m for m in z.infolist() if not m.is_dir()]
            if len(members) > MAX_ZIP_FILES:
                raise StageError("A101", "That ZIP contains too many files.",
                                 dev=f"files={len(members)} > {MAX_ZIP_FILES}")
            total = sum(m.file_size for m in members)
            if total > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise StageError("A101", "That ZIP is too large after extraction.",
                                 dev=f"uncompressed={total}")
            for member in members:
                rel = Path(member.filename.replace("\\", "/"))
                if rel.is_absolute() or ".." in rel.parts:
                    raise StageError("A101", "That ZIP contains an unsafe file path.",
                                     dev=member.filename)
                # Only photo files are useful here. Ignoring metadata and macOS
                # resource-fork entries also keeps them out of later validation.
                if rel.suffix.lower() not in PHOTO_EXTS or rel.name.startswith("._"):
                    continue
                target = destination / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile as e:
        raise StageError("A101", "We couldn't read that ZIP file.",
                         dev=str(e)) from e


def validate_input(ctx):
    raw = ctx.d("raw")
    files = [f for f in raw.rglob("*") if f.is_file() and not f.name.endswith(".json")]
    if not files:
        raise StageError("A101", "We couldn't read your upload — no input file found.")

    # Expand a photo ZIP in place.
    zips = [f for f in files if f.suffix.lower() == ".zip"]
    if zips:
        _extract_photo_zip(zips[0], raw / "photos")
        files = [f for f in raw.rglob("*") if f.is_file() and f.suffix.lower() != ".zip"]

    videos = [f for f in files if f.suffix.lower() in VIDEO_EXTS]
    photos = sorted(f for f in files if f.suffix.lower() in PHOTO_EXTS
                    and not f.name.startswith("._"))

    if videos:
        ctx.input_type, ctx.video_path = "video", videos[0]
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json",
             "-show_format", "-show_streams", str(videos[0])],
            capture_output=True, text=True)
        if probe.returncode != 0:
            raise StageError("A101", "We couldn't read your upload — please use MP4 (H.264/HEVC) "
                             "or JPG/HEIC/PNG.", dev=probe.stderr[-2000:])
        meta = json.loads(probe.stdout)
        duration = float(meta["format"].get("duration", 0))
        vstreams = [s for s in meta["streams"] if s.get("codec_type") == "video"]
        if not vstreams:
            raise StageError("A101", "That file doesn't contain a video stream.")
        if duration <= 0:
            raise StageError("A101", "We couldn't determine the video's duration.")
        if duration < 10:
            ctx.warn("Short video — a slow 20+ second orbit gives the model more "
                     "distinct views to work with.")
        info = {"input_type": "video", "video": str(videos[0]),
                "duration_s": duration,
                "codec": vstreams[0].get("codec_name"),
                "width": vstreams[0].get("width"), "height": vstreams[0].get("height")}
    elif photos:
        ctx.input_type = "photos"
        # Photo floor is 1 for the AI worker (single-image generation is a
        # supported path); multi-view conditioning wants 4+.
        if len(photos) < 4:
            ctx.warn(f"Only {len(photos)} photo(s) — 4+ distinct views around the "
                     "object give better geometry.")
        info = {"input_type": "photos", "count": len(photos),
                "photos": [str(p) for p in photos]}
    else:
        raise StageError("A101", "We couldn't read your upload — please use MP4 (H.264/HEVC) "
                         "or JPG/HEIC/PNG photos (optionally zipped).")

    jwrite(ctx.job_dir / "metadata" / "validation.json", info)
    return {"outputs": ["metadata/validation.json"],
            **{k: v for k, v in info.items() if k != "photos"}}


def extract_video_frames(ctx):
    frames = ctx.d("frames")
    duration = ctx.metrics["ValidateInput"]["duration_s"]
    # Adaptive: ~300 candidates, 1-6 fps (lifted).
    fps = float(np.clip(300.0 / duration, 1.0, 6.0))
    try:
        sh(ctx.d("logs") / "ExtractVideoFrames.log",
           ["ffmpeg", "-y", "-i", str(ctx.video_path), "-vf", f"fps={fps:.3f}",
            "-qscale:v", "2", str(frames / "f_%06d.jpg")])
    except RuntimeError as e:
        raise StageError("A101", "We had trouble reading your video. Try re-recording or "
                         "exporting at standard settings.", dev=str(e)[-2000:], transient=True)
    n = len(list(frames.glob("f_*.jpg")))
    if n < 4:
        raise StageError("A102", "The video was too short or unreadable — we couldn't extract "
                         "enough frames.", dev=f"extracted={n}")
    jwrite(ctx.job_dir / "metadata" / "frames_index.json",
           {"fps": fps, "candidates": n, "duration_s": duration})
    return {"outputs": ["frames/"], "candidates": n, "fps": fps}


def ingest_photos_as_frames(ctx) -> int:
    """Copy/convert raw photos into frames/ as JPEG so downstream is
    input-agnostic (lifted; floor lowered to 1)."""
    from PIL import Image, ImageOps
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    frames = ctx.d("frames")
    photos = [Path(p) for p in
              json.loads((ctx.job_dir / "metadata" / "validation.json").read_text())["photos"]]
    kept = 0
    for i, p in enumerate(sorted(photos)):
        try:
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            img.save(frames / f"p_{i:06d}.jpg", quality=97)
            kept += 1
        except Exception:
            ctx.warn(f"Skipped one unreadable photo ({p.name}).")
    if kept < 1:
        raise StageError("A101", "None of the photos could be read. Please re-export "
                         "as JPG or HEIC.")
    if kept < 4:
        ctx.warn("Fewer than 4 usable photos — the model will fill in unseen sides.")
    return kept
