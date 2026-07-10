#!/usr/bin/env bash
# =============================================================================
# aiworker Phase 0 — local environment build (RTX 5070 Ti / sm_120, WSL2)
#
# Builds an isolated venv (~/aiworker/.venv, Python 3.11 — never touches the
# photogrammetry venv) with the TRELLIS.2 stack, following the known-good
# Modal build chain (scratchpad/trellis2-vram-test/modal_vram_test_t2.py):
#   torch cu132 wheels -> xformers -> python deps -> utils3d(pinned)
#   -> nvdiffrast v0.4.0 -> nvdiffrec(renderutils) -> CuMesh -> FlexGEMM
#   -> TRELLIS.2 clone -> o-voxel -> rembg/birefnet -> HF snapshot -> smoke.
#
# Idempotent: each step drops a stamp file in ~/aiworker/.stamps and is
# skipped on re-run. Safe to re-run after fixing a failed step.
#
# Usage (inside WSL Ubuntu-24.04):
#   bash aiworker/setup_env.sh                 # full build
#   SKIP_SMOKE=1 bash aiworker/setup_env.sh    # build only, no GPU smoke
#   FORCE_STEP=nvdiffrast bash aiworker/setup_env.sh   # redo one step
#
# HF auth: the DINOv3 image-cond model (facebook/dinov3-vitl16-pretrain-
# lvd1689m) is gated. If no token is present the script builds everything,
# then stops before the model download with instructions. After
# `~/aiworker/.venv/bin/huggingface-cli login`, re-run this script; completed
# steps are skipped and it resumes at the download.
#
# sm_120 note: TORCH_CUDA_ARCH_LIST=12.0 targets Blackwell directly. If an
# extension refuses sm_120, retry that step with
#   TORCH_CUDA_ARCH_LIST="12.0+PTX" FORCE_STEP=<step> bash aiworker/setup_env.sh
# =============================================================================
set -euo pipefail

AIW_HOME="${AIW_HOME:-$HOME/aiworker}"
VENV="$AIW_HOME/.venv"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
SRC="$AIW_HOME/src"
TRELLIS2_ROOT="${AIWORKER_TRELLIS2_ROOT:-$AIW_HOME/trellis2}"
STAMPS="$AIW_HOME/.stamps"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG="$AIW_HOME/setup_env.log"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export CXX=g++
# Hugging Face's Xet transport opens many parallel range connections. On this
# workstation that can wedge the Wi-Fi driver under a multi-GB snapshot.
# Use ordinary HTTP and one file at a time; trickle adds a per-process cap.
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-300}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export HF_DOWNLOAD_LIMIT_MBIT="${HF_DOWNLOAD_LIMIT_MBIT:-40}"
# WSL's CUDA driver lives outside the normal development-linker search path.
# Runtime discovery sees libcuda.so.1 via ldconfig, but extension builds link
# with `-lcuda` and need the unversioned library in /usr/lib/wsl/lib.
if [ -d /usr/lib/wsl/lib ]; then
    export LIBRARY_PATH="/usr/lib/wsl/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# Compile parallelism: full 24 threads OOM-risks 40GB WSL RAM on nvcc-heavy TUs.
export MAX_JOBS="${MAX_JOBS:-12}"

mkdir -p "$AIW_HOME" "$SRC" "$STAMPS"
exec > >(tee -a "$LOG") 2>&1
echo "=== aiworker setup_env.sh $(date -Is) ==="
echo "AIW_HOME=$AIW_HOME  TRELLIS2_ROOT=$TRELLIS2_ROOT  ARCH=$TORCH_CUDA_ARCH_LIST"

step() {  # step <name> <fn> — run once, stamp on success
    local name="$1" fn="$2"
    if [ -f "$STAMPS/$name" ] && [ "${FORCE_STEP:-}" != "$name" ]; then
        echo "[skip] $name (stamped)"
        return 0
    fi
    echo "=== [step] $name ==="
    local t0=$SECONDS
    "$fn"
    touch "$STAMPS/$name"
    echo "=== [done] $name in $((SECONDS - t0))s ==="
}

# --- 00 preflight ------------------------------------------------------------
preflight() {
    command -v nvidia-smi >/dev/null || { echo "FATAL: nvidia-smi not found"; exit 1; }
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    [ -x "$CUDA_HOME/bin/nvcc" ] || { echo "FATAL: nvcc not at $CUDA_HOME/bin"; exit 1; }
    nvcc --version | tail -1
    command -v python3.11 >/dev/null || { echo "FATAL: python3.11 missing (deadsnakes PPA)"; exit 1; }
    command -v ffmpeg >/dev/null || { echo "FATAL: ffmpeg missing"; exit 1; }
    command -v git >/dev/null || { echo "FATAL: git missing"; exit 1; }
    # Build headers nvdiffrast needs (Modal image apt list). Check, don't sudo-prompt.
    local missing=""
    for pkg in build-essential ninja-build libgl1-mesa-dev libglib2.0-0 libsm6 libxrender1 libxext6; do
        dpkg -s "$pkg" >/dev/null 2>&1 || missing="$missing $pkg"
    done
    if [ -n "$missing" ]; then
        echo "Missing apt packages:$missing"
        if sudo -n true 2>/dev/null; then
            sudo apt-get install -y $missing
        else
            echo "FATAL: run  sudo apt-get install -y$missing  then re-run this script."
            exit 1
        fi
    fi
    df -h "$AIW_HOME" | tail -1
}

# --- 01 venv ------------------------------------------------------------------
make_venv() {
    [ -x "$PY" ] || python3.11 -m venv "$VENV"
    "$PIP" install --upgrade pip wheel setuptools
    "$PY" --version
}

# --- 02 torch (pinned cu132 — the box's known-good sm_120 pair, same index the
#        photogrammetry worker's SAM2 stack was validated on) -------------------
install_torch() {
    "$PIP" install torch==2.12.1 torchvision==0.27.1 \
        --index-url https://download.pytorch.org/whl/cu132
    "$PY" -c "import torch; print(f'[diag] torch={torch.__version__} cuda={torch.version.cuda} sm={torch.cuda.get_device_capability()}')"
}

# CUDA 13.3's nvcc rejects one otherwise-valid dependent-type expression in
# torch 2.12.1's List_inl.h when third-party .cu files include torch/extension.h.
# Split the expression through a local alias. This touches only the isolated
# aiworker venv and is exact-match guarded so an upstream header change fails
# visibly rather than receiving a fuzzy patch.
patch_torch_cuda_headers() {
    "$PY" - <<'PYEOF'
from pathlib import Path
import torch

p = Path(torch.__file__).parent / "include" / "ATen" / "core" / "List_inl.h"
original = "  return {impl_->list.begin() + static_cast<typename decltype(impl_->list)::difference_type>(pos)};"
first_attempt = ("  using difference_type = typename decltype(impl_->list)::difference_type;\n"
                 "  return {impl_->list.begin() + static_cast<difference_type>(pos)};")
# Avoid a dependent type entirely: nvcc 13.3 misparses `typename
# decltype(impl_->list)::difference_type` even when split through an alias.
new = ("  return {impl_->list.begin() + "
       "static_cast<c10::detail::ListImpl::list_type::difference_type>(pos)};")
text = p.read_text()
if original in text:
    p.write_text(text.replace(original, new, 1))
    print(f"[patch] CUDA 13.3 torch header compatibility: {p}")
elif first_attempt in text:
    p.write_text(text.replace(first_attempt, new, 1))
    print(f"[patch] CUDA 13.3 torch header compatibility: {p}")
elif new in text:
    print(f"[diag] torch header compatibility patch already present: {p}")
else:
    raise SystemExit(f"FATAL: expected torch List_inl.h expression not found in {p}")
PYEOF
}

# --- 03 build tools + xformers (ATTN_BACKEND=xformers avoids the flash-attn
#        compile fight, per the Modal chain) -----------------------------------
install_xformers() {
    "$PIP" install packaging ninja wheel
    local check='import xformers, xformers._cpp_lib as c; assert c._cpp_library_load_exception is None, c._cpp_library_load_exception; print(f"[diag] xformers={xformers.__version__} CUDA extension OK")'
    if "$PY" -c "$check" 2>/dev/null; then
        return 0
    fi
    # Prefer the wheel matched to the cu132 torch build; fall back to PyPI
    # without deps so pip can't swap our pinned torch out from under us. A
    # plain `import xformers` is not a sufficient check: incompatible wheels
    # only emit a warning and leave the CUDA extension unavailable.
    "$PIP" uninstall -y xformers >/dev/null 2>&1 || true
    "$PIP" install --no-deps xformers \
        --index-url https://download.pytorch.org/whl/cu132 || true
    if ! "$PY" -c "$check"; then
        echo "[xformers] no compatible cu132 wheel; building against the pinned torch"
        "$PIP" uninstall -y xformers >/dev/null 2>&1 || true
        "$PIP" install -v --no-deps --no-build-isolation \
            --no-binary xformers xformers
        "$PY" -c "$check"
    fi
}

# --- 04 python deps -----------------------------------------------------------
install_pydeps() {
    "$PIP" install -r "$SCRIPT_DIR/requirements-aiworker.txt"
    "$PY" -c "import cv2, trimesh, imagehash, pymeshfix, open3d; print('[diag] core deps ok')"
}

# --- 05..09 CUDA extensions, same order/pins as the Modal script --------------
build_nvdiffrast() {
    rm -rf "$SRC/nvdiffrast"
    git clone --depth 1 -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git "$SRC/nvdiffrast"
    "$PIP" install --no-build-isolation "$SRC/nvdiffrast"
    "$PY" -c "import nvdiffrast; print('[diag] nvdiffrast ok')"
}

build_nvdiffrec() {
    rm -rf "$SRC/nvdiffrec"
    git clone --depth 1 -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git "$SRC/nvdiffrec"
    "$PIP" install --no-build-isolation "$SRC/nvdiffrec"
}

build_cumesh() {
    rm -rf "$SRC/cumesh"
    git clone --depth 1 --recurse-submodules https://github.com/JeffreyXiang/CuMesh.git "$SRC/cumesh"
    "$PIP" install --no-build-isolation "$SRC/cumesh"
}

build_flexgemm() {
    rm -rf "$SRC/flexgemm"
    git clone --depth 1 --recurse-submodules https://github.com/JeffreyXiang/FlexGEMM.git "$SRC/flexgemm"
    "$PIP" install --no-build-isolation "$SRC/flexgemm"
}

clone_trellis2() {
    if [ ! -d "$TRELLIS2_ROOT/.git" ]; then
        git clone --depth 1 --recurse-submodules https://github.com/microsoft/TRELLIS.2 "$TRELLIS2_ROOT"
    fi
    echo "[diag] TRELLIS.2 at $TRELLIS2_ROOT"
}

build_ovoxel() {
    "$PIP" install --no-build-isolation "$TRELLIS2_ROOT/o-voxel"
    # No import-diag here: flex_gemm touches the GPU at import for triton
    # autotune; that's exercised by the smoke step instead (same as Modal).
}

register_path() {
    "$PY" - <<PYEOF
import site, pathlib
sp = pathlib.Path(site.getsitepackages()[0]) / "trellis2.pth"
sp.write_text("$TRELLIS2_ROOT\n")
print(f"[diag] trellis2 path registered: {sp}")
PYEOF
}

# --- 10 rembg + BiRefNet session pre-download (background removal upgrade:
#        birefnet-general; briaai/RMBG-2.0 is gated) ---------------------------
install_rembg() {
    "$PIP" install "rembg[cpu]"
    # GPU EP is optional — matting falls back to CPU and records the provider.
    "$PIP" install onnxruntime-gpu || echo "[warn] onnxruntime-gpu unavailable; CPU EP only"
    "$PY" -c "import onnxruntime as ort; ort.preload_dlls(); from rembg import new_session; s = new_session('birefnet-general', providers=['CUDAExecutionProvider', 'CPUExecutionProvider']); print(f'[diag] birefnet-general cached, providers={s.inner_session.get_providers()}')"
}

# --- 11 HF auth + model snapshot ----------------------------------------------
hf_snapshot() {
    if ! "$PY" -c "from huggingface_hub import get_token; import sys; sys.exit(0 if get_token() else 1)"; then
        cat <<'MSG'
============================================================================
BLOCKED: no Hugging Face token. facebook/dinov3-vitl16-pretrain-lvd1689m is
gated and the TRELLIS.2 pipeline loads it at init.

Fix (one time):   ~/aiworker/.venv/bin/huggingface-cli login
(accept the DINOv3 gate at
 https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m first)
then re-run:      bash aiworker/setup_env.sh
Completed build steps are stamped and will be skipped.
============================================================================
MSG
        exit 2
    fi
    download_snapshot() {
        "$PY" -c '
from huggingface_hub import snapshot_download, auth_check
auth_check("facebook/dinov3-vitl16-pretrain-lvd1689m")
print("[diag] DINOv3 gate: access OK")
d = snapshot_download("microsoft/TRELLIS.2-4B", max_workers=1)
print(f"[diag] TRELLIS.2-4B snapshot at {d}")
dino = snapshot_download("facebook/dinov3-vitl16-pretrain-lvd1689m", max_workers=1)
print(f"[diag] DINOv3 snapshot at {dino}")
'
    }

    # Limit only WSL traffic while the snapshot runs. The subshell EXIT trap
    # removes the qdisc on success, failure, or Ctrl+C. Do not replace a
    # pre-existing custom traffic policy.
    local iface qdisc restore_qdisc
    iface="$(ip route show default | awk '/default/ {print $5; exit}')"
    qdisc="$(tc qdisc show dev "$iface" 2>/dev/null || true)"
    restore_qdisc=""
    if echo "$qdisc" | grep -q '^qdisc mq '; then
        restore_qdisc="mq"
    elif [ -z "$qdisc" ] || echo "$qdisc" | grep -q '^qdisc noqueue '; then
        restore_qdisc="delete"
    fi
    if [ -n "$iface" ] && command -v tc >/dev/null \
            && sudo -n true 2>/dev/null \
            && [ -n "$restore_qdisc" ]; then
        echo "[hf] transport=http, workers=1, WSL rate_limit=${HF_DOWNLOAD_LIMIT_MBIT}mbit on $iface"
        (
            cleanup_hf_rate() {
                if [ "$restore_qdisc" = "mq" ]; then
                    sudo -n tc qdisc replace dev "$iface" root mq 2>/dev/null || true
                else
                    sudo -n tc qdisc del dev "$iface" root 2>/dev/null || true
                fi
            }
            trap cleanup_hf_rate EXIT INT TERM
            sudo -n tc qdisc replace dev "$iface" root tbf \
                rate "${HF_DOWNLOAD_LIMIT_MBIT}mbit" burst 1mbit latency 500ms
            download_snapshot
        )
    else
        echo "[warn] WSL rate limit unavailable; HTTP remains serialized to one worker"
        download_snapshot
    fi
}

# --- 12 smoke: single clean image -> pipe.run 512 -> vertices ------------------
smoke() {
    if [ "${SKIP_SMOKE:-0}" = "1" ]; then echo "[skip] smoke (SKIP_SMOKE=1)"; return 0; fi
    local img="${SMOKE_IMAGE:-}"
    if [ -z "$img" ]; then
        img="$(ls "$REPO_DIR"/outputs/phoenix01/frames/f_*.jpg 2>/dev/null | head -1 || true)"
    fi
    [ -n "$img" ] || { echo "FATAL: no smoke image; set SMOKE_IMAGE=/path/to/photo"; exit 1; }
    "$PY" "$SCRIPT_DIR/scripts/phase0_smoke.py" --image "$img"
}

# --- 13 pin versions into ENVIRONMENT.md ---------------------------------------
freeze() {
    {
        echo ""
        echo "## Pinned versions ($(date -Is))"
        echo ""
        echo '```'
        "$PY" -m pip freeze
        echo '```'
    } >> "$SCRIPT_DIR/ENVIRONMENT.md"
    echo "[diag] pip freeze appended to aiworker/ENVIRONMENT.md"
}

step preflight       preflight
step venv            make_venv
step torch           install_torch
step torch_headers   patch_torch_cuda_headers
step xformers        install_xformers
step pydeps          install_pydeps
step nvdiffrast      build_nvdiffrast
step nvdiffrec       build_nvdiffrec
step cumesh          build_cumesh
step flexgemm        build_flexgemm
step trellis2_clone  clone_trellis2
step ovoxel          build_ovoxel
step register_path   register_path
step rembg           install_rembg
step hf_snapshot     hf_snapshot
step smoke           smoke
step freeze          freeze

echo "=== Phase 0 complete: $VENV ready ==="
