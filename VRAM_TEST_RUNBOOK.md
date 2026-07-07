# VRAM Test Runbook — does geometry-only TRELLIS fit in 16 GB?

Goal: confirm that mesh-only (no-texture) TRELLIS inference stays under 16 GB at your
target detail level, so you can buy the **RTX 5070 Ti (16 GB)** with confidence instead
of stretching for a used 24 GB 4090.

Time: ~30–45 min. Cost: **~$1** (one cheap cloud GPU-hour). Nothing installed on your machine.

Two files do the work:
- `gpu_peak_monitor.py` — foolproof; watches the GPU no matter how you launch TRELLIS.
- `run_trellis_vram_test.py` — scripted mesh-only benchmark with built-in peak measurement.

---

## What "pass" looks like

Run the test, read the peak reserved/used VRAM:

| Peak VRAM | Meaning |
|---|---|
| **< 14 GB** | Fits 16 GB comfortably → **buy the 5070 Ti, done.** |
| 14–15.8 GB | Tight. Works, but lower detail (`--steps`) for margin, or consider 24 GB. |
| > 16 GB | Exceeds → favor a 24 GB card (used 4090). |

Test at the detail level you actually plan to ship. Re-run with higher `--steps` to see how hard you can push before 16 GB becomes the wall.

---

## Path A — RunPod (easiest, recommended)

1. **Make a RunPod account** (runpod.io) and add ~$5–10 of credit.
2. **Deploy a Pod** → pick a **16 GB GPU** (RTX 4080 16 GB or RTX A4000 16 GB — the point is to emulate the 5070 Ti's 16 GB ceiling). Pick a **PyTorch 2.x / CUDA 12.x** template. On-demand is fine (~$0.30–0.50/hr).
3. **Open the web terminal** (or Jupyter) from the pod's Connect button.
4. **Upload a test image** — a real, representative buyer-style photo (the thing you'll actually ask the model to reconstruct). Drag it into Jupyter, or `wget` a URL.
5. **Install TRELLIS** (it has finicky deps — flash-attn, spconv, nvdiffrast):
   ```bash
   git clone https://github.com/microsoft/TRELLIS && cd TRELLIS
   . ./setup.sh --new-env --basic --flash-attn --spconv --nvdiffrast --diffoctreerast --mipgaussian
   conda activate trellis   # if setup made a new env
   ```
   *Shortcut:* search RunPod's **community templates for "TRELLIS"** — if one exists, deploy that instead and skip the manual install.
6. **Drop in the two scripts** (`run_trellis_vram_test.py`, `gpu_peak_monitor.py`) and run:
   ```bash
   # terminal 1 — the watcher
   python3 gpu_peak_monitor.py

   # terminal 2 — the benchmark
   python3 run_trellis_vram_test.py --image test.jpg --steps 12
   # then push it:
   python3 run_trellis_vram_test.py --image test.jpg --steps 25
   ```
   Stop the watcher (Ctrl-C) after each run to read its peak.
7. **Read the verdict.** Both the script summary and the monitor print a 16 GB verdict.
8. **TERMINATE THE POD.** Don't just stop it — terminate, or it keeps billing. This is the one thing people forget.

---

## Path B — already have a TRELLIS setup (e.g. ComfyUI-TRELLIS)

You don't need the script at all. Just:
```bash
python3 gpu_peak_monitor.py
```
…then run a **mesh-only** generation in your existing UI (disable/skip the texture or
gaussian output so you're measuring the geometry path), and Ctrl-C the monitor to read the peak.
This is the most foolproof method — it measures the real device, whatever the front-end.

---

## Path C — Vast.ai (cheapest)

Same as Path A but on vast.ai — typically ~$0.20–0.35/hr for a 16 GB card. Slightly more
DIY (you pick a Docker image; use a `pytorch/pytorch:2.x-cuda12.x` image), but the cheapest way to run the test.

---

## Notes / gotchas

- **Mesh-only is the whole point.** `formats=["mesh"]` (in the script) skips the appearance
  decoders — that's the VRAM you're saving by not texturing. If your front-end outputs
  gaussians/texture by default, turn that off or you'll measure the wrong (higher) number.
- **Peak scales with `--steps` and resolution**, not much with the input image. Test your
  intended quality setting, and one notch higher for safety margin.
- **CUDA context** eats ~0.5–1 GB on top of model tensors. The monitor (device-level) captures
  this; the script's `peak_reserved` mostly does too. Trust the higher of the two.
- **Architecture differences are minor for a fit test.** A 4080's 16 GB and the 5070 Ti's 16 GB
  hold the same model the same way; you're testing capacity, not speed.
- **TRELLIS.2-4B** is a bigger model than original TRELLIS — if that's your target engine, test
  *it* specifically (edit `load_pipeline()` to its HF id and follow its README), since it may sit higher.

---

## Bottom line

If mesh-only peak comes in under ~14 GB at your chosen detail — which is the expected result —
the 5070 Ti is the correct, no-compromise buy and you keep the balanced $3,000 build. If it
creeps toward 16 GB only when you crank detail way past what you'll ship, that's still a pass.
