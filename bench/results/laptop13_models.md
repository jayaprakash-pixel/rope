# Laptop 13 — every catalog model run on Rope (2–3 December 2026)

Field test by a tester (HANDOVER.md tests 4, 5, 7, 9, 10). The code fixes found here are PRs #1–#4 (merged in 0.1.2). This file holds the model results, which were only in the tester's git-ignored `field-results/` until now.

## Machine

| | |
|---|---|
| Laptop | Acer Aspire A715-76G ("Laptop 13") |
| CPU | Intel Core i5-12450H, 4P + 4E cores, 12 threads, AVX2 + AVX-VNNI, no AVX-512 |
| RAM | 15 GB (14.6 usable, ~9.5 free at start) |
| GPU | NVIDIA GeForce RTX 2050, 4 GB (3.59 GiB free), sm_86 — used only in the GPU section below |
| OS | Ubuntu 26.04.1 LTS, Linux 7.0 |
| Disk | NVMe SSD, 2.8 GB/s read (`rope probe`) |
| Build | from source, `cargo build --release` (Rust 1.100.1, gcc 15.2); CPU build unless stated |

## Method

- One prompt and seed for every model: `"a lighthouse on a cliff at dusk, detailed, photograph"`, `--seed 42`, default plan (balanced) unless stated.
- Command: `rope image --model-id <id> --prompt "..." --seed 42 --out <id>.png` (`--model-id` from PR #1). Files downloaded by Rope and sha256-verified, one model at a time, deleted after its test.
- Charger connected for every timed row (checked with `rope probe` → `"on_ac": true`).
- "Plan" = the estimate `rope image` printed before the run; "real" = its own `done in` line. Error = plan / real − 1 (positive = plan too slow).
- "Correct" = looked at by eye: the prompt's subject, no noise, no black or wrong-colour image, no tiling seams.

## Result: the 13 models marked "not tested on Rope yet" all work

| Model | Run | Plan s | Real s | Error | Peak commit GiB | Picture |
|---|---|---|---|---|---|---|
| dreamshaper-8 | 512², 20 steps, CFG 7, TAESD | 203.0 | 168.4 | +21% | 0.39 | correct — [webp](laptop13/dreamshaper-8.webp) |
| absolutereality-1.8.1 | 512², 20 steps, CFG 7, TAESD | 200.3 | 168.4 | +19% | 0.39 | correct — [webp](laptop13/absolutereality-1.8.1.webp) |
| realistic-vision-5.1 (FP16 file) | 512², 20 steps, CFG 7, TAESD | 201.4 | 168.0 | +20% | 0.39 | correct — [webp](laptop13/realistic-vision-5.1.webp) |
| realistic-vision-6.0 (FP16 file) | 512², 20 steps, CFG 7, TAESD | 208.7 | 169.8 | +23% | 0.39 | correct — [webp](laptop13/realistic-vision-6.0.webp) |
| deliberate-v2 | 512², 20 steps, CFG 7, TAESD | 206.1 | 169.6 | +22% | 0.39 | correct — [webp](laptop13/deliberate-v2.webp) |
| sdxl-lightning-4step | 1024², 4 steps, full VAE | 218.0 | 194.2 | +12% | 0.99 | correct, sharp; the feared timestep-spacing problem did not appear — [webp](laptop13/sdxl-lightning-4step.webp) |
| dreamshaper-xl-turbo | 1024², 6 steps, CFG 2, full VAE | 476.7 | 401.7 | +19% | 1.02 | correct — [webp](laptop13/dreamshaper-xl-turbo.webp) |
| sdxl-base-1.0 | **768²** (`--size 768`), 25 steps, CFG 5, full VAE | 866.9 | 722.4 | +20% | 0.58 | correct, painterly (normal for the base model) — [webp](laptop13/sdxl-base-1.0.webp) |
| realvisxl-4.0 | **768²**, 25 steps, CFG 5, full VAE | 872.5 | 721.3 | +21% | 0.58 | correct, photo-real — [webp](laptop13/realvisxl-4.0.webp) |
| juggernaut-xl-9 | **768²**, 25 steps, CFG 5, full VAE | 995.8 | 732.5 | +36% | 0.58 | correct — [webp](laptop13/juggernaut-xl-9.webp) |
| flux-schnell-q4-0 | 512², 4 steps, full VAE | 280.9 | 265.7 | +6% | 1.00 | correct — [webp](laptop13/flux-schnell-q4-0.webp) |
| flux-schnell-q6k | 512², 4 steps, full VAE | 281.0 | 275.7 | +2% | 1.00 | correct — [webp](laptop13/flux-schnell-q6k.webp) |
| flux-schnell-q8 | 512², 4 steps, full VAE | 271.7 | 268.1 | +1% | 0.90 | correct — [webp](laptop13/flux-schnell-q8.webp) |

Limits of this table:
- The three 25-step SDXL models ran at **768², not their 1024² default** (the 1024² plan was ~50 min each). Same weights and code path; 1024² itself was run only by sdxl-lightning-4step and dreamshaper-xl-turbo.
- The five SD 1.5 models ran with **TAESD** (the 0.1.1 balanced rule). DreamShaper 8 was run again with the full VAE (PR #3 rule): 180.7 s, plan 209.2 s, correct and sharper — [webp](laptop13/dreamshaper-8-vae.webp). The other four were not re-run with the full VAE.
- Linux, command line, CPU build. Not run in the Windows app.

## Already-tested models, re-checked here

| Model | Run | Plan s | Real s | Error | Picture |
|---|---|---|---|---|---|
| sd-turbo | 512², 1 step, VAE, 3 runs | 16.6 | 13.3 / 13.6 / 13.7 | +22..24% | correct — [webp](laptop13/sd-turbo.webp) |
| sd-turbo | same, on battery (44%) | 30.6 | 12.9 | +137% | correct |
| flux-schnell-q4k | 512², 4 steps, VAE | 412.7 | 335.9 | +23% | correct (CPU reference for the GPU row below) |

Not run here: sd-1.5, sdxl-turbo.

## GPU (CUDA build, PR #4), RTX 2050

| Model | CPU build | CUDA build | Speed-up | GPU plan | GPU vs CPU picture |
|---|---|---|---|---|---|
| sd-turbo 512², 1 step | 13.5 s | 4.2 s (3 runs) | 3.2× | 6.8 s (+62%) | PSNR 77.8 dB — [webp](laptop13/gpu-sd-turbo.webp) |
| flux-schnell-q4k 512², 4 steps | 335.9 s | 66.7 s | 5.0× | 103.1 s (+54%) | PSNR 58.8 dB — [webp](laptop13/gpu-flux-schnell-q4k.webp) |

SDXL was not run on the GPU.

## Findings for the planner (data, nothing changed)

1. **CPU plans are ~20% too slow for SD 1.5 / SDXL on this Intel 12th-gen CPU** (+12..+23% on 11 of 12 runs), and close for FLUX (+1..+6%). One laptop: not refitted.
2. **Juggernaut +36%** is planner noise, not the model: RealVisXL has the same compute and was planned at 873 s (real 721 s). Its plan ran right after a 12-minute job (hot CPU, lower GEMM benchmark). Idle on the charger the benchmark reads 443–481 GFLOPS and plans vary ±3.5%: not worth a fix.
3. **On battery the GEMM benchmark reads 182–265 GFLOPS** (vs ~470 on the charger) and the plan was 2.4× too slow (sd-turbo 30.6 s planned, 12.9 s real).
4. **GPU plans are ~55–60% too slow on Ampere** (sm_86). `gpu_gflops` counts 128 FLOP/clock/SM; Ampere does 2× the FP32 per SM of Turing. Your RTX 3050 plans erred the other way, so this needs more cards.
5. **Memory:** every model, including the 15 GB FLUX Q8 file, peaked at ≤ 1.02 GiB commit. The memory-mapped weights work as designed.

## Not tested (HANDOVER section 3)

Windows tests 1–3, 6, 8, 11–16: installer, app, warnings, 4 GB laptop, AMD/Intel graphics, upscale ×4, your own model file, pause/prompt/cancel, offline, screens, uninstall. Known open bug: after a CUDA error the job stops with `GPU download failed` instead of falling back to the CPU (`ops.rs`).
