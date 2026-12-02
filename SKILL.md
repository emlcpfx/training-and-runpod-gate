---
name: training-and-runpod-gate
description: >-
  Mandatory pre-launch optimization, parallelization, and RunPod spend-safety gate.
  ALWAYS load and follow this skill whenever packing/converting datasets, writing or
  modifying PyTorch trainers or DataLoaders, running batch tracking/rendering/evals
  (>15 min), estimating compute time/cost or wall-clock plans, or launching, staging,
  monitoring, or terminating any RunPod / cloud GPU pod.
---

# Training, Data Packing & RunPod Spend Gate

Run through every applicable gate below BEFORE kicking off any dataset pack, batch job, PyTorch training run, compute estimate, or cloud GPU pod. Copy-paste reference code and guard scripts live in [code_patterns.md](./references/code_patterns.md) and [pod_selfttl.sh](./scripts/pod_selfttl.sh).

---

## Gate 1: CPU Packing, Rasterization & Batch Prep ("14 h -> 6 min")

Never launch a single-process Python loop over >1,000 frames or items.

1. **Audit what you can skip before touching a CPU core:**
   - Check existing manifests, output folders, and queues first so completed work is never re-run.
   - Skip synthetic / ground-truth windows that already carry exact labels (0 re-solving).
   - Run ONLY the sub-pass that changed (e.g. re-solving one head/sub-module on existing tracks rather than re-running full upstream detection/tracking) and drop retired conditioning views.
2. **Check disk headroom first:**
   - Verify free space on target drives (`Get-PSDrive` on Windows / `df -h` on Linux) before multi-GB writes. Never write bulk training caches to OS boot drives (`C:` / `/`).
3. **1-unit single-core smoke benchmark + visual QA FIRST:**
   - Time 1 subject / 1 shard on 1 core -> record exact `items/s` and `MB/unit`, project total wall-clock and GB across `N` workers, and put those numbers in your launch summary.
   - Render and inspect a **visual QA overlay** (RGB + segmentation + keypoints + depth across multiple angles) on that 1 unit to catch label alignment bugs (mesh poke-through, horizontal flip mirror bugs, frame-0 pose offsets) before packing the full dataset.
4. **ProcessPoolExecutor + hard inner thread caps = 1:**
   - Partition 1 worker process per subject/clip/shard (`ProcessPoolExecutor(max_workers=N)`, typically `20..24` on a workstation).
   - Set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1` before numerical imports AND call `cv2.setNumThreads(1)` inside the worker initializer/function. Without this, `20 workers x 32 OpenMP/OpenCV threads = 640 threads` thrashing CPU caches to a crawl.
   - For jobs >30 min, split shards across every idle local workstation before renting cloud CPU/GPU.
5. **Kill per-frame I/O and worker heap duplication:**
   - Pack per-subject frames into a single uncompressed `frames.zip` (`ZIP_STORED`) instead of hundreds of thousands of loose files; open `ZipFile` **once per subject** (or per-worker LRU handle), never per frame.
   - Precompute forward kinematics / deformed meshes at pack time into `.npy` files and load them in workers via `np.load(..., mmap_mode="r")` so all workers share the OS page cache (~0 GB heap duplication instead of multi-GB copies per worker).
6. **Rasterize dense labels at loss stride, NOT RGB cache resolution:**
   - Keep RGB crops at full cache resolution (e.g. `768x768` JPEG q95), **but rasterize dense supervision maps (class IDs, amodal masks, UV/correspondence, depth) at the model head's loss stride (e.g. `256x256`)** -> **9x fewer pixels** to rasterize, **9x smaller** `.npz` zlib decompression, and **9x faster** `cv2.warpAffine` in DataLoaders.
   - Mask 16-bit depth PNGs to supervised foreground classes only (~10-15x smaller on disk).
   - In `Dataset.__getitem__`, auto-detect `lbl_scale = label_map.shape[0] / CACHE_RES` and scale the crop affine matrix (`Ml[:, :2] /= lbl_scale`) so compact caches remain 100% backward-compatible with legacy full-resolution caches.

---

## Gate 2: GPU Trainer & DataLoader Stall Audit

Never launch a full training run until a 40-200 step benchmark proves DataLoader wait time (`data=`) is near zero.

1. **Mandatory CUDA & optimizer flags:**
   - `torch.backends.cuda.matmul.allow_tf32 = True`
   - `torch.backends.cudnn.allow_tf32 = True`
   - `torch.backends.cudnn.benchmark = True`
   - `torch.autocast("cuda", dtype=torch.bfloat16)` (cast sensitive head outputs back to `fp32` before NLL / CIoU / small-margin losses; log gradient norms and enforce a `--max_skips` non-finite step guard so bf16 NaNs never train silently on black renders for hours).
   - `torch.optim.AdamW(..., fused=True)` when running on CUDA.
   - If using `torch.compile`, strip `_orig_mod.` state_dict prefixes on save/resume/eval and verify uncompiled checkpoint loading.
2. **Zero-stall DataLoader & zero-sync inner loop checklist (train AND val):**
   - `pin_memory=True` paired with `.to(device, non_blocking=True)`
   - `persistent_workers=True` (whenever `num_workers > 0`)
   - `prefetch_factor=4` (train), `prefetch_factor=2` (val)
   - `worker_init_fn` calling `cv2.setNumThreads(1)` inside every spawned worker.
   - **NEVER use `collate_fn=lambda x: x` returning raw NumPy dicts/lists over IPC:** Pickling/unpickling `1024x1024` NumPy arrays in the main process + calling `torch.as_tensor(np_arr, device="cuda")` on unpinned pageable memory pins the **trainer main thread at 100% CPU (1 core / GIL)** and starves fast GPUs (RTX 5090 / H100) at 40-60% util! Workers MUST return `torch.from_numpy(...)` tensors collated via PyTorch shared memory (`default_collate` + `pin_memory=True`), moved once via `.to(device, non_blocking=True)`.
   - **Ban ALL GPU->CPU sync barriers inside the training step:** Never call `.item()`, `bool(tensor.any())`, `if tensor > 0:`, `.cpu()`, or `.numpy()` per step or per sample! Each forces `cudaStreamSynchronize()` and stalls the GPU pipeline. Replace `if mask.any(): loss += ...` with branchless masked math (`denom = mask.sum().clamp_min(1)`), batch per-sample `for j in range(B):` Python loops where possible, accumulate loss scalars as 0-D GPU tensors, and call `.item()` ONLY on logging steps (`step % 20 == 0` / `step % 200 == 0`).
   - Always wrap `np.load` in a context manager (`with np.load(path) as z:`) so file descriptors never leak across epochs.
   - Collapse per-channel `cv2.warpAffine` loops (e.g. 3 separate `X/Y/Z` channel warps) into ONE multi-channel `cv2.warpAffine` call on `np.ascontiguousarray(arr)`.
3. **Measure `s/step` AND `(data=...)` in a 40-step smoke test (at target rank count):**
   - Time `next(dl_tr)` separately from GPU forward/backward and print `s/step=0.XXX (data=0.XXX)` ([pattern](./references/code_patterns.md)). On multi-GPU DDP runs, run the smoke at the **full rank count (`N` GPUs)** so multi-rank IPC/CPU contention is measured before committing to a long run.
   - Steady-state `data=` must be `<= 0.02 s` (`<10%` of `s/step`).
   - Check real device utilization via `nvidia-smi` + `top -bn1` (NEVER rely on `torch.cuda.mem_get_info()` on Windows WDDM, which reports per-process virtualized headroom and misses other active GPU processes) - **4 distinct signatures:**
     - **95-100% sustained GPU util** -> healthy GPU-bound (tune precision, batch size, `torch.compile`, or multi-GPU DDP).
     - **40-65% GPU util + trainer PIDs pinned at ~100% CPU (1.0 core each)** -> **single-thread Python / GIL bottleneck in the main trainer loop!** Caused by unpickling raw NumPy lists (`collate_fn=list`), pageable `torch.as_tensor(..., device=cuda)` copies, per-sample Python `for` loops, or mid-step `bool(t.any())` / `.item()` CUDA syncs. Adding more DataLoader workers will NOT fix this - move tensor conversion to `default_collate` + `pin_memory=True` and remove inner-loop Python/syncs.
     - **0-100% sawtooth GPU util + workers at high CPU (`data=` >> `0.02 s`)** -> DataLoader worker-starved (fix decompression, compact `256x256` labels, warps, zip/mmap I/O, or worker count).
     - **~10% GPU util + >1000% CPU on a cloud pod** -> uncapped OpenMP/MKL threads fighting container cgroup quota (see Gate 4.4).
   - **GPU contention rule:** One heavy training/inference/ComfyUI job per GPU. Never run review renders or batch inference on an active training GPU (collapses epoch speed ~5x). For light multi-process GPU inference, measure 1 process's peak VRAM first and cap `N <= floor(0.85 * card_VRAM / peak_VRAM)`, then verify `<95%` VRAM and `>0%` CPU 2 minutes after launch.
4. **NON-NEGOTIABLE: Every training script MUST be resumable (`last.pt` + `--resume`):**
   - **Hard gate:** Never launch a training job (>1 epoch or >200 steps) on a script that cannot resume cleanly. If a trainer lacks resumability, add it BEFORE launching.
   - **Auto-resume by default + `--resume <path>` (`--fresh` to override):** Re-running the exact same launch command after Ctrl+C, OOM, crash, or pod preemption MUST automatically pick up `<out_dir>/last.pt` without manual flag surgery.
   - **Atomic `last.pt` (`tmp` + `os.replace`) EVERY epoch AND every `--save_every` steps (~10-15 min):** Never rely on `best.pt` alone (`best.pt` often holds weights only and updates only when val improves; resuming from `best.pt` wipes Adam moments and restarts LR schedules from step 0). Atomic `os.replace` guarantees a kill mid-save never leaves a corrupt half-written checkpoint.
   - **Complete resume payload + config contract:** `last.pt` MUST store `model` (`_orig_mod.` stripped if compiled), `optimizer`, `scheduler`, `scaler` (if fp16), `epoch`, `step` (never reset `step` to 0 like weights-only `safetensors` loaders do!), `best_metric`, and the architecture/hyperparameter contract (`config` dict) - aborting loudly if incompatible flags drifted (`--resume_force` to override).
   - **Step-exact mid-epoch resume:** Seed per-epoch shuffling deterministically (`seed + epoch`) and skip already-completed batches (`i < step % steps_per_epoch`) or drive the loop by `global_step < total_steps` so resuming from a mid-epoch `save_every` checkpoint never repeats work or overflows `OneCycleLR.total_steps`.
   - **On-pod checkpoint drain:** On cloud pods (`volumeInGb=0`), sync `last.pt` and `best.pt` off the pod periodically during training (to local disk, R2, or network volume) so a host crash or TTL expiry loses minutes, never hours.
   - **Prove resume in the pre-launch smoke test:** Run steps `1..20` (`--max_steps 20`), exit, re-run the exact command to `--max_steps 40`, and verify `[RESUME] step=20` with continuous step count, LR, and finite loss.
5. **Experiment & validation hygiene:**
   - Report clean subject-disjoint validation metrics, never frame-leaky splits.
   - Ensure training conditioning and inference conditioning share ONE exact function (parity-checked) and visually inspect rendered conditioning before training.

---

## Gate 3: Wall-Clock Compression & Upload Arithmetic

Whenever estimating or proposing a multi-stage compute pipeline:

1. **Compress wall-clock via horizontal fan-out (same GPU-hours, same cost):**
   - `16x GPUs` for 45 min costs the **exact same GPU-hours and dollars** as `8x GPUs` for 1.5 h or `1x GPU` for 12 h. Multi-GPU DDP (`4x` / `8x`) cuts 10-12 h large-model LoRA/prior runs down to ~3 h for ~same spend.
   - Always present two side-by-side execution plans with step-by-step hours and `$`:
     - **Fastest Wall-Clock (Hybrid Parallel):** Local multi-core CPU packing/rendering ($0) + parallel cloud pods / multi-GPU DDP for heavy GPU stages.
     - **Minimum Spend (Budget):** Overnight local GPU(s) for everything that fits local VRAM ($0) + cloud GPU only for stages exceeding local VRAM.
2. **Do the Upload vs. Local Compute Math BEFORE proposing cloud:**
   - Measure actual transfer throughput (`hours_to_upload = pack_GB / measured_MB_s` via a real 60 s transfer test to the target pod or object store - never guess!) and compare against `local_GPU_hours` extrapolated from the local smoke step time.
   - If `upload_hours >= local_GPU_hours` and the model fits local VRAM, train locally! Show this calculation explicitly before launching cloud pods.

---

## Gate 4: RunPod Spend-Safety & Operations Rules (Zero Overspend)

**Core Law: You are not paying for pods; you are paying for FILES THAT REACH YOUR DISK.**
A pod reporting `RUNNING` under 100% GPU load whose outputs never land locally - or whose container disk is wiped before draining - is 100% wasted spend.

1. **Provider & Data Staging Rules:**
   - **Stick to RunPod** (avoid unreliable spot/community marketplaces with frequent unbooted `None` states, hung SSH host-key prompts, or broken CDI GPU injection).
   - **Best pack staging (any-DC, $0 egress, zero pod secrets): Cloudflare R2 presigned GET manifest.** Push pack files once from local disk, generate 7-day presigned `GET` URLs locally, upload only the JSON URL manifest to the pod, and pull in 12 parallel threads directly into `/workspace` (no S3/R2 credentials on the pod, no DC lock-in, no `tar xf` disk doubling).
   - **Large single-DC packs (20-250+ GB): RunPod SECURE Network Volume.** Pick a DC that has BOTH network-volume support AND stock for your target GPU *at the required multi-GPU count* (attach is pod-create-time only). Upload multipart slices (`part_1..part_N` over ~8 parallel SSH streams) and extract via `cat part_1..part_N | tar xf -` - **NEVER reassemble parts onto the volume** (triggers `Disk quota exceeded` because volume size is a hard quota). Delete the volume immediately after the campaign (volumes bill hourly).
   - **Audit repo tarball size before upload:** Keep code tarballs `<100 MB` (exclude `training_data/`, caches, checkpoints, large vendor checkouts) before blaming "flaky hosts" for `scp` timeouts.
2. **Mandatory $0 Pre-Launch Checks (Run in order):**
   - **Self-test spend guards on CPU ($0, ~2 s):** Verify self-TTL script, orphan detector, drain watcher, budget watchdog, and thread-cap logic before touching the API.
   - **Launcher `--dry_run`:** Verify every local asset and external `.onnx.data` weight file exists, query live catalog pricing, print shard assignments, and **abort if `MAX_RUN_MINUTES < 1.4x planned_work_minutes`** (prevents pods self-terminating mid-shard).
   - **Compute missing shards from disk**, never hand-typed `--offset` ranges.
   - **1-pod ~$0.30 smoke test before fleet scale-out:** Prove `PUBLIC_KEY` SSH works (RunPod REST v2 has no `startSsh` flag - `PUBLIC_KEY` must be in pod `env`), dry-run exact entrypoint imports + ONNX/CUDA loads (`onnxruntime-gpu` version matched to image CUDA), confirm `[self-ttl] PROBE` succeeds in `start.log`, and confirm output files land on local disk.
3. **Three Independent Kill & Stall Backstops:**
   - **On-pod hard TTL ([pod_selfttl.sh](./scripts/pod_selfttl.sh)):** Must read credentials from `/proc/1/environ` (SSH subshells often lack `$RUNPOD_API_KEY`), send a browser `User-Agent` header (Cloudflare 403s default `curl` User-Agents!), retry `DELETE` up to 60 times, and log HTTP status codes. Never write fire-once `curl ... >/dev/null 2>&1 || true`, and never treat `kill 1` as a billing stop (stopping PID 1 in a container does NOT terminate RunPod billing!).
   - **External monitors in SEPARATE local processes/terminals** (guards inside the launcher die when the launcher crashes!):
     1. **Drain stall watcher:** Alarms if pods are live while destination directory newest-file mtime stalls past `N` minutes.
     2. **Budget watchdog:** Polls real billed spend + pod count; treats fleet as finished ONLY after seeing pods live AND observing 3 consecutive empty polls (never exits on an initial empty poll or transient API error).
   - **Unconditional detached local kill timer:** Spawn an OS-detached process (`Start-Process powershell -PassThru` on Windows, `nohup ... &` disowned on Linux/macOS) that sleeps `hard_cap_seconds` then runs drain-and-terminate by prefix. **Never use PowerShell `Start-Job`** - it dies when the parent shell exits.
   - **MANDATORY 10-second guard-liveness check:** Detached background guards (`WindowStyle Hidden` / `nohup`) fail silently on import errors, bad CLI flags, or missing env vars! Redirect every guard's stdout/stderr to a log file, sleep 5-10 seconds after spawning, and **verify every guard PID is still alive (`Get-Process -Id $p.Id` / `kill -0 $pid`) AND has written its first healthy startup/poll line** before moving on. A crashed watchdog = an unguarded pod.
   - **10-minute post-launch SSH check:** Within 10 min of launch, verify via SSH (`nvidia-smi` + `top -bn1`). `desiredStatus: RUNNING` only means requested; if `runtime` is null or setup failed, terminate immediately so the dead pod doesn't bill or block retries.
4. **Host Lottery Defenses (Identical Price != Identical Speed):**
   - **CPU lottery (up to 4.9x spread):** RunPod GPU APIs omit host CPU model names. Run a ~4 s stdlib benchmark at boot (before uploading data!) reading **cgroup-allowed** cores (`/sys/fs/cgroup`), not `os.cpu_count()` (which reports all 128 host cores inside an 8-vCPU container), and reject repeat-offender slow CPU parts.
   - **Thread-pool thrashing (`11% GPU util` trap):** Because containers see all 120+ host cores, PyTorch/OpenMP spawns ~120 threads that fight over a 12-core cgroup quota, starving a fast GPU to ~11% util! Always set `OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = NUMEXPR_NUM_THREADS = max(1, min(16, cgroup_cores - 2) // gpu_count)`.
   - **Multi-GPU NCCL lottery (~3 in 4 hosts broken on some pools):** Single-GPU smoke tests PASS on hosts with broken inter-GPU NCCL, then DDP dies asynchronously inside Adam step 1! Require an N-rank `all_reduce` preflight on THAT host before starting training; roll to a fresh host on failure.
   - **Pod network route lottery (up to 100x spread):** Measure a 60 s upload to the actual pod; if `<5 MB/s`, roll a second pod before blaming local uplink.
5. **Drain-Before-Kill & Scoped Termination:**
   - **Kill the LAUNCHER before killing a pod:** Terminating a pod under a live launcher causes the launcher's retry loop to spin up a fresh pod and re-run the shard.
   - **DRAIN THEN KILL (`volumeInGb=0`):** Container disks vanish permanently on terminate! Always rescue/drain newer files from `/workspace` to local disk and verify file counts/sizes before issuing `DELETE` (require explicit `--force` to discard unreachable pods).
   - **Scope every kill to YOUR exact `--prefix`:** Never run unscoped "kill all pods" loops on a shared account. Immediately terminate your prefix once final outputs are verified on local disk - never let finished pods idle until TTL.
   - **Local network blips != pod failure:** Re-open dropped SSH tunnels and retry transient connection errors rather than terminating a healthy pod holding uncollected work.
6. **Secrets & Windows-to-Pod Shell Safety:**
   - **Zero leaked keys:** Never dump full pod JSON/env records to stdout/chat/logs. Never inject master account API keys or raw S3/R2 write keys into Community Cloud (third-party host) pods - rely on RunPod's pod-scoped env key and presigned URLs. Pull secrets from your secret manager (`bws` / `1password` / env) straight into child-process memory.
   - **No inline quotes or pipes over Windows `ssh`:** Windows `ssh` mangles nested quotes, backslashes, and `|` pipes (causing remote `grep` to hang on stdin while the pod bills!). Write LF (`\n`) `.sh` scripts locally, `scp` them, and run `bash script.sh`.
   - **Never run self-matching `pkill -f <pat>` or `ps | grep <pat>` over SSH:** Inline `pkill -f` kills its own SSH subshell; `grep` wait loops match their own command string and hang forever. Use PID files or log completion markers.
   - **Windows PowerShell traps:** PowerShell pipes prepend UTF-8 BOM (`U+FEFF`), corrupting piped API/HF tokens - write ASCII files via `[IO.File]::WriteAllText`. Prefix Git Bash `/mnt/...` arguments with `MSYS_NO_PATHCONV=1`. Never `tail -F` a log file that a Windows PowerShell driver appends to (`Add-Content` fails on file lock) - monitor stdout task logs instead.
