# training-and-runpod-gate

A battle-tested **Agent Skill** for **Claude Code** and **Google Antigravity** (plus Cursor / Codex / Gemini CLI) that enforces a mandatory 4-gate pre-launch audit before any dataset packing job, PyTorch training run, >15-minute batch job, wall-clock/cost estimate, or RunPod cloud GPU launch.

Every rule in this skill exists because skipping it previously cost real wall-clock days or wasted cloud GPU spend.

---

## What It Prevents (Real Measured Wins)

| Bottleneck / Failure Mode | Before Gate | After Gate | How |
|---|---|---|---|
| Single-process Python dataset packing + full-res dense label rasterization | **~14 hours** | **~6 minutes** | `ProcessPoolExecutor(20)` + `OMP/MKL/OPENBLAS/cv2=1` + single-open `ZIP_STORED` + `mmap_mode="r"` + `256x256` loss-stride label maps (`9x` fewer pixels) |
| Stalled PyTorch `DataLoader` starving fast GPUs | **~290 ms/step** (`264 ms` loader stall) | **~84 ms/step** (`<=20 ms` `data=`) | `pin_memory` + `persistent_workers` + `prefetch_factor=4` + worker `cv2.setNumThreads(1)` + `with np.load(...)` + collapsed multi-channel `cv2.warpAffine` + `TF32` + `fused=True` AdamW |
| Trainer main-thread GIL / sync bottleneck (`100% CPU` per rank, `41-58% GPU` on multi-GPU) | **41-58% GPU util** (single-thread Python bound) | **95%+ GPU util** | Ban `collate_fn=list` raw NumPy IPC (use `default_collate` shared-mem tensors + `pin_memory`), ban per-step `.item()` / `bool(t.any())` CUDA syncs, and vectorize per-sample loops |
| Container thread-pool thrashing on cloud pods (120 host cores visible inside 12-core cgroup) | **11% GPU util** (`0.78 s/it`) | **70-98% GPU util** (`0.19 s/it`) | Boot cgroup quota probe (`/sys/fs/cgroup`) + automatic `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS` cap |
| Multi-stage pipeline wall-clock bloat | **~20-22 hours** serial | **~6-7 hours** (**same `$`**) | Horizontal pod fan-out + multi-GPU DDP at identical total GPU-hours |
| Non-resumable trainers / weights-only `best.pt` saves | **Hours of epochs lost** on stop, crash, or pod preemption | **<=10 min lost max** | Mandatory atomic `last.pt` (`tmp` + `os.replace`) every epoch + `--save_every` steps with model + optimizer + scheduler + step + config contract, auto-resume on restart, and smoke-tested `1->20->40` resume |
| Orphaned / stalled / over-TTL RunPod fleets (`volumeInGb=0`) | **$50-$168** burned with 0 files saved | **$0** silent burn | `$0` CPU guard self-test, `--dry_run` (`TTL >= 1.4x` work), R2 presigned-URL staging (zero pod secrets), Cloudflare-safe `pod_selfttl.sh`, external drain + budget watchdogs, detached OS kill timer, and drain-before-kill |

---

## Repository Layout

```text
training-and-runpod-gate/
  SKILL.md                     # Entry-point 4-gate checklist loaded by Claude Code & Antigravity
  references/
    code_patterns.md           # Drop-in Python/PowerShell/Bash templates (packer, DataLoader, R2 SigV4, cgroup caps)
  scripts/
    pod_selfttl.sh             # On-pod hard TTL script (/proc/1/environ creds, browser User-Agent, 60x retry)
  .claude-plugin/
    plugin.json                # Native Claude Code skills-dir plugin manifest
  .gitattributes               # Enforces LF line endings on *.sh across Windows/Linux/macOS
  LICENSE                      # MIT
```

---

## Install

### 1. Claude Code (Global - all projects on your machine)

Clone directly into `~/.claude/skills/`:

```bash
git clone https://github.com/emlcpfx/training-and-runpod-gate.git \
  ~/.claude/skills/training-and-runpod-gate
```

*(Because `.claude-plugin/plugin.json` is included, Claude Code discovers and enables `training-and-runpod-gate` automatically with zero `settings.json` edits.)*

### 2. Google Antigravity (Global - all workspaces on your machine)

```bash
git clone https://github.com/emlcpfx/training-and-runpod-gate.git \
  ~/.gemini/config/skills/training-and-runpod-gate
```

### 3. Per-Repository Install (Checked into version control for teams)

```bash
# Antigravity workspace discovery:
git clone https://github.com/emlcpfx/training-and-runpod-gate.git \
  .agents/skills/training-and-runpod-gate

# Claude Code workspace discovery:
git clone https://github.com/emlcpfx/training-and-runpod-gate.git \
  .claude/skills/training-and-runpod-gate
```

---

## Make It Mandatory ("Always Call" Rule)

Skills use progressive disclosure (loaded on demand). To guarantee your coding agent **never** forgets to run this gate before writing a packer, launching a trainer, estimating cloud spend, or booting a RunPod pod, paste this rule into your always-on instructions (`~/.claude/CLAUDE.md`, repo `CLAUDE.md`, `AGENTS.md`, or `~/.gemini/GEMINI.md`):

```markdown
## Training, packing & RunPod gate (MANDATORY)

Before packing or converting datasets, writing or running PyTorch trainers/DataLoaders,
running >15 min batch jobs, estimating compute wall-clock/cost, or launching/monitoring/terminating
ANY RunPod / cloud GPU pod, ALWAYS load the `training-and-runpod-gate` skill (`SKILL.md`) and
run all four gates (CPU parallelization, GPU DataLoader stall audit, wall-clock compression,
and RunPod zero-overspend guards).
```

---

## Summary of the Four Gates

1. **Gate 1: CPU Packing, Rasterization & Batch Prep**
   - Benchmark **1 subject on 1 core** + inspect a **visual QA overlay** before launching all workers.
   - `ProcessPoolExecutor` (1 worker/subject) with `OMP/MKL/OPENBLAS/NUMEXPR=1` + `cv2.setNumThreads(1)`.
   - Single-open uncompressed `frames.zip` (`ZIP_STORED`) + `np.load(..., mmap_mode="r")` shared OS page cache.
   - Rasterize dense label maps at loss stride (`256x256` vs `768x768` -> `9x` faster/smaller) with auto-scaled crop affines in `Dataset.__getitem__`.
2. **Gate 2: GPU Trainer & DataLoader Stall Audit**
   - `TF32` (`matmul` + `cudnn`), `cudnn.benchmark = True`, `bfloat16` autocast (fp32-safe losses + non-finite guard), and `fused=True` AdamW.
   - `pin_memory=True`, `persistent_workers=True`, `prefetch_factor=4`, worker `cv2.setNumThreads(1)`, `with np.load(...)`, and single multi-channel `cv2.warpAffine`.
   - Mandatory **40-step GPU benchmark** logging `s/step=... (data=...)` (`data <= 0.02 s`) and `nvidia-smi` utilization check.
   - **NON-NEGOTIABLE Resumability:** Every trainer MUST atomically write `last.pt` (`tmp` + `os.replace`) every epoch + `--save_every` steps (weights, optimizer, scheduler, step, config contract), auto-resume on restart (`--resume` / `--fresh`), drain checkpoints off cloud pods periodically, and prove `1->20->40` step resume in the pre-launch smoke test.
3. **Gate 3: Wall-Clock Compression & Upload Math**
   - Compress 20 h serial plans into 3-6 h via horizontal pod fan-out or multi-GPU DDP at identical GPU-hours.
   - Present both **Fastest Wall-Clock** and **Minimum Spend (Local Overnight + Cloud >VRAM only)** tables.
   - Measure `upload_hours = GB / measured_MB_s` vs `local_GPU_hours` before choosing cloud.
4. **Gate 4: RunPod Zero-Overspend Operations**
   - Stage packs via **Cloudflare R2 presigned GET manifests** (`$0` egress, any DC, zero credentials on pods) or multipart SECURE volumes (`cat part_* | tar xf -`, never reassembled on-volume).
   - Run `$0` CPU guard checks + launcher `--dry_run` (`MAX_RUN_MINUTES >= 1.4x` work) + **1-pod ~$0.30 smoke** before fleet launch.
   - Arm 3 independent backstops: on-pod [pod_selfttl.sh](./scripts/pod_selfttl.sh), external drain + budget watchdogs in separate processes, and an OS-detached local kill timer (`Start-Process` / `nohup`, never `Start-Job`).
   - Defend against the RunPod host lottery (boot cgroup CPU probe, thread-pool caps, multi-rank NCCL `all_reduce` preflight, route upload check) and **always drain before terminating** (`volumeInGb=0`).

---

## License

MIT
