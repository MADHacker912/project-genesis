# Environment & Hardware Audit

**Audit Date:** 2026-12-08  
**Audit Method:** Direct non-destructive inspection of the active host workspace (`~/Documents`) using OS, CPU, RAM, disk, DMI, Python, and toolchain queries.  
**Important Rule:** No large packages were installed and no training jobs were executed during this Phase 0 audit.

---

## 1. Measured Hardware & OS Specifications

| Component | Measured Value | Significance for Project Genesis |
| --- | --- | --- |
| **System Model** | `LENOVO 4236AJ9 ThinkPad T420` | Confirmed to be the expected ThinkPad T420 laptop target. |
| **Operating System** | `Ubuntu 26.04.1 LTS (Resolute Raccoon)` | Modern Linux environment; supports standard Python/C++ toolchains. |
| **Linux Kernel** | `7.0.0-44-generic` (`x86_64`) | Standard 64-bit x86 Linux kernel. |
| **CPU** | `Intel(R) Core(TM) i3-2310M CPU @ 2.10GHz` | 2nd Gen Intel "Sandy Bridge" (2011). 2 physical cores, 4 logical threads (Hyper-Threading), max clock `2.10 GHz`. |
| **CPU Caches** | L1d: `64 KiB` (2x32 KiB), L1i: `64 KiB` (2x32 KiB), L2: `512 KiB` (2x256 KiB), L3: `3 MiB` | Small L3 cache means large matrix multiplications spill quickly to main RAM bandwidth. |
| **CPU SIMD Flags** | `sse`, `sse2`, `ssse3`, `sse4_1`, `sse4_2`, `avx` | **Supports AVX (AVX1). Lacks `AVX2`, `FMA`, and `AVX-512`.** *(See Critical Risk Section 3 below!)* |
| **System RAM** | `11 GiB` total (`~6.4 GiB` available, `4.6 GiB` used, `5.9 GiB` buff/cache at inspection) | Sufficient for tiny/micro models and small datasets; prohibits large models or in-memory multi-GB batch caches. |
| **Swap Space** | `4.0 GiB` total (`4.0 GiB` free) | Safety buffer only; swapping during tensor training severely slows execution. |
| **GPU / Graphics** | `Intel Corporation 2nd Generation Core Processor Family Integrated Graphics Controller (rev 09)` (HD Graphics 3000) | Display output only. **No CUDA GPU, no ROCm GPU, no Intel Arc/XPU acceleration.** `nvidia-smi` is not present. |
| **Disk Space** | `/dev/sda2`: `233 GiB` total, `127 GiB` used (`58%`), **`95 GiB` available** | Plenty of storage for Phase 0–2 code, logs, and small curated corpora, though multi-hundred-GB web crawls will not fit comfortably. |

---

## 2. Installed Software & Developer Toolchain

| Tool / Runtime | Observed Status | Details |
| --- | --- | --- |
| **System Python** | Installed (`/usr/bin/python3`) | `Python 3.14.4` with `pip 25.1.1`. |
| **`uv` Package Manager** | Installed (`~/.local/bin/uv`) | `uv 0.13.12`. Already has **`cpython-3.12.16-linux-x86_64-gnu`** cached locally at `~/.local/share/uv/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12`. |
| **PyTorch (`torch`)** | **Not Installed** | `import torch` raised `ModuleNotFoundError: No module named 'torch'`. Intentionally left uninstalled pending Phase 1 user authorization. |
| **NumPy (`numpy`)** | Installed & Verified | `numpy 2.3.5` installed in system Python; verified `float32` `(64, 64) @ (64, 64)` matrix multiply runs cleanly without `SIGILL`. |
| **Pytest (`pytest`)** | Installed & Verified | `pytest 9.0.2` available. |
| **Git & GitHub CLI** | Installed | `git 2.53.0`, `gh 2.106.0`. Note: global `git config user.name` and `user.email` are currently unset. |
| **C/C++ Compiler** | Installed | `gcc` / `g++ 15.2.0`. Enables building Python C extensions or custom C++ kernels if ever needed. |
| **Node.js & npm** | Installed | `Node v26.14.0` (via `nvm`) and `npm`. Ready if a modern web dashboard frontend is built in Phase 2+. |

---

## 3. Critical Hardware & Compatibility Findings (Beginner Explanation)

### Why CPU Instruction Sets (`AVX` vs. `AVX2` and `FMA`) Matter
Modern deep learning works by multiplying millions of numbers together in grids called **matrices** or **tensors**. CPUs speed this up using special instructions called **SIMD** (*Single Instruction, Multiple Data*), which process multiple numbers in one clock cycle:
- Your ThinkPad T420's **Core i3-2310M (Sandy Bridge, 2011)** supports **AVX** (sometimes called AVX1), which processes eight 32-bit floats at once.
- Starting with Intel's 2013 "Haswell" CPUs, Intel added **AVX2** (faster integer/vector operations) and **FMA** (*Fused Multiply-Add*, doing `a * b + c` in one instruction—which is the heartbeat of matrix multiplication!).
- Because the i3-2310M **lacks `AVX2` and `FMA`**, two important things happen:
  1. **Risk of `Illegal instruction (core dumped)` (`SIGILL`) with Prebuilt PyTorch Wheels**: Many modern precompiled Linux binaries for deep learning (including certain PyTorch / oneDNN / MKL / FBGEMM code paths) compile with AVX2 assumptions or rely on kernels that assume Haswell+ hardware. While PyTorch includes runtime CPU dispatch for several paths, **untested prebuilt wheels on Sandy Bridge carry a documented risk of crashing with `SIGILL`**.
  2. **Throughput Ceiling**: Without FMA and with only 2 physical cores at 2.10 GHz, CPU matrix multiplication will be orders of magnitude slower than even a modest modern CPU or entry-level GPU.

### Python 3.14 vs. Python 3.12 Compatibility
- System Python on Ubuntu 26.04 is **Python 3.14.4**.
- Official PyTorch support for Python 3.14 only arrived in **PyTorch 2.10** (and some third-party data/visualization wheels still lag behind Python 3.14).
- Fortunately, `uv` on this machine already has **Python 3.12.16** available locally. Pinning Project Genesis's virtual environment to **Python 3.12** provides maximum wheel compatibility across the ML ecosystem while keeping system Python untouched.

---

## 4. Recommended Environment Strategy for Phase 1

1. **Create an Isolated `uv` Virtual Environment on Python 3.12**: Avoid modifying `/usr/bin/python3` system packages.
2. **Start Phase 1 with Pure Python + NumPy (Verified Safe)**: `numpy 2.3.5` is already proven to run without `SIGILL` on the i3-2310M. Building our Phase 1 educational autograd engine and tiny Microscope MLP in pure Python/NumPy guarantees immediate progress, zero `SIGILL` crashes, and deep understanding of backpropagation.
3. **Run PyTorch Gate-0 Smoke Test (When Authorized)**: Before Phase 2 Transformer implementation, install CPU-only PyTorch into the isolated `uv` venv (only after user confirmation) and test tensor ops, `nn.Linear`, `backward()`, and `AdamW` on the T420.
   - If it passes cleanly: proceed with PyTorch CPU for tiny models (`<= 2M` params).
   - If it hits `SIGILL`: evaluate (a) building PyTorch from source with `-mno-avx2 -mno-avx512f -mno-fma` (slow on 2 cores, requires `MAX_JOBS=2` and swap awareness), (b) sticking with a pure-NumPy/C++ custom tensor engine for local T420 experiments, or (c) moving PyTorch execution to external cloud CPU/GPU nodes while keeping T420 for editing, testing, and visualization!

---

## 5. Summary Verdict on Local Machine Capability

- **Ideal on ThinkPad T420:** Code development, documentation, unit tests, BPE tokenizer training/testing on small corpora (MBs), scalar/NumPy autograd, Microscope Mode visualization, tiny toy models (`1K–500K` params), inference on very small checkpoints (`1M–15M` params), and dashboard UI.
- **Marginal on ThinkPad T420:** Training micro Transformers (`1M–10M` params) to convergence—feasible only on tiny toy subsets or overnight runs once measured `tokens/sec` is known.
- **Requires External GPU:** Real language pretraining (`10M–125M+` params, hundreds of millions to billions of tokens), full TinyStories/OpenWebText-scale runs, and multi-checkpoint continual learning sweeps. (See [`COMPUTE_REQUIREMENTS.md`](COMPUTE_REQUIREMENTS.md).)
