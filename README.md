# SODA — System Offload Dynamics Analyzer

![SODA Banner](assets/banner.svg)

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-enabled-green?logo=nvidia&logoColor=white)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)

**Project owner and maintainer** · [Prabhu Vellaisamy](https://github.com/prabsy96)

[How to credit SODA](#citation)

LLM inference on GPUs wastes significant time between kernel launches — in Python dispatch, vendor library front-ends, and CUDA driver overhead. That time is invisible to conventional profilers.

**SODA** instruments this gap. It decomposes the host-side overhead of every kernel invocation into four independently attributable components — Python translation, ATen dispatch, CUDA library overhead, and kernel launch floor — and maps them to the operations driving them. The result is a per-operation breakdown that tells you not just *that* your model is host-bound, but exactly *which layer* of the stack is the bottleneck and by how much.

## How It Works

SODA operates in three progressive stages, each building on the last:

```mermaid
flowchart LR
    A["Model + prompt"] --> B["Stage 1<br/>Full-model trace"]
    B --> C["Kernel database<br/>latency, utilization, memory, carbon"]
    C --> D["Stage 2<br/>TaxBreak decomposition"]
    D --> E["Per-op overhead map<br/>Python, ATen, CUDA library, launch floor"]
    D --> F["Stage 3<br/>Per-kernel power/energy replay"]
    F --> G["Power report<br/>raw/net watts, energy, balance"]
    C --> H["Stage 4<br/>MoE expert profiling"]
    H --> I["Expert hardware map<br/>HBM bytes, FLOPs, shared vs. routed experts"]
```

| Phase | Depends on | Main question answered | Primary output |
| --- | --- | --- | --- |
| Stage 1: full-model trace | Model run | Is inference host-bound, fragmented, memory-heavy, or energy-heavy? | Full-run metrics and kernel database |
| Stage 2: TaxBreak decomposition | Stage 1 kernel database | Which software layer creates launch overhead per operation? | Python / ATen / CUDA library / launch-floor breakdown |
| Stage 3: per-kernel power/energy replay | Stage 2 TaxBreak replay | Which kernels consume power and energy, and how does kernel-active energy compare to full-inference energy? | `taxbreak/power_report.json` with per-kernel watts, µJ, and energy balance |
| Stage 4: MoE expert profiling | Live MoE inference pass | Which expert paths drive memory traffic and compute? | Shared-vs-routed expert HBM/FLOP attribution |

**Stage 1 — Full-model trace** runs 150 profiled inference passes under PyTorch Profiler and extracts per-kernel timing sequences from the Chrome trace. This gives you GPU utilization, TTFT/TPOT latency, throughput, memory footprint, kernel fragmentation, and carbon footprint — with no additional tooling.

**Stage 2 — TaxBreak decomposition** replays each unique kernel in isolation under Nsight Systems and subtracts a measured null-kernel floor, exposing the purely software-attributable launch overhead. This separates framework translation time (Python + ATen), vendor library front-end cost (cuBLAS/cuDNN), and the irreducible hardware launch floor per kernel. Roofline plots are generated when NCU profiling is enabled.

**Stage 3 — Per-kernel power/energy replay** uses NVML power sampling and hardware energy counters during isolated kernel replays to report raw power, idle-subtracted net power, kernel-active energy, and an energy balance against Stage 1 inference-level energy.

**Stage 4 — MoE expert profiling** uses CUPTI hardware counters inside a live inference pass to attribute HBM bytes and compute FLOPs per expert type (shared vs. routed), exposing the memory access patterns that aggregate HDBI scores hide.

## Installation

```bash
conda create -y -n soda-311 python=3.11
conda activate soda-311
python -m pip install "torch>=2.13.0" --index-url https://download.pytorch.org/whl/cu126
git clone https://github.com/prabsy96/SODA---System-Offload-Dynamics-Analyzer.git
cd SODA---System-Offload-Dynamics-Analyzer
pip install -e .
source env.sh   # required before every run
```

For other CUDA versions or CPU-only use, select a compatible [official PyTorch wheel](https://pytorch.org/get-started/locally/) before installing SODA. Do not install archived benchmark environments for general use.

SODA does not execute Hugging Face model-repository code by default. Only use `--trust-remote-code` with a model repository whose code you have reviewed and trust. Avoid loading untrusted checkpoints.

## Quick Start

```bash
# Stage 1: full-model trace
soda-cli -m gpt2 --output-dir output/ --seq-len 512 --batch-size 1

# Stage 2: TaxBreak decomposition (requires Stage 1 kernel database)
soda-cli -m gpt2 --output-dir output/ --kernel-db
soda-cli --taxbreak --kernel-db-path output/gpt2_.../kernel_database.json

# Stage 3: per-kernel power/energy replay
soda-cli --taxbreak --kernel-db-path output/gpt2_.../kernel_database.json --power-replay
```

Full CLI reference, pipelines, SLURM, and Docker: **[docs/USER_MANUAL.md](docs/USER_MANUAL.md)**

## Offline vLLM profiling

Use a CUDA environment with vLLM and a compatible PyTorch build. The engine must
support `LLM(profiler_config=...)`, `start_profile()` and `stop_profile()`.

```bash
soda-cli -m gpt2 --engine vllm --execution-mode auto --precision float16 \
  --batch-size 4 --seq-len 512 --max-new-tokens 32 --warmup 2 --runs 3 \
  --chunked-prefill --max-num-batched-tokens 1024 --no-prefix-caching \
  --output-dir output/
```

Repeat with `--execution-mode eager` for a baseline. The legacy `--vllm`
flag defaults to eager. `--engine vllm` defaults to auto, allowing vLLM to
choose compilation and CUDA Graph execution. Check observed graph launches
in `vllm_metrics.json`. Use `--num-gpus` for local tensor parallelism.
Omitting caching, chunking or token budget options uses engine defaults.

Prompts share identical synthetic token IDs across requests and runs.
`--prefix-caching` therefore measures repeated-prefix reuse after warmup.
Use `--no-prefix-caching` for full prefill. Generation ignores EOS and SODA
checks both input and output lengths.

Each run directory contains raw worker traces, a merged `trace.json`, and
profiled batch latency and generated tokens/s in `vllm_metrics.json`.
Timing includes offline generation and instrumentation, excluding trace export.
SODA expects one GPU trace per worker. Compare linked kernel counts with
worker totals before interpreting launch metrics. CUDA Graph replay can
execute many kernels per launch. Use eager mode for per-kernel TaxBreak.
Parent-process allocator statistics are omitted for worker execution.

## Cerebras CSX inference telemetry

On the ByteBoost host, use the SDK-pinned Model Zoo environment without
installing SODA's GPU dependency set over it:

```bash
source env.sh
activate_cerebras_env
soda_cerebras_inference CSX --params path/to/inference.yaml
```

Override `SODA_CEREBRAS_VENV` when the Model Zoo environment is elsewhere.
Sourcing `env.sh` adds SODA's source tree to `PYTHONPATH`; no editable install
or change to the SDK-pinned Torch version is required.

The Cerebras inference runner writes DataExecutor telemetry to
`<model_dir>/soda_output/performance.json`: samples, elapsed time, local/global
throughput, and compiler-derived FLOP utilization. FLOP utilization is model
MFU, not PE occupancy.

Cross-model throughput runs use a fixed synthetic prompt from
`/cra-1684/cerebras-inference/pvellaisamy/SODA---System-Offload-Dynamics-Analyzer/dummy_data_msl512`
(the configs use the repo-relative `dummy_data_msl512`) and an explicit benchmark contract:

```yaml
soda_benchmark:
  mode: decode       # decode or prefill
  prompt_tokens: 512
  output_tokens: 128 # prefill requires 1
  warmup_steps: 5
  measured_steps: 30
  save_final_prediction: true
```

SODA reserves exactly `output_tokens` generation slots, disables early stopping
with a non-generatable sentinel, and verifies the final output. Decode
`output_tokens_per_sec` is computed from warmup-excluded DataExecutor sample and
time deltas. Prefill configs use 512 input tokens plus one output token and
should be interpreted as prefill/first-token latency, not sustained decode.
Use a result only when `performance.json` reports both
`generation_verified: true` and `benchmark_valid: true`; queued, interrupted,
or partially executed jobs are explicitly invalid. The artifact also records
the absolute dataset path and SHA-256 digest.
The default decode configs retain names such as `gpt2_bs_1.yaml`; matching
prefill configs use names such as `gpt2_bs_1_prefill.yaml`.

Set `SODA_CSTORCH_OP_PROFILE=1` to additionally export a Chrome trace and, when
provided by the runtime, an appliance summary. Use
`SODA_CSTORCH_PROFILE_START_STEP` and `SODA_CSTORCH_PROFILE_END_STEP` to select
the steady-state window (defaults: 2 and the final inference step).

These artifacts contain executor throughput, elapsed time, compiler-derived
MFU, and runtime-provided operation traces. They do not expose hardware PE
occupancy, SRAM/fabric counters, or WSE-only energy.

## Citation

When you use SODA in public materials, include the following credit as required by the [license](LICENSE).

> Prabhu Vellaisamy developed SODA (System Offload Dynamics Analyzer) during his time at Carnegie Mellon University.

If you use SODA in your research or product, **cite both papers**:

**ISPASS 2025 — TKLQT Characterization:**

```bibtex
@INPROCEEDINGS{11096369,
  author={Vellaisamy, Prabhu and Labonte, Thomas and Chakraborty, Sourav and Turner, Matt and Sury, Samantika and Shen, John Paul},
  booktitle={2025 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)},
  title={Characterizing and Optimizing LLM Inference Workloads on CPU-GPU Coupled Architectures},
  year={2025},
  pages={49-61},
  doi={10.1109/ISPASS64960.2025.00015}}
```

**ISPASS 2026 — TaxBreak:**

```bibtex
@article{vellaisamy2026taxbreak,
  title={TaxBreak: Unmasking the Hidden Costs of LLM Inference Through Overhead Decomposition},
  author={Vellaisamy, Prabhu and Tripathi, Shreesh and Natarajan, Vignesh and Thenarasu, Surya Santhan and Blanton, Shawn and Shen, John P},
  journal={arXiv preprint arXiv:2603.12465},
  year={2026}
}
```
