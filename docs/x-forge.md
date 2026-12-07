# Accelerating Intel Arc Kernel Optimization with X-Forge

[Back to the lab](../README.md) · [Arc inference skill](../skills/intel-arc-inference/SKILL.md) · [TensorFold on B70](tensorfold-b70.md)

[**IntelLabs/X-Forge**](https://github.com/IntelLabs/X-Forge) (formerly `Xe-Forge`) is an open-source agentic performance-engineering harness for GPUs and CPUs. It combines LLM-driven kernel rewrites with deterministic code gates: device roofline calibration (`x-forge calibrate`), `unitrace`/VTune profiling, weighted multi-shape correctness and speedup checks, trial trees, and upstream patch generation (`x-forge run`, `x-forge`, `x-forge-skill`, and `x-forge-mcp`).

> **Note:** X-Forge is in active development upstream and its CLI interfaces evolve quickly. Treat X-Forge as an **accelerated candidate-generation and hardware-gated trial engine**, and keep the lab's non-negotiable Arc rules — real checkpoint dtypes, critical-rank TP2/TP4 rooflines, `0-ULP` engine parity where required, and full-window + common-overlap ABBA serving receipts — as your final ship gate.

---

## How X-Forge pairs with `intel-arc-inference`

| Stage | What `intel-arc-inference` owns | What **X-Forge** accelerates |
| --- | --- | --- |
| **1. Hardware & roofline** | PCI sysfs inventory (`arc_inventory.py`), negotiated PCIe Gen5 link check under load, **multi-rank critical-rank roofline** (`rank_roofline.py`), Xe2 occupancy (`xe2_occupancy.py`) | **`x-forge calibrate`**: measures real single-device read bandwidth, STREAM triad bandwidth, and per-dtype matmul TFLOP/s into a reusable `calibration.json` |
| **2. Bottleneck discovery** | Multi-rank Level Zero timeline (`ze_prof`), rank skew / P2P collective measurement, real checkpoint dtype & scale-pointer verification | **`x-forge run --analyze-only`** & **`x-forge-skill profile`**: runs `unitrace` (`ComputeBasic` including ALU2/XMX pipe, bytes, occupancy + `EuStallSampling` + optional `--assembly` IGC shader dumps) or VTune, bounds each op against calibration, and ranks kernels by recoverable device time |
| **3. Kernel iteration** | Xe2 Battlemage constraints (SIMD16/32, 128/256 GRF modes, 128 KB SLM / 16 banks, `ocloc -device bmg` zero spills, engine-specific `0-ULP` rules) | **`x-forge`** / **`x-forge-skill trial`**: runs structured plan-first trials (`triton`, `gluon`, `sycl`, `opencl`, `cuda`), refuses baselines slower than `captured_us`, blocks regressions on any weighted shape (`SLOWER_ON`), and generates `output/upstream.patch` |
| **4. End-to-end proof** | Served ABBA (`stock / candidate / candidate / stock`), solo + concurrent aggregate + common-overlap decode, greedy token-ID parity, cold vs. warm TTFT | **`--prove --prove-repeat 5`**: builds unpatched vs. patched stacks and runs interleaved ABBA captures plus token/output scoring |

---

## 1. Install & verify prerequisites

Install X-Forge on the Linux GPU host (Python 3.11+, Intel GPU driver + matching PyTorch XPU build for built-in execution):

```sh
git clone https://github.com/IntelLabs/X-Forge.git
cd X-Forge
uv sync --extra intel
cp .env.example .env
```

Optional extras:

- **MCP server** (to drive X-Forge tools from an MCP-enabled coding agent or over SSH from a laptop):
  ```sh
  uv pip install '.[mcp]'   # or: pip install 'x-forge[mcp]'
  ```
- **Hardware counters (`unitrace` + `libigdml`)**:
  - `x-forge run` and `x-forge-skill profile --tool unitrace` use Intel PTI `unitrace`.
  - Reading `ComputeBasic` (L3/memory bytes, ALU2/XMX utilization, occupancy) requires **both** metrics discovery (`libigdmd`) and the user-space [**intel/metrics-library**](https://github.com/intel/metrics-library) (`libigdml`). If `unitrace --metric-list` shows `EuStallSampling` without `ComputeBasic`, build `intel/metrics-library` matching your installed `libigdmd` release and put its `lib64/` on `LD_LIBRARY_PATH` (or in `lib/` next to `unitrace`).
- **Engine backend in `.env`**:
  - Configure `LLM_MODEL` (and optionally a smaller `LLM_FAST_MODEL` for `tool-runner` / `code-explorer`) plus `OPENAI_API_BASE` / `OPENAI_API_KEY`, or use a workspace CLI (`claude`, `codex`, or `copilot` with `X_FORGE_COPILOT_MODEL`).

Check everything visible on your machine with the skill's non-invasive probe:

```sh
python3 skills/intel-arc-inference/scripts/arc_inventory.py
python3 skills/intel-arc-inference/scripts/xforge_detect.py
```

`xforge_detect.py` reports installed X-Forge binaries (`x-forge`, `x-forge-skill`, `x-forge-mcp`), profilers (`unitrace` metric groups, `vtune`), compilers (`ocloc`, `clang`, `llvm-spirv`, `icpx`), workspace agent CLIs, cached calibrations, and the recommended orchestration mode.

---

## 2. Calibrate your Arc GPU once

Run `x-forge calibrate` on the target GPU before optimizing kernels or models:

```sh
X_FORGE_DEVICE=xpu:0 x-forge calibrate -o b70-calibration.json
```

This measures sustained device read bandwidth (`bandwidth_gbs`, exceeding L2 cache via 1 GiB default), STREAM triad (`triad_gbs`), and per-dtype matmul TFLOP/s (`matmul_tflops`).

- Pass `--calibration b70-calibration.json` to `x-forge run` (reuse the same file when resuming a run so `analyze` stays consistent).
- Reuse the measured `bandwidth_gbs` (~600 GB/s on Arc Pro B70) and `matmul_tflops` directly in `skills/intel-arc-inference/scripts/rank_roofline.py` for critical-rank multi-GPU roofline checks!

---

## 3. Workflow A: Full-model profiling & optimization (`vLLM XPU`, `llama.cpp SYCL`, `SGLang`, `native`)

For frameworks that X-Forge drives directly (PyTorch XPU stacks like **vLLM**, **SGLang**, **OpenVINO**, **llama.cpp SYCL**, or X-Forge's **native** SYCL generator):

### Step 1 — Capture & rank hotspots first (`--analyze-only`)

Always stop after analysis first so you can verify dtypes, shapes, and roofline headroom before spending LLM turns on trials:

```sh
x-forge run \
  --framework vllm \
  --model "$MODEL_DIR" \
  --framework-python "$VLLM_XPU_VENV/bin/python" \
  --batch 4 --input-len 512 --output-len 32 \
  --prompt-file prompts.txt \
  --calibration b70-calibration.json \
  --kernel-repos "$KERNEL_REPOS_DIR" \
  --analyze-only \
  -o runs/vllm-b70-qwen
```

Inspect `runs/vllm-b70-qwen/kernels.yaml` and `analysis.json`:
- Verify declared dtypes and shapes match the actual production checkpoint (Arc Skill Rule 3).
- Check which kernels were skipped as `at roofline` (`--at-roofline 0.8`) vs. ranked by recoverable device time.
- If `unitrace` missed short decode kernels or truncated metrics, adjust `X_FORGE_SAMPLING_INTERVAL_US` (default `25`; try `50`–`100` if truncated, or `10`–`15` for very short decode ops).

### Step 2 — Optimize top kernels, fuse chains, and prove end-to-end

```sh
x-forge optimize runs/vllm-b70-qwen/kernels.yaml \
  --engine claude \
  --kernel-repos "$KERNEL_REPOS_DIR" \
  --only kernel_a kernel_b

# Or resume the full pipeline through op fusion and ABBA stack proof:
x-forge run \
  --framework vllm \
  --model "$MODEL_DIR" \
  --framework-python "$VLLM_XPU_VENV/bin/python" \
  --batch 4 --input-len 512 --output-len 32 \
  --prompt-file prompts.txt \
  --calibration b70-calibration.json \
  --kernel-repos "$KERNEL_REPOS_DIR" \
  --top 3 --fuse --prove --prove-repeat 5 \
  -o runs/vllm-b70-qwen
```

For **`llama.cpp` SYCL**, pass `--framework llama.cpp`, `--framework-python` (venv with SYCL `llama-cpp-python`), and `--reference-python` (PyTorch XPU + Transformers venv for teacher-forced token scoring), with oneAPI runtime libraries on `LD_LIBRARY_PATH`.

---

## 4. Workflow B: Using X-Forge on TensorFold (and native Level Zero / OpenCL C engines)

Native Level Zero engines like [**TensorFold**](tensorfold-b70.md) (Zig + OpenCL C compiled via `ocloc -device bmg`) and [**Tessera**](https://github.com/kindlingai/tessera) (Rust + Level Zero / OpenCL C) differ from PyTorch stacks in three critical ways:

1. **Compiler & register-spill hygiene:** Kernels compile offline with `ocloc -device bmg` and must pass **0 warnings** and **0 GRF register spills**.
2. **Kernel contracts & exactness:** TensorFold enforces kernel-contract limits (`xpu-kernel-contract-limits`, `xpu-contract-run`) and **bit-exact (`0-ULP` / identical `token_sha`)** parity against `main` — default `rtol=1e-2` random-tensor checks are too loose to clear upstream PRs.
3. **Rank-local production shapes & dtypes:** On 4× B70 (`TP=4`), narrow decode widths (e.g., BF16 shared-expert width `128`, routed MoE `m <= 8`, or packed TFQ/MLX4 tiles) behave very differently from large square GEMMs.

X-Forge handles this cleanly through two paths:

### Path B1 (Recommended for TensorFold PRs): Host Integration (`--external-validate` + `--external-benchmark`)

X-Forge's [`src/x_forge/external.py`](https://github.com/IntelLabs/X-Forge/blob/main/src/x_forge/external.py) lets a host project own building, correctness, and timing in a separate process via a zero-dependency stdout contract:

```text
CORRECTNESS: pass|fail
BASELINE_US: <float>
TRIAL_US:    <float>
SPEEDUP:     <float>          # omit if comparison is gated / inside noise floor
TIMER:       <methodology>
VERDICT:     <gate name>
DONE
```

> **`DONE` must be the final non-empty line on stdout.** If a command crashes, times out, or fails to print `DONE`, X-Forge refuses to read partial numbers.

#### Example TensorFold validator (`xf_tf_validate.sh`)

Checks `ocloc -device bmg` compilation with **0 warnings and 0 GRF register spills** before any GPU benchmark runs:

```sh
#!/usr/bin/env bash
set -euo pipefail
TRIAL_FILE="$1"

# Extract OpenCL C source if TRIAL_FILE is a .py wrapper, or compile .cl directly.
TMP_CL=$(mktemp --suffix=.cl)
TMP_OUT=$(mktemp -d)
trap 'rm -rf "$TMP_CL" "$TMP_OUT"' EXIT

if [[ "$TRIAL_FILE" == *.cl ]]; then
  cp "$TRIAL_FILE" "$TMP_CL"
else
  python3 -c 'import importlib.util, sys; s=importlib.util.spec_from_file_location("m", sys.argv[1]); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print(getattr(m, "KERNEL_SRC", ""))' "$TRIAL_FILE" > "$TMP_CL"
fi

LOG=$(ocloc compile -file "$TMP_CL" -device bmg -output "$TMP_OUT/k" -options "-cl-std=CL3.0" 2>&1) || {
  echo "$LOG" >&2
  exit 1
}
if echo "$LOG" | grep -qiE "spill|warning:"; then
  echo "Rejected by Xe2 compile hygiene (warnings or GRF spills detected):" >&2
  echo "$LOG" >&2
  exit 1
fi
```

#### Example TensorFold external benchmark (`xf_tf_bench.py`)

Runs TensorFold's real Zig kernel contract + interleaved A/B microbenchmark on the target B70 shape, enforces `0-ULP` (or exact contract) parity, and emits X-Forge's `DONE` contract:

```python
#!/usr/bin/env python3
"""Adapter translating TensorFold's Zig contract + interleaved A/B bench to X-Forge's external.py contract."""
import os
import subprocess
import sys

def main():
    trial_file, baseline_file, variant = sys.argv[1], sys.argv[2], sys.argv[3]
    tf_repo = os.environ["TENSORFOLD_DIR"]
    bench_cmd = os.environ["TF_KERNEL_BENCH_CMD"]  # e.g. a pinned zig bench/contract harness

    # Run your project-specific exactness + interleaved A/B harness for (baseline_file, trial_file, variant).
    # Replace the placeholder invocation below with your target kernel's contract + timing runner.
    proc = subprocess.run(
        [bench_cmd, "--repo", tf_repo, "--baseline", baseline_file, "--trial", trial_file, "--variant", variant],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        print("CORRECTNESS: fail")
        print("TIMER: tensorfold-level-zero-interleaved-ab")
        print("VERDICT: CONTRACT_OR_BUILD_FAILED")
        print("DONE")
        return

    # Expected JSON from your harness: {"exact": true, "baseline_us": 9.79, "trial_us": 7.12, "min_effect": 0.02}
    import json
    res = json.loads(proc.stdout)
    exact = bool(res["exact"])
    base_us = float(res["baseline_us"])
    trial_us = float(res["trial_us"])
    min_effect = float(res.get("min_effect", 0.02))

    print(f"CORRECTNESS: {'pass' if exact else 'fail'}")
    print(f"BASELINE_US: {base_us:.4f}")
    print(f"TRIAL_US: {trial_us:.4f}")
    ratio = base_us / trial_us if trial_us > 0 else 0.0
    if exact and abs(ratio - 1.0) >= min_effect:
        print(f"SPEEDUP: {ratio:.4f}")
        print("VERDICT: PASS" if ratio > 1.0 else "VERDICT: SLOWER")
    elif exact:
        print("VERDICT: INDISTINGUISHABLE")
    else:
        print("VERDICT: EXACTNESS_MISMATCH")
    print("TIMER: tensorfold-level-zero-interleaved-ab")
    print("DONE")

if __name__ == "__main__":
    main()
```

#### Launch X-Forge against a TensorFold kernel

```sh
x-forge \
  --dsl opencl \
  --device xpu \
  --engine claude \
  --kernel-repo "$TENSORFOLD_DIR" \
  -n fn_qsa_scores \
  -s specs/fn_qsa_scores_b70.yaml \
  --external-validate "./xf_tf_validate.sh {trial}" \
  --external-benchmark "python3 ./xf_tf_bench.py {trial} {baseline} {variant}" \
  --lessons "$BENCH_RESULTS_DIR/xforge-lessons" \
  --workspace ws/fn_qsa_scores \
  --max-trials 12 \
  --auto-launch
```

Key flags that make this shine for TensorFold:
- `--kernel-repo "$TENSORFOLD_DIR"` (read-only): `kernel-locator` maps exact file/line ranges and build targets; `port-back` writes `output/upstream.patch` and `output/PORT.txt` cleanly without dirtying your working tree.
- `--lessons "$BENCH_RESULTS_DIR/xforge-lessons"`: persists measured Xe2 findings across kernel sessions so later runs don't retry dead ends.
- `REQUIRE_PLAN=true`: forces `x-forge-skill trial plan` so structural Xe2 changes (e.g., 16-column coalesced DPAS packing, SLM query-blocking, active-subgroup masking) run before parameter sweeps.
- Weighted YAML spec (`weights` + `captured_us`): score both decode (`R=1`), verify (`R=2..16`), and prefill (`R=64..2048`) shapes together so no candidate regresses one regime to win another.

### Path B2 (Fast standalone prototyping): Built-in `--dsl opencl` (`x_forge.opencl`)

When prototyping a brand-new OpenCL C kernel idea before wiring it into TensorFold's Zig runtime, X-Forge's built-in OpenCL DSL compiles OpenCL C via `clang -target spir64` + `llvm-spirv` and launches it on PyTorch XPU's SYCL queue (`x_forge.opencl.load(src, name)`):

1. Write a standalone `.py` wrapper holding `KERNEL_SRC` (OpenCL C) and `class Model(torch.nn.Module)` calling `x_forge.opencl.load(KERNEL_SRC, "my_kernel")(...)`.
2. Write a `.yaml` spec matching the **real B70 rank-local dimensions, dtypes, and `captured_us`** from your `ze_prof` trace (never generic square shapes).
3. Run:
   ```sh
   X_FORGE_OPENCL_OPTIONS="-cl-std=CL3.0 -O2" \
   x-forge --dsl opencl --device xpu --engine claude --unitrace \
     -i my_kernel.py --reference my_kernel_ref.py -s my_kernel_b70.yaml \
     --workspace ws/my_kernel --auto-launch
   ```
4. **Before porting into TensorFold:** compile the winning OpenCL C source with `ocloc -device bmg` (verify **0 warnings, 0 spills**), check occupancy with `scripts/xe2_occupancy.py`, verify exact `0-ULP` reduction order under TensorFold's kernel contract (`xpu-contract-run`), and run a full served ABBA (`bench_openai.py` + `bench_concurrent.py --alone --serial`).

---

## 5. Using `x-forge-skill` standalone or via MCP (`x-forge-mcp`)

You don't have to run the full loop to get value from X-Forge. Every gate works standalone:

```sh
# Profile a single kernel with unitrace (ComputeBasic + EuStallSampling + IGC assembly dumps)
x-forge-skill profile my_kernel.py -s my_kernel.yaml --tool unitrace --metric-group all --assembly

# Compare a candidate against baseline under weighted shapes & noise floor
x-forge-skill benchmark baseline.py candidate.py -s my_kernel.yaml --dsl opencl --builtin-benchmark

# Manage an explicit trial tree from your own agent session
x-forge-skill trial init my_kernel baseline.py --require-plan --require-profiles ComputeBasic EuStallSampling
x-forge-skill trial plan my_kernel --item "slm_qblock: load 16 BF16 queries into SLM to reuse KV slice"
x-forge-skill trial save my_kernel candidate.py --plan-item slm_qblock
x-forge-skill trial status my_kernel
```

### Driving a remote 4× B70 rig over MCP (`x-forge-mcp`)

If your coding IDE runs on a laptop while your Arc Pro B70 rig sits over SSH, point `x-forge-mcp` at the remote box:

```json
{
  "servers": {
    "x-forge": {
      "type": "stdio",
      "command": "x-forge-mcp",
      "env": {
        "X_FORGE_DEVICE": "xpu:0",
        "X_FORGE_MCP_REMOTE": "ssh b70-rig"
      }
    }
  }
}
```

This exposes `analyze_kernel`, `validate_kernel`, `benchmark_kernel`, `query_knowledge_base`, `optimize_kernel`, `profile_model`, `optimize_model`, and async job controls (`job_status`, `list_jobs`, `cancel_job`).

---

## 6. Xe2 & Multi-B70 guardrails (do not skip)

X-Forge's default config is tuned primarily for large Triton/SYCL GEMMs on single-device XPU. When running on **Arc Pro B60/B65/B70** or **Arc B390**, override or check these five things:

1. **Do not blindly inherit `GRF_MODE=256` or `DEFAULT_NUM_WARPS=32` for narrow decode / sparse MoE.** On Xe2 Battlemage, `256` GRF mode halves thread slots per Xe-core (64 → 32 subgroups). Narrow `R=1` GEMVs and sparse MoE tiles (`m <= 8`) often win in `128` GRF mode with `[32x64]` `KERNEL(256)` and active-subgroup masking (`0` spills). Always check `skills/intel-arc-inference/scripts/xe2_occupancy.py`.
2. **Random-tensor `rtol=1e-2` is NOT `0-ULP` parity.** For TensorFold (`#2543`), keep exact FP32 accumulation order (e.g., fixed left-to-right K-reductions, `#pragma OPENCL FP_CONTRACT OFF` in collectives) and validate with `--external-benchmark` + full greedy `token_sha` equality.
3. **Single-GPU `captured_us` does not expose TP2/TP4 rank skew or PCIe P2P overhead.** Always run `skills/intel-arc-inference/scripts/rank_roofline.py` on the busiest rank's actual bytes and verify all 12 directed P2P pairs on 4× B70 before blaming a rank-local kernel.
4. **Watch `unitrace` sampling intervals.** Default `25 µs` can miss `< 15 µs` decode kernels (e.g., 9.8 µs BF16 shared-expert GEMV) or truncate on very long traces. Tune `X_FORGE_SAMPLING_INTERVAL_US` and check `metrics-no-records/`.
5. **Finish with a full serving ABBA receipt.** A winning standalone kernel trial is only step 2. Always verify solo decode, concurrent multi-stream aggregate + common-overlap throughput, cold vs. retained-prefix TTFT, and per-card VRAM before submitting upstream. See [docs/benchmarks.md](benchmarks.md).
