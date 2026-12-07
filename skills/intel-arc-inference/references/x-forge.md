# Orchestrating IntelLabs/X-Forge on Intel Arc

Use this reference whenever `python3 scripts/xforge_detect.py` reports `"installed": true` (or when setting up [IntelLabs/X-Forge](https://github.com/IntelLabs/X-Forge) to accelerate kernel/model optimization on Arc B390 / B60 / B65 / B70).

## 1. Detect and choose the orchestration mode

Run `python3 scripts/xforge_detect.py` right after `python3 scripts/arc_inventory.py`. Branch on `recommended_modes`:

| Detected mode | When to use | Primary X-Forge path |
| --- | --- | --- |
| `xforge_external_host_bridge` | Native Level Zero / OpenCL C engines (`TensorFold`, `Tessera`, `xe-serve`, `arcint`) where `ocloc -device bmg` compile hygiene, kernel contracts, and `0-ULP` parity govern acceptance | `x-forge --dsl opencl --kernel-repo <repo> --external-validate <cmd> --external-benchmark <cmd> --lessons <dir>` |
| `xforge_model_run` | Serving frameworks with `unitrace` + an agent CLI (`vLLM XPU`, `SGLang XPU`, `llama.cpp SYCL`, `OpenVINO`, `native`) | `x-forge calibrate` → `x-forge run --analyze-only` → inspect `kernels.yaml` → `x-forge optimize` → `--fuse --prove --prove-repeat 5` |
| `xforge_opencl_builtin` | Rapid standalone OpenCL C kernel prototyping before porting into a native engine (`clang` + `llvm-spirv` + PyTorch XPU present) | `x-forge --dsl opencl --device xpu -i kernel.py --reference ref.py -s spec.yaml --unitrace` |
| `xforge_sycl_opt` | SYCL / ESIMD / oneDNN / `vllm-xpu-kernels` / `llama.cpp` SYCL kernels (`icpx` present) | `x-forge --dsl sycl --device xpu --kernel-repo <repo> ...` |
| `xforge_mcp` | Driving X-Forge from an MCP client or remote GPU host (`X_FORGE_MCP_REMOTE="ssh <host>"`) | `x-forge-mcp` tools (`profile_model`, `optimize_kernel`, `benchmark_kernel`, `query_knowledge_base`) |
| `manual_arc_skill_loop` | X-Forge not installed | Standard Arc skill 3-layer toolchain (`diagnosis.md`) + manual ABBA loop |

## 2. Calibration feeds both X-Forge and `rank_roofline.py`

If `xforge_detect.py` lists no cached calibration JSON, run once on the target GPU:

```sh
X_FORGE_DEVICE=xpu:0 x-forge calibrate -o calibration.json
```

- Pass `--calibration calibration.json` to `x-forge run` (keep the same file across resumes).
- Feed the measured `bandwidth_gbs` and `matmul_tflops` into `scripts/rank_roofline.py` for multi-rank critical-rank ceilings (Rule 2).

## 3. Model-level orchestration (`x-forge run`)

Always run **`--analyze-only` first** so you can enforce Arc Skill Rules 2 & 3 before launching kernel trials:

```sh
x-forge run --framework <vllm|sglang|llama.cpp|openvino|native> \
  --model <hub-id-or-local-path> \
  --framework-python <venv/bin/python> \
  --batch <B> --input-len <L_in> --output-len <L_out> \
  --prompt-file <prompts.txt> \
  --calibration calibration.json \
  --kernel-repos <repos-dir> \
  --analyze-only -o runs/<name>
```

Before running `x-forge optimize runs/<name>/kernels.yaml`:
1. Verify `kernels.yaml` dtypes and tensor shapes against the actual checkpoint (Rule 3).
2. Check whether `unitrace` captured `ComputeBasic` (requires both `libigdmd` and `intel/metrics-library` `libigdml`); if short decode kernels (< 15 µs) were missed or metrics truncated (`metrics-no-records/`), tune `X_FORGE_SAMPLING_INTERVAL_US` (default `25`).
3. Keep `--top`, `--min-gain`, and `--at-roofline 0.8` focused on exposed critical-path bottlenecks.
4. For multi-card serving (`TP=2/4`), verify rank-local widths and P2P collectives separately — `x-forge run` profiles a single device by default.

## 4. Native Level Zero / OpenCL C host bridge (TensorFold, Tessera)

Do **not** rely on X-Forge's default random-tensor `rtol=1e-2` gate for engines requiring bit-exact (`0-ULP`) parity or `ocloc -device bmg` zero-spill contracts. Delegate validation and benchmarking via `--external-validate` and `--external-benchmark` (`src/x_forge/external.py`).

### Required stdout contract for `--external-benchmark`

```text
CORRECTNESS: pass|fail
BASELINE_US: <float>
TRIAL_US:    <float>
SPEEDUP:     <float>          # omit when gated / within noise band
TIMER:       <methodology>
VERDICT:     <gate name>
DONE
```

Rules enforced by X-Forge's `external.py`:
- `DONE` **must** be the last non-empty stdout line (otherwise X-Forge rejects the run as incomplete).
- Available command placeholders: `{kernel}` `{baseline}` `{trial}` `{spec}` `{variant}` `{device}` `{dsl}` `{workspace}`.
- Use `--external-validate` to compile with `ocloc -device bmg` and reject any warnings or GRF spills before timing.
- Use `REQUIRE_PLAN=true` so structural Xe2 changes (coalesced DPAS packing, SLM reuse, active-subgroup masking) execute before tile/thread parameter sweeps.
- Pass `--lessons <dir>` to retain measured Xe2 outcomes across kernel sessions.
- Write weighted YAML specs (`weights` + `captured_us`) covering real decode (`R=1`), verify (`R=2..16`), and prefill (`R=64..2048`) widths so no candidate regresses one regime to win another (`VERDICT: SLOWER_ON`).

## 5. Standalone `x-forge-skill` gates

Even during manual kernel editing, prefer X-Forge's deterministic gates over ad-hoc scripts when installed:

```sh
# Hardware counters (ComputeBasic + EuStallSampling + optional IGC assembly)
x-forge-skill profile <kernel.py> -s <spec.yaml> --tool unitrace --metric-group all --assembly

# Weighted multi-shape benchmark with timer-floor subtraction & captured_us gate
x-forge-skill benchmark <baseline> <candidate> -s <spec.yaml> --dsl <dsl> --builtin-benchmark

# Structured trial tree & upstream patch export
x-forge-skill trial init <name> <baseline> --require-plan --require-profiles ComputeBasic EuStallSampling
x-forge-skill upstream patch <name> --kind upstream
```

## 6. Mandatory Xe2 / Arc guardrails on X-Forge outputs

1. **Override X-Forge's large-GEMM defaults for narrow decode/MoE:** X-Forge defaults (`GRF_MODE=256`, `DEFAULT_NUM_WARPS=32`, `PREFERRED_TILE_M/N=256`) halve Xe2 thread occupancy (64 → 32 subgroups/Xe-core). Verify with `scripts/xe2_occupancy.py` and prefer `128` GRF mode / `[32x64]` `KERNEL(256)` for narrow decode or sparse MoE (`m <= 8`).
2. **Never skip exactness checks:** Verify full greedy token-ID parity (and `0-ULP` kernel contracts on TensorFold) after porting any X-Forge winner.
3. **Always finish with a serving ABBA receipt:** Microbenchmark or single-rank `--prove` wins must still clear stock → candidate → candidate → stock serving runs with solo + concurrent aggregate + common-overlap throughput, cold vs. warm TTFT, and per-card VRAM.
