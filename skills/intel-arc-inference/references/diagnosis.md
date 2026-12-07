# Locate time on the critical path

## Solve the bandwidth question at the right granularity

For each rank, estimate bytes touched per target or verification step. A lower bound on memory time under the stated traffic model is the largest rank-local `bytes / bandwidth` ratio. Measure each rank's effective bandwidth under simultaneous load if ranks share a bottleneck. Count speculative and shared throughput using measured **committed output tokens across the timed step**. Verification width counts all work performed, including rejected proposals. With shared memory or host fan-out, estimate the shared controller or link separately. Combine simultaneous resource bounds with a maximum and add costs only when a trace shows serialization.

```sh
# Memory-only critical-rank floor (decode)
python3 scripts/rank_roofline.py --rank 3.512 600 --tokens-per-step 1

# Full roofline check (adds Arithmetic Intensity, Ridge Point, compute floor & bound)
python3 scripts/rank_roofline.py --rank 3.512 600 --tokens-per-step 1 \
  --flops-per-step 850 --peak-tflops 180
```

Supply `--tokens-per-step` as committed output tokens divided by synchronized target verification steps over the same interval. Include emitted fallback or bonus tokens once. An aggregate such as 80 accepted out of 96 proposals gives an acceptance fraction of 83.3% — it does not specify tokens per step. Omit the argument in that case and the helper reports only memory time.

When `--flops-per-step` (GFLOPs on the critical rank) and `--peak-tflops` (use the **XMX** ceiling for matrix ops or the lower **XVE vector** ceiling for Softmax/LayerNorm/RoPE) are also provided, `rank_roofline.py` computes the rank's **Arithmetic Intensity** (`FLOP/Byte`), **Ridge Point** (`Peak_TFLOP/s * 1000 / BW_GB/s`), compute floor (`compute_ms_per_step`), combined roofline floor (`max(memory_ms, compute_ms)`), and dominant regime (`memory` vs. `compute`). Below the Ridge Point (typical decode GEMV, Softmax, LayerNorm), focus on **reducing bytes moved** (quantization, fusion, coalescing, eliminating replicated rank work). Above the Ridge Point (wide prefill GEMM, long-context QK/PV), focus on **XMX utilization** (FP16/BF16/INT8 DPAS, tile alignment, SLM reuse, zero spills).

This B70 example gives **5.85 ms** and **170.8 output tok/s** from a selected-weight model on the busiest rank. It omits other weights, cache misses, KV/recurrent state, launch, and communication costs. If weights are cache-resident, estimate actual DRAM traffic or label the streaming assumption. Four copies of a published bandwidth figure do not account for replicated work. [Measured bandwidth and weight inventory](https://github.com/supernovae/TensorFold/tree/de1b2cc83ab48c8c43969224c3acf431cd4bd8c2/docs/receipts/qwen4-b70-tfq/traffic)

## Three-layer Intel GPU performance toolchain

Use three complementary layers so you classify the bottleneck before editing code:

1. **System & hardware monitor (`intel_gpu_top`, `xpu-smi`, `arc_inventory.py`, `lspci -vv`)**: live Render/Compute busy %, clocks, power/thermal limits, and active PCIe link speed/width under load.
2. **Timeline & microarchitectural profiler**: native Level Zero timestamps (non-intrusive event pools — never blocking host syncs), **Intel PTI `unitrace`** (`ComputeBasic` for bytes, ALU2/XMX pipe, occupancy — requires both `libigdmd` and `intel/metrics-library` `libigdml` — plus `EuStallSampling` and optional `--assembly` shader dumps; automated via `x-forge-skill profile` / `x-forge run --analyze-only` when [X-Forge](x-forge.md) is installed), **Intel VTune Profiler** (`gpu-offload` for CPU-GPU submission gaps; `gpu-hotspots` for `EU/XVE Active/Stall/Idle`, `L3 Bandwidth`, `SLM Usage`, `XMX Busy`), `ONEDNN_VERBOSE=1` (correlate VTune kernel names back to oneDNN primitives), and `ocloc -device bmg` compile logs (check for `0` GRF register spills).
3. **End-to-end benchmark & cache hygiene**: engine serving benchmarks (`bench_openai.py`, `bench_concurrent.py`) or OpenVINO `benchmark_app` (`-niter`, `-nireq`, `-nstreams`, reporting Median, Average, and P99). Always separate first-run JIT from steady-state measurements and verify persistent cache env vars (`CL_CONFIG_USE_PERSISTENT_CACHE=1`, `CL_CONFIG_PERSISTENT_CACHE_PATH=...`, `SYCL_CACHE_PERSISTENT=1`).

## Optimization decision tree & common bottleneck patterns

Walk this tree from top to bottom before proposing kernel edits:

```text
Latency / throughput below roofline
 ├─ GPU Busy > 80%? (from intel_gpu_top / xpu-smi / timeline)
 │   ├─ YES (GPU-side) → Check Arithmetic Intensity (rank_roofline.py) & VTune counters
 │   │   ├─ High AI + Active high + L3/DRAM BW below peak → COMPUTE-BOUND
 │   │   │   Action: verify XMX Busy (FP16/BF16/INT8 DPAS, not FP32), align DPAS tiles, cut padding
 │   │   ├─ Low AI + L3/DRAM BW near peak (or memory Stall high) → MEMORY-BOUND
 │   │   │   Action: fuse adjacent ops, pack 64B-coalesced tiles, cut replicated rank bytes, SLM reuse
 │   │   └─ High XVE Idle or high barrier/sync Stall (neither BW nor XMX saturated) → OCCUPANCY / STALL-BOUND
 │   │       Action: run scripts/xe2_occupancy.py; check GRF spills, Large GRF mode, SLM/WG, WG size, grid width
 │   └─ NO (GPU Busy < 50–80%) → Check timeline gaps, CPU %, TP collectives, and power/clocks
 │       ├─ High CPU % or visible inter-kernel gaps → HOST-BOUND
 │       │   Action: remove blocking syncs/readbacks, reuse Level Zero command lists, async dispatch, check GIL
 │       ├─ TP2/TP4 rank skew or exposed collective wait → MULTI-RANK / P2P-BOUND
 │       │   Action: verify all-pairs P2P, time 16–128 KiB reductions, shard duplicated indexers/selectors
 │       └─ Clocks dropping or hitting board/package TDP (especially B390 iGPU) → THROTTLING
 │           Action: inspect power cap, cooling, DVFS/turbo, and CPU+GPU memory/TDP contention
```

## VTune GPU analysis in practice

When Intel VTune Profiler is supported on the installed stack, collect both microarchitectural hotspots and host offload timelines via CLI (and archive `summary` outputs alongside ABBA receipts):

```sh
# 1. Microarchitectural hotspots (XVE Active/Stall/Idle, L3 BW, SLM, XMX Busy)
vtune -collect gpu-hotspots -result-dir vtune_gpu -- ./your_workload
vtune -report summary -r vtune_gpu

# 2. CPU-GPU submission gaps, queue waits, and host synchronization bubbles
vtune -collect gpu-offload -result-dir vtune_offload -- ./your_workload
```

Correlate **Bottom-up by GPU Task** (longest kernels) with the **Timeline** view (host submission bubbles) and `ONEDNN_VERBOSE=1` (for OpenVINO / PyTorch XPU / oneDNN workloads):

| VTune metric | Target / healthy | Problem signal | Diagnostic meaning & first check |
| --- | --- | --- | --- |
| **EU / XVE Active** | > 70–80% on compute kernels | Low despite busy workload | Inspect Stall vs. Idle before editing kernel math. |
| **EU / XVE Stall** | Low | High (> 20–30%) | Threads waiting on global memory, SLM bank conflicts, or `barrier()`. Check L3 BW, coalescing, SLM swizzle, GRF spills. |
| **EU / XVE Idle** | Low | High | Insufficient occupancy or small dispatch grid. Run `scripts/xe2_occupancy.py`; check SLM/WG, Large GRF mode, and grid width. |
| **L3 / Memory Bandwidth** | Near sustained ceiling on decode | ~90–100% with high Active/Stall | **Memory-bound**: fuse ops, eliminate redundant reorders, pack weights, shrink per-rank traffic. |
| **SLM Usage** | Balanced with concurrent work-groups | Near 128 KB/Xe2-core | Caps resident work-groups per Xe2-core; verify occupancy trade-off and 16-bank conflicts. |
| **XMX Busy** | High during large MatMul / prefill | Low on GEMM / `brgemm` | XMX bypassed or underutilized — inspect real tensor dtype (FP32 disables XMX), scale-pointer branch, and DPAS tile alignment. |

## Quick Linux stack & link checks

Run these before blaming a kernel for bad numbers:

```sh
# 1. Hardware & PCIe sysfs inventory (non-invasive, safe while a server runs)
python3 scripts/arc_inventory.py

# 2. Active PCIe speed/width under load (replace <BDF>, e.g. 0000:03:00.0)
lspci -vv -s <BDF> | grep -E 'LnkCap:|LnkSta:'

# 3. Runtime & compiler versions actually on PATH / loaded by the process
command -v ocloc && ocloc --version
dpkg-query -W 'intel-opencl-icd' 'libze-intel-gpu*' 'intel-igc-*' 2>/dev/null || true
```

Also log any Intel runtime environment variables active in the shell (`ZE_AFFINITY_MASK`, `ONEAPI_DEVICE_SELECTOR`, `SYCL_CACHE_PERSISTENT`, `NEOReadDebugKeys`, `EnableDeferBacking`) — silent env differences frequently explain "mysterious" OOMs, device-order swaps, or cold-start regressions across runs.

## Choose the profiler for the running backend

| Observation | Discriminating measurement | Candidate if confirmed |
| --- | --- | --- |
| Long intervals between short kernels | Compare host monotonic submission times, queue waits, GPU timestamps, and request wall time. Use VTune GPU Offload / GPU Compute Hotspots when supported by the installed stack. | Batch dependent submissions, reuse command lists/resources, or eliminate a measured blocking readback. |
| TP4 delivers little more than TP2 | Inspect per-rank tensor shapes, actual bytes, expert ownership, peer direction, message size, and barriers. Time the native collective for observed sizes (e.g. 16–128 KiB) and the slowest rank. | Remove duplicated selectors (e.g. shard sparse indexing) or batch peer transfers while preserving reduction order. Also compare against 4× TP1 at equal total concurrency. |
| Slow narrow expert or projection | Check the actual weight representation, scale-pointer branch, subgroup count (`SIMD16`/`SIMD32`), thread-group limits, SLM, and GRF spills at `R=1` and at real verification widths. Compare hot and model-sized working sets. | Adjust occupancy or K-partitioning while preserving required reduction order. Treat register/SLM costs and tail shapes as measured tradeoffs. |
| Fast speculative microbench, slower chat | Keep prompt IDs and seed fixed. Capture draft, verify, accepted/rejected rows, stream admission waits, and state rollback. | Tune draft depth or peer scheduling for the measured workload. Retest TTFT, aggregate, and overlapping decode. |
| High "busy", low watts | Compare board energy over prefill and decode with GPU timestamps, memory traffic, and clocks. Package-level measurements require a matched CPU load. | Investigate exposed stalls, small-kernel launch gaps, or bandwidth ceilings before touching clock/power settings. |
| Slow load or first request | Time NVMe reads, conversion/repacking, H2D transfers, shader/JIT build, and first prefill separately. Repeat with filesystem warm and serving prefix cache disabled. | Reuse verified AOT/cached binaries or improve placement for the observed stage. |

Backend-specific tracing rules:
- **TensorFold native XPU (Level Zero):** Collect native Level Zero event and queue timestamps first.
- **PyTorch XPU / vLLM XPU / SGLang XPU:** Profile host/device syncs and XCCL/oneCCL only when the trace or source proves they execute; verify whether custom ESIMD/XMX kernels actually dispatched.
- **SYCL (`llama.cpp` SYCL, `b70_engine`):** Inspect selected Level Zero driver, in-order vs. out-of-order queue properties, AOT target (`bmg`), and event dependencies.
- **Vulkan:** Capture Vulkan's own device timestamps; do not compare against Level Zero without matching backend flags.

Remember: the sum of overlapped kernel times across multiple GPUs can exceed elapsed wall time — always report unresolved wall time separately. For sparse/MoE models, distinguish expert parallelism, tensor slicing, replicated KV, and host-mapped embeddings before changing placement.

### Concrete B70 example: why dtype & width checks matter

In the B70 Qwen4 FP8 investigation, all 80 target shared-expert gate/up tensors were **BF16** (not E4M3), with rank-local widths **256** at TP2 and **128** at TP4. The warm stock BF16 one-row kernel measured ~9.8 µs. A separate E4M3 benchmark at width 512 tested a completely different code path. Matching stored dtype, null vs. populated scale pointers, width, and row count is mandatory before benchmarking a candidate kernel. [Probe and raw timings](https://github.com/supernovae/TensorFold/tree/6d35a8792deae80f2a436f982f4577bb8046d9ee/docs/receipts/qwen4-b70-shared-bf16)

## Replay a native TensorFold endpoint

From the root of a pinned TensorFold checkout, set `BASE` to the local HTTP URL and `MODEL` to its served model name. These client commands exercise an already-running server. For an ABBA comparison, run both arms with identical checkpoint, prompts, engine options, and output cap:

```sh
python3 tools/bench_openai.py "$BASE" "$MODEL" --tokens 256 --reps 3 --temperatures 0 --output solo.json
python3 tools/bench_concurrent.py "$BASE" "$MODEL" --tokens 256 --reps 3 --temperatures 0 \
  --levels 1,4 --alone --serial --output shared.json
```

Inspect per-request token hashes, cached lengths, speculative counters, errors, and common overlap. The serial check is valid for a drafter comparison only when the enabled arm accepted proposals and the disabled arm proposed `0`. Repeat with fixed seeds at the desired sampling temperature. To investigate a cache or chunk change, run the project's context client on a cold prefix and then on its retained copy with continuation and output cap fixed. Report `input_tokens / TTFT` as an effective client rate and use engine timestamps for prefill-only rates. Where an engine has no OpenAI-compatible endpoint, apply the same comparisons to its native benchmark API. [TensorFold performance and context receipts](https://github.com/supernovae/intel-arc-inference-lab/blob/main/docs/tensorfold-b70.md)
