---
name: intel-arc-inference
description: Measure, profile, and tune local LLM inference on Intel Arc B390 (Panther Lake Xe3 iGPU) and Intel Arc Pro B60, B65, and B70 (Battlemage Xe2 discrete GPUs). Use whenever working on Xe2/Xe3 or Level Zero / OpenCL / SYCL / ESIMD / XMX DPAS kernels, ocloc builds, IntelLabs/X-Forge orchestration, TensorFold, Tessera, vLLM XPU, SGLang XPU, llama.cpp SYCL, TTFT, decode speed, FP8/TFQ/EXL3/INT4 quantization, speculative decoding (MTP, DFlash2), prefix caching, or TP2/TP4 PCIe P2P scaling.
---

# Intel Arc inference optimization

Start with the user's operating point: solo decode latency, cold TTFT, concurrent aggregate throughput, or fitting a model into a fixed VRAM/RAM budget each have different winners. Pick one primary metric up front and preserve the user's accuracy, context, memory, and concurrency constraints.

## Non-negotiable Intel Arc rules (do not skip)

Do not carry CUDA or NVLink habits onto Intel Arc — read [Xe2 ↔ CUDA mapping](references/xe2-cuda-mapping.md) whenever translating warp, Shared Memory, Tensor Core, or NCCL patterns. Enforce these seven rules before proposing or claiming any optimization:

1. **Inventory the exact board and loaded runtime first.** Run `python3 scripts/arc_inventory.py` from this skill directory. Distinguish `0xe223` (Arc Pro B70, 32 Xe cores / 32 GB), `0xe222` (B65, 20 Xe cores / 32 GB, same 608 GB/s bus), `0xe211` (B60, 20 Xe cores / 24 GB / PCIe ×8), and `0xb080–0xb086` (B390 Xe3 iGPU sharing system DRAM & package power). Record the *actual* loaded compute-runtime, IGC/`ocloc`, engine commit, build flags, and startup backend line.
2. **Model the slowest rank, never `N × spec bandwidth`.** Four B70s are four separate 32 GB PCIe 5.0 ×16 cards — not a unified 128 GB pool and not NVLink. Replicated dense layers, embeddings, host-mapped tables, and duplicated indexers hit every rank. Run `python3 scripts/rank_roofline.py` with the busiest rank's actual touched bytes and a checksummed sustained read probe (> cache size; ~600 GB/s on B70).
3. **Inspect real checkpoint dtypes and scale pointers before touching a kernel.** Quantization labels lie about individual layers. Example proven on B70: in Qwen4 FP8, all 80 shared-expert gate/up matrices are BF16 (TP2 width 256, TP4 width 128), so tuning an E4M3 512-wide kernel never executes on them. Verify stored tensor dtype, null vs. populated scale pointers, and rank-local dimensions on the production branch first.
4. **Never trust idle `lspci` or P2P capability flags alone.** Discrete cards downshift PCIe speed/width at idle, and a positive `zeDeviceCanAccessPeer` flag does not prove serving stays on device P2P. Verify negotiated link width/speed under load; on 4× B70, check all 12 directed pairs for data correctness and time the actual small-message collective (16–128 KiB all-reduce / AllGather).
5. **Separate every timed phase.** Never combine NVMe weight load, `ocloc`/IGC/SYCL shader JIT warmup, uncached cold TTFT (prefix reuse disabled), engine-only prefill, and retained-prefix decode.
6. **No speculative claims without exact parity and concurrency.** Measure plain target first, then target + drafter. Record proposed, accepted, and committed output tokens. Verify full greedy token-ID hashes match plain serial decode (and confirm forced-disabled drafting proposes `0`). Always test multi-stream chat alongside solo: a drafter that boosts solo (+73% on Qwen4 TFQ Ultra) can regress 4-stream chat (−10%) via head projection, rollback, or admission waits. Report both full-window aggregate and common-overlap throughput.
7. **ABBA or it didn't happen.** Change one independent variable at a time. Run stock → candidate → candidate → stock, keeping every sample, output hash, and baseline drift. Preserve negative results, cold-start costs, per-card memory, and regressions.

## Step 1: Establish the baseline

1. **Hardware & stack capture.** Run `python3 scripts/arc_inventory.py` and `python3 scripts/xforge_detect.py`, and read [GPU profiles](references/hardware.md) before choosing a compiler target (`ocloc -device bmg` for Xe2; separate Xe3 target for B390), subgroup width (`SIMD16`/`SIMD32`), bandwidth budget, or kernel-optimization harness. If `xforge_detect.py` reports **IntelLabs/X-Forge** installed, read [X-Forge orchestration](references/x-forge.md) and run `x-forge calibrate` once on the target GPU so real measured bandwidth and matmul ceilings feed both X-Forge and `rank_roofline.py`.
2. **Freeze workload inputs.** Pin prompt token IDs, generation length, temperature/seed, draft depth, request arrival pattern, and prefix-cache state. Put weights, build caches, and logs on the storage requested by the operator. Record actual prompt lengths, cached tokens, and finish reasons.
3. **Measure solo and real concurrency separately.** Run both the engine's native benchmark and a matching served request. For concurrent runs, report total useful tokens over the full elapsed window, per-stream rates, and throughput during the common decode overlap interval. A positive overlap window with complete responses proves the run actually exercised concurrency.
4. **Compute the critical-rank roofline.** Count replicated dense layers + head, active routed expert weights, scales, KV reads, recurrent state (e.g., DeltaNet), and observable transfers per rank. Feed decimal GB/step, sustained GB/s, and committed output tokens/step into `scripts/rank_roofline.py` (add `--flops-per-step` and `--peak-tflops` for XMX vs. XVE compute ceilings and Ridge Point classification). For custom Xe2 kernels, check sub-group/SLM/GRF occupancy with `scripts/xe2_occupancy.py` before editing tiles. See [Roofline and profiling guide](references/diagnosis.md).

## Step 2: Run a controlled experiment

Follow the three-layer toolchain (`intel_gpu_top`/`xpu-smi` → Level Zero timestamps + `unitrace` / VTune `gpu-hotspots`/`gpu-offload` + `ONEDNN_VERBOSE=1` / `ocloc` spill check → engine bench) and walk the bottleneck decision tree in [Roofline and profiling guide](references/diagnosis.md) before editing any kernel or scheduler. Target the single largest **exposed** stage on the critical path. Write down:
- Hypothesized bottleneck and root cause
- Expected ms/step or TTFT savings
- What measurement would disprove the hypothesis

**When X-Forge is installed (`xforge_detect.py` → `"installed": true`):** accelerate hotspot ranking and kernel iteration using [X-Forge orchestration](references/x-forge.md) while keeping all seven Arc rules active:
- **PyTorch / SYCL serving stacks (`vLLM XPU`, `SGLang`, `llama.cpp` SYCL, `OpenVINO`, `native`):** run `x-forge run --analyze-only` with `--calibration` first to rank kernels under `unitrace` (`ComputeBasic`), audit `kernels.yaml` dtypes/shapes against Rule 3, then run `x-forge optimize` (plus `--fuse` and `--prove --prove-repeat 5`).
- **Native Level Zero / OpenCL C engines (`TensorFold`, `Tessera`):** drive X-Forge through `--dsl opencl --kernel-repo <repo>` with `--external-validate` (`ocloc -device bmg` 0-warning/0-spill gate) and `--external-benchmark` (real contract + `0-ULP` parity + interleaved timing via `DONE` stdout contract), or use standalone `x-forge-skill profile` / `trial` / `benchmark` (or `x-forge-mcp` over SSH). Always override X-Forge's large-GEMM defaults (`GRF_MODE=256`, `DEFAULT_NUM_WARPS=32`) when `scripts/xe2_occupancy.py` shows narrow decode or sparse MoE (`m <= 8`) benefits from `128` GRF mode.

Change one independent variable. Run **stock / candidate / candidate / stock** (ABBA), and restart the server fresh whenever a change touches startup, JIT/AOT binaries, cache format, or buffer layout. Rerun close results.

- **Long TTFT:** Separate prompt ingestion from GPU prefill. Sweep legal chunk sizes (`256`–`4096` rows depending on model/memory). Inspect XMX DPAS matmul tiling, sparse-index duplication across ranks (QSA), DeltaNet grid width, and short/partial/long chunk tails.
- **Slow decode or flat TP scaling:** Check actual weight dtype, scale-pointer branch, subgroup occupancy (`scripts/xe2_occupancy.py`), SLM usage & 16-bank conflicts, GRF mode/spills (`ocloc -device bmg`), rank-local widths at `R=1` and real verify widths, routed-expert ownership, and P2P collective latency vs. host fallback. Compare 1× TP4 group against 4× TP1 independent workers at equal total concurrency when the model fits on one card.
- **Speculative decoding (MTP / DFlash2):** Profile draft, verify, rollback, and stream admission separately. Exercise both accept and reject paths. If a context length shows a sharp throughput cliff (e.g., 8K), vary prompt ending and prompt length independently to separate acceptance collapse from kernel/cache slowdown.
- **Quantization (FP8 / TFQ / EXL3 / INT4):** For exactness claims, preserve calibrated scales, rounding, and reduction order; verify against an independent same-pack reference plus a planted-error check, and size scratch buffers for actual active experts. Report any changed arithmetic path as a separate quality comparison.

## Step 3: Verify and emit a compact receipt

Re-run the winning build at the claimed context lengths and concurrency levels with both cold and retained prefixes. Verify full token-ID hashes against same-configuration serial output (and fixed-seed sampling where promised). Follow the target project's GPU lock and contribution workflow.

Every optimization report must include:
- Exact hardware (PCI IDs, card count, negotiated PCIe link under load, power cap) and software stack (kernel, `xe` driver, compute-runtime/IGC/`ocloc`, engine SHA + build flags, model + drafter revisions)
- Critical-rank traffic model + `rank_roofline.py` floor vs. observed ms/step
- ABBA raw numbers (all four arms), solo + concurrent aggregate + common overlap, and cold vs. warm TTFT
- Token-ID parity result, speculative accept/propose counts (with disabled control = `0`), peak host RAM and per-card VRAM, and any regressions or negative results

This Intel-specific workflow adapts the experiment method of [Sybil Solutions’ inference optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill/tree/fda968e7fc1996aa23c67139c755fe541c9d4be0). [Upstream MIT notice](LICENSE.sybil)
