# Intel Arc Pro Inference Lab

[![Benchmark checks](https://github.com/supernovae/intel-arc-inference-lab/actions/workflows/receipts.yml/badge.svg)](https://github.com/supernovae/intel-arc-inference-lab/actions/workflows/receipts.yml)
[![Hardware: 4× Arc Pro B70](https://img.shields.io/badge/hardware-4%C3%97%20Arc%20Pro%20B70%20(128%20GB)-0068B5)](docs/quickstart.md)
[![Byron Miller on X](https://img.shields.io/badge/%40byron__miller-111111?logo=x&logoColor=white)](https://x.com/byron_miller)

Real Linux LLM benchmarks, upstream Xe2 kernel & multi-GPU patches, and a living directory for **Intel Arc Pro B70** (plus B60, B65, and B390) inference.

Built and maintained by [Byron Miller (@supernovae)](https://github.com/supernovae) on a 4× 32 GB Arc Pro B70 PCIe Linux rig. Every number here links back to its exact commit, command, parity check, and raw receipt — including the regressions and the runs that didn't pan out.

[Qwen4-35B-A3B](#qwen4-35b-a3b-on-4-b70s) · [Upstream Contributions](#what-weve-shipped--upstream-status) · [Arc Optimization Skill](#intel-arc-inference-optimization-skill) · [B70 Ecosystem Hub](#intel-arc-b70-inference-hub) · [Quickstart](docs/quickstart.md) · [Benchmarks](docs/benchmarks.md)

---

## Qwen4-35B-A3B on 4× B70s

Qwen4 just dropped, so it's the main thing on the bench right now. On four 32 GB B70s (`TP=4`) running my TensorFold fork with FP8 weights, a BF16 DFlash2 drafter, peer drafting across requests, and a retained 16,384-token prompt:

| Workload (4× Arc Pro B70, `TP=4`) | Plain decode | With drafting | Notes |
| --- | ---: | ---: | --- |
| **FP8 + DFlash2**, 1 request (16K cached prompt) | 74.2 tok/s | **227.1 tok/s** | ~98% draft acceptance, 30/30 exact greedy parity |
| **FP8 + DFlash2**, 4 requests (full decode window) | — | **324.2 tok/s** | Combined output across 4 concurrent streams |
| **FP8 + DFlash2**, 4 requests (all-4 overlap window) | — | **334.4 tok/s** | Common interval while all 4 streams decode |
| **FP8 cold prefill**, 65,152 tokens (`QSA` sharded) | 22.30 s TTFT | **20.25 s TTFT** | 3,218 input tok/s effective client TTFT |
| **Native TFQ Ultra** + embedded MTP, 1 req (code) | 32.3 tok/s | **55.9 tok/s** | 165/165 fixture parity across all 5 TFQ packs |
| **Native TFQ Ultra** + embedded MTP, 4 req (chat) | 80.3 tok/s | 72.4 tok/s | Known regression — actively profiling next |

- **Proof & raw timings:** [16K FP8+DFlash2 receipt](https://github.com/supernovae/TensorFold/tree/728175a3ababc0e08c69ebfbc5dcf4dd6b4c14f6/docs/receipts/qwen4-b70-prefill) · [Full Qwen4 TP1/TP2/TP4 & TFQ breakdown](docs/tensorfold-b70.md)
- **Where the code lives:** TensorFold `main` already merged the FP8 target, Engram, and shared decode ([PR #6424](https://github.com/ashhart/TensorFold/pull/6424), [PR #6426](https://github.com/ashhart/TensorFold/pull/6426)). The DFlash2 runtime runs on my fork ([PR #1](https://github.com/supernovae/TensorFold/pull/1)). TensorFold cleared it for a source-only PR with a local drafter supplied by the user. [Upstream decision](https://github.com/ashhart/TensorFold/issues/6376#issuecomment-7440820748)
- **Porting Qwen4 or DFlash2 to another Intel engine?** Tell me which engine and cards you're on — happy to test patches on the 4× B70 rig. [Ping me on X](https://x.com/byron_miller) or [open an issue](https://github.com/supernovae/intel-arc-inference-lab/issues/new).

---

## What we've shipped & upstream status

We submit our Level Zero, Xe2 kernel, and multi-GPU work upstream instead of keeping private forks. Here's where everything stands across engines:

| Engine / Repo | Track | Headline result / scope | Status | Links |
| --- | --- | --- | --- | --- |
| **TensorFold** | Qwen4 FP8 target, Engram & shared decode | Native W8A16 reader (`TP2`/`TP4`), prefix reuse, 45/45 TP2=TP4 exact logits | **Merged** | [#6372](https://github.com/ashhart/TensorFold/pull/6372) · [#6423](https://github.com/ashhart/TensorFold/pull/6423) · [#6424](https://github.com/ashhart/TensorFold/pull/6424) · [#6426](https://github.com/ashhart/TensorFold/pull/6426) |
| **TensorFold** | Qwen4 FP8 + external DFlash2 | 227.1 solo / 324.2 four-req tok/s @ 16K; peer drafting & wider verify | **Fork / Source review cleared** | [Fork #1–#4](https://github.com/supernovae/TensorFold/pull/1) · [Discussion](https://github.com/ashhart/TensorFold/issues/6376#issuecomment-7439570858) |
| **TensorFold** | Qwen4 FP8 long prefill (QSA + GDN) | Sharded sparse indexer + wider GDN grid: 65K TTFT 22.30 s → 20.25 s | **In review / Drafts** | [#6425](https://github.com/ashhart/TensorFold/pull/6425) · [#6432](https://github.com/ashhart/TensorFold/pull/6432) · [#6433](https://github.com/ashhart/TensorFold/pull/6433) · [#6434](https://github.com/ashhart/TensorFold/issues/6434) |
| **TensorFold** | Qwen4 native TFQ (all 5 packs) | Ultra/Pro/Balanced/Compact/Micro on TP1/2/4; 165/165 exact parity | **In review (Ultra)** | [#6454](https://github.com/ashhart/TensorFold/pull/6454) · [All 5 PRs](docs/upstream.md#whats-upstream-for-qwen4-on-b70) |
| **TensorFold** | Qwen4 TFQ faster kernels & native MTP | Paired prefill & expert decode speedups; MTP solo 32.3 → 55.9 tok/s | **Fork WIP** | [Prefill #7](https://github.com/supernovae/TensorFold/pull/7) · [Decode #8](https://github.com/supernovae/TensorFold/pull/8) · [MTP #9](https://github.com/supernovae/TensorFold/pull/9) |
| **TensorFold** | Qwen3.8-27B, Flash Next & P2P AllGather | 34.0 → 56.3 → 76.0 tok/s (TP1/2/4); Flash Next 256K; +38% AllGather busbw | **Merged** | [#3585](https://github.com/ashhart/TensorFold/pull/3585) · [#3587](https://github.com/ashhart/TensorFold/pull/3587) · [#3603](https://github.com/ashhart/TensorFold/pull/3603) · [#5686](https://github.com/ashhart/TensorFold/pull/5686) |
| **Tessera** | Intel Level Zero runtime & native Xe2 kernels | XMX DPAS, SIMD16 GEMV, DeltaNet, attention; Qwen3.6-27B `int4_g32` **55.03 tok/s** @ 4K TP4 | **Merged** | [#1411](https://github.com/kindlingai/tessera/pull/1411) · [#1412](https://github.com/kindlingai/tessera/pull/1412) · [#1418](https://github.com/kindlingai/tessera/pull/1418) · [#1622](https://github.com/kindlingai/tessera/pull/1622) · [#1623](https://github.com/kindlingai/tessera/pull/1623) |
| **Tessera** | Level Zero IPC peer collectives | 4-rank BF16 Butterfly all-reduce: **35.02 µs/sum** (25,000-sum P2P soak) | **Merged** | [#1624](https://github.com/kindlingai/tessera/pull/1624) · [Tracker #1409](https://github.com/kindlingai/tessera/issues/1409) |
| **Kybern Model Lab** | PyTorch XPU variable-length GQA fix | Fixed XPU attention crash on variable-length prompts via SDPA path | **Merged** | [model-lab #820](https://github.com/supernovae/model-lab/pull/820) |
| **vLLM (XPU)** | Multi-B70 serving & parity comparisons | Comparing B70 configs against native Level Zero engines | **In progress** | [vLLM XPU setup](docs/quickstart.md#trying-vllm) · [Share a run](https://github.com/supernovae/intel-arc-inference-lab/issues/new?template=measurement.yml) |

Full patch notes, open review gates, and reproducer commands live in [docs/upstream.md](docs/upstream.md) and [docs/benchmarks.md](docs/benchmarks.md). Machine-readable receipts are in [benchmarks/](benchmarks/) (`python3 tools/receipt.py csv`).

---

## Intel Arc Inference Optimization Skill

> **Using an AI coding agent to profile or tune Intel Arc inference?** Point it at [`skills/intel-arc-inference/`](skills/intel-arc-inference/SKILL.md) (or invoke `$intel-arc-inference`).

Most agents bring NVIDIA CUDA habits to Intel GPUs — assuming NVLink scaling, trusting quant labels instead of real checkpoint dtypes, or mixing shader JIT warmup into TTFT. This skill encodes the exact workflow and hardware pitfalls we learned the hard way on **Arc B390 (Xe3 iGPU)** and **Arc Pro B60 / B65 / B70 (Xe2 Battlemage)**:

- **Hardware & PCIe inventory script** (`scripts/arc_inventory.py`): reads Linux PCI sysfs (`0xb080–0xb086`, `0xe211`, `0xe222`, `0xe223`), render nodes, driver binding, NUMA node, and link width/speed without disturbing a running server.
- **Critical-rank & compute roofline calculator** (`scripts/rank_roofline.py`): computes real memory-time floors from the slowest rank's actual touched bytes and sustained bandwidth — plus optional Arithmetic Intensity, Ridge Point, and XMX/XVE compute-bound classification — not `4 × 608 GB/s` fantasy math.
- **Xe2 occupancy estimator & CUDA translation guide** (`scripts/xe2_occupancy.py`, `references/xe2-cuda-mapping.md`): models verified Xe2-core geometry (8 SIMD16 XVEs, 64 sub-groups/core, 128/256 GRF modes, 128 KB SLM) and maps CUDA warps, Shared Memory, Tensor Cores, PTX, and NCCL to where each feature belongs on Intel Arc.
- **Bottleneck decision tree, VTune playbook & ABBA discipline**: walks GPU-busy, Arithmetic Intensity, and VTune `XVE Active/Stall/Idle` / `L3 BW` / `XMX Busy` counters; forces tensor-dtype/scale-pointer verification before kernel edits, all-12-pair P2P verification on 4× B70, strict stock/candidate/candidate/stock runs, exact greedy token-ID parity, and both full-window + common-overlap concurrency reporting.

- **X-Forge auto-detection & orchestration** (`scripts/xforge_detect.py`, `references/x-forge.md`): detects [IntelLabs/X-Forge](https://github.com/IntelLabs/X-Forge), `unitrace` (`ComputeBasic` / `EuStallSampling`), `vtune`, `ocloc`, and agent CLIs; when X-Forge is installed, orchestrates `x-forge calibrate`, `x-forge run --analyze-only`, and `--external-validate` / `--external-benchmark` host bridges for native Level Zero / OpenCL C engines like TensorFold while keeping all Arc exactness and ABBA gates intact.

Read the full skill: [SKILL.md](skills/intel-arc-inference/SKILL.md) · [Hardware profiles](skills/intel-arc-inference/references/hardware.md) · [Xe2 ↔ CUDA mapping](skills/intel-arc-inference/references/xe2-cuda-mapping.md) · [Profiling & diagnosis](skills/intel-arc-inference/references/diagnosis.md) · [X-Forge orchestration](skills/intel-arc-inference/references/x-forge.md) · [X-Forge inference guide](docs/x-forge.md) · [Xe2 architecture review](docs/xe2-architecture-review.md)

---

## Intel Arc B70 Inference Hub

Bookmark this section if you run LLMs on **Arc Pro B70 / B65 / B60**. The Intel GPU inference community is moving fast — here are the active open-source engines, stacks, cookbooks, and tools worth tracking. *(Missing a project? Open a PR or issue and we'll add it.)*

### Native & custom Arc / Level Zero engines

| Project | What it is |
| --- | --- |
| [**TensorFold**](https://github.com/ashhart/TensorFold) | Zig + native Level Zero XPU engine; Qwen4 FP8/TFQ, Qwen3.8, DFlash2/MTP, direct P2P collectives |
| [**Tessera**](https://github.com/kindlingai/tessera) | Rust multi-platform engine with native Xe2 XMX DPAS / OpenCL kernels and Level Zero IPC collectives |
| [**SergiioB/xe-serve**](https://github.com/SergiioB/xe-serve) | Standalone C++20 / Intel Level Zero LLM inference engine & OpenAI HTTP/SSE server for Xe2 (B50/B60/B65/B70) |
| [**urakozz/intel-arc-inference-server**](https://github.com/urakozz/intel-arc-inference-server) | Custom Level Zero / OpenCL B70 inference server targeting Qwen4, Flash Next, Qwen3.8-27B, and Inkling 2 Mini |
| [**steveseguin/b70-optimization-lab**](https://github.com/steveseguin/b70-optimization-lab) | Zero-oneAPI native Xe2 SYCL/ESIMD/XMX runtime (`b70_engine`), CLI, and multi-B70 scoreboard |
| [**Niluthon/Xenithium**](https://github.com/Niluthon/Xenithium) | Local LLM engine and OpenAI-compatible server for single and multi-GPU Arc Pro B60/B65/B70 |
| [**marfrit/arcint**](https://github.com/marfrit/arcint) | Arc B60/B70 server on llama.cpp + custom OpenCL kernels, VRAM/RAM MoE expert cache, MTP, and multimodal |

### vLLM, SGLang, llama.cpp & EXL3 on Intel XPU

| Project | What it is |
| --- | --- |
| [**intel/llm-scaler**](https://github.com/intel/llm-scaler) | Intel's official Arc Pro B60/B70 GenAI stack (`intel/llm-scaler-vllm` & `omni`) with tuned vLLM XPU containers |
| [**vllm-project/vllm-xpu-kernels**](https://github.com/vllm-project/vllm-xpu-kernels) | Upstream vLLM SYCL / ESIMD / XMX kernels for Intel GPUs ([vLLM Intel XPU install docs](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/#intel-xpu)) |
| [**sybil-solutions/exl3xpu**](https://github.com/sybil-solutions/exl3xpu) | Bit-exact ESIMD EXL3 (ExLlamaV3 trellis) kernels packaged as a vLLM XPU plugin for Battlemage |
| [**sgl-project/sglang**](https://github.com/sgl-project/sglang) | SGLang serving framework — see the [Intel XPU roadmap (#44674)](https://github.com/sgl-project/sglang/issues/44674) and [wu1ff's SGLang B70 evidence](https://github.com/wu1ff/B70-LLM-Controller/blob/main/model-packs/Qwen3.8-Flash-Next-SGLang/EVIDENCE.md) |
| [**ggml-org/llama.cpp**](https://github.com/ggml-org/llama.cpp) | GGUF inference with SYCL & Vulkan backends; see [**snailium/llama.cpp-sycl-intel-b70**](https://github.com/snailium/llama.cpp-sycl-intel-b70) for B70 AOT SYCL Docker builds |

### Cookbooks, benchmarks, toolboxes & ops

| Project | What it is |
| --- | --- |
| [**SergiioB/intel-arc-pro-b70-inference-cookbook**](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook) | Pinned B60/B65/B70 recipes, EXL3 262K runs, and a machine-checked catalog flagging lossless vs. lossy drafters |
| [**PMZFX/intel-arc-pro-b70-benchmarks**](https://github.com/PMZFX/intel-arc-pro-b70-benchmarks) | Community B70 benchmark tracker covering LLM inference, video generation, and dual-GPU scaling |
| [**kyuz0/intel-b70-ai-toolboxes**](https://github.com/kyuz0/intel-b70-ai-toolboxes) | Pre-built Toolbx containers for llama.cpp & vLLM on B70, plus an interactive benchmark dashboard |
| [**wu1ff/B70-LLM-Controller**](https://github.com/wu1ff/B70-LLM-Controller) | `b70ctl` TUI to install and serve qualified vLLM/SGLang model packs on Arc Pro B70 |
| [**MikeCaldera/intel-arc-pro-b70-qwen38-vllm**](https://github.com/MikeCaldera/intel-arc-pro-b70-qwen38-vllm) | Reproducible Qwen3.8-27B GPTQ INT4 + MTP4 setup on B70 using vLLM XPU |
| [**Hal9000AIML/arc-pro-b70-inference-setup-ubuntu-server**](https://github.com/Hal9000AIML/arc-pro-b70-inference-setup-ubuntu-server) | Automated Ubuntu Server setup scripts for multi-B70 vLLM tensor parallelism |
| [**exzile/intel-arc-pro-fan-control**](https://github.com/exzile/intel-arc-pro-fan-control) | Linux fan curve, power limit, and clock control utility for Arc Pro B60/B70 |
| [**IntelLabs/X-Forge**](https://github.com/IntelLabs/X-Forge) | Intel Labs' agentic inference optimization harness (`unitrace`/VTune profiling, roofline calibration, gated Triton/SYCL/OpenCL kernel trials, MCP server & `--external-benchmark` bridge) — [our B70/TensorFold guide](docs/x-forge.md) |
| [**riceharvest/b70-sram-superopt**](https://github.com/riceharvest/b70-sram-superopt) | Agent-ready B70/Xe2 kernel superopt harness: 4-target AOT ISA oracle, `<20s` scratch `.so` builder, paired ABAB runner, and L2-resident SRAM surrogate |
| [**riceharvest/b70-cookbook**](https://github.com/riceharvest/b70-cookbook) | Single-B70 vLLM XPU recipes & ABBA receipts for Inkling-2-Mini (NVFP4/MXFP8, DSpark K=7, 128K/256K), Qwen3.8-27B, and Qwen3.6-35B-A3B |

### Core drivers, conformance & sister labs

- **Drivers, runtime & learning:** [intel/compute-runtime](https://github.com/intel/compute-runtime) (Level Zero & OpenCL driver) · [oneapi-src/level-zero-tests](https://github.com/oneapi-src/level-zero-tests) · [intel/gpu-ai-skills](https://github.com/intel/gpu-ai-skills) (official Intel skills for PyTorch, vLLM-XPU & SGLang-XPU) · [jonathanding/llm-learning](https://github.com/jonathanding/llm-learning) ([Intel iGPU / Xe2 inference learning path](https://jonathanding.github.io/llm-learning/en/paths/intel-igpu-inference/))
- **Training & models on Arc:** [Intel Arc Training Lab](https://github.com/supernovae/intel-arc-training-lab) · [Kybern Model Lab](https://github.com/supernovae/model-lab) · [Kybern Workshop](https://github.com/supernovae/kybern-workshop)

---

## Inside this repo

| Path | What's there |
| --- | --- |
| [`docs/xe2-architecture-review.md`](docs/xe2-architecture-review.md) | Fact-checked Xe2/Xe3 architecture review, quantified Xe2 ↔ CUDA mapping, Roofline & VTune playbook, and bottleneck decision tree |
| [`docs/x-forge.md`](docs/x-forge.md) | How to install, calibrate, and orchestrate [IntelLabs/X-Forge](https://github.com/IntelLabs/X-Forge) for vLLM/SYCL stacks and native TensorFold OpenCL C kernels |
| [`docs/tensorfold-b70.md`](docs/tensorfold-b70.md) | Deep dive on Qwen4 FP8, cold prefill, all 5 native TFQ packs, native MTP, and open optimization targets |
| [`docs/upstream.md`](docs/upstream.md) | Full PR-by-PR upstream tracker for TensorFold, Tessera, vLLM, and Kybern, plus defect-reporting norms |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Benchmark catalog, reproduction protocol, and the standalone Level Zero P2P collective probe |
| [`docs/quickstart.md`](docs/quickstart.md) | First-run Linux bring-up checklist for one or more B70s (inventory, TensorFold, Tessera, vLLM, troubleshooting) |
| [`benchmarks/`](benchmarks/) | Schema-checked JSON receipts — run `python3 tools/receipt.py csv` to export everything to CSV |
| [`skills/intel-arc-inference/`](skills/intel-arc-inference/SKILL.md) | Agent skill + PCI sysfs inventory and critical-rank roofline helpers |

## Bring your Arc

One card is plenty to help. A second PCIe topology, a single B60/B65 concurrency sweep, or a slower run with a known-good comparison tells us things a single 4× B70 machine never can.

- [Share a measurement or reproduction](https://github.com/supernovae/intel-arc-inference-lab/issues/new?template=measurement.yml)
- [How to contribute a receipt or link](CONTRIBUTING.md)
- [Engine ports & hardware collaboration](COLLABORATION.md) (also looking for a test window on Intel D270!)
