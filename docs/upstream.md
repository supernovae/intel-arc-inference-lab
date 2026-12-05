# Upstream support, patches and related work

[Back to the lab](../README.md)

These are the patches and test runs behind the lab. If you’re working on the same code, jump into the linked thread so we can compare notes.

## What’s upstream for Qwen4 on B70?

| Work | Where it stands on December 5, 2026 |
| --- | --- |
| FP8 target, Engram and shared serving | The [geometry checks](https://github.com/ashhart/TensorFold/pull/6372), [FP8 target](https://github.com/ashhart/TensorFold/pull/6424), [shared decode and prefix reuse](https://github.com/ashhart/TensorFold/pull/6426), and [DFlash2 checkpoint reader](https://github.com/ashhart/TensorFold/pull/6423) have merged into TensorFold. |
| FP8 + DFlash2 runtime | My fork holds the [causal drafter and verifier](https://github.com/supernovae/TensorFold/pull/1), [peer drafting](https://github.com/supernovae/TensorFold/pull/2), [wider verification](https://github.com/supernovae/TensorFold/pull/3) and [long-prefill changes](https://github.com/supernovae/TensorFold/pull/4). TensorFold cleared a source-only submission with a user-supplied local drafter. The runtime still needs its device checks on the submitted head. [Upstream decision](https://github.com/ashhart/TensorFold/issues/6376#issuecomment-7440820748) |
| FP8 prefill | The [sparse-index tests](https://github.com/ashhart/TensorFold/pull/6425) have merged. The [sharded indexer](https://github.com/ashhart/TensorFold/pull/6432) and [DeltaNet kernels](https://github.com/ashhart/TensorFold/pull/6433) are upstream drafts. Their benchmark needs logprobs on the base revision. The [logprobs adapter](https://github.com/ashhart/TensorFold/pull/6543) is an upstream draft under [#6434](https://github.com/ashhart/TensorFold/issues/6434). |
| Five native TFQ packs | The original [five-pack fork](https://github.com/supernovae/TensorFold/pull/5) is now five upstream submissions. [Ultra](https://github.com/ashhart/TensorFold/pull/6454) has passed the checkpoint metadata review and is waiting on maintainer integration. Our B70 runs cover the device tests, and the [published config, headers and sidecar digests](https://github.com/ashhart/TensorFold/pull/6454#issuecomment-7440641286) are on the PR. [Maintainer response](https://github.com/ashhart/TensorFold/pull/6454#issuecomment-7441644353) · [Pro](https://github.com/ashhart/TensorFold/pull/6464), [Balanced](https://github.com/ashhart/TensorFold/pull/6470), [Compact](https://github.com/ashhart/TensorFold/pull/6476) and [Micro](https://github.com/ashhart/TensorFold/pull/6479) are drafts behind it. |
| Faster TFQ kernels | Both fork patches build on the Ultra PR. The upstream issues have the paired timings for [dense prefill](https://github.com/ashhart/TensorFold/issues/6466) and [packed expert decode](https://github.com/ashhart/TensorFold/issues/6472). [Prefill patch](https://github.com/supernovae/TensorFold/pull/7) · [Decode patch](https://github.com/supernovae/TensorFold/pull/8) |
| TFQ’s embedded drafter | Solo code and chat sped up, but four-way chat slowed down. The MTP change is a [fork draft](https://github.com/supernovae/TensorFold/pull/9) with the measurements in [#6488](https://github.com/ashhart/TensorFold/issues/6488). |

For a look at what would actually go into the first DFlash2 runtime PR, the [17-file diff against TensorFold main](https://github.com/supernovae/TensorFold/compare/52ef0367cda4d2c7b16bd12e077b0a9cfd557711...f305b35e886bab0b26b3fad98ddbab4e77ac1223) contains just the Zig and OpenCL changes. The 324.2 tok/s four-request run also used the peer drafting and wider verification patches linked above.

We also tried adapting draft depth to acceptance. At 8K it helped four requests on a low-acceptance prompt by 22.5%, but cost 9.9% on a high-acceptance solo run. That tradeoff is why it’s still an experiment. [Adaptive-depth results](https://github.com/ashhart/TensorFold/issues/6387)

## Earlier TensorFold work

- Qwen3.8-27B runs on one, two and four B70s. Its sharding and DFlash2 changes landed with the Flash Next merge, which also brought host-RAM PLE and embedded MTP. [B70 bring-up and timings](https://github.com/ashhart/TensorFold/issues/3583) · [27B implementation](https://github.com/ashhart/TensorFold/pull/3586) · [Flash Next merge](https://github.com/ashhart/TensorFold/pull/3587)
- The Xe2 follow-up added tile kernels, chunk scheduling and confidence-based MTP. There’s a separate set of results for long-context draft attention on the 27B. [Xe2 kernels](https://github.com/ashhart/TensorFold/pull/3603) · [Long-context tests](https://github.com/ashhart/TensorFold/issues/4005)
- The Level Zero peer collectives include fixed rank-order accumulation checks. A later TP4 AllGather change raised collective bus bandwidth by 38% in its microbenchmark. [Peer reductions](https://github.com/ashhart/TensorFold/pull/3585) · [AllGather timings](https://github.com/ashhart/TensorFold/pull/5686) · [Standalone XPU build fix](https://github.com/ashhart/TensorFold/pull/5685)

## Tessera

[Tracking issue #1409](https://github.com/kindlingai/tessera/issues/1409) ties runtime wiring, native Xe2 lowering, and peer collectives together. The table links the changes that landed in Tessera.

| Contribution by supernovae | Upstream evidence |
| --- | --- |
| Intel Level Zero runtime integration | [Merged #1411](https://github.com/kindlingai/tessera/pull/1411) |
| Intel dense decoder prefill lowering | [Merged #1412](https://github.com/kindlingai/tessera/pull/1412) |
| int4_g32 model-weight repacking | [Merged #1418](https://github.com/kindlingai/tessera/pull/1418) |
| Level Zero timestamps, graph replay, IPC and OpenCL code generation | [Merged #1622](https://github.com/kindlingai/tessera/pull/1622) |
| Xe2 XMX DPAS matmul, SIMD16 GEMV, DeltaNet, Conv1d and attention kernels | [Merged #1623](https://github.com/kindlingai/tessera/pull/1623) |
| Level Zero IPC-backed OpenCL peer collectives | [Merged #1624](https://github.com/kindlingai/tessera/pull/1624) |

## vLLM and Kybern Model Lab

The vLLM work is in progress. If you’ve got an Arc model serving, share the engine commit and prompt so we can compare runs. [Intel LLM Scaler (`intel/llm-scaler-vllm`)](https://github.com/intel/llm-scaler) · [vLLM XPU kernels](https://github.com/vllm-project/vllm-xpu-kernels) · [Intel XPU setup in vLLM](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/#intel-xpu) · [Lab issues](https://github.com/supernovae/intel-arc-inference-lab/issues)

In Kybern Model Lab, variable-length prompts could crash grouped-query attention on XPU. The fix routes inference through PyTorch’s scaled dot-product attention. [Merged Kybern patch and regression test](https://github.com/supernovae/model-lab/pull/820)

## More people running Arc

For the curated homepage directory, see the [Intel Arc B70 Inference Hub](../README.md#intel-arc-b70-inference-hub). Highlights across the community and Intel's driver stack:

- **Native / standalone Arc engines:**
  - [SergiioB/xe-serve](https://github.com/SergiioB/xe-serve): standalone C++20 / Intel Level Zero LLM inference engine and OpenAI HTTP/SSE server for Xe2 (B50/B60/B65/B70).
  - [urakozz/intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server): custom Level Zero / OpenCL B70 server covering Qwen4, Flash Next, Qwen3.8-27B and Inkling 2 Mini.
  - [steveseguin/b70-optimization-lab](https://github.com/steveseguin/b70-optimization-lab): zero-oneAPI native Xe2 SYCL/ESIMD/XMX runtime (`b70_engine`), `b70` CLI and multi-B70 scoreboard.
  - [Niluthon/Xenithium](https://github.com/Niluthon/Xenithium): local LLM engine and OpenAI-compatible server for single and multi-GPU B60/B65/B70.
  - [marfrit/arcint](https://github.com/marfrit/arcint): B60/B70 server combining llama.cpp with custom OpenCL kernels, VRAM+RAM MoE expert caching, MTP and multimodal pipelines.
- **vLLM, SGLang, EXL3 & llama.cpp on XPU:**
  - [intel/llm-scaler](https://github.com/intel/llm-scaler) and [vllm-project/vllm-xpu-kernels](https://github.com/vllm-project/vllm-xpu-kernels): Intel's official B60/B70 vLLM/XPU containers and upstream SYCL/ESIMD kernel repo.
  - [sybil-solutions/exl3xpu](https://github.com/sybil-solutions/exl3xpu): bit-exact ESIMD EXL3 (ExLlamaV3 trellis) kernels as a vLLM XPU plugin for Battlemage.
  - [Independent SGLang Flash Next work on four B70s](https://github.com/wu1ff/B70-LLM-Controller/blob/main/model-packs/Qwen3.8-Flash-Next-SGLang/EVIDENCE.md) and [wu1ff/B70-LLM-Controller](https://github.com/wu1ff/B70-LLM-Controller): `b70ctl` TUI plus W4A16 + DFlash2 patches, model packs and run receipts.
  - [SGLang Intel XPU roadmap](https://github.com/sgl-project/sglang/issues/44674): tracks initial Crescent Island enablement and separates operator-level measurements from end-to-end serving performance.
  - [snailium/llama.cpp-sycl-intel-b70](https://github.com/snailium/llama.cpp-sycl-intel-b70): B70-specific AOT SYCL Docker builds of `llama.cpp` with Flash Attention, MTP and reorder kernels enabled.
- **Cookbooks, benchmarks, toolboxes & ops:**
  - [SergiioB's Intel Arc Pro B70 Inference Cookbook](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook): pinned recipes for B60/B65/B70 (vLLM, EXL3 262K, TensorFold) with a machine-checked parity catalog.
  - [PMZFX/intel-arc-pro-b70-benchmarks](https://github.com/PMZFX/intel-arc-pro-b70-benchmarks): B70 LLM, video generation and dual-GPU scaling benchmarks.
  - [kyuz0/intel-b70-ai-toolboxes](https://github.com/kyuz0/intel-b70-ai-toolboxes): pre-built Toolbx containers for llama.cpp SYCL and vLLM XPU plus a live benchmark dashboard.
  - [MikeCaldera/intel-arc-pro-b70-qwen38-vllm](https://github.com/MikeCaldera/intel-arc-pro-b70-qwen38-vllm): reproducible Qwen3.8-27B GPTQ INT4 + MTP4 setup on B70 using vLLM XPU.
  - [Hal9000AIML/arc-pro-b70-inference-setup-ubuntu-server](https://github.com/Hal9000AIML/arc-pro-b70-inference-setup-ubuntu-server): automated Ubuntu Server multi-B70 vLLM tensor-parallel setup.
  - [exzile/intel-arc-pro-fan-control](https://github.com/exzile/intel-arc-pro-fan-control): custom fan curves and power/clock tuning for Arc Pro B60/B70 on Linux.
- **Core drivers, conformance & official skills:**
  - [Intel Compute Runtime](https://github.com/intel/compute-runtime), [Level Zero conformance tests](https://github.com/oneapi-src/level-zero-tests) and [intel/gpu-ai-skills](https://github.com/intel/gpu-ai-skills): go here for driver/runtime changes, conformance testing, and Intel's official PyTorch/vLLM-XPU/SGLang-XPU skills.

When reporting a possible upstream defect, capture a minimal public reproducer and a known-good baseline. Separate a runtime failure from a model-format or engine regression, link a device-level test if it fails outside the engine, and record whether the same workload works on one rank. Remove private machine names, credentials, prompts and filesystem paths before attaching logs.
