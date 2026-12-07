# TensorFold on Intel Arc Pro B70

I ran these tests on four 32 GB B70s connected over PCIe, with the checkpoints on NVMe. TensorFold’s native XPU server uses Zig and Level Zero on Linux. TP2 and TP4 mean that two or four GPUs share one model. The upstream status below is from December 5, 2026. [Upstream Qwen4 tracker](https://github.com/ashhart/TensorFold/issues/6317)

## What can I run?

| Workload | Available implementation | Results and next steps |
|---|---|---|
| Qwen3.8-27B and Qwen3.8 Flash Next | The Xe2 work landed through the Flash Next merge train. The 27B path supports DFlash2. Flash Next supports host-RAM PLE and its embedded MTP. | Plain 27B decode measured 34.0 / 56.3 / 76.0 tok/s at TP1 / TP2 / TP4. Later changes added tile kernels, adaptive chunks, confidence MTP and faster peer AllGather. [Bring-up](https://github.com/ashhart/TensorFold/issues/3583) · [Merge](https://github.com/ashhart/TensorFold/pull/3587) · [Kernel follow-up](https://github.com/ashhart/TensorFold/pull/3603) · [AllGather](https://github.com/ashhart/TensorFold/pull/5686) |
| Qwen4-35B-A3B FP8 with Engram | Upstream main contains the opt-in W8A16 reader for TP2/TP4, shared decode and prefix reuse. The checkpoint and DFlash2 header inspectors also merged. | Build with `-Dxpu-qwen4-fp8-experimental=true`. The target stores E4M3 routed experts with block scales, BF16 dense/shared projections, and a host-mapped PLE table. [Reader](https://github.com/ashhart/TensorFold/pull/6424) · [Shared lane](https://github.com/ashhart/TensorFold/pull/6426) · [Geometry](https://github.com/ashhart/TensorFold/pull/6372) · [Drafter inspector](https://github.com/ashhart/TensorFold/pull/6423) |
| FP8 target with external BF16 DFlash2 | My fork runs the causal drafter, drafts peer requests in parallel, verifies wider batches and supports long prefill. | TensorFold cleared a source-only submission with a user-supplied local drafter. [Upstream decision](https://github.com/ashhart/TensorFold/issues/6376#issuecomment-7440820748) [Runtime](https://github.com/supernovae/TensorFold/pull/1) · [Peer drafts](https://github.com/supernovae/TensorFold/pull/2) · [Wide verification](https://github.com/supernovae/TensorFold/pull/3) · [Prefill](https://github.com/supernovae/TensorFold/pull/4) · [Publisher discussion](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/discussions/1) |
| Qwen4 TFQ plain on TP1/TP2/TP4 | Five native Level Zero implementations are submitted in pack order. Ultra is ready for maintainer review. Pro, Balanced, Compact and Micro are dependent drafts. | The serving path reads each release's original calibrated expert bytes. The five-pack gate includes CPU unpack, same-format projection, corrupt-sidecar refusal and served tokens. All 165 cold, resumed and concurrent replies matched the independent same-pack references. [Pack qualification and five upstream PRs](https://github.com/ashhart/TensorFold/issues/6427#issuecomment-7436771420) |
| Qwen4 TFQ with native MTP | The fork can draft with the prediction head embedded in each TFQ release. `XPU_MTP=1` enables it. The default is plain. | The BF16 head proposes against the packed target. The next production gate includes shared chat throughput. [Fork draft and review gates](https://github.com/supernovae/TensorFold/pull/9) · [MTP qualification](https://github.com/ashhart/TensorFold/issues/6488#issuecomment-7439132044) |

The earlier four-card Qwen3.8 Flash Next MLX-4bit/MTP work also has a reproducible long-context baseline. Its merged Xe2 change measured 1,640.8 tok/s cold prefill at 2K and 1,173.9 tok/s at 256K in the cache client. On the 256-output-token greedy server benchmark it returned 176.5 tok/s on Fibonacci and 146.6 on chat. These results belong to Flash Next’s own checkpoint and MTP setup. The separate 27B DFlash2 attention experiment tracks the 8K–32K range. [Flash Next benchmark](https://github.com/ashhart/TensorFold/pull/3603) · [27B attention follow-up](https://github.com/ashhart/TensorFold/issues/4005)

For FP8 fidelity, native TP2 and TP4 produced identical **full-vocabulary logits on 45/45 teacher-forced histories**. Native W8A16 and the publisher's dynamic-FP8 Transformers XPU graph agreed on the top token on 41/45 histories. The independent BF16 checkpoint agreed on 44/45. The receipt lists the four FP8 disagreements and their winner margins. [Teacher-forced comparison](https://github.com/ashhart/TensorFold/issues/6317#issuecomment-7433016351)

## FP8 decode and cold prefill

These are useful output tokens/s on a **retained 16,384-token synthetic prompt**, with 256 greedy output tokens per request. “Four total” measures the full four-request decode interval. “Four overlap” measures the common interval during which all four streams decode. The two right columns describe the same requests. [Baseline, checkpoint revisions and acceptance](https://github.com/ashhart/TensorFold/issues/6376)

| Runtime | GPU group | Solo plain | Solo DFlash2 | DFlash2 four total | DFlash2 four overlap |
|---|---|---:|---:|---:|---:|
| Original baseline | TP2 | 64.9 | 192.6 | 226.6 | 257.8 |
| Original baseline | TP4 | 74.2 | 228.3 | 232.4 | 293.7 |
| Peer drafting, reused streams, wider verifier | TP4 | — | 227.1 | 324.2 | 334.4 |

In the last row, 30/30 warm replies matched the plain target. The drafter accepted 1,303/1,328 solo proposals and 4,852/4,949 shared proposals. An earlier narrow-mixer experiment reached **342.6 tok/s during four-way overlap on TP4**. At 8K, changing just the ending of the synthetic prompt gave **221.1 tok/s on TP4 solo**. At fixed length that change moved acceptance from 21.7% to 98.2%. The 8K dip is workload-sensitive. [Shared decode receipt](https://github.com/ashhart/TensorFold/issues/6386#issuecomment-7430902876) · [Controlled 8K experiment](https://github.com/ashhart/TensorFold/issues/6387#issuecomment-7429647534)

The native topology audit found working peer access in all twelve directed B70 pairs. With four logical FP32 partials held on two devices, a ready 16 KiB reduction measured 4.64 µs at TP2 versus 8.45 µs at TP4. At 128 KiB the pair was 9.42 versus 16.59 µs. The 80 reductions at 128 KiB account for about 0.75 and 1.33 ms respectively in isolation. Rank skew and dependent kernel execution require a serving trace. This path uses TensorFold’s own Level Zero collective. [Native collective measurement](../benchmarks/tensorfold-qwen4-native-collectives.json) · [Upstream transport](https://github.com/ashhart/TensorFold/pull/3585)

The target already distributes whole routed experts by rank. Work on the PCIe path exposed other limits, including duplicated index selection and formerly centralized draft work. Long cold prefill improved when Gated DeltaNet used a wider execution grid and Qwen Sparse Attention distributed index selection. This comparison fixes GDN, external DFlash2 and 4,096-row prefill chunks on both arms, disables prefix caching and times the client’s first token. Each scored request also generated 256 matching greedy tokens. [Raw prefill receipt and reproduction](https://github.com/supernovae/TensorFold/tree/8b46a194def9b3f94566724693a16de4d5481983/docs/receipts/qwen4-b70-qsa)

| Cold prompt | Replicated indexer TTFT | Sharded indexer TTFT | Input tokens / client TTFT |
|---:|---:|---:|---:|
| 8,192 | 2.462 s | 2.443 s | 3,353 tok/s |
| 16,384 | 5.076 s | 4.921 s | 3,330 tok/s |
| 32,768 | 10.586 s | 9.972 s | 3,286 tok/s |
| 65,152 | 22.295 s | 20.246 s | 3,218 tok/s |

The separate plain, default-chunk GDN arm reduced cold TTFT from 5.696 to 5.192 s at 16K and from 24.843 to 22.848 s at 65,152. Standard-pack decode stayed within baseline noise. [Isolated GDN and QSA review queue](https://github.com/ashhart/TensorFold/issues/6317#issuecomment-7432545104)

## Native TFQ serving

The tuned fork pairs dense BF16 prefill rows and parallelizes the packed expert block dots while preserving scale accumulation and rounding. Below, solo decode uses a resumed prefix and 16 generated tokens. Memory is GiB **per active card** at the tested 512-token server capacity. The 38.1 GiB host Engram table is additional. The same-format Vulkan path produced reference tokens. The timed server used native Level Zero. [Per-pack and per-rank receipts](https://github.com/supernovae/TensorFold/tree/8f7ae24a3ac4367b38cb45ce595753324ebdc34f/docs/receipts/qwen4-b70-tfq/tuned)

| TFQ release | TP1 solo tok/s | TP2 solo tok/s | TP4 solo tok/s | GiB/card TP1 / TP2 / TP4 |
|---|---:|---:|---:|---|
| Ultra 4.50 | 30.15 | 32.04 | 32.22 | 22.40 / 13.41 / 8.93 |
| Pro 4.00 | 30.15 | 32.05 | 32.24 | 20.52 / 12.47 / 8.45 |
| Balanced 3.00 | 30.05 | 32.02 | 32.27 | 16.77 / 10.59 / 7.51 |
| Compact 2.50 | 30.92 | 32.33 | 32.59 | 14.89 / 9.65 / 7.04 |
| Micro 2.00 | 31.21 | 32.49 | 32.68 | 13.01 / 8.71 / 6.56 |

On Ultra TP4, the paired prefill arms took 7.84 and 8.04 s to first token on a cold 2,048-token prompt, with 11.38 and 10.99 s on the two controls. On the longer context sweep at 16,384 tokens, the tuned plain server took 71.31 s cold and **0.036 s with the prefix retained**. At 65,504 tokens the corresponding measurements were 292.45 and 0.046 s. Cold effective input rates were 229.7 and 224.0 tok/s. The 16K experiment averaged 202.3 W/card cold and 141.4 W/card on the resumed solo request under a 230 W/card cap. Energy measurements cover each entire request. [Prefill ABBA](https://github.com/supernovae/TensorFold/pull/7) · [Decode ABBA](https://github.com/supernovae/TensorFold/pull/8) · [Context and energy](https://github.com/supernovae/TensorFold/tree/8f7ae24a3ac4367b38cb45ce595753324ebdc34f/docs/receipts/qwen4-b70-tfq/tuned)

## Native TFQ drafting

On the Ultra release, the embedded head at depth two accepted **80/96 proposals at each of TP1, TP2 and TP4** in the eleven-request fixture. All 33 output streams matched independent same-pack greedy references. The native MTP server reports accepted and rejected proposals. A disabled-draft request provides a separate same-target control. [Native reproduction and raw receipts](https://github.com/supernovae/TensorFold/tree/faa77bd57f1f15388a825498d561cd823bea2e4a/docs/receipts/qwen4-b70-tfq/mtp)

Across **all five packs and all three GPU counts**, the drafted server matched all **165/165** fixture streams and accepted **1,164 of 1,318** proposals. On Ultra, 54/54 additional fixed-seed concurrent outputs matched their solo controls across TP1/TP2/TP4 with two, three and four clients. Both the default serving mode and the forced disable control proposed zero tokens. [Qualification by pack and GPU count](https://github.com/supernovae/TensorFold/blob/faa77bd57f1f15388a825498d561cd823bea2e4a/docs/receipts/qwen4-b70-tfq/mtp/qualification.json)

| Ultra TP4, 256 greedy output tokens, standard client | Solo tok/s plain → MTP | Four aggregate tok/s plain → MTP | Four overlap tok/s plain → MTP |
|---|---:|---:|---:|
| Code | 32.3 → 55.9 | 79.5 → 80.3 | 83.9 → 84.9 |
| Chat | 32.3 → 48.8 | 80.3 → 72.4 | 83.9 → 75.3 |

The common four-stream chat interval also slowed. A same-server off/on/on/off replay confirmed that direction. With 256-row prompt chunks, the standalone native head matched serial outputs at all three synthetic context lengths below. These are one-run engine measurements. Prefill includes the prediction head absorbing the prompt. [Same-server comparison and engine output](https://github.com/supernovae/TensorFold/tree/faa77bd57f1f15388a825498d561cd823bea2e4a/docs/receipts/qwen4-b70-tfq/mtp)

| Context | Plain decode | MTP decode | Plain prefill | Prefill with MTP | Head accepted/proposed |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 30.8 tok/s | 52.0 tok/s | 267.6 tok/s | 262.9 tok/s | 40/42 |
| 8,192 | 29.0 tok/s | 33.0 tok/s | 261.4 tok/s | 256.2 tok/s | 23/47 |
| 16,384 | 30.1 tok/s | 48.9 tok/s | 258.8 tok/s | 253.4 tok/s | 35/44 |

## What we’re still optimizing

- **Shared native MTP.** Measure per-request head projection, draft scheduling, batched verification and rollback on four streams, using the chat regression above as the control. Keep the solo improvement and existing token, prefix and sampling checks. [MTP tracker](https://github.com/ashhart/TensorFold/issues/6488)
- **Long FP8 prefill and upstream qualification.** The QSA owner-selection contract is ready for review. The two performance drafts still need the strict benchmark on an upstream parent that serves its long logprobs request. The fork adapter returned identical selected tokens and alternatives on all 72 checked rows per GPU configuration. [Owner contract](https://github.com/ashhart/TensorFold/pull/6425) · [QSA exchange](https://github.com/ashhart/TensorFold/pull/6432) · [GDN](https://github.com/ashhart/TensorFold/pull/6433) · [Logprobs prerequisite](https://github.com/ashhart/TensorFold/issues/6434)
- **Shared-expert decode.** Mirrdhyn reported a K-parallel kernel and described the 512-wide benchmark as E4M3-bound. In the released FP8 target, all 80 shared gate/up matrices are BF16. A warm stock R1 launch measured 9.79 µs at TP2 width 256 and 9.74 µs at TP4 width 128. The candidate comparison still needs the proposed patch, byte equivalence at these widths, and served A/B timings. [Discussion and reproducible probe](https://github.com/ashhart/TensorFold/issues/6317#issuecomment-7439018183)
- **TFQ weight traffic and context.** The four B70s delivered about 600 GB/s each in separate checksummed 512 MiB reads. The selected TFQ weight model assigns 3.512 GB per Ultra target step to the busiest TP4 rank, including 3.27 GB of selected dense traffic. At 600 GB/s that portion alone costs about 5.85 ms if it streams once. Micro cuts the selected total by about 0.10 GB. Measure actual traffic, KV/state, host gathers and exposed gaps before projecting end-to-end gains. [Weight inventory and bandwidth probe](https://github.com/supernovae/TensorFold/tree/de1b2cc83ab48c8c43969224c3acf431cd4bd8c2/docs/receipts/qwen4-b70-tfq/traffic) · [Packed expert optimization](https://github.com/ashhart/TensorFold/issues/6472)

For reproduction on another machine, start with the lab’s [Arc inference skill](../skills/intel-arc-inference/SKILL.md) and [benchmark protocol](benchmarks.md). To accelerate OpenCL C kernel iteration with gated `ocloc -device bmg` zero-spill validation and exact-parity microbenchmarks, see the [X-Forge workflow guide](x-forge.md#4-workflow-b-using-x-forge-on-tensorfold-and-native-level-zero--opencl-c-engines). Pin the linked runtime and model revisions, retain the same tokenized workload and record the full time window, output hashes, draft counters and per-rank memory.
