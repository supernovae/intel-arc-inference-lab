# Your first request on Intel Arc Pro B70

[Back to the lab](../README.md)

Start with one GPU, one short prompt and greedy generation. Once that works, you’ll have an answer to compare against when you add cards, drafting or a prefix cache. I use native Linux with the Xe driver and Level Zero.

## 1. Inventory before changing the stack

```sh
uname -r
lspci -Dnnk -d 8086:e223
lspci -tv
ls -l /dev/dri/renderD*
command -v ocloc && ocloc --version
```

The B70 used in the cited studies reports PCI ID `8086:e223`. Check that a render node is accessible to the account that will run the engine and that the device uses the intended Linux driver. PCI enumeration alone is not proof of Level Zero access. Follow the [Intel compute runtime release notes](https://github.com/intel/compute-runtime/releases) for your distribution and [Intel's B70 product specifications](https://www.intel.com/content/www/us/en/products/sku/245797/intel-arc-pro-b70-graphics/specifications.html) for the hardware; don't mix repository packages or force kernel modules to match a benchmark.

For multiple cards, record the negotiated speed and width per slot with `lspci -vv -s <BDF>`. Check actual peer operation with an engine device test. An enumerated GPU or a positive peer-capability flag is not proof that a serving run stays on device P2P.

## 2. Bring up TensorFold

Use a pinned [TensorFold release](https://github.com/ashhart/TensorFold/releases) with Linux XPU support, or follow the [upstream XPU build instructions](https://github.com/ashhart/TensorFold/tree/main/docs/xpu) for the commit you intend to reproduce. Record the actual binary version or full Git SHA. The latter path uses the branch-appropriate Zig compiler, Intel `ocloc`, a C++ toolchain and oneDNN nGEN headers. For the historical build target, once those dependencies are available:

```sh
# Run inside the pinned TensorFold source tree. Supply absolute paths.
zig build xpu-native -Doptimize=ReleaseFast -Dngen-include="$NGEN_INCLUDE"
zig-out/xpu/bin/tensorfold-native serve --help
```

Choose a [qualified Qwen3.8-27B checkpoint and revision](https://github.com/ashhart/TensorFold/blob/main/docs/xpu/RECIPE-qwen38-27b-b70.md) rather than a similarly named quantization. Download that snapshot to local NVMe, point `MODEL_DIR` at it and start the XPU server.

```sh
zig-out/xpu/bin/tensorfold-native serve "$MODEL_DIR" \
  --parallel 1 --context 4096 --host 127.0.0.1 --port 8081
```

From a second terminal, check that the server lists your model:

```sh
curl --fail --silent --show-error http://127.0.0.1:8081/v1/models
```

Substitute the returned model ID for `MODEL_ID` and send a short prompt.

```sh
curl --fail --silent --show-error http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL_ID","messages":[{"role":"user","content":"Write one sentence about a solar eclipse."}],"temperature":0,"max_tokens":24}'
```

Confirm logs show XPU execution, model loading and no unintended fallback. Keep the endpoint local while testing. Add DFlash2 with the matched drafter only after the undrafted run is repeatable. For `--tp 2` or `--tp 4`, verify the pinned engine's list of supported model families. See [TensorFold's TP qualification](https://github.com/ashhart/TensorFold/issues/3583) rather than assuming every model supports every rank count.

## 3. Bring up Tessera

Start at the [upstream source and package instructions](https://github.com/kindlingai/tessera); pin the commit and build features. The [Intel runtime tracking issue](https://github.com/kindlingai/tessera/issues/1409) and [hardware proof from the Xe2 kernel PR](https://github.com/kindlingai/tessera/pull/1623) distinguish stock Intel runtime support, progress in kernel lowering, and the exact revisions tested. To replay the kernel correctness probe rather than start with a full model, the latter documents this source-tree command (uses cargo-nextest and the system's Intel runtime):

```sh
TESSERA_REQUIRE_GPU=intel cargo nextest run -p tessera-intel-linear --features tessera-run/intel
```

Look for a completed Intel device test in the output. To investigate multi-GPU support, use the [collective soak and served parity notes](https://github.com/kindlingai/tessera/pull/1624) for the pinned revision. Record whether the run used GPU P2P or a host transport before publishing performance.

## Trying vLLM

I’m working on vLLM on Arc too. Select **Intel XPU** in the vLLM installation guide to find the matching runtime and kernel requirements. If you already have a model serving on B70, I’d love the model revision, vLLM commit and command so we can run the same prompt on both machines. [vLLM GPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/#intel-xpu) · [Share your setup](https://github.com/supernovae/intel-arc-inference-lab/issues/new?template=measurement.yml)

## Quick troubleshooting

| Symptom | Check first |
| --- | --- |
| Driver sees cards; engine sees none | Render-node permissions, which loader/compute runtime the process loaded, and device enumeration in the engine. |
| Model opens but will not admit a request | Weights, KV cache and recurrent state, scratch memory, drafter, cache and streams all compete for per-device memory. Retry a smaller context and one stream. |
| TP is slower than one card | Check collective fallback, slot widths, rank placement, payload size and the baseline's exact workload. That result is worth keeping. |
| Performance changed after reinstall | Recover the effective engine/model/driver versions and clock/power envelope before attributing the change to a kernel. |
| Output changes across settings | Verify tokenizer, quantization, sampling and seeds. Use fixed greedy token-ID parity within one engine before performance comparisons. Include both revisions when reporting a mismatch. |

Once one request succeeds, follow the [benchmark protocol](benchmarks.md), and if you want agent-assisted kernel profiling and gated optimization trials on B70, see [Accelerating Intel Arc Kernel Optimization with X-Forge](x-forge.md).
