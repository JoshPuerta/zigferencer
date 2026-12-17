<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg">
    <img src="docs/assets/logo-light.svg" alt="Zigferencer" width="480">
  </picture>
</h1>

zigferencer is a small inference engine for LLMs (to be extended), written
in Zig 0.16. It reads a model file in the GGUF format and runs the model, with some extra conveniences.

```console
$ zigferencer run Qwen3.5-2B-Q8_0 --chat --prompt "Write a haiku about a GPU." --max-tokens 48
+    0.276ms info(parallel): threads 8 (auto), floor 250000 FLOPs (auto), spin 50000 ns (auto)
+    0.664ms info(gguf): loading Qwen3.5-2B-Q8_0.gguf...
+  109.418ms info(gguf): loaded qwen35: 320 tensors, ctx 262144, 1919 MiB in 109 ms
+  109.535ms info(run): backend: simd_pf
+  171.469ms info(serve): precision: weights q8_0, activations f32, accum f32, kv f16, logits f32
+  171.488ms info(serve): kv window: 174592 positions, the 2048 MiB session budget (model ceiling 262144)
+  171.490ms info(serve): ram: 2065 of 14899 MiB usable = 2065 MiB host kv + 0 MiB blobs + 0 MiB prefix + 0 MiB stages
+ 1090.939ms info(run): qwen cpu runner ready in 919 ms
+ 1090.958ms info(run): generating up to 48 tokens (prompt 20 tokens)
Write a haiku about a GPU.
Silent chips,
Huge heat,
Powerful dreams.
+ 2124.741ms info(run): 15 tokens | TTFT 309.2 ms | ITL 51.8 ms = 19.3 tok/s
```

The same engine serves many conversations at once, through ZMQ or through the OpenAI HTTP API:

```console
$ zigferencer serve-openai Qwen3.5-2B-Q8_0 --port 8080 &
$ curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"Qwen3.5-2B-Q8_0","messages":[{"role":"user","content":"Name three prime numbers."}],"max_tokens":48}'
{"id":"chatcmpl-1","object":"chat.completion","created":0,"model":"Qwen3.5-2B-Q8_0","choices":[{"index":0,"message":{"role":"assistant","content":"Here are three prime numbers:\n\n1.  **2** (the only even prime number)\n2.  **3**\n3.  **7**"},"finish_reason":"stop"}],"usage":{"prompt_tokens":17,"completion_tokens":35,"total_tokens":52}}
```

One of the main goals of this project is to provide a sandbox to tinker with small models and kernels implemented on
non-typical hardware, using Zig. Don't expect a production-grade inference engine (not because of Zig, but due to the scope).

Another side-quest was to minimize dependencies (that's one of the reasons for the size of the repo). Along the way, I heavily used
AI assistance to research and build most of this repo, which is proving to be a good learning exercise on how to steer from
abstract and obscure code towards a human/AI extensible and maintainable codebase.

Lastly, part of the thesis behind this repo is that as experimenting with and evaluating algorithms got way cheaper thanks to AI
assistance, having an inference engine where extensions, debuggability and comparison are low-friction (or lower than summoning huge
Python deps, or extending an opset for a given HW target + op fusions) might be of use to anyone interested.

- Four families, each on the CPU and the GPU (not all quantizations, check the registered
  models with `list` and the formats of each backend with `info`):
  - Llama 3 and SmolLM2.
  - Qwen3.5, a hybrid of Gated DeltaNet and full attention, with the ternary Bonsai 27B.
  - Inkling-2, a looped mixture of experts.
  - Qwen4, a mixture of experts with sparse attention. The GPU can run it with a part of the experts
    in host memory, so the model can be larger than the card.
- x86_64 CPUs, with scalar and AVX2 paths, and GPUs through Vulkan.
  The GPU kernels are tuned for one AMD RDNA2 card, but the design aims to support
  extensions (ideally, with limited pain).
- One prompt from the command line, or a server that holds many
  conversations at once, with thinking and tool calls.

## Commands

| Command | What it does |
| --- | --- |
| `run` | Generates text for one prompt, then exits. It always picks the most likely token, so the same prompt gives the same text. |
| `serve` | Starts a server that keeps many conversations open. It advances all active conversations together, one batched step per token, and it keeps the state of each conversation between turns (clients connect through ZMQ). |
| `serve-openai` | Starts the same server behind the OpenAI HTTP API, so OpenAI clients and tools can use it. It streams, and it takes `tools` and returns tool calls. |
| `client` | Chats with a running `serve` from the terminal. |
| `list`, `fetch`, `inspect`, `info` | List the registered models, download one, print the metadata of a model file, and print what the host and the build support. |

A backend is the set of kernels that computes the operations of the model:

| Backend | Where | What it is |
| --- | --- | --- |
| `naive` | CPU | Scalar code. It is the slowest backend, and the reference that every other backend must match. |
| `simd`, `simd_pf` | CPU | AVX2 vector code. `simd_pf` adds software prefetch. It is the default on a CPU with AVX2 and FMA. |
| `vulkan_fused` | GPU | The whole model step in one GPU submission. It is the fast GPU path. `--gpu-layers` can split the layers of a Llama or Qwen3.5 model between the CPU and the GPU. `--expert-frames` can keep a part of the experts of a mixture-of-experts model in host memory. |

The servers have no TLS and no authentication, and they bind to 127.0.0.1 by default. To reach
one from another network, put a reverse proxy or a tunnel that adds both in front of it.

The engine is also a Zig module. A dependent package reads it with `dep.module("zigferencer")`,
and its API can change in any release. Only the surface of a CPU backend has a promise, see
[`docs/extending.md`](docs/extending.md).

## Requirements

Ubuntu 24.04 and Windows 10 22H2, both on x86_64, are the tested platforms. On Ubuntu, these
commands install what the quick start needs:

```bash
sudo apt install make curl xz-utils
curl -fsSLO https://ziglang.org/download/0.16.0/zig-x86_64-linux-0.16.0.tar.xz
tar -xf zig-x86_64-linux-0.16.0.tar.xz
export PATH="$PWD/zig-x86_64-linux-0.16.0:$PATH"

# Only for the GPU build:
sudo apt install glslc libvulkan-dev
```

- **CPU build.** It needs only Zig 0.16.0. The binary links no libc and is static. By default the
  build targets the CPU that builds it, and `-Dcpu=x86_64_v3` gives a binary for any x86_64 CPU of
  that level. The CPU build also passes the compile check for macOS, which is not tested yet.
- **`fetch`.** It downloads over HTTPS from huggingface and needs no account and no token. It does
  not read `HTTPS_PROXY`. It writes to `models/` under the current directory, or to
  `$ZIGFERENCER_MODELS_DIR` when that is set. A command looks in `models/` first, then in that
  store, and `list` prints where each model is. `fetch` downloads one file, so for a model in
  shards (Qwen4) it prints where to get them.
- **GPU build.** It needs `glslc` and the Vulkan registry file `vk.xml`, which `libvulkan-dev`
  installs. Another distribution passes its path with `-Dvk-registry`. The binary links no Vulkan
  library.
- **GPU run.** It opens the Vulkan loader of the system at run time (`libvulkan1` on Debian and
  Ubuntu). It needs a Vulkan 1.2 driver with `VK_EXT_subgroup_size_control`, 16-bit storage,
  f16 arithmetic, and a subgroup size of 32. On Linux with an AMD card, RADV in the stock
  `mesa-vulkan-drivers` package provides it (not fully tested yet). The tested Linux setup is
  WSL2 with the Mesa Dozen driver, which needs more than the stock packages:
  [`docs/gpu-rdna2.md`](docs/gpu-rdna2.md) lists its versions and its limits.

**Optional tools:**

| Tool | Needed for |
| --- | --- |
| GNU make, bash | the `Makefile` and `tools/*.sh` |
| `uv` | the Python scripts of `tools/`: `make gate`, `make deps`, and the report step of `make profile` |
| `libzmq5` | the ZMQ interop test, which skips without the library |
| `perf`, the FlameGraph scripts | `make profile`, see [`docs/profiling.md`](docs/profiling.md) |
| `lldb` or `gdb` | `make debug`, see [`docs/debugging.md`](docs/debugging.md) |
| the model files | the integration tests. A test skips a missing model file, unless `$ZIGFERENCER_MODELS_DIR` is set |

## Quick start

Install the requirements above first. A `Makefile` wraps the common `zig build` commands. To use a Zig binary that is not
on `PATH`, run `make <target> ZIG=/path/to/zig`.

```bash
make build   # ReleaseFast, the fastest CPU backend the host supports
make test    # unit tests, integration tests, and the format check
make help    # every target and variable

zig-out/bin/zigferencer fetch SmolLM2-135M-Instruct-Q8_0  # download the small test model
zig-out/bin/zigferencer run SmolLM2-135M-Instruct-Q8_0 --prompt "Tell me a joke" --max-tokens 64
zig-out/bin/zigferencer serve SmolLM2-135M-Instruct-Q8_0 --port 8000 --max-sessions 4
zig-out/bin/zigferencer client --connect 127.0.0.1:8000  # in a second terminal
zig-out/bin/zigferencer info  # host CPU, RAM, SIMD, and the backends this build can run

zig-out/bin/zigferencer fetch Qwen3.5-2B-Q8_0  # the model of the examples above, about 2 GB
```

`make build BACKEND=vulkan_fused` builds the GPU binary, and `make debug` builds for lldb or gdb.

`zig build --help` lists every build option. `zigferencer --help` lists the commands. The
benchmarks and the kernel checks are in a second executable, `zigferencer-dev`.
`make build` installs both.

### Windows

Windows 10 version 1809 or later, on x86_64. The CPU build needs only
[Zig 0.16.0 for Windows](https://ziglang.org/download/0.16.0/zig-x86_64-windows-0.16.0.zip).
The GPU build also needs the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows), which
installs `glslc` and the registry file `vk.xml`.
The `Makefile` and the shell scripts of `tools/` need bash, so on Windows the `zig build`
commands take their place:

```powershell
zig build install dev -Doptimize=ReleaseFast   # as `make build`
zig build test -Doptimize=ReleaseSafe          # as `make test`
zig build install dev -Doptimize=ReleaseFast -Dops-backend=vulkan_fused   # the GPU build

zig-out\bin\zigferencer.exe fetch SmolLM2-135M-Instruct-Q8_0
zig-out\bin\zigferencer.exe run SmolLM2-135M-Instruct-Q8_0 --prompt "Tell me a joke" --max-tokens 64
zig-out\bin\zigferencer.exe serve SmolLM2-135M-Instruct-Q8_0 --port 8000 --max-sessions 4
zig-out\bin\zigferencer.exe info
```

Some caveats:
- A Linux host can build the Windows binaries with
  `zig build install dev -Doptimize=ReleaseFast -Dtarget=x86_64-windows-gnu`. A build with
  `-Dtarget` and no `-Dcpu` needs a CPU with AVX2 and FMA.
- A CPU build gives the same tokens on Windows and on Linux in every measured case (if not I messed up badly).
- `uv run tools/gate.py backends --cpu` runs a token-hash gate of `make gate`. It
  needs [uv](https://docs.astral.sh/uv/), and `zig` on the `PATH` or in `ZIG`.
- For GPU runtime, it needs only the driver of the GPU, which installs the Vulkan loader
  `vulkan-1.dll`. The Vulkan SDK is a build dependency only. A Linux host can also build the
  GPU binaries for Windows: add `-Dops-backend=vulkan_fused` to the command above.
- A unix socket path must be absolute on Windows.
- A second process on the same host can listen on the port of a running server and take some of
  its connections. Run a server on a host whose accounts you trust.

## Performance

Tokens per second on Windows 10, with a Ryzen 9 5950X (DDR4-3600) and an RX 6800 XT on the AMD driver:

| Model | GPU prompt | GPU output | CPU prompt | CPU output |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M Q8_0 | 8970 | 199 | 1780 | 242 |
| Qwen3.5-2B Q8_0 | 1190 | 132 | 199 | 22 |
| Llama-3.1-8B Q8_0 | 417 | 39 | 45 | 5.8 |
| Qwen3.5-9B Q8_0 | 343 | 40 | 48 | 5.4 |
| Ternary-Bonsai-2.5-27B Q2_0 | 139 | 33 | 14 | 4.5 |
| Inkling-2-Mini IQ2_M | 218 | 55 | 20 | 6.5 |
| Qwen4-35B-A3B Q4_K_XL | 322 | 59 | - | - |

Each value is the median of 3 runs with one conversation, 512 prompt tokens, and 128 output tokens.
Qwen4 runs with `--expert-frames auto`, because it does not fit the card. The prompt is synthetic, and
Qwen4 is slower on real text.

To measure your own host, run:

```bash
zigferencer-dev bench-model MODEL --prompt-tokens 512 --max-tokens 128 --ignore-eos --runs 3
zigferencer-dev bench-serve MODEL --max-tokens 128
```

## Documentation

- [`docs/architecture.md`](docs/architecture.md): how the engine works. The build,
  the forward pass, CPU threads, memory, serving, and correctness.
- [`docs/extending.md`](docs/extending.md): how to add a weight format, a CPU backend, or a GPU
  kernel.
- [`docs/gpu-rdna2.md`](docs/gpu-rdna2.md): the target GPU. The RDNA2 hardware details
  and how the Vulkan kernels use them.
- [`docs/profiling.md`](docs/profiling.md): how to find where the time is spent.
- [`docs/debugging.md`](docs/debugging.md): step through a command, a test, or `build.zig` in lldb
  or gdb.
- Each top-level source directory (`src/*`, `tests/`, `tools/`) has a `README.md`
  with one entry per file and a short guide to the directory.

## Roadmap

Planned after this release, in no fixed order:

- Improve design, modules and cohesion (APIs, surfaces, etc)
- MacOS and metal.
- Better kernels.
- More model families.
- An evented serve layer.
- More of the OpenAI API.

## How this was built

AI assistance was and is heavily used in the development. Most decisions came from experiments and iterations,
but each relevant aspect was agreed, so in case of a complaint, blame the author and not the AI.

## License

MIT. See [`LICENSE`](LICENSE).
