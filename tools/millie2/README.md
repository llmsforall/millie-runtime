# Millie 2 runtime integration

This directory builds the Millie 2 native inference engines alongside the
existing Millie Runtime tools. The current runners accept pretokenized prompts
as a JSON object with a `prompt_ids` array. They report the generated token IDs
and execution details in JSON. The bundled 87-token input is for smoke tests.

Use the release GGUF for Millie 2 Q3 or Millie 2 Ternary. The Q3 checkpoint is
56,341,281,376 bytes and its SHA-256 is
`d118fb9305bb2df61731511452f3977bf3af1f7ceb4c533df55bf066aa65d2cd`.
The ternary checkpoint is 36,892,250,112 bytes and its SHA-256 is
`1443c0b954df06e3ae77f13c38f34e32a7533448c1cfc7ee97ce63ee7d055377`.
The runtime bundles the matching manifests and sampling policies. Generate Android expert prepacks against the release GGUF and manifest.

## Desktop chat

In the extracted macOS or Linux archive, run `bin/millie-chat` with the path
to a complete model release. It starts a local chat server for Millie CLI,
uses the release sampling policy and builds tokenizer tables from the model
directory on first use. Both models share the same cached tables.

```sh
bin/millie-chat /path/to/Millie-2-Q3
# Or choose Ternary
bin/millie-chat /path/to/Millie-2-Ternary
```

Leave the server running. In a second terminal, send a first question:

```sh
curl -N http://127.0.0.1:28297/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"millie-2-q3","messages":[{"role":"user","content":"Write a two-line poem about rain."}],"max_tokens":64,"stream":true}'
```

The answer arrives as text fragments in `choices[0].delta.content`, followed by
`data: [DONE]`. Omit `"stream"` or set it to `false` for one JSON response.
For Ternary, start the server with the Ternary model directory and use
`millie-2-ternary` in the request. The `developer` role works as an
instruction message.

### Millie-Qwen4

Download the eight GGUF shards and `flash-router.bin` from the
[pinned Millie-Qwen4 revision](https://huggingface.co/llmsforall/Millie-Qwen4-35B-A3B-Q4/tree/c429d2c0cffa1bc47aa49f2d749cb12ca8ad6308)
into one directory and keep the published filenames.

```sh
bin/millie-chat /path/to/Millie-Qwen4-35B-A3B-Q4
```

On Windows, run `py .\bin\millie-chat.py C:\models\Millie-Qwen4-35B-A3B-Q4`
from the extracted Runtime directory.

The first launch verifies the files against the same release manifest used
on iOS. Use `llmsforall/Millie-Qwen4-35B-A3B-Q4` as the API model ID or read
it from `GET /v1/models`. The macOS package includes the matching DFlash
draft and vision projector. For image requests, send `image_url` parts in
Chat Completions or `input_image` parts in Responses with a base64 image
data URL. See the Flash configuration below for the shared engine.

<a id="flash-preview"></a>

### Millie 2 Flash Preview

Download [Millie 2 Flash Preview from Hugging Face](https://huggingface.co/llmsforall/Millie-2-Flash-Preview-2026-12-05). Start the same launcher with the directory containing the eight
`Millie-2-Flash-preview` GGUF shards and `flash-router.bin`. The first shard
contains the tokenizer. For API requests, use `millie-2-flash-preview` as
the model ID. The model accepts up to 1,048,576 tokens including the requested
output. The trained lookahead router defaults to 64 eligible experts per layer,
a +0.5 residency bias, and zero exceptions. iPhones with 7 GB to under 9 GB
of physical memory use 32 eligible experts per layer, 40 physical weight slots,
a +1.5 bias, and one cold-expert exception. Below 7 GB, the eligible set is 24
with a +1.5 bias and one cold-expert exception. Apple Metal streams older
attention blocks from disk. Linux and Windows use native attention with Q8 keys
and values. Memory requirements increase with prompt length on these
platforms. The desktop launcher accepts `--context` on Linux and Windows to
set a smaller limit.

The server caches the system prefix and conversation prefix. Clients can
supply a stable `conversation_id` to retain separate conversations across
restarts. The final streaming event reports reused input tokens in
`usage.prompt_tokens_details.cached_tokens`.

On macOS, each distinct system prompt and tool list keeps its own cached
prefix, so a new `conversation_id` with the same instructions starts from
that prefix. The cache directory is limited to 32 GiB of allocated disk space
by default. The least recently used prefixes are removed first. Set
`MILLIE_FLASH_CACHE_GIB` before starting the server to change the limit, or
to `0` to disable eviction. `DELETE /v1/conversations/{conversation_id}`
removes one conversation's prefix.

The macOS server runs one request at a time and queues the rest. A request
whose client disconnects, while queued or during prompt processing or
generation, stops at the next batch.

Start Millie 2 Flash Preview from a macOS runtime installation with

```sh
bin/millie-chat /path/to/Millie-2-Flash-preview
```

For images, keep `Millie-2-Flash-preview-vision-Q4_0.gguf` beside the
model shards or pass `--mmproj /path/to/projector.gguf`. The server loads
the projector on the first image request.

The macOS runtime uses **Q8_0 hyperconnections** by default. Pass
`--flash-hc bf16` to use the published BF16 hyperconnection weights, or
`--flash-hc q8` to select Q8_0 explicitly. Both options use the same GGUF
shards. The runtime keeps a separate prefix cache for each precision.
`GET /props` reports the active setting under `runtime.hyperconnection_precision`.

On Apple Silicon with Q8 hyperconnections, automatic prefill usually uses
wide batches when at least 512 prompt tokens remain after prefix-cache reuse.
High-memory iPads use a 128-token threshold and can run 2,048-row live
batches when memory permits. Wide live prefill uses the dense kernels and
parallel PLE reads on these iPads and on Macs with at least 24 GiB of memory.
On high-memory iOS devices resuming a
million-token prefix, wide archive batches start at the saved boundary.
Automatic mode favors narrow prefill for longer replies with a saved
DFlash state. Send `"flash_prefill": "narrow"` or `"flash_prefill": "wide"` to
override the request. `MILLIE_FLASH_WIDE_PREFILL=0` or `1` sets the default.

Flash Preview also supports opt-in DFlash2 on Apple devices. Set `DF_MODEL`
to a compatible DFlash2 GGUF before loading Flash Preview.

```sh
DF_MODEL=/path/to/dflash2-q8.gguf bin/millie-chat /path/to/Millie-2-Flash-preview
```

DFlash defaults to four proposals per round. High-memory iPhones use
raw decode by default when resuming a prefix of at least one million
tokens. Set `MILLIE_FLASH_DFLASH_DRAFT_TOKENS` to an integer
from 1 to 4 to change the proposal count. The target samples using the
request settings. Positive thinking budgets use ordinary generation. A
matching draft state can resume alongside the target prefix. A target-only
million-token prefix can rebuild draft state from at least 2,048 new tokens.

Set `MILLIE_FLASH_DFLASH_OVERLAP=1` to overlap expert reads and computation
in full five-position verification rounds. On high-memory iPhones, the bundled
Q8 profile also uses a larger expert staging plan for short requests when
process memory permits. Requests eligible for that staging plan can reuse
purgeable expert weights within the same session. Each request still restores
its own routing history.

Streaming requests accept a numeric `thinking_budget` (also accepted inside `vllm_xargs`). Zero is the default. A positive budget enables reasoning with `reasoning_effort` set to `low` by default, or explicitly to `high` or `xhigh`. The server streams reasoning in `delta.reasoning_content` and the answer in `delta.content`.

Requests can set the sampling with `temperature` (0 to 2, default 1), `top_k` (an integer, 0 disables it, default 20), `top_p` (0 to 1, default 0.95), `min_p` (0 to 1, default 0) and `presence_penalty` (-2 to 2, default 0). An absent or null field keeps its default. The penalty applies to the last 64 tokens generated in the reply, reasoning included. A value outside its range returns HTTP 400.

On Linux, run `bin/millie-chat /path/to/Millie-2-Flash-Preview-2026-12-05`. On Windows, run `py bin/millie-chat.py C:\models\Millie-2-Flash-Preview-2026-12-05` from the extracted package. Windows selects the CPU kernels supported by the processor. The launcher uses the Vulkan GPU selected by `--device` when available.

The runtime selects weight placement from available GPU memory. Use `--gpu-budget-mib 8192` to target an 8 GiB allocation on a shared card. With limited VRAM, dense layers stay on the GPU and selected experts stream from the host into a reusable GPU cache. Longer prompts need additional KV and compute memory. The allocation target is calibrated for short contexts. For manual control, use one of these configurations:

| Configuration | Options |
| --- | --- |
| GPU compute with a 4 GiB cache for routed experts | `--n-cpu-moe 40 --expert-cache-mib 4096` |
| CPU computation for the first 20 layers’ routed experts | `--n-cpu-moe 20` |
| Offload 24 model layers to the GPU | `--gpu-layers 24` |
| CPU only | `--gpu-layers 0` |

The weight cache is independent of the trained 64-expert routing policy. `/props` reports the active backend, placement, cache size and CPU thread count. Use `--threads N` to set CPU compute threads. The portable Flash engine is based on llama.cpp revision `59b716523f1ba73be12a9f0f51eb4c072b7fa523`.

To build the macOS server from source, run

```sh
cmake -S tools/millie2/apple/flash -B build/flash-mac \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64
cmake --build build/flash-mac --target millie-serve-flash
cmake --install build/flash-mac --prefix "$PWD/flash-mac"
flash-mac/bin/millie-chat /path/to/Millie-2-Flash-Preview-2026-12-05
```

To build the standalone iPhone runtime from the source archive, run

```sh
cmake -S tools/millie2/apple/flash -B build/flash-ios \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/flash-ios --target MillieFlashRuntime
cmake --install build/flash-ios --prefix "$PWD/build/flash-ios-install"
```

Embed and sign `Frameworks/MillieFlashRuntime.framework` in the host.
`Session.h` exposes tokenization, prompt preparation, streamed replies and
cache deletion. Pass the first GGUF shard, the framework's bundled
`metal-profile.json` and a writable cache directory scoped to the installed
weights and router. Serialize requests to the session. Use the same
`conversationId` across turns and set `cacheTurn` to save the user turn
during generation.

### Connect Millie CLI

With the local server running, open a second terminal in the extracted runtime
directory. This example connects the published Millie CLI 0.1.1 to Q3 on Linux.

```sh
export MILLIE_MODELS="$PWD/share/millie2/millie-models.json"
millie --local-provider vllm -c model=millie-2-q3 \
  -c vllm.base_url=http://127.0.0.1:28297/v1 \
  -c vllm.served_model=millie-2-q3 -c model_context_window=32768
```

Set both `model` and `vllm.served_model` to the ID reported by
`GET /v1/models`. Use `millie-2-ternary` for Ternary,
`millie-2-flash-preview` for Flash Preview, and
`llmsforall/Millie-Qwen4-35B-A3B-Q4` for Millie-Qwen4. The
`MILLIE_MODELS` setting selects the Runtime package's catalog, which
includes these models. For a custom port or context length, use the
values from your server. Millie CLI calls its connection to an
already-running chat server `vllm`.

### Server options

The desktop chat servers support streaming and non-streaming requests at
`/v1/chat/completions` and `/v1/responses`. Both accept function tools and
tool results. Responses stored on the server can be continued with
`previous_response_id` during the same server session.

For a browser client, pass its exact origin to the launcher, for example
`--cors-origin http://localhost:3000`. Browser access is opt-in. Streaming
chat accepts `max_completion_tokens` as an alias for `max_tokens`. If both
are supplied, `max_tokens` takes precedence. Without either, a Flash reply
may continue to the end of the context. Q3 and Ternary default to at most 4,096
reply tokens. On Apple with streamed attention, an explicit output limit can be
as high as 262,144 tokens as long as the prompt and reply fit in the context.
Apple native attention allows 4,096 tokens for the prompt and reply combined. When generation reaches the limit, the
final event reports `finish_reason: "length"`. During a long
prefill, the server sends an SSE keep-alive comment every 15 seconds.


On Linux, the Vulkan default uses native sparse selection. To
stream the attention cache, run the launcher with `--attention streamed`
and `--kv host`. The model processes the full prompt, then uses lookahead
during decode to admit historical four-token K/V blocks to a bounded GPU
cache. Each attention layer selects its active blocks from that cache and
the current block. Expert streaming and MTP remain enabled.

The server reports the active model and context window at `GET /props`.
The `runtime` field identifies the backend, attention mode and YaRN factor.
On Vulkan it also reports the MTP draft count, expert and K/V backing,
and the allocated residency blocks per layer when streaming. Each block
holds four tokens. Short contexts use a smaller bank automatically. Contexts
up to 4,096 tokens complete before streamed selection starts.

For 64K resident tokens per layer and a +0.5 standard-deviation residency
bias, pass `--resident-tokens 65536 --bias-std 0.5`. The default fixed
Vulkan streaming profile uses 4,096 tokens and +2. A 16K profile uses
`--resident-tokens 16384 --bias-std 1`. The unscaled context window is
262,144. To allocate one million tokens on Vulkan, add
`--context 1000000 --yarn-factor 4`.

On macOS, `--attention native` and `--attention streamed` select the K/V path.
`--yarn-factor` controls context extension independently. For example,
`--attention streamed --resident-tokens 65536 --bias-std 0.5` keeps the native
262,144-token limit and sets the per-layer residency target and bias. Add
`--yarn-factor 4` to configure the one-million-token limit.

On Linux, `--experts disk` reads experts on demand and `--experts ram` loads
their backing into system RAM. Both stream active experts to the GPU. The native sparse selector supports
`--kv host` and `--kv gpu`. The streamed selector uses host backing for cold
K/V and bounded GPU residency. Both use the release MTP head. The default
32,768-token native server uses a
7,424 MiB allocation budget with Q3 and a 12,288 MiB budget with Ternary.
For a smaller GPU, use `--gpu-budget-mib 5120` or `6144`. The
runtime keeps the same number of logically resident experts and places more
of their weights in host RAM. Decode can reuse the GPU space that held
the prefill expert bank. The allocation budget excludes the GPU driver's
own allocations and other applications. These configurations were exercised on an RTX PRO 6000 Blackwell with software
allocation caps. The server reuses completed prefill batches when the next conversation starts with the same tokens. It keeps one conversation prefix in memory per server and reports the reused token count in the final streaming usage record. Set `MILLIE_VULKAN_PROMPT_CACHE=0` before starting the server to disable reuse.
Use `--port` to change the localhost port.

The server reports the configured context limit at `/props` in
`default_generation_settings.n_ctx`. Set Millie CLI's `model_context_window`
to that value.

On Vulkan, `--context` sets the allocated token capacity and `--yarn-factor`
selects the rotary basis independently of `--kv` and `--experts`. The native
basis covers 262,144 tokens, factor 2 covers 524,288 and factor 4 covers
1,000,000, including output. For example, `--context 65536 --kv host` keeps the K/V backing
in host RAM at native positions. Add `--attention streamed` to enable
residency-biased selection and its GPU cache. For longer text, `--context 1000000 --yarn-factor 4
--kv host` allocates the extended context. GPU and host memory requirements
grow with the configured capacity. The launcher adds the K/V and index storage
required by the requested capacity to its default GPU budget. An explicit
`--gpu-budget-mib` takes precedence. The standalone runner reads the same
factor from `MILLIE_YARN_FACTOR`.

## Text prompts

Install `requirements.txt` for the optional host-side tokenizer helper. Use the
verified Millie 2 tokenizer and the model's chat template. The template is
optional when the input already contains the model's prompt formatting.

```sh
python3 tools/millie2/prompt.py --tokenizer "$TOKENIZER_JSON" \
  encode prompt.txt prompt.json --chat-template "$CHAT_TEMPLATE"
python3 tools/millie2/prompt.py --tokenizer "$TOKENIZER_JSON" \
  decode /tmp/millie-mac-q3.json
```

Pass the resulting JSON to the Mac launcher with `--fixture`, the Android
launcher with `--prompt`, or copy it to `millie-request.json` on iPhone.
The Vulkan runner accepts the same file as its token input. Pass the matching MTP directory for two-token speculative
decoding. An explicit `draft_tokens` in the request overrides that default. Decode the runner's single-request JSON output with
the same `prompt.py decode` command.

## Q3 and Ternary context and YaRN

Streamed attention controls KV residency. YaRN selects the rotary scaling
factor independently and defaults to 1 (native 262,144-token context).
A factor of 2 allows up to 524,288 tokens and a factor of 4 allows up to
1,000,000 tokens in the streaming runners, counting input and generated tokens.
Device memory, backing storage, and the runner's own limits still apply.

On Mac and iPhone, set `"yarn_factor": 4` in the streaming request to opt into
the 1M configuration. A request containing only `"stream_attention": true`
uses streaming at the native context length. On RedMagic, use
`--yarn-factor 4` alongside Q3's `--stream-attention` when needed. Ternary
uses its own attention profile and accepts the same YaRN option.
On Apple, the optional `kv_profile` object sets `resident_tokens_per_layer`
and `bias_std`. The default is 4,096 tokens and a bias of 2. For a 64K
resident set with a bias of 0.5, use
`"kv_profile": {"resident_tokens_per_layer": 65536, "bias_std": 0.5}`.
When restoring a prefix, use the same residency profile and YaRN factor
that were used to create it.
The near-million-token benchmark prefixes use factor 4.

## Apple Silicon Mac

Set `MLX_ROOT` to the native MLX installation containing `include/mlx/mlx.h`,
`lib/libmlx.dylib` and `lib/mlx.metallib`. The initial builds used arm64 MLX
0.30.4. The packaged binaries target macOS 26 and later.

```sh
cmake -S tools/millie2 -B build/millie2-mac \
  -DCMAKE_BUILD_TYPE=Release -DMILLIE_MLX_ROOT="$MLX_ROOT"
cmake --build build/millie2-mac
cmake --install build/millie2-mac --prefix "$PWD/millie2-mac"
millie2-mac/bin/millie-chat /path/to/Millie-2-Q3
python3 tools/millie2/apple/run.py --runner build/millie2-mac/millie-run \
  --model "$Q3_GGUF" --steps 8 --output /tmp/millie-mac-q3
python3 tools/millie2/apple/run.py --runner build/millie2-mac/millie-run \
  --quant ternary --model "$TERNARY_GGUF" --steps 8 --output /tmp/millie-mac-ternary
```

On macOS, `millie-chat` and `millie-run-streaming` automatically select the
Mac-optimized Q3 engine. Both native and streamed attention use its expert
kernels and overlapped weight reads. Ternary uses its own Metal path.
The default expert profile uses 32 resident experts for Q3 or 48 for Ternary,
with +1.5 expert admission bias. To reproduce the faster Q3 operating point
from the native-attention Mac sweep, run
`millie-chat /path/to/Millie-2-Q3 --attention native --resident-experts 16 --expert-bias 3`.
These options change expert routing. The attention options `--resident-tokens`
and `--bias-std` independently control K/V residency.

For repeatable sampled responses, the macOS chat endpoint accepts an unsigned
32-bit `seed` (default 42). When thinking is enabled, `reasoning_effort` accepts
`low` (default), `medium`, or `xhigh`. The Mac sweep used `xhigh`, a 512-token
output limit, and seeds 42 and 48 for its two prompts.

The macOS chat endpoint also accepts `temperature` (0 to 2, default 1), `top_k`
(an integer, 0 disables it, default 20), `top_p` (0 to 1, default 0.95), `min_p`
(0 to 1, default 0) and `presence_penalty` (-2 to 2, default 0). An absent or null
field keeps its default, and a request without any of them uses the release sampler
unchanged. `temperature` 0 selects the most likely token. The penalty applies to the
last 64 tokens generated in the reply, reasoning included. A value outside its range
returns HTTP 400.

The installed Mac programs load their libraries from the sibling `lib/` directory.

Use `millie-run-streaming` for the Apple disk attention path. The JSON
request accepts `prompt_ids`, `quant` and `max_tokens`. The program writes a
report and uses a disposable subdirectory of the scratch path. Set
`"save_prefix": "my-prefix"` to save a streamed prompt in `SCRATCH/prefixes`.
Set `"load_prefix": "my-prefix"` with the same prompt or a prompt that begins
with those tokens to reuse it. To continue a saved +1.5 prefix with +3 expert
routing, set `"load_prefix_expert_bias": 1.5` and `"expert_bias": 3`. The runtime
checks the saved bias and applies the new bias to the prompt suffix and generated
tokens. For performance measurements, set
`"profile_decode": true` to log model-weight bytes read during decode,
streamed K/V I/O counters, and Apple’s thermal state before and after decode.
`decode_seconds` includes sampling and excludes prompt processing.

```sh
build/millie2-mac/millie-run-streaming "$Q3_GGUF" tools/millie2/apple \
  prompt.json /tmp/millie-kv /tmp/millie-mac-streaming.json
```

### Millie CLI on Mac

Build the `millie-serve` target and export tokenizer tables from the same
model release. The server listens on loopback and accepts streamed text chat
with tool calls. It uses the model's bundled sampling policy.

```sh
cmake --build build/millie2-mac --target millie-serve
python3 tools/millie2/apple/export_tokenizer.py \
  "$MODEL_RELEASE/tokenizer.json" /tmp/millie2-tokenizer
build/millie2-mac/millie-serve "$Q3_GGUF" tools/millie2/apple \
  /tmp/millie2-tokenizer "$MODEL_RELEASE/chat_template.jinja" \
  /tmp/millie2-chat q3 1 28297
```

In Millie CLI's `config.toml`, set the provider and server alias.

```toml
model_provider = "vllm"
model = "millie-2-q3"
model_context_window = 262144

[vllm]
base_url = "http://127.0.0.1:28297/v1"
served_model = "millie-2-q3"
```

For Ternary, use its release directory and GGUF, pass `ternary` to the
server, and set both `model` and `served_model` to `"millie-2-ternary"`.
The Millie CLI catalog must include these model entries. For an existing
CLI binary, point `MILLIE_MODELS` to the updated `millie-models.json`.
The macOS streamed server saves a matching user-turn prefix longer than 4,096 tokens in its scratch directory. During Q3 chat it can also keep a more recent checkpoint at a completed prefill batch as tool results arrive. Each request resumes from the longest saved prefix that matches its token IDs. An edit before both checkpoints starts a fresh prefill. The final streaming usage record reports the number of cached prompt tokens.
Give each server instance its own scratch directory.

## Linux Vulkan

To build the standard Linux runner and chat server from source, install a
Vulkan SDK with `glslc`, ICU development libraries, CMake and a C++17 compiler.
From the repository root run

```sh
cmake -S tools/millie2 -B build/millie2-linux -DCMAKE_BUILD_TYPE=Release
cmake --build build/millie2-linux --parallel
cmake --install build/millie2-linux --prefix "$PWD/millie2-linux"
millie2-linux/bin/millie-chat /path/to/Millie-2-Q3
```

The executables are in `build/millie2-linux/vulkan` alongside the compiled
shaders. Use `-DMILLIE_VULKAN_CHAT=OFF` to build the standalone runner without
the ICU dependency.

The standalone Vulkan runner supports Millie 2 Q3 and Ternary on Linux. It
uses the release GGUF and manifest. The build requires a C++17 compiler and
a Vulkan SDK with `glslc`. Set `DEVICE` to the Vulkan device index.

```sh
export MILLIE_VULKAN_BUILD="$PWD/build/millie2-vulkan"
export VULKAN_HEADERS="$VULKAN_SDK/include"
export VULKAN_LIBRARY="$VULKAN_SDK/lib/libvulkan.so.1"
export GLSLC="$VULKAN_SDK/bin/glslc"
tools/millie2/vulkan/build.sh
jq '.prompt_ids' prompt.json > /tmp/millie-prompt-ids.json
"$MILLIE_VULKAN_BUILD/run-model" "$DEVICE" "$MODEL_GGUF" \
  "$MODEL_RELEASE" "$MILLIE_VULKAN_BUILD" 4096 /tmp/millie-prompt-ids.json 32 \
  "$MODEL_RELEASE/release-sampling-policy.json" "$MODEL_RELEASE/mtp"
```

The Vulkan runner supports the release sampling policy and MTP head, RAM-
and NVMe-backed expert weights, and optional host-backed target K/V.
See [Vulkan runner options](vulkan/README.md) for commands and benchmark controls.

## RedMagic Android

This ARM64 package runs on the RedMagic NX819J with the Hexagon v85 DSP. Start in the unpacked runtime directory on a Mac or Linux host with Python 3 and Android platform-tools (`adb`). Enable USB debugging on the phone, connect it, and approve the host when Android asks. The commands below run in the host shell.

Q3 and Ternary run on the NX819J with this command-line package and their matching Hexagon prepacks.

### Choose a model and phone

Run `adb devices -l` and choose the serial of the NX819J listed as `device`. Download the complete matching model release on the host, including its `mtp/` directory for speculative decoding.

| Model | Peak model storage during setup | Installed directory including MTP |
| --- | ---: | ---: |
| Millie 2 Q3 | 104.1 GB | about 57.9 GB |
| Millie 2 Ternary | 71.4 GB | about 47.9 GB |

These are decimal GB. Leave additional room for the runtime and attention cache.

```sh
SERIAL='YOUR-REDMAGIC-SERIAL'
QUANT=q3
MODEL_DIR='/path/to/Millie-2-Q3'
RUNNER=bin/millie-run
REMOTE="/data/local/tmp/millie2-$QUANT"
```

For Ternary, set `QUANT=ternary`, `MODEL_DIR` to the Ternary download, `RUNNER=bin/millie-run-ternary` and `REMOTE=/data/local/tmp/millie2-ternary`.

### Install once

Choose a new device directory for `REMOTE`. From the extracted runtime package, run

```sh
python3 share/millie2/android/install.py --device "$SERIAL" --quant "$QUANT" \
  --model-dir "$MODEL_DIR" --remote "$REMOTE"
```

The installer builds and verifies the Hexagon expert pack, then reclaims the duplicated blocks in the phone’s copy of the GGUF. Keep the installed files together. The phone’s `model.gguf` is sparse and requires its matching `experts.bin` and `experts.json`. Use `adb -s "$SERIAL" shell du -sk "$REMOTE"` to see the space actually allocated. Keep the original Hugging Face download on the host for other platforms or reinstalls.

If the host loses its connection during installation, reconnect and check the temporary directory printed at startup. An interrupted installation can leave that directory behind. Remove that specific staging directory before retrying.

### Generate and read an answer

The package includes a short tokenized prompt. The launcher stages the executable and prompt and writes a JSON report on the host. Choose a fresh report filename on each run.

```sh
python3 share/millie2/android/run.py --device "$SERIAL" \
  --quant "$QUANT" --runner "$RUNNER" \
  --remote-model "$REMOTE/model.gguf" --remote-manifest "$REMOTE/manifest.json" \
  --remote-libraries "$REMOTE/lib" --remote-prepack "$REMOTE/experts" \
  --remote-mtp-assets "$REMOTE/mtp" --steps 8 --output "$QUANT-first.json"

python3 -m venv .venv
.venv/bin/python -m pip install -r share/millie2/requirements.txt
.venv/bin/python share/millie2/prompt.py --tokenizer "$MODEL_DIR/tokenizer.json" \
  decode "$QUANT-first.json"
```

For a full answer to your own prompt, save the text to `question.txt` and prepare a chat fixture:

```sh
.venv/bin/python share/millie2/prompt.py --tokenizer "$MODEL_DIR/tokenizer.json" \
  encode question.txt question.json --chat-template "$MODEL_DIR/chat_template.jinja" --no-thinking
```

Repeat the launch command with `--prompt question.json --steps 64` and a new output filename, then decode that report. Passing `--remote-mtp-assets` enables the recommended MTP decode path for both models. Omitting it selects serial generation.

For Q3, `--stream-attention` enables fresh streamed prefill. Context extension is independent. The default YaRN factor of 1 supports 262,144 tokens. Pass `--yarn-factor 4` to extend to 1,000,000 tokens. An imported prefix requires its matching full prompt and the same YaRN factor used when saving it. See `python3 share/millie2/android/run.py --help` for prefix and decode timing options.

### Build from source

Use Android NDK r27b and target arm64-v8a, API 31. Supply the matching Millie
Hexagon ggml headers and built libraries, plus Khronos OpenCL headers. The
RedMagic NX819J Q3 tests used the native3-prefillpair-v2 Hexagon backend and its v85 DSP
library. Treat the host and DSP libraries as a matched set.

Build the bundled backend on an x86-64 Linux host with Android NDK r29 and the
Hexagon SDK 6.7.0.0 and tools 21.0.04 installed. Set `HEXAGON_SDK` and
`HEXAGON_TOOLS` to those directories.

```sh
cmake -S tools/millie2/android/backend -B build/millie2-hexagon -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=30 \
  -DGGML_HEXAGON=ON -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=ON \
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
  -DHEXAGON_SDK_ROOT="$HEXAGON_SDK" -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS"
cmake --build build/millie2-hexagon
cmake --install build/millie2-hexagon --prefix "$GGML_INSTALL"
```

Use `$GGML_INSTALL/include` and `$GGML_INSTALL/lib` for the runner's GGML include
and library directories. The OpenCL header checkout used for the runner was
Khronos OpenCL-Headers commit `82f60316cc142e7b21dc1d8983b26de18858fbd9`.

```sh
cmake -S tools/millie2 -B build/millie2-android \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=31 -DANDROID_STL=c++_static \
  -DMILLIE_ANDROID_GGML_INCLUDE="$GGML_INCLUDE" \
  -DMILLIE_ANDROID_GGML_LIB="$GGML_LIB" \
  -DMILLIE_OPENCL_HEADERS="$OPENCL_HEADERS"
cmake --build build/millie2-android
```

Stage the model, the Q3 manifest from `apple/assets/manifest.json`, and the
matched backend libraries in the device's test directory. Build the Q3 native
prepack there with `millie-prepack-q3 MODEL MANIFEST OUTPUT_PREFIX`. The
prepack records model size and modification time, so generate it against the
actual file being used on the device. The launcher expects the absolute remote
paths. `REMOTE_PREPACK` is the prefix shared by the `.json` and `.bin` files.

```sh
python3 tools/millie2/android/run.py \
  --runner build/millie2-android/millie-run \
  --remote-model "$REMOTE_MODEL" --remote-manifest "$REMOTE_MANIFEST" \
  --remote-libraries "$REMOTE_LIBRARIES" --remote-prepack "$REMOTE_PREPACK" \
  --remote-mtp-assets "$REMOTE_MTP_ASSETS" \
  --output /tmp/millie-redmagic-q3.json
```

MTP speculative decoding is the recommended RedMagic setup for Q3 and
Ternary. Both use up to three draft tokens per round, the setting used for the
RedMagic phone benchmarks. Stage the matching model release's `mtp/` directory on the device
and pass its absolute path as `REMOTE_MTP_ASSETS`. Omit
`--remote-mtp-assets` to run serial decoding. Use `--stream-attention` for
fresh Q3 prefill with streamed attention. Add `--remote-prefix "$REMOTE_PREFIX" --prompt "$FULL_PROMPT_JSON"`
to continue from a compatible saved streaming prefix. For the included benchmark instructions, pass `--yarn-factor 4` with a 4× prefix. The prompt must start
with the prefix's exact input token IDs. The app-side prefix export and draft
head assets must match the model. Imported Q3 prefixes use the REDMAGIC
paper's three-layer early selection and rolling queue of 32 K/V reads.
The draft model starts at the prompt suffix. The runner uses a fresh device
directory for each result and its writable KV files. For a prefix generated entirely by
the RedMagic runner, use `--save-native-prefix` with a new output directory
and `--remote-native-prefix` with the same prompt to restore it.

The REDMAGIC Q3 million-token result measures 128 generated tokens after
prefix restoration and prompt prefill. The paper run paused before timed
decoding until the phone's skin sensor was about 31 °C and all three CPU
clusters were at their full frequency limits. To reproduce that timing, pass
`--remote-decode-gate "$REMOTE_GATE"` with an unused absolute device path.
After the runner prints `Decode ready`, check the thermal conditions and run
`adb shell touch "$REMOTE_GATE"` to begin timed decoding. Use a fresh gate
path for each run. On the NX819J, `--redmagic-fast-selectors` pins the imported
Q3 prefix's selection workers to cores 3–7. Omit it to use the paper's
eight-worker configuration.

The separate `millie-run-ternary` target builds against the same SDK interface.
Use it with the launcher and `--quant ternary` plus the matching ternary
model, manifest, DSP libraries, and prepack prefix. Generate the ternary
prepack with `millie-prepack-ternary MODEL MANIFEST OUTPUT_PREFIX`. The
physical-device smoke test used the Android instrumentation app and the existing
ternary assets in its app container. Both serial and speculative decoding
passed from a fresh prompt. The same app also passed speculative decoding
from the restored 989,693-token ternary prefix. With an imported Ternary
prefix and MTP enabled, the launcher limits the draft head to the first
131,072 vocabulary entries plus special tokens, as in the paper run. The Ternary million-token paper replay used the draft head distributed with Q3. To reproduce it, keep the Ternary target model and point `--remote-mtp-assets` at the Q3 `mtp/` directory on the phone. For ordinary Ternary inference, the installer stages the head included in the Ternary download.
The target still uses the full vocabulary for verification and sampling.

## iPhone

For an on-device chat example, see [the Millie iPhone example](apple/tutorial/README.md).

The Xcode target requires an iPhoneOS MLX archive and its Metal library. The
local test build used MLX commit `2f324cc3b200700b422db4811ae3ff8bd5bf48b4` with
the changes in `apple/ios/mlx-iphoneos.patch`. The patch selects the iPhoneOS
shader compiler, configures the MLX task queue, and fixes external-buffer
residency cleanup.

From the Millie Runtime source root, set `YOUR_BUNDLE_ID` to a unique bundle identifier for your team. Apply the patch to the pinned MLX checkout, then build the archive
and shaders using Xcode's iPhoneOS SDK and Metal Toolchain.

```sh
git clone https://github.com/ml-explore/mlx.git build/mlx-source
IOS_MLX_SOURCE="$PWD/build/mlx-source"
git -C "$IOS_MLX_SOURCE" checkout 2f324cc3b200700b422db4811ae3ff8bd5bf48b4
git -C "$IOS_MLX_SOURCE" apply "$PWD/tools/millie2/apple/ios/mlx-iphoneos.patch"
cmake -S "$IOS_MLX_SOURCE" -B build/millie2-mlx-ios \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DMLX_BUILD_PYTHON_BINDINGS=OFF -DMLX_BUILD_TESTS=OFF \
  -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_BENCHMARKS=OFF -DMLX_BUILD_GGUF=OFF \
  -DMLX_METAL_JIT=ON -DCMAKE_C_FLAGS="-march=armv8.2-a+fp16" \
  -DCMAKE_CXX_FLAGS="-march=armv8.2-a+fp16 -DFMT_CONSTEVAL="
cmake --build build/millie2-mlx-ios
```

The outputs are `libmlx.a` and `mlx/backend/metal/kernels/mlx.metallib` inside
`build/millie2-mlx-ios`.

```sh
cmake -S tools/millie2 -B build/millie2-ios -G Xcode \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 \
  -DMILLIE_IOS_MLX_INCLUDE="$IOS_MLX_SOURCE" \
  -DMILLIE_IOS_MLX_ARCHIVE="$PWD/build/millie2-mlx-ios/libmlx.a" \
  -DMILLIE_IOS_METALLIB="$PWD/build/millie2-mlx-ios/mlx/backend/metal/kernels/mlx.metallib" \
  -DMILLIE_IOS_BUNDLE_ID="$YOUR_BUNDLE_ID"
open build/millie2-ios/Millie2Runner.xcodeproj
```

Select your development team and a physical iPhone in Xcode. The benchmark
build used the Increased Memory Limit entitlement. Configure with
`-DMILLIE_IOS_INCREASED_MEMORY=ON` when signing with a provisioning profile
that grants it. Install the app and tap **Choose GGUF…** to open a model in place
from Files. After the app validates the file, **Run saved model** reopens it
using the access granted by Files. The app remembers one file per quantization.
The app also starts automatically when its own `Documents/model.gguf` exists.
To start an external model automatically on launch after the first selection,
set `run_saved_model` to `true` in the request. To customize the run,
place `millie-request.json` in Documents with optional `quant` (`q3` or
`ternary`), `prompt_ids`, `max_tokens`, `resident_experts`, `expert_bias`, `stream_attention`, and `yarn_factor` fields. The increased-memory build defaults to the model’s 32 or 48 resident experts. For native attention without that entitlement the app defaults to 16. Streaming can also accept `load_prefix` and
`save_prefix`, with prefixes stored in `Documents/streaming/prefixes`. The app
writes `Documents/millie-smoke.json`. Streaming is opt-in and uses temporary
on-device storage. The separate iPhone app passed ternary inference with a fresh
4,200-token streamed prefill.

### Ask a question on iPhone

The app accepts a request file and shows a JSON report. The request defaults to
Q3. For Ternary, set `"quant": "ternary"` **before choosing the GGUF** so the
app validates the matching model and saves access under the correct name.

From the runtime source root on your Mac, set `MODEL_DIR` to the complete
downloaded Ternary directory (or use the Q3 directory and set `QUANT=q3`).
Use a fresh work directory for this example.

```sh
MODEL_DIR="/path/to/Millie-2-Ternary"
QUANT=ternary
WORK=$(mktemp -d)
python3 -m venv "$WORK/venv"
PY="$WORK/venv/bin/python"
"$PY" -m pip install -r tools/millie2/requirements.txt
printf '%s\n' 'Write a two-line poem about rain.' > "$WORK/question.txt"
"$PY" tools/millie2/prompt.py --tokenizer "$MODEL_DIR/tokenizer.json" \
  encode "$WORK/question.txt" "$WORK/prompt.json" \
  --chat-template "$MODEL_DIR/chat_template.jinja" --no-thinking
"$PY" - "$WORK" "$QUANT" <<'PYTHON'
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
request = json.loads((work / "prompt.json").read_text())
request.update(quant=sys.argv[2], max_tokens=64, run_saved_model=True)
(work / "millie-request.json").write_text(json.dumps(request))
PYTHON
```

Install the app first. Connect your iPhone to the Mac, run
`xcrun devicectl list devices`, and set `DEVICE` to **that iPhone's identifier**.
Use the bundle ID you signed in Xcode. The following command replaces the app's
current request file.

```sh
DEVICE="your-iphone-identifier"
xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer \
  --domain-identifier "$YOUR_BUNDLE_ID" --source "$WORK/millie-request.json" \
  --destination Documents/millie-request.json
```

Make the matching GGUF available locally in Files on the iPhone. Open the app,
tap **Choose GGUF…**, and select that file. The app reads it in place. For
subsequent requests, tap **Run saved model**. When the on-screen report shows
`"complete": true`, copy it back and decode the answer on the Mac:

```sh
xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer \
  --domain-identifier "$YOUR_BUNDLE_ID" --source Documents/millie-smoke.json \
  --destination "$WORK/millie-smoke.json"
"$PY" tools/millie2/prompt.py --tokenizer "$MODEL_DIR/tokenizer.json" \
  decode "$WORK/millie-smoke.json"
```

## Local verification

| Target | Check | Result |
| --- | --- | --- |
| Apple Silicon Mac | Standalone Q3 GGUF and 87-token prompt | 8 sampled tokens |
| Apple Silicon Mac | Ternary GGUF and 87-token prompt | 8 sampled tokens |
| Apple Silicon Mac | Q3 fresh streamed prefill | 4,200 prompt tokens, 4 sampled tokens, disk KV active |
| RedMagic | Q3 serial and speculative decoding with 87-token prompt | 8 sampled tokens in each run |
| RedMagic | Q3 speculative decoding with streamed attention and a restored prefix | 989,737 total prompt tokens, 8 sampled tokens, exact final history and disk extents. The bundled backend matched all 8 output IDs. |
| Apple Silicon Mac | Ternary fresh streamed prefill | 4,200 prompt tokens, 4 sampled tokens, disk KV active |
| Apple Silicon Mac | Saved Q3 stream prefix | Restored 4,200 tokens and matched all 4 sampled IDs |
| Apple Silicon Mac | Millie CLI with release Q3 and Ternary | Both completed a shell tool call and follow-up with cached prompt reuse |
| Linux Vulkan on RTX PRO 6000 | Release Ternary and its MTP head | Serial and speculative harnesses matched all 64 generated IDs. The accepted-prefix rollback check passed. |
| Linux Vulkan on RTX PRO 6000 | Ternary expert weights in RAM and on NVMe | Both matched all 16 output IDs against the same early-routing reference. GPU allocations fell from 24.9 GiB to 5.8 GiB in the harness. |
| Linux Vulkan on RTX PRO 6000 | Ternary with RAM- or NVMe-backed experts, host target K/V, and MTP | Both paths matched greedy decode through 192 generated IDs on a 65,536-token prompt. Device-local allocations peaked at 8.73 GiB. |
| Linux Vulkan on RTX PRO 6000 | Q3 release sampling with RAM- or NVMe-backed experts, host target K/V, and MTP | Both paths matched serial sampling through 128 generated IDs on a 65,384-token chat prompt. Device-local allocations peaked at 10.24 GiB. |
| RedMagic | Fresh Q3 streamed prefill | 4,200 prompt tokens, 4 sampled tokens, exact final history and disk extents |
| RedMagic | Saved Q3 stream prefix | Restored the 4,200-token prefix and matched all 4 sampled IDs |
| RedMagic | Q3 with the bundled Hexagon backend built from source | 87 prompt tokens, 8 sampled tokens, exact final history and disk extents |
| RedMagic | Ternary serial and speculative generation through the shell launcher | 87 prompt tokens, 8 sampled tokens per run, exact final history and disk extents |
| RedMagic | Ternary speculative generation from restored prefix | 989,737 prompt tokens, 8 sampled tokens, exact final history and disk extents |
| iPhone 18 Pro | Q3 GGUF opened in place in the separate app | 87 prompt tokens, 8 sampled tokens, 16 resident experts, 3.76 GB peak physical footprint |
| iPhone 18 Pro | Ternary GGUF opened in place with fresh streamed prefill | 4,200 prompt tokens, disk attention active, 4 sampled IDs matching Mac, 2.65 GB peak physical footprint |

The long-context RedMagic test restored a previously generated 989,693-token
prefix and prefilled its 44-token suffix. The near-million-token run therefore measures continuation from a staged prefix.
The long-context prompt, prefix, and draft weights are external assets.


## BABILong at about 990,000 tokens

We evaluated the same Q3 checkpoint on the same 64 questions across four
contexts, with 16 questions per context. All reported runs used full-expert prefill
with native attention and matched sampling settings, seeds, and a 49,152-token
output limit. The table compares attention policies during generation on the
server evaluation harness. Answers that reached the output limit count as
incorrect.

| Attention during generation | Correct | Reached output limit |
| --- | ---: | ---: |
| Native attention | 51/64 (79.7%) | 4 |
| Streamed, 64K resident tokens, +0.5σ bias | 54/64 (84.4%) | 5 |
| Streamed, 16K resident tokens, +1σ bias | 47/64 (73.4%) | 6 |

On this sample, the 64K streamed setting answered three more questions
correctly than native attention, and the 16K streamed setting answered
four fewer. The small differences across four contexts warrant caution. This
comparison isolates the generation policies after native prefill. It does not
measure the effect of streaming attention during prefill or isolate the resident
budget from the bias setting.
