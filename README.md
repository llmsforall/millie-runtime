# Millie Runtime

Millie Runtime is LLMs For All's inference runtime, built on [llama.cpp](https://github.com/ggml-org/llama.cpp).
It uses expert streaming and attention streaming to run models whose weights and attention cache exceed available memory.
The [Millie 2 paper](https://arxiv.org/abs/2611.41874) describes both methods.
The runtime also uses custom quantization formats for Millie's weights and supports both text and image input.

## Millie-Qwen4

Run [Millie-Qwen4](tools/millie2/README.md#millie-qwen4) from the pinned Hugging Face snapshot with `millie-chat`. The macOS package includes its DFlash draft and vision projector. The [iPhone example](tools/millie2/apple/tutorial/README.md) uses the same Runtime source, model manifest, and draft as the app.

## Millie 2

[Millie 2 Flash Preview](https://huggingface.co/llmsforall/Millie-2-Flash-Preview-2026-12-05) runs on Apple Silicon, iPhone, Linux x86-64 and Windows x86-64. Use the eight published GGUF shards and the trained lookahead router. The macOS runtime defaults to Q8_0 hyperconnections. The runtime supports persistent Q8 KV caching. Apple devices use streamed attention and the Linux and Windows backends use native attention. See the [Millie 2 Flash Preview instructions](tools/millie2/README.md#millie-2-flash-preview).

Download the complete [Millie 2 Q3](https://huggingface.co/llmsforall/Millie-2-Q3) or
[Millie 2 Ternary](https://huggingface.co/llmsforall/Millie-2-Ternary) model directory.
Each includes its matching multi-token prediction (MTP) head.

For desktop inference, extract the runtime archive for your platform. To download
Q3 with the Hugging Face CLI, run this from the extracted runtime directory:

```sh
hf download llmsforall/Millie-2-Q3 --local-dir ./models/Millie-2-Q3
```

Start the server from that directory. On Windows, use PowerShell and run
`py .\bin\millie-chat.py .\models\Millie-2-Q3`. On macOS or Linux, run:

```sh
bin/millie-chat ./models/Millie-2-Q3
```

Leave the server running. In a second terminal, send a first question:

```sh
curl -N http://127.0.0.1:28297/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"millie-2-q3","messages":[{"role":"user","content":"Write a two-line poem about rain."}],"max_tokens":64,"stream":true}'
```

The answer arrives as text fragments in `choices[0].delta.content`, followed by
`data: [DONE]`. Omit `"stream"` to receive one JSON response. For Ternary, start
the server with the Ternary model directory and use `millie-2-ternary` in the
request. The desktop server also supports `/v1/responses` and function tools.

The server listens on `127.0.0.1:28297` and works with Millie CLI. On Linux,
the launcher uses Vulkan, the model’s MTP head, disk-backed experts and host
K/V. On macOS, it uses Metal and streamed attention at the native context
length. See the [Millie 2 guide](tools/millie2/README.md) for CLI configuration,
standalone generation and longer contexts. For phones, follow the
[iPhone source build and first question](tools/millie2/README.md#iphone) or
the [REDMAGIC first run](tools/millie2/README.md#redmagic-android).

## Millie 1.1

1. Download the archive for your platform from [Releases](https://github.com/llmsforall/millie-runtime/releases) and extract it.
2. Download `Millie-1.1-35B-A3B-Ternary.gguf` from [Millie 1.1 Ternary on Hugging Face](https://huggingface.co/llmsforall/Millie-1.1-35B-A3B-Ternary).
3. Open a terminal in the extracted runtime folder and run:

```sh
./bin/llama-cli \
  -m /path/to/Millie-1.1-35B-A3B-Ternary.gguf \
  --jinja --reasoning off \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 \
  --presence-penalty 1.5 --repeat-penalty 1
```

Replace `/path/to/` with your model's location, then type a message to chat.
For thinking, use `--reasoning on --temp 1.0 --top-p 0.95` instead.

For images, also download `Millie-1.1-35B-A3B-vision.gguf` from the same model
page and add these arguments:

```sh
--mmproj /path/to/Millie-1.1-35B-A3B-vision.gguf --image /path/to/photo.jpg
```

The runtime supports ordinary inference and a low-memory mode that keeps a
bounded number of experts resident per layer. Low-memory mode currently
requires Apple Metal. See [low-memory setup](docs/hot-experts.md).

Prefer to build it yourself? See [build instructions](docs/build-millie.md).

## Millie 1

The original Millie 35B-A3B models are available in three sizes on Hugging Face:
[7 GB](https://huggingface.co/llmsforall/Millie-35B-A3B-7GB),
[9 GB](https://huggingface.co/llmsforall/Millie-35B-A3B-9GB), and
[11 GB](https://huggingface.co/llmsforall/Millie-35B-A3B-11GB).

## More information

- [Custom tensor formats](docs/tensor-types.md)
- [Command-line usage](tools/cli/README.md)
- [Local server and API](tools/server/README.md)
- [Millie CLI](https://github.com/llmsforall/millie-cli), a separate application using this runtime
- [Upstream llama.cpp documentation](https://github.com/ggml-org/llama.cpp#readme)

Existing `llama_*` APIs and executable names such as `llama-cli` and
`llama-server` are retained for compatibility.

## License

MIT licensed. See [LICENSE](LICENSE) for the ggml authors' and LLMs For All's
copyright notices and license terms.
