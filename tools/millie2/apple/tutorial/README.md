# Millie iPhone example

Run a model on the iPhone, stream replies, and reuse the conversation prefix
across turns. The example uses the same model and prefix-cache engines as
Millie Runtime.

## Build and run

Use the [iPhone build instructions](../../README.md#iphone) to prepare the
pinned MLX archive and Metal library. Obtain `chat_template.jinja` and
`tokenizer.json` from the [Millie-2-Q3 repository](https://huggingface.co/llmsforall/Millie-2-Q3).
Run `python3 tools/millie2/apple/export_tokenizer.py /path/to/tokenizer.json /path/to/tokenizer-assets`,
then copy the template to the same asset directory.

From the runtime source root, configure the Xcode project with those assets.

```sh
cmake -S tools/millie2 -B build/iphone-example -G Xcode \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 \
  -DMILLIE_IOS_MLX_INCLUDE=/path/to/mlx-source \
  -DMILLIE_IOS_MLX_ARCHIVE=/path/to/libmlx.a \
  -DMILLIE_IOS_METALLIB=/path/to/mlx.metallib \
  -DMILLIE_IOS_TUTORIAL=ON -DMILLIE_IOS_INCREASED_MEMORY=ON \
  -Dtutorial_tokenizer_assets=/path/to/tokenizer-assets \
  -Dtutorial_bundle_id=your.team.millie.example
open build/iphone-example/Millie2Runner.xcodeproj
```

Open the generated Xcode project. Select the **MillieTutorial** target, choose
your signing team and a physical iPhone, and run it. The increased-memory
entitlement needs a matching provisioning profile.

Choose a model and tap **Download and load**. If the model files are already
in `Models/owner/repo/revision`, the button says **Load model**. The app checks
files against their pinned size and SHA-256 and reuses verified files.

A build signed for an App Group can set `MillieModelAppGroup` in its Info.plist.
The example can load a complete pinned model from the group's matching
`Models/owner/repo/revision` directory. It keeps the verification receipt and
conversation cache in its own Application Support directory. New downloads
still use the example's private Models directory.

To build the Qwen4 example with the release configuration, extract the
matching `millie-qwen4-ios-example-assets` release archive. Pass
`-Dtutorial_flash_release_framework=/path/to/millie-qwen4-ios-example-assets`
when configuring CMake. A matching `Millie2FlashChat.framework` directory
also works. CMake checks the draft and Metal profile and copies the release
manifest and precompiled Metal kernels. The app builds the Runtime
framework from source. Qwen4 appears in the model picker and uses the
bundled draft automatically. Millie by LLMs for All keeps its model downloads
in private storage.

Use these backend build options when reproducing iPhone release benchmarks.

```sh
-DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BLAS=ON \
-DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16 \
-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON
```

Tap **Try an example prompt** to fill the composer, then send the message.
The Flash runtime reports prefill progress while it prepares a long input.
After a reply, the status shows the time from Send to the first visible text
and the token rate during generation. With a Flash model loaded, choose
**More → Index a text document**, pick a plain text file, and then ask a
question. The document is indexed in the current conversation.

To add a compatible repository, generate a manifest, open **More**, and choose
**Add model manifest**. The script reads Hugging Face metadata and leaves the
model weights on Hugging Face.

```sh
python3 tools/millie2/apple/tutorial/model-manifest.py owner/model \
  --backend flash --entry model-00001-of-00008.gguf > model.json
```

Use `q3` or `ternary` for a checkpoint supported by the Millie 2 backend.
Use `flash` for a model that matches the Flash Preview runtime layout.
Use `--draft draft.gguf` to pin a compatible head from the same repository.
Use `--hyperconnections q8` or `--hyperconnections bf16` when the checkpoint
requires an explicit precision. The runtime otherwise uses its profile default.

## Try the conversation cache

Send an example prompt, then ask a follow-up in the same conversation.
The runtime can reuse the saved prefix when the earlier tokens match.
Open **More → Conversation cache** to choose how the next request uses it.

| Setting | Behavior |
| --- | --- |
| **Reuse cache** | Use a matching saved prefix and update it with this turn. This is the default. |
| **Refresh cache** | Process the prompt from the beginning and save the resulting prefix. |
| **Cache off** | Process the prompt from the beginning and preserve the saved prefix. |
| **Clear cache** | Remove the saved prefix for this conversation. |
