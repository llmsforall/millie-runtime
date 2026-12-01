# Millie 2 Vulkan development runtime

The Linux and Windows Vulkan runtime serves Millie 2 Q3 and Ternary. Start local
chat from an extracted package with `bin/millie-chat /path/to/Millie-2-Q3`
on Linux or `py -3 bin/millie-chat.py "D:\Models\Millie-2-Q3"` on Windows.
The standalone runner accepts token IDs and reports generation, timing and memory
use. Both entry points use the GGUF and manifest from the model release.

Implemented paths include packed dense, Q3 and ternary expert projections,
residual mixers, hashed embeddings, recurrent attention, sparse attention, and packed Q8
Hadamard KV storage. The default path keeps weights on GPU. An optional RAM-backed
path retains embedding tables and expert weights in host memory, transfers only
requested embedding blocks, and maintains packed hot-expert slabs on GPU. Expert
computation still runs on GPU. Disk-backed expert and embedding storage is also
available in chat and standalone inference. Packed target K/V can independently use
system RAM. The chat server can reuse the most recent matching prefill prefix
with offloaded experts. It reports reused tokens in the final streaming usage
record. The standalone session adapter supports portable file snapshots with
fully GPU-resident weights.
The serial forward path serves as a reference for layer-at-a-time batched prefill.

The current kernels require 32-lane Vulkan subgroups with arithmetic and shuffle
support. They have been exercised on NVIDIA Ampere and Blackwell; AMD/Intel portability remains
unverified. Devices exposing the required BF16 cooperative-matrix features use
an additional matrix path for batched dense projections; other devices retain
the vector path. FP16 workgroup matrices group tokens by expert where reuse
justifies it; lightly used experts retain the vector path.
`MILLIE_VULKAN_DISABLE_EXPERT_MATRIX=1` disables that selection for comparisons.
Packed prefill uses a compact token tile when device limits allow it.
`MILLIE_VULKAN_DISABLE_COMPACT_EXPERT_MATRIX=1` selects the wider fallback;
`MILLIE_VULKAN_DISABLE_WIDE_EXPERT_MATRIX=1` disables that wider fallback.
Large prefill chunks can temporarily unpack one expert projection and gather
its inputs for tensor loads when the device reports sufficient spare VRAM.
The scratch is released after prefill. A missing or insufficient budget report
retains the packed kernels; `MILLIE_VULKAN_DISABLE_EXPERT_TENSOR=1` also disables
this path for comparison.
Short reduction dimensions use a lossless GPU group layout. Large batched
dense projections can temporarily decode one weight matrix into BF16 scratch;
the resident weights remain packed. `MILLIE_VULKAN_DISABLE_DENSE_BF16=1`
disables this path for comparisons. Dense generation kernels specialize to loaded tensor dimensions
through Vulkan pipeline specialization. No model-specific shader source or
external shader compiler is needed at runtime.
`MILLIE_VULKAN_DISABLE_SHAPE_SPECIALIZATION=1` selects generic pipelines.
Descriptor bindings are reused across
synchronous submissions; `MILLIE_VULKAN_DISABLE_DESCRIPTOR_CACHE=1` disables
that cache for validation. Per-dispatch parameters use aligned uniform-buffer
slots. Command groups can be reused across decode steps; buffer replacement,
dispatch changes, and descriptor-pool resets invalidate the affected commands.
`MILLIE_VULKAN_DISABLE_COMMAND_CACHE=1` disables command reuse for validation.
`MILLIE_VULKAN_DISABLE_CM2=1` forces the vector path for comparisons.
Supported devices also use matrix attention with FP16 query and reconstructed
Q8 key/value operands, matching the native attention contract, and F32
accumulation. Softmax probabilities retain extra precision through split FP16
components during the value multiplication.
`MILLIE_VULKAN_DISABLE_MATRIX_ATTENTION=1` selects the vector reference path.
Routing and sparse-index projection weights retain their original BF16 storage;
vector and matrix paths expand operands without changing their values.
Generation can load several reduction iterations together while preserving
the accumulation order; `MILLIE_VULKAN_DISABLE_RAW_BLOCK_LOADS=1` selects
the original load schedule.
Routing and expert input conversion share a dispatch;
`MILLIE_VULKAN_DISABLE_FUSED_ROUTE_PREPARE=1` selects separate operations.
The sparse index stores each completed four-token block's 128 reference-key
coordinates in BF16. They already have BF16 precision when produced. A
million-token allocation uses 832 MB for the twelve target indexes and one
draft index. Sparse index scoring uses matrix operations on supported devices.
`MILLIE_VULKAN_DISABLE_QSA_MATRIX=1` selects scalar scoring for comparison.
Sparse-index tail updates, pooled-key normalization, and rotation use fixed
bindings across decode steps. `MILLIE_VULKAN_DISABLE_FUSED_QSA_PREPARE=1`
selects separate preparation operations for comparison.
Wide serial normalization distributes output writes across workgroups while
retaining the same reduction order; `MILLIE_VULKAN_DISABLE_SPLIT_RMS=1` selects
a single output group.
Serial residual updates can share a dispatch with the next normalization,
preserving the intermediate residual and rounding.
`MILLIE_VULKAN_DISABLE_FUSED_RESIDUAL_NORM=1` selects separate operations.
Serial convolution, query/key normalization, and recurrent gate preparation
share one dispatch while preserving convolution history and rounding.
`MILLIE_VULKAN_DISABLE_FUSED_CONV_NORM=1` selects separate dispatches.
Prefill preparation reads combined projections directly for chunks of at least
three tokens, preserving the previous three-token convolution history.
`MILLIE_VULKAN_DISABLE_DIRECT_BATCH_CONV=1` selects separate preparation for
comparison. Residual and mixer operations write directly to their destinations
with the same arithmetic and rounding.

Build with `build.sh`, setting `VULKAN_HEADERS`, `GLSLC`, `VULKAN_LIBRARY`, and
optionally `MILLIE_VULKAN_BUILD`. The build reuses dependency-tracked objects
and shaders; `MILLIE_VULKAN_BUILD_JOBS` selects parallel jobs (default 8).
Test entry points:

```sh
build/test-yarn DEVICE build
build/test-sparse-batch DEVICE build
build/test-metadata
build/test-memory
build/test-split-rms build
build/test-qsa-decode build
build/test-conv-norm build
build/test-batch-conv build
build/test-residual-update build
build/test-residual-norm build
build/test-route-prepare build
build/test-raw-block build MODEL MANIFEST TENSOR
build/test-graph DEVICE build
build/test-replay build
build/test-expert-tensor DEVICE build MODEL MANIFEST TENSOR TOKENS CLUSTERED
build/test-attention DEVICE build build
build/test-selection DEVICE build/qsa_top.spv
build/test-dense DEVICE build/bf16_matrix.spv MODEL.gguf assets/manifest.json TENSOR
build/test-matrix DEVICE build/matrix_cm2.spv MODEL.gguf assets/manifest.json TENSOR
build/test-groups DEVICE build/matrix_g16.spv MODEL.gguf assets/manifest.json TENSOR
build/test-packed DEVICE build/packed_mv.spv MODEL.gguf assets/manifest.json TENSOR
build/run-model DEVICE MODEL.gguf assets build CONTEXT TOKENS.json GENERATE
```

`TOKENS.json` is an array of token IDs, or an object containing `cases`, each with
`name`, `tokens`, and `generate`. The multi-case form resets all model state
between cases without reloading weights and emits one JSON result per case.
A case may specify `prefill_batch` to compare chunk sizes on the same loaded model.

The MTP head supports resident, RAM-backed and NVMe-backed experts, with
either GPU or host target K/V. Pass the release sampling policy to
`run-model` for sampled generation. Add the release's `mtp/` directory as
the last argument to enable speculative decoding.

```sh
MILLIE_VULKAN_GPU_BUDGET_MIB=14336 MILLIE_VULKAN_HOT_EXPERTS=32 \
MILLIE_VULKAN_ROUTING=early MILLIE_VULKAN_ADMISSION_BIAS=1.5 \
MILLIE_VULKAN_HOST_KV=1 MILLIE_VULKAN_SCRATCH_MIB=768 \
MILLIE_VULKAN_PREFILL_BATCH=1024 \
build/run-model DEVICE Millie-2-Q3.gguf assets build 32768 TOKENS.json 128 \
  assets/release-sampling-policy.json assets/mtp
```

This Q3 configuration uses 32 hot experts and host target K/V. For
NVMe-backed experts, pass the GGUF on NVMe and set
`MILLIE_VULKAN_DISK_CACHE_MIB=8192`. Multi-case inputs may set
`sampling_seed`, `draft_tokens` from 0 to 4, and `minimum_margin`.

`MILLIE_VULKAN_EXPERT_BACKING_SLOTS` adds a bounded GPU cache for expert
weights used during prefill. The admission policy and its hot-expert count
continue to govern routing. The cache works with asynchronous early routing
for either RAM- or NVMe-backed experts. The default is zero additional slots.

### Q3 with an 8 GiB GPU allocation cap

Use the shared expert bank and host target K/V when GPU memory is tight. The
shared bank overlaps expert transfers for short batches and reuses one full
layer bank for larger prefill batches. This preserves the routing and packed
weights. The Vulkan device must expose a separate transfer queue and
host-visible coherent memory outside its device-local heaps.

```sh
MILLIE_VULKAN_GPU_BUDGET_MIB=8192 MILLIE_VULKAN_HOT_EXPERTS=32 \
MILLIE_VULKAN_ROUTING=early MILLIE_VULKAN_ADMISSION_BIAS=1.5 \
MILLIE_VULKAN_SHARED_EXPERT_BANK=1 MILLIE_VULKAN_HOST_KV=1 \
MILLIE_VULKAN_DISK_CACHE_MIB=1024 MILLIE_VULKAN_DISK_EMBEDDING_CACHE_MIB=128 \
MILLIE_VULKAN_SCRATCH_MIB=384 MILLIE_VULKAN_PREFILL_BATCH=512 \
MILLIE_VULKAN_HOST_EXPERT_BACKING=1 MILLIE_VULKAN_EXPERT_BACKING_SLOTS=24 \
build/run-model DEVICE /path/on/nvme/Millie-2-Q3.gguf assets build 32768 CASES.json 96 \
  assets/release-sampling-policy.json assets/mtp
```

Set `draft_tokens` to 2 in each case. With SSD-backed experts, the disk
cache and optional pinned host backing slots consume system RAM. Omit both
expert backing variables to disable the pinned cache. For RAM-backed experts,
omit the disk-cache and expert backing variables.

Use RAM-backed experts when system memory can hold the packed weights.
SSD-backed experts reduce the RAM requirement. Their decode speed depends
on storage throughput and how often the requested weights are already cached.

Both Q3 and Ternary have been tested on Linux Vulkan with expert streaming,
host-backed K/V and MTP.

For longer prompts, `MILLIE_VULKAN_HOST_DRAFT_EXPERTS=1` keeps packed draft
expert weights in system RAM. Larger prefill batches require additional GPU
scratch space. Changing the batch size can change sampled output at the same seed.

To benchmark serial against MTP using the same seed and release policy, pass
`["sample-serial", "sample-mtp"]` in the case's `modes` array.

```sh
build/test-mtp-model DEVICE MODEL.gguf assets build 32768 CASES.json 128 assets/mtp sample-mtp assets/release-sampling-policy.json
```

`MILLIE_VULKAN_PREFILL_BATCH` selects the experimental batched prefill size
(2–8192); the default of 1 uses serial execution. These are development harness
controls, not new end-user launch options.
`MILLIE_VULKAN_SCRATCH_MIB` sets temporary GPU scratch space (default 1024 MiB in resident mode);
this adds to resident weights and KV
storage and does not change model precision or context capacity.
Batched matrix attention can reconstruct Q8 cache values into temporary FP16
operands within this scratch allocation. The persistent KV cache remains Q8.
`MILLIE_VULKAN_DISABLE_ATTENTION_HALF_CACHE=1` selects the packed reference path.

`DEVICE` is a Vulkan enumeration index, not a CUDA ordinal. Set
`MILLIE_VULKAN_PCI_BUS` to require the expected PCI bus before device creation.
Use the vendor ICD when multiple Vulkan drivers are installed. CUDA_VISIBLE_DEVICES
does not restrict Vulkan.

`MILLIE_VULKAN_PROFILE=1` records dispatch timings. `MILLIE_VULKAN_TRACE` selects
an intermediate-output directory; `MILLIE_VULKAN_TRACE_POSITION` optionally
restricts tracing to one serial token position. Both perturb timing and must be
disabled for final throughput comparisons.

Packed matrix checks use independent CPU dequantization and double-precision
accumulation. Dense coefficients preserve BF16 rounding and quantized scales
preserve FP16 rounding. Graph checks cover routing ties, recurrent state,
Hadamard transforms, packed KV bytes, attention, normalization, embedding-value
broadcasting, and sparse selection. These are necessary correctness checks, not
a substitute for full-model and server integration tests.

Compare full-model runs using identical input IDs, output count, routing,
cache semantics, concurrency, and GPU. Separate loading, cold prefill, and decode;
record clocks and thermal conditions. Compare unrestricted offloading against the
full-GPU baseline. Compare early-admission offloading against the same admission
policy, since that policy intentionally restricts the local expert choices.

Decode result transfers share the compute submission and queue wait.
`MILLIE_VULKAN_DISABLE_FUSED_READBACK=1` restores the separate transfer for
comparison. With fused readback, execution timing includes the GPU copy and
readback timing measures only the final host memcpy.
`MILLIE_VULKAN_DISABLE_EXPERT_SHAPE_SPECIALIZATION=1` uses the generic
expert prefill pipeline for numerical and performance comparisons.

For batches of at least 4096 tokens, residual updates can prepare the next mixer normalization in the same
dispatch. `MILLIE_VULKAN_DISABLE_BATCH_RESIDUAL_NORM=1` selects the separate
operations. The fused path reserves one residual-sized slice of prefill scratch.

On supported cooperative-matrix devices, recurrent prefill uses 16-token chunks
when scratch space permits. State remains FP32; matrix operands use high and
low half components. `MILLIE_VULKAN_DISABLE_CHUNKED_DELTA=1` selects serial
recurrence. Small batches and insufficient scratch use the serial path.

On devices supporting the 256-invocation BF16 matrix tile, dense prefill uses a
128-by-128 output tile for batches of at least 1024 tokens and projections with
at least 2560 output rows. Smaller batches retain the existing tile. Set
`MILLIE_VULKAN_DISABLE_WIDE_DENSE_MATRIX=1` to use the smaller tile throughout.

Decode attention preparation combines head extraction, RMS normalization, partial
RoPE, and the Hadamard rotation while preserving their rounding boundaries.
`MILLIE_VULKAN_DISABLE_ATTENTION_PREPARE=1` selects the separate operations.

## RAM-backed development runs

The standalone runner exposes the controls below. The packaged chat launcher
sets a tested combination for each model. Use its `--gpu-budget-mib`,
`--experts` and `--kv` options to choose memory placement.

- `MILLIE_VULKAN_GPU_BUDGET_MIB`: enables RAM-backed embeddings and expert caching.
  The budget includes non-expert weights, context state, hot experts, scratch and
  temporary buffers. A 256 MiB allowance is kept for driver overhead. Vulkan
  device-local buffer allocations are counted and rejected before exceeding the
  remaining budget; external driver allocations are measured separately.
- `MILLIE_VULKAN_HOT_EXPERTS`: optional explicit cache size, 10–512 per layer.
  Otherwise the cache size is derived from available budget after fixed storage
  and prefill reserves. An explicit size that cannot fit fails clearly.
- `MILLIE_VULKAN_ROUTING=unrestricted`: default; select the original top ten experts
  and fetch missing weights into cache slots. It preserves full-model routing.
- `MILLIE_VULKAN_ROUTING=early`: use causal early admission, the best-cold-expert
  exemption, deterministic ties, and local selection from the admitted cache.
  `MILLIE_VULKAN_ADMISSION_BIAS` is required explicitly. The Mac phone policy uses
  48 hot experts and bias 1.5; the laptop policy uses 128 and bias 1.0. These policy
  settings are independent of the GPU storage budget.
- `MILLIE_VULKAN_HOST_EMBEDDINGS=1`: offload only the embedding tables, for isolated
  comparisons. Embedding offloading is always enabled when a GPU budget is set.
- `MILLIE_VULKAN_HOST_KV=1` moves the target's packed Q8 attention K/V to pinned
  system RAM. The GPU stages selected K/V rows for decode and can stage a
  populated prefix once per layer for larger prefill chunks. The run uses the
  same sparse attention selector. Selector keys, MTP draft K/V and temporary
  attention scratch remain on GPU. `host_kv_bytes` reports the system-memory
  allocation. The device must expose coherent host-visible memory outside its
  device-local heaps. This option is independent of the expert and embedding
  settings.

RAM-backed mode uses 256 MiB of GPU scratch by default. An explicit
`MILLIE_VULKAN_SCRATCH_MIB` still applies. Start development measurements with
prefill batches of 512 or smaller. With room for additional scratch, explicitly
select a larger batch with `MILLIE_VULKAN_PREFILL_BATCH`; it can reduce prefill
latency. Batch size and scratch must fit alongside the requested hot cache and
context. Scratch-exhaustion errors report required and available bytes.
A budget failure does not silently change context, batch size or routing policy.

Embedding gathering transfers packed quantization blocks and decodes them on GPU,
preserving row boundaries and rounding. All packed host tables remain in ordinary
RAM; this path does not rely on repeated model-file reads during generation.
It therefore still requires enough system RAM for the packed weights plus runtime
memory, even with a small GPU cache.

Early-admission mode pipelines prediction, transfer and computation. A persistent
CPU coordinator reads the next layer's admission result while the compute queue
continues the current layer. Expert weights live in Vulkan-mapped system RAM;
transfers read that storage directly instead of copying each expert through a
second host staging buffer. These host allocations are pinned, so this mode still
requires physical RAM for the expert weights. Embedding tables remain ordinary RAM.

A separate transfer queue is required for this pipeline; devices with only one
queue retain the synchronous same-policy path. Buffers shared across different
queue families use concurrent sharing; semaphores establish visibility before the
consumer reads them. Graph parameter slots, descriptors, command buffers and
synchronization objects stay valid until the corresponding forward pass completes.
The coordinator copies admission readback into CPU memory before selecting experts.

Prefill follows the causal cache trajectory in token order. Two alternating layer
banks let one layer compute while the next is loaded. GPU-resident experts are
copied locally; missing experts transfer directly from RAM. Per-token resident
maps preserve local selection, including deterministic ties. The final hot cache
is refreshed by device copies from the populated bank, retaining it across chunks
and the transition into decode. Reset restores seeded cache order and state.

`MILLIE_VULKAN_DISABLE_ASYNC_OFFLOAD=1` selects the synchronous same-policy
comparison path. Unrestricted routing and the diagnostic resident reference also
use that path. `MILLIE_VULKAN_ASYNC_TRACE=1` emits GPU timestamp intervals for
compute submissions and expert transfers; use an untraced run for throughput.
These intervals describe submissions, not individual-kernel utilization. The
asynchronous path does not emit the synchronous per-dispatch profile.

Per-case harness results include device-local allocation high-water marks, host
weight bytes, transferred embedding/expert bytes, misses and cache size. Wall-clock
timing includes host routing and transfers. Sub-dispatch GPU timings alone do not.
`scratch_peak_bytes` records the scratch high-water mark over the model lifetime.
`first_logits_seconds` measures loaded-model prefill, including batch setup and
teardown; it excludes model loading, reset, tokenization and HTTP overhead.
`prefill_setup_seconds` and `load_seconds` report those measured phases separately.
The first continuation step is distinct from prefill producing the first logits.
If a batch fails during recording, submitted GPU work is drained before releasing
its buffers. Recreate the model after such an error; partial state is not a
completed prefill.

For correctness testing only, `MILLIE_VULKAN_OFFLOAD_REFERENCE=1` keeps the complete
expert banks on GPU while applying the same cache admission/local-selection policy.
This diagnostic deliberately does **not** enforce the requested GPU allocation
budget and requires room for the resident model. It is not a low-memory mode.

Additional checks:

```sh
build/test-host-rows build MODEL.gguf assets/manifest.json
build/test-expert-cache
build/test-offload-transfer build
build/test-offload-route build
build/test-admission build
build/test-async-offload build
build/test-async-route build
build/test-direct-ram build
build/test-graph-cancel build
```

### NVMe-backed weights (Linux harness)

Set `MILLIE_VULKAN_DISK_CACHE_MIB` to enable disk-backed expert and embedding
storage. The model argument must point to the GGUF on the desired storage device.
This uses the existing early-admission routing policy and asynchronous transfer
queue; it does not change expert selection. The model file must remain unchanged
while loaded. Unsupported direct I/O produces an error rather than silently
switching to a buffered, unbounded file-cache path.

- `MILLIE_VULKAN_DISK_CACHE_MIB`: packed-weight cache capacity, 64–65536 MiB.
  This is **not** a limit on total process RAM. Leave space for transfer buffers,
  driver allocations, metadata, and the operating system.
- `MILLIE_VULKAN_DISK_BLOCK_KIB`: read/cache block size, 16, 64, 256 or 1024 KiB;
  default 256. Smaller blocks reduce over-reading but issue more I/O requests.
- `MILLIE_VULKAN_DISK_EMBEDDING_CACHE_MIB`: optionally reserves space within the
  disk-cache budget for embedding reads, using 16 KiB blocks. Use at least
  16 MiB and leave at least 64 MiB for expert blocks. The default is zero.
- `MILLIE_VULKAN_DISK_TRANSFER_MIB`: maximum expert-payload chunk before submitting
  a GPU transfer, 4–512 MiB; default 32. Two fenced staging slots let the next
  disk-read chunk overlap the previous GPU transfer.

By default, packed embedding rows and expert ranges share the cache. Persistent
I/O workers perform aligned direct reads. Cache pages occupy a bounded anonymous
mapping and are reused by LRU eviction. Packed ranges fill the transfer staging
slot directly from that cache; complete host-resident expert or embedding copies
are not retained. Frequently used experts also remain in the existing GPU cache.

The disk path currently requires early routing and a separate transfer queue;
resident-reference and synchronous-offload diagnostics should use the RAM path.
Prefill batch size still matters: smaller batches reduce GPU workspace but may
reload the same layer weights more often. Choose batch, context, GPU cache and
scratch explicitly within the GPU allocation budget.

Harness cases may set `disk_cache_cold: true` to discard the application disk
cache after resetting model state. This preserves initialized GPU hot experts;
it is a cold disk-cache test, not a measurement of starting a new process.
Direct reads bypass the kernel file cache without globally dropping caches.
Per-case disk counters include cache hits/misses, bytes read, cache capacity and
high-water mark. `prefill_memory` captures counters before decode so the two
phases can be analyzed separately. Transfer preparation time includes disk-cache
filling when this path is enabled.

For matched sampling benchmarks, keep the seed, prefill chunk size, routing
policy and hot-expert count fixed. In `test-mtp-model` cases, set
`prefill_chunk` to control prefill and `minimum_margin` to skip drafts whose
two highest logits are close.

Storage checks create and remove a small temporary file in the supplied directory:

```sh
build/test-disk-weights /path/on/nvme
```

For local chat with an SSD-backed GGUF, pass the model directory to the
packaged launcher and use `--experts disk`, the default. Use `--experts ram`
when system RAM can hold the packed expert weights.

### Streamed attention in the standalone runner

Set `attention` to `"streamed"` in a request or an individual case, with
optional `resident_tokens` and `bias_std` fields. Streamed attention
requires asynchronous expert streaming and host-backed K/V. A request can
use the same residency profile with native rotary coordinates or YaRN.
The result's memory counters include resident K/V rows, rows read directly
from the host, and cold four-token blocks fetched into the GPU bank.
