# ggml and llama.cpp overlays

The `ggml` overlay pins the Llavon fork commit used by ime-core. Backend and
vcpkg compatibility changes live on the fork's
`feature/configurable-vulkan-pipeline-cache` branch. Host-only pipeline
preparation is included in fork commit
`80b8081c627deee05ebcf377f64746b58b4b82c7`. The overlay pins
`4b55751aaf6f2558bd5d895fe0472532ad8ed39f`, which also makes Vulkan shader
generation start glslc with posix_spawn and fail the build when any shader
cannot be compiled, instead of leaving shaders out and failing at link time.
The overlay uses that source directly without a local ggml patch.

The `llama-cpp` overlay pins the organization's `llavon-ime/llama.cpp` fork at
`b6a78f93a7c265658eecaad08cde728cc585f91d`, on
`feature/vulkan-pipeline-preparation`. It is based on upstream b9030 and includes
the graph-construction bridge, vcpkg packaging adjustments, and contiguous output
projection. Both overlays consume their forks directly without source patches.
Update these two dependency overlays together:
the bridge uses the new ggml scheduler preparation API.

The fork adds an opt-in contiguous Llama output head. Context
parameters select the first global token ID and output width; input embeddings
and vocabulary IDs stay intact. Weight views are taken before multiplication,
including the matching LoRA B rows while retaining original adapter lookup.
Output allocation, transfer, indexing, and reordering all use the selected width.
Default contexts keep the full vocabulary and existing sampling behavior.
Restricted contexts require custom sampling; ordinary samplers, encoder,
embedding, and optimizer modes are rejected. Rebuild callers with the matching
header and library because the context parameter structure has changed.

Sparse logits use the existing `llama_batch.logits` flags and require no new
llama API. The core selects rows predicting readings, omits fixed literal and
selected-character outputs, and permits KV-only batches with no logits.

The Vulkan backend exposes optional registry functions that configure and save
a persistent pipeline cache. Caching is cross-platform but opt-in: a host must
pass an explicit UTF-8 directory through `CoreConfig::vulkan_pipeline_cache_dir`
before model loading. An empty path performs no cache reads or writes.

The cache envelope identifies the backend schema, GPU vendor/device, driver,
pointer width and Vulkan pipeline-cache UUID. It validates the Vulkan header and
payload checksum before passing data to a driver, ignores files larger than
128 MiB, and replaces cache files with `std::filesystem::rename` from a unique
temporary file in the same directory. Cache failures never prevent inference.

The core saves immediately after Vulkan pipeline preparation and the backend
saves remaining changes during device destruction. Prediction does not write
cache files.

Pipeline preparation builds representative single-sequence graphs for batch
sizes 1 through 8, powers of two up to the microbatch capacity, one/all output
tokens, and short/full KV extents. The scheduler allocates and splits these
graphs, but never copies graph inputs or evaluates CPU splits. Vulkan walks its
existing fusion and kernel-selection logic using a temporary recording context.
Dispatches are skipped and recorded commands are discarded. Submission and
synchronization guards reject accidental execution during preparation.

Where `pipelineCreationCacheControl` is available, each new pipeline is first
created with `FAIL_ON_PIPELINE_COMPILE_REQUIRED`. A successful handle is retained;
only misses are compiled. The cache-only API returns `GGML_STATUS_ABORTED` for
missing pipelines, `GGML_STATUS_FAILED` if probing is unsupported, and never
silently falls back to compilation. Normal preparation permits a regular host
pipeline creation on devices without this feature and reports it as `unprobed`.
`cache_hits` means creation without compilation; the driver may use either the
application cache or its own cache. It is not an application-cache-hit feedback
measurement. Coverage is limited to the prepared shapes; other runtime shapes
can still request additional pipelines normally.

`llama_prepare_pipelines` changes neither KV metadata/data nor evaluation
counters. It currently prepares one sequence at a time. The short-KV simulation
supports the standard KV cache; other memory implementations support only the
full-memory form. Builds with Vulkan tensor-execution diagnostics reject the
preparation API because those diagnostic helpers deliberately execute tensors.

The optional `ime-core-vulkan-prepare-tests MODEL CACHE_DIRECTORY` target checks
cache-only misses, repeated probes, empty/populated KV preservation, multiple
sequence slots and logits against a context that did not run preparation. Run
it twice with the same cache directory to check reuse across processes.

Manual hardware validation is in
`service/tests/vulkan_pipeline_cache_hardware.ps1`. It runs fresh processes
against `ime-core-latency-check` using an explicit cache directory and checks
reuse, corrupt data, incompatible identities, repair, and an unwritable path.
