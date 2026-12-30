# Port a kernel on the V100 Megaspeed Honeypot V-12 for DeepSeek (twelve cards)

This guide covers the [package on 1Cat-vLLM](README.md#the-package-on-1cat-vllm). The [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine) has its own kernels.

## Library index

Find the name in an error or trace.
Follow its link for the reference, build and test.
Jump to [Start here](#start-here), [Build one library](#build-one-library), [Bytes to preserve](#bytes-to-preserve) or [Prove the port](#prove-the-port).
A short switch name in an entry inherits the `VLLM_V41_` prefix unless the full name is shown.
The compiler column gives the CUDA release for each recipe or the host compiler for CPU code.

### The 68 libraries in kernels/libraries.toml

| Library | Source folder | Compiler | Entry file |
|---|---|---|---|
| [`v41astra_ops`](#v41astra_ops) | `kernels/v41astra/` | 12.8 | `routing.cu` |
| [`v41pf23_layer`](#v41pf23_layer) | `kernels/v41pf23/` | 12.8 | `v41pf23_layer.cu` |
| [`v41pf23_index`](#v41pf23_index) | `kernels/v41pf23/` | 12.8 | `v41pf23_index.cu` |
| [`v41pf23_long`](#v41pf23_long) | `kernels/v41pf23/` | 12.8 | `v41pf23_long.cu` |
| [`v41decode_ops`](#v41decode_ops) | `kernels/v41decode/` | 12.8 | `tiles.cu` |
| [`v41retry`](#v41retry) | `kernels/v41retry/` | 12.8 | `retry.cu` |
| [`v41slim`](#v41slim) | `kernels/v41slim/` | 12.8 | `slim.cu` |
| [`v41slima`](#v41slima) | `kernels/v41slim/` | 12.8 | `attend6_c.cu` |
| [`v41slimr`](#v41slimr) | `kernels/v41slim/` | 12.8 | `slim_route.cu` |
| [`v41slims`](#v41slims) | `kernels/v41slim/` | 12.8 | `slim_settle.cu` |
| [`v41slimx`](#v41slimx) | `kernels/v41slim/` | 12.8 | `slim_experts.cu` |
| [`v41index`](#v41index) | `kernels/v41slim/` | 12.4 | `slim_index.cu` |
| [`v41route4`](#v41route4) | `kernels/v41route4/` | 12.8 | `slim_route4.cu` |
| [`v41split`](#v41split) | `kernels/v41slim/` | 12.8 | `slim_split.cu` |
| [`v41emc`](#v41emc) | `kernels/v41emc/` | 12.8 | `coupling.cu` |
| [`v41dk23_ops`](#v41dk23_ops) | `kernels/v41dk23/` | 12.8 | `dense8.cu` |
| [`v41lk23_exchange`](#v41lk23_exchange) | `kernels/v41lk23/` | 12.8 | `v41lk23_exchange.cu` |
| [`v41lk23_hop`](#v41lk23_hop) | `kernels/v41lk23/` | 12.4 | `v41lk23_hop.cu` |
| [`v41_push_hc6_sm70`](#v41_push_hc6_sm70) | `kernels/v41_push_hc6/` | 12.8 | `v41_push_hc6.cu` |
| [`v41tiles`](#v41tiles) | `kernels/v41tiles/` | 12.8 | `tiles.cu` |
| [`v41qpn576`](#v41qpn576) | `kernels/v41qpn576/` | 12.8 | `v41qpn576.cu` |
| [`v41pfw2`](#v41pfw2) | `kernels/v41pfw2/` | 12.8 | `w2.cu` |
| [`v41pf20`](#v41pf20) | `kernels/v41pf20/` | 12.8 | `payload.cu` |
| [`v41mhc`](#v41mhc) | `kernels/v41mhc/` | 12.8 | `v41mhc.cu` |
| [`v41lk23_engram`](#v41lk23_engram-and-v41bt23_engram) | `kernels/v41lk23/` | g++ | `engram_reader.cpp` |
| [`v41bt23_engram`](#v41lk23_engram-and-v41bt23_engram) | `kernels/v41lk23/` | g++ | `engram_reader.cpp` |
| [`v41k`](#v41k) | `kernels/v41k/` | 12.6 | `v41k.cu` |
| [`v41idx`](#v41idx) | `kernels/v41idx/` | 12.8 | `v41idx.cu` |
| [`v41idx3`](#v41idx3) | `kernels/v41idx3/` | 12.6 | `v41idx3.cu` |
| [`v41pidx`](#v41pidx) | `kernels/v41pidx/` | 12.8 | `v41pidx.cu` |
| [`v41draft`](#v41draft) | `kernels/v41draft/` | 12.8 | `v41draft.cu` |
| [`ds41_sparse_prefill`](#ds41_sparse_prefill) | `kernels/sparse_prefill/` | 12.8 | `ds41_sparse_prefill_sm70.cu` |
| [`k2attn`](#k2attn) | `kernels/k2attn/` | 12.6 | `k2_attn.cu` |
| [`v41prefmoe`](#v41prefmoe) | `kernels/v41prefmoe/` | 12.8 | `prefill_iq.cu` |
| [`v41qpnrb4`](#v41qpnrb4) | `kernels/v41qpnrb4/` | 12.8 | `v41qpnrb4.cu` |
| [`k3s4_blas`](#k3s4_blas) | `engine/src/vllm/models/deepseek_v41/` | 12.8 | `s4_blas.cpp` |
| [`v41act6`](#v41act6) | `kernels/v41act6/` | 12.4 | `act6.cu` |
| [`v41act6_evict`](#v41act6_evict) | `kernels/v41act6/` | 12.4 | `act6.cu` |
| [`v41ask6`](#v41ask6) | `kernels/v41ask6/` | 12.4 | `ask6.cu` |
| [`v41best6`](#v41best6) | `kernels/v41best6/` | 12.4 | `best6.cu` |
| [`v41choose6`](#v41choose6) | `kernels/v41choose6/` | 12.4 | `choose6.cu` |
| [`v41dk23_ops_evict`](#v41dk23_ops_evict) | `kernels/v41dk23_ops/` | 12.8 | `binding6.cpp` |
| [`v41downq`](#v41downq) | `kernels/v41downq/` | 12.4 | `downq.cu` |
| [`v41five`](#v41five) | `kernels/v41five/` | 12.4 | `five.cu` |
| [`v41keys6`](#v41keys6) | `kernels/v41keys6/` | 12.4 | `keys6.cu` |
| [`v41late6`](#v41late6) | `kernels/v41late6/` | 12.4 | `settle.cu` |
| [`v41late6_evict`](#v41late6_evict) | `kernels/v41late6/` | 12.4 | `settle.cu` |
| [`v41lean6`](#v41lean6) | `kernels/v41lean6/` | 12.4 | `lean6.cu` |
| [`v41open6`](#v41open6) | `kernels/v41open6/` | 12.4 | `open6.cu` |
| [`v41pf25_attn`](#v41pf25_attn) | `kernels/v41pf25/` | 12.4 | `attn.cu` |
| [`v41pf25_norm`](#v41pf25_norm) | `kernels/v41pf25/` | 12.4 | `norm.cu` |
| [`v41plan6`](#v41plan6) | `kernels/v41choose6/` | 12.4 | `choose6.cu` |
| [`v41quick6`](#v41quick6) | `kernels/v41quick6/` | 12.4 | `quick6.cu` |
| [`v41seek6`](#v41seek6) | `kernels/v41seek6/` | 12.4 | `seek6.cu` |
| [`v41slimx_evict`](#v41slimx_evict) | `kernels/v41slimx/` | 12.4 | `slim_experts.cu` |
| [`v41turn6`](#v41turn6) | `kernels/v41turn6/` | 12.4 | `turn6.cu` |
| [`v41twice6`](#v41twice6) | `kernels/v41twice6/` | 12.4 | `twice6.cu` |
| [`v41twicemix`](#v41twicemix) | `kernels/v41twicemix/` | 12.4 | `mix.cu` |
| [`v41unit6`](#v41unit6) | `kernels/v41late6/` | 12.4 | `settle.cu` |
| [`v41unit6_evict`](#v41unit6_evict) | `kernels/v41late6/` | 12.4 | `settle.cu` |
| [`v41unpack16`](#v41unpack16) | `kernels/v41unpack16/` | 12.4 | `unpack16.cu` |
| [`v41_native_prompt`](#v41_native_prompt) | `kernels/v41_native_prompt/` | 12.8 | `native_prompt.cu` |
| [`v41cut`](#v41cut) | `kernels/v41cut/` | 12.4 | `cut.cu` |
| [`v41draft5`](#v41draft5) | `kernels/v41draft5/` | 12.4 | `round.cu` |
| [`v41enter`](#v41enter) | `kernels/v41enter/` | 12.4 | `enter.cu` |
| [`v41few`](#v41few) | `kernels/v41few/` | 12.4 | `few.cu` |
| [`v41near6`](#v41near6) | `kernels/v41near6/` | 12.4 | `near6.cu` |
| [`v41place`](#v41place) | `kernels/v41place/` | 12.4 | `place.cu` |

### Inside the engine wheel

| Native target | Build |
|---|---|
| [`_C`](#_c) | `wheel_target _C` |
| [`_C_stable_libtorch`](#_c_stable_libtorch) | `wheel_target _C_stable_libtorch` |
| [`_C_gguf`](#_c_gguf) | `wheel_target _C_gguf` |
| [`_moe_C`](#_moe_c) | `wheel_target _moe_C` |
| [`_sm70_sampler_C`](#_sm70_sampler_c) | `wheel_target _sm70_sampler_C` |
| [`_sm70_qsa_indexer_C`](#_sm70_qsa_indexer_c) | `wheel_target _sm70_qsa_indexer_C` |
| [`_sm70_qsa_device_C`](#_sm70_qsa_device_c) | `wheel_target _sm70_qsa_device_C` |
| [`_sm70_router_C`](#_sm70_router_c) | `wheel_target _sm70_router_C` |
| [`_sm70_exact_reduce_C`](#_sm70_exact_reduce_c) | `wheel_target _sm70_exact_reduce_C` |
| [`_gguf_expert_cache_C`](#_gguf_expert_cache_c) | `wheel_target _gguf_expert_cache_C` |
| [`_h3_w8a16_C`](#_h3_w8a16_c) | `wheel_target _h3_w8a16_C` |
| [`_h3_flashinfer_C`](#_h3_flashinfer_c-and-_h3_flashattn_c) | `wheel_target _h3_flashinfer_C` |
| [`_h3_flashattn_C`](#_h3_flashinfer_c-and-_h3_flashattn_c) | `wheel_target _h3_flashattn_C` |
| [`_sm70_sparse_attention_C`](#_sm70_sparse_attention_c) | `wheel_target _sm70_sparse_attention_C` |
| [`_vllm_fa2_C`](#_vllm_fa2_c) | `wheel_target _vllm_fa2_C` |
| [`cumem_allocator`](#cumem_allocator-and-spinloop) | `wheel_target cumem_allocator` |
| [`spinloop`](#cumem_allocator-and-spinloop) | `wheel_target spinloop` |
| [`flash_attn_v100_cuda`](#flash_attn_v100_cuda) | `bundle flash_attn_v100_cuda` |
| [`paged_kv_utils`](#paged_kv_utils) | `bundle paged_kv_utils` |
| [`flash_qla_sm70_gdn_strided`](#flash_qla_sm70_gdn_strided) | `bundle flash_qla_sm70_gdn_strided` |
| [`triton_kernels`](#engine-extensions) | Python package and JIT |

## Start here

Use this page from the repository root in Bash.
Find the failing name in the index, then read just that entry and the proof steps below.
All paths refer to this checkout.
A library may be built and never called by the supplied profile.

For a short context, replace `v41astra_ops` with the library name and read one entry at a time.
Run from the repository root.

```bash
awk -v lib=v41astra_ops '
  /^## /  { emit=0 }
  /^### / { emit=index(" " substr($0,5) " ", " " lib " ") > 0 }
  emit    { print; found=1 }
  END     { if (!found) exit 1 }
' LLM-README.md
```

1. Run `bash scripts/check.sh --quick` to identify machine and package requirements.
   The board check is for this whole server.
   A refusal on a different card still permits a standalone experiment.
   On a supported, idle machine run `bash scripts/check.sh` after installation to check transfers.
2. For a build failure read the earliest compiler error in `build/logs/engine.log` or `build/kernels/NAME/build.log`.
   Replace `build` with `BUILD_DIR` from `config/settings.env`.
   Match the missing file or symbol to `to` or `sources` in [kernels/libraries.toml](kernels/libraries.toml).
   A Torch or C++ ABI error calls for the pinned wheel and compiler before any change to the math.
3. For a wrong result save the failing test name, inputs, expected bytes and actual bytes.
   Run `git grep -n -F 'v41astra_ops' -- kernels engine/src config scripts` with your name in place of `v41astra_ops`.
   Inspect the Python caller and `build/run/server.log` for the effective switch, shape and selected branch.
   For an asynchronous fault repeat the small failing case with `CUDA_LAUNCH_BLOCKING=1` in a fresh process.
   For slow results verify the symbol in a trace and separate cold compilation, waiting for peers and transfers from kernel time.
4. **Switch it off.
   Get the reference right.
   Then rebuild one library.**
   In a disposable copy set the entry's switch in `config/engine.env` and check [scripts/engine_env.sh](scripts/engine_env.sh) for later assignments.
   The launcher clears inherited `VLLM_*` settings.
   A shell export alone can leave the same kernel active.
   Restart the test process and recapture graphs after a change.
   A required library may have no off switch.
   In that case stop before loading it and run the specified reference on saved inputs outside the server.
   A disabled call may still be required to compile and load by `scripts/build.sh` and `scripts/check_engine.py`.
   Keep those checks intact.
   Never disguise a missing object with an empty file.
5. Verify the reference on a known example before using it to judge new code.
   A replacement must satisfy the same argument checks, stream order, workspace lifetime, memory limit and arithmetic.
   The [proof procedure](#prove-the-port) applies to every entry.

## Build one library

On the original target use the Python environment and toolkits prepared by [RUNNING.md](RUNNING.md).
Define `one` once in this shell.
It builds only the named manifest entry and stages its library and any digest in a fresh directory.
It leaves the installed copy alone.

```bash
source scripts/common.sh
one() (
  set -eu
  test "$#" -eq 1
  stage=$(mktemp -d)
  echo "$stage"
  "$PY" -I kernels/build.py --engine engine/src \
    --cuda-12.8 "$CUDA_128" --cuda-12.6 "$CUDA_126" --cuda-12.4 "$CUDA_124" \
    --cutlass "$BUILD_DIR/engine/.deps/cutlass-src/include" \
    --out "$stage/objects" --site "$stage/site" --bench "$stage/bench" --jobs 1 "$1"
)
```

Look in `$stage/objects/NAME/build.log` and `$stage/objects/NAME/NAME.so` using the directory printed by `one`.
The normal installation uses the manifest's `to` path under site-packages or the build's `bench` directory.
`@engine/` means `engine/src/`.
Other source folders start under `kernels/`.
Let `kernels/build.py` make any headers and provenance files.
Read its `prepare` handlers and digest rules before moving a file.
The builder checks all three toolkits even for one target.
The pinned nvcc versions in `config/toolchain.txt` are 12.8.93, 12.6.85 and 12.4.131.
The wheel uses GCC 14, CUDA 12.8 and Python 3.12 with Torch 2.10.0+cu128.
Separate libraries use GCC 13 and the toolkit in the index.
A compiler change can change register spills and rounding.

For another card, work on a private copy of the recipe.
`git grep -nE 'compute_70|sm_70|TORCH_CUDA_ARCH_LIST|CMAKE_CUDA_ARCHITECTURES' -- kernels/build.py kernels/libraries.toml scripts/build.sh` finds the target settings.
Change the selected recipe's explicit `-gencode` and the builder's default flags and Torch architecture where applicable.
For example, use `arch=compute_86,code=sm_86`, Torch `8.6` and CMake `86` for an RTX 3090.
A Torch setting cannot override an explicit nvcc flag.
Check `nvcc --list-gpu-code` and `python -c 'import torch; print(torch.cuda.get_arch_list())'` before building.
Use the full toolkit for inspection.
The component installer can omit cuobjdump.
Check the result with `cuobjdump --list-elf FILE.so`.
Read the caller's device guard.
A successful isolated launch does not qualify the whole engine.
Measure and prove a separate supported branch before changing any guard.
Keep the original switch, pack reader and refusal of unknown devices.

## What the kernels assume

The serving profile uses three stages of four NVLink peers.
The layer split is 14, 14, 12.
The prompt budget is 4096 tokens per scheduler step.
Keep the true number of valid rows separate from the padded width.
All routed experts live on the cards.
Recompute per-rank capacity for all eight slots.
Read the active layout after `scripts/engine_env.sh` processes `LAYOUT_SWITCHES`.
This page describes the supplied default profile.
`kit/` contains older versions.
Large rank sums round in FP16 so preserve the bus order from `scripts/cards.py`.
Stage handoffs use PCIe.
The supplied `NCCL_P2P_LEVEL=PXB` limits direct NCCL traffic.
See [the transfer checks](RUNNING.md#the-cards) before using peer memory.

- Warp size is 32.
  A V100-SXM2 here has 80 SMs, 32 GB HBM2 and 6 MB L2.
  Each SM has 65,536 32-bit registers, up to 2,048 resident threads and a combined 128 KiB L1 and shared memory.
  Up to 96 KiB can be shared.
  Opt in above 48 KiB per block and check the target limit.
  A grid of 80 blocks may encode a synchronization assumption.
  Check resident blocks before using any spin barrier.
- On sm_70 tensor cores take FP16.
  These kernels use `mma.sync.m8n8k4` with FP32 or FP16 sums.
  BF16, FP8 and FP4 are not native matrix inputs here.
  Preserve decoded values, scale application, partial sum order and the exact point of each FP16 conversion.
- In December 2026 on one V100-SXM2 32 GB at 1,530 MHz with CUDA 12, consecutive small host launches were 2.1–2.2 µs apart.
  In a recorded graph the gap was about 0.3 µs and a small node about 3 µs.
  These are different measures.
  Remeasure both under the new workload.
  See the [Volta measurements](https://github.com/ProprietaryLegal/pli-volta-builder/blob/main/skills/pli-volta-builder/references/volta-facts.md).
- Read `config/serve.yaml.in` for the actual batch cap and speculative width.
  One verify round has one live token and five guesses.
  Exercise 1 through 6 rows, then the prompt branch.
  A prompt tail, padding rows, multiple requests or a shorter draft can change the path.
  Recalculate memory for weights, scratch, graph pools, KV pages and every active slot before increasing any length.
- Run `nvidia-smi topo -m` and check full messages in both directions.
  The four TP ranks of a stage require direct access in the peer kernels.
  Without NVLink verify peer access independently.
  PCIe alone can make a valid peer kernel lose.
  Without peer access use a supported collective or explicit host staging and an ordered reference reduction.
  Never let one rank skip a barrier.
  Repartitioning needs new weight shards, communication tests and a new sum-order check.

| Target | Change to try and what to keep |
|---|---|
| [sm_70](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html) | Keep the CUDA 12 recipe, FP16 fragments and 32-lane mapping. Recheck spills with `-Xptxas=-v`. |
| [sm_75](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html) | Turing has up to 64 KiB shared per SM. Shrink large tiles. Try `ldmatrix` and `m16n8k8` with a matching lane permutation. Keep FP16. |
| [sm_80](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) | A100 has up to 164 KiB shared per SM. Try asynchronous copies and `m16n8k16`. Compare cuBLASLt at the real row counts. BF16 and TF32 change arithmetic. |
| [sm_86](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) and [sm_89](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html) | Budget at most 99 KiB shared per block. Recount SMs, cache and active warps. Retune small grids separately from prompt tiles. Ada FP8 hardware still needs the right scaling and layout. |
| [sm_90](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) and [newer](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) | Benchmark native attention and GEMM before rewriting. Hopper TMA and warp-group MMA require new descriptors, barriers and tiles. Check the exact target for block-scaled formats, memory limits and toolkit support. Never reinterpret packed bytes as a native format. |

For every target, record the card's actual SM count, L2 size, shared memory, memory capacity and topology.
Retune the split count and thresholds at the serving row counts.
Prefer a stock primitive when it meets the same numerical rule, fits and wins in the complete layer.
See NVIDIA's [PTX instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/) for operand and target restrictions.

## Bytes to preserve

There are 40 layers of 384 routed experts with hidden width 5120.
[convert/experts.py](convert/experts.py) reads NVFP4 codes, one E4M3 scale per 16 weights and a tensor FP32 factor.
It requires an exact fold to two E2M1 values per byte and a power-of-two scale per 32 weights.
Do not feed NVFP4 block scales directly to an MXFP4 reader.
Each of four ranks takes 576 intermediate channels of 2304.
The raw 4,700,160-byte record has gate then up, each with `[576,2560]` bytes of codes and `[576,160]` scale bytes.
Down has `[5120,288]` code bytes then `[5120,18]` scale bytes.
Use `engine/src/vllm/model_executor/layers/fused_moe/experts/expert_pack576.py` to check the format and rank.
A padded 640-channel down matrix has different offsets.

The profile sets `VLLM_V41_EXPERT_PACKED576=1`.
The hot file of each layer and rank holds 384 records in expert order and the cold file is empty.
For the permuted representation read `engine/src/vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py`.
A 32-output tile has 32 lanes with eight bytes each per 16 input values.
Rebase exponent bytes for FP16 and undo the shift with the matching global factor.

For GGUF, unpack the resident planes, not the bytes of the disk block.
Read `engine/src/csrc/sm70_turbomind/ops/gguf_dense_segments_sm70.cuh`.
For each tile of 32 output columns and 128 inputs, four steps each cover 32 inputs.
A 16-byte vector per lane per step carries 32 low nibbles for Q5_K or two such vectors carry 32 signed bytes for Q8.
Q5_K adds a 32-bit high-bit word per lane and step.
A scale word carries an FP16 scale and, for Q5_K, a signed FP16 offset.
Keep the lane permutation, half rounding and output leading dimension in elements.
The drafter's block-FP8 code order is `DENSE_K` in `engine/src/vllm/models/deepseek_v41/draft_pack.py`.
A 32 by 32 block has one unsigned exponent byte.
Its factor is `2^(byte-127)`.
A compatible byte count alone proves nothing.
Decode one real tile independently before testing a multiplication.

## Prove the port

1. Before timing, write down the old path, inputs and acceptance rule.
   Use captured public weights and real layer inputs.
   Save shapes, strides, mask, stream, seed and rank order.
   Verify the reference runs with the candidate disabled.
   Count calls and nonempty outputs.
2. Make a deliberately wrong **scratch build** as specified in the entry.
   Demand a concrete mismatch at a live element or an explicit guard violation.
   A compile error, missing input, skipped path or crash cannot validate this check.
   Keep faulty synchronization out of a live collective.
   Test a wrong contribution in a bounded reference replay.
3. Run the clean build on exactly those inputs.
   For exact results compare the bytes, including signed zeros, with `torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))` after checking shape and dtype.
   For changed arithmetic, fix an absolute and relative bound **before** collecting results against a higher precision calculation.
   Require `abs(new-ref) <= atol + rtol*abs(ref)` element by element and no worse error than the accepted path on the same bank.
   Compare IDs, valid lengths and untouched guards exactly.
   Refuse unexpected NaNs or infinities.
   Test empty work where legal, one row, tails around every tile, full batches, multiple slots and graph replay.
   Check launch return codes and synchronize the test stream before reading results.
4. Run `compute-sanitizer --tool memcheck --error-exitcode 17 python proof.py` on the small reproducer you write.
   Repeat with `racecheck` and `synccheck` where applicable.
   A checker that never saw the kernel is inconclusive.
5. On a supported full test machine rebuild the isolated installation with `bash scripts/build.sh` and use [RUNNING.md](RUNNING.md) to prepare its model.
   Run `bash scripts/start.sh` and `bash scripts/smoke.sh`.
   Confirm the selected branch in the log or a trace.
   Compare the same public prompts, greedy token IDs, scores, long reads, follow-ups and concurrent slots with the reference.
   Hold the cache and routing state fixed.
   Trace a changed decision back to its logits.
   Smoke alone cannot prove parity.
6. Warm both implementations.
   Replay the same complete layer in the same process with CUDA events in old, new, new, old order.
   Include copies, waits and layout conversion.
   Synchronize the end event.
   Record all samples and peak memory.
   Require each paired gain to exceed the old path's own spread.
   Time the server separately at fixed load and clocks.
   If any check cannot run, record precisely which result remains unknown.
   Keep the reference available.

The proof lines below are instructions for a reproducer unless they explicitly name a shipped test.
Historical measurements describe their stated workloads only.
Read [CREDITS.md](CREDITS.md), [NOTICE](NOTICE) and [engine/NOTICE](engine/NOTICE) with each credit.
Preserve the licence texts in the source tree and any redistributed binary.

## Dead ends

- Splitting a 512–2047-row turn into two overlapping parts changed answers.
  On 23 December 2026 at 185 W per V100 the twelve-card short-turn trial had a median mean absolute log-probability difference of 0.0294 against 0.018 allowed.
  Repeated runs of the changed path agreed with each other.
  They still failed against the reference.
- Do not enable direct transfers across every PCIe root port on the strength of a successful launch.
  [RUNNING.md](RUNNING.md#the-cards) records silent data damage and the tested NCCL restrictions.
- The unused third index-push variant spills 136 bytes according to the manifest.
  Check the symbol that actually spills before changing the hot kernel's register limit.

## Library entries

### v41_native_prompt

**Source** `kernels/v41_native_prompt/native_prompt.cu` and [build recipe](kernels/v41_native_prompt/build.sh).

**Switch** `NATIVE_PROMPT`. It needs `GROUP_PREFILL`, `EXPERT_W13_K64`, `EXPERT_W2_K80`, `EXPERT_PREFILL` and `EXPERT_PACKED576`.

**Contract** One card's quarter of the routed experts for a prompt step of up to 4,096 rows, from the packed weights that are on the card already: gate and up together, then down. The products, their order and every FP16 rounding are those of the tiles it replaces.

**Port** Compare whole expert passes with `v41tiles` and `v41pf20` at 64, 120, 300, 893, 1,536 and 4,092 rows, bit for bit; the shape changes at 1,536. It includes `kernels/v41slimx/fp4.cuh`.

**Build** `one v41_native_prompt`

**Record** One pass of 4,092 rows fell from 10.30 to 9.30 ms, one of 120 rows by 0.36 ms. Measured on V100s on December 28, 2026, the part by itself; the whole server is in the [measurements](docs/speed-1214.md).

### v41cut

**Source** `kernels/v41cut/cut.cu` and [build recipe](kernels/v41cut/build.sh).

**Switch** `CUTLASS`. It needs the packed prompt matrices (`QKV_BLAS`, `WO_A_BLAS`, `JOINED_BLAS`).

**Contract** Four FP16 multiply programs of NVIDIA CUTLASS v4.4.2, used as they are. Each adds a whole sum in the order of k in FP32 and rounds once, so all four give the bytes of the packed multiply. A table in `engine/src/vllm/models/deepseek_v41/cut_dense.py` picks one for each 64 rows.

**Port** Compare with the packed multiply at every row count from 65 to 4,096, then time the four programs on your card and write a new table. A newer card has more programs in CUTLASS's own list. The build takes the headers that the engine's build has fetched; `build.sh` alone fetches them itself.

**Build** `one v41cut`

**Record** No figure of its own. Measured on V100s on December 28, 2026, the part by itself; the whole server is in the [measurements](docs/speed-1214.md).

### v41draft5

**Source** `kernels/v41draft5/round.cu` and [build recipe](kernels/v41draft5/build.sh).

**Switch** `DRAFT5` and `TAIL6`. It needs `DRAFT_CHAIN` and `MAX_COUPLING`; `TAIL6` needs `DRAFT5` and `ACCEPT_SHARD`.

**Contract** The drafter's round on four cards in one captured graph, from the last token to the five guesses: `attend.cu`, `open.cu`, `down.cu` and `settle.cu` are a layer, `round.cu` the bookkeeping, the drafter's keys (`TAIL6`) and its first row. `guess.cu` belongs to `GUESS6`, which stays off: it needs a file made from the model's weights that is not in this repository, and it cost 1.7 % more rounds. The router, first row and shared expert keep their bytes; attention and settling round differently, with an error no larger than before. Only guesses can move; the target checks each of them.

**Port** Count how many guesses the target keeps over a few thousand places, not only the bytes. All blocks of the waiting launches must be on the card at once. `build.sh OUT cpu` builds the same text for the processor, to test its waits.

**Build** `one v41draft5`

**Record** The round before the target fell from 661 to 552 us with `DRAFT5`, and the part `TAIL6` replaces from 220 to 36 us. Measured on V100s on December 28, 2026, the part by itself; the whole server is in the [measurements](docs/speed-1214.md).

### v41enter

**Source** `kernels/v41enter/enter.cu` and [build recipe](kernels/v41enter/build.sh).

**Switch** `PP_INPUT_FIRST`. It needs `PP_LEAN_HANDOFF`, `PP_HOP6` and `PUSH_HC6`.

**Contract** The hand-off of six rows between the second and the last board in two pieces: first what the next attention needs, then the rest of the residual. A gate is one block, copies only copy.

**Port** Check every word on the receiving cards, and that no copy waits beside a kernel of the layer. With direct links between all your cards the ordinary hand-off may be as good: at our first hand-off it was.

**Build** `one v41enter`

**Record** A round is 57 to 70 us shorter at the second hand-off. Measured on V100s on December 28, 2026, the part by itself; the whole server is in the [measurements](docs/speed-1214.md).

### v41few

**Source** `kernels/v41few/few.cu` and [build recipe](kernels/v41few/build.sh).

**Switch** `FEW_ROWS`. It needs no other.

**Contract** A dense FP16 multiply for 65 to 256 rows in small tiles, so that all units have work. One chain a sum in the order of k, as in the programs it replaces: the same bits.

**Port** Compare at 65, 128, 220 and 256 rows for each matrix, and find your own upper end: at 320 rows it was slower here.

**Build** `one v41few`

**Record** 0.16 to 0.22 ms a layer at 128 to 256 rows. Measured on V100s on December 28, 2026, the part by itself; the whole server is in the [measurements](docs/speed-1214.md).

### v41near6

**Source** `kernels/v41near6/near6.cu` and [build recipe](kernels/v41near6/build.sh).

**Switch** `NEAR6`. It needs `ATTN_PREP_DECODE`, `ATTN_POST_DECODE` and `STEP_ROPE`.

**Contract** The attention of layers 0 and 1, which see a window of 128 keys, for the six rows of a round in one launch in place of seven. A block makes all it needs, so nothing in it waits.

**Port** Compare the quantized output bit for bit, also where the window crosses a page. The values are summed outside the tensor cores on purpose: there the last bit differs.

**Build** `one v41near6`

**Record** A round is 24 us shorter. Measured on V100s on December 28, 2026, the part by itself; the whole server is in the [measurements](docs/speed-1214.md).

### v41place

**Source** `kernels/v41place/place.cu` and [build recipe](kernels/v41place/build.sh).

**Switch** `INDEX_PLACE`. It needs `INDEX_PUSH`, `INDEX_LONG` and `INDEX_FUSE=ilp4`.

**Contract** The index search of a prompt step on four cards. Each card scores a quarter of the chat's keys with all 32 heads, instead of all keys with its own eight, adds the four partial scores in the order of the old four-card sum and sends the finished score to the card that picks the 512.

**Port** Compare all four score tables and the chosen places at several lengths up to 524,288 keys. NCCL's order of adding changes with the size of a sum; the kernel follows it. Measure where it wins on your links: `v41_index_place.py` holds the lengths where it did here.

**Build** `one v41place`

**Record** An index layer gains 0.4 to 1.1 ms at 90,000 keys and 5.8 to 17.9 ms at 400,000. Measured on V100s on December 28, 2026, the part by itself; the whole server is in the [measurements](docs/speed-1214.md).

### v41act6

**Source** `kernels/v41act6/act6.cu` and [build recipe](kernels/v41act6/build.sh).

**Switch** `ACT6`.

**Contract** Apply limited SwiGLU and the routed expert down projection together. Round activations to FP16 before multiplying.

**Port** Compare with separate activation and slim down, including experts with no rows and six rows.

**Build** `one v41act6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41act6_evict

**Source** `kernels/v41act6/act6.cu` and [build recipe](kernels/v41act6/build.sh).

**Switch** `ACT6 + EVICT6`.

**Contract** Apply limited SwiGLU and the routed expert down projection together. Round activations to FP16 before multiplying. This variant reads its weights so that they leave the second-level cache first and the kernels' programs stay in it. The results are the same bytes. On since December 28.

**Port** Compare with separate activation and slim down, including experts with no rows and six rows.

**Build** `one v41act6_evict`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41ask6

**Source** `kernels/v41ask6/ask6.cu` and [build recipe](kernels/v41ask6/build.sh).

**Switch** `ASK6`.

**Contract** Project the six index queries and weights for eight heads in one launch.

**Port** Check each head’s query and weight independently before scoring.

**Build** `one v41ask6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41best6

**Source** `kernels/v41best6/best6.cu` and [build recipe](kernels/v41best6/build.sh).

**Switch** `BEST6`.

**Contract** Merge the four cards’ index candidates and select the final positions.

**Port** Compare winning indices with the original index merge, including ties across cards.

**Build** `one v41best6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41choose6

**Source** `kernels/v41choose6/choose6.cu` and [build recipe](kernels/v41choose6/build.sh).

**Switch** `CHOOSE6`.

**Contract** Compute 384 scores per row and choose six weighted experts. UNIT6 replaces this standalone route in the default late path.

**Port** Compare scores, expert order and weights at the sixth-place cutoff.

**Build** `one v41choose6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41dk23_ops_evict

**Source** `kernels/v41dk23_ops/binding6.cpp` and [build recipe](kernels/v41dk23_ops/build.sh).

**Switch** `EVICT6`.

**Contract** Use evict-first reads in the draft extension. Keep Torch registration separate from the ordinary build. This variant reads its weights so that they leave the second-level cache first and the kernels' programs stay in it. The results are the same bytes. On since December 28.

**Port** Compare all five draft picks and the target checks in separate processes.

**Build** `one v41dk23_ops_evict`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41downq

**Source** `kernels/v41downq/downq.cu` and [build recipe](kernels/v41downq/build.sh).

**Switch** `DOWN_Q5`.

**Contract** Multiply six shared expert rows of width 576 into 5120 outputs directly from Q5 codes. On since December 28, together with `EVICT6`.

**Port** Compare against cuBLAS on unpacked weights, including cancelling terms and final FP16 rounding.

**Build** `one v41downq`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41five

**Source** `kernels/v41five/five.cu` and [build recipe](kernels/v41five/build.sh).

**Switch** `BLOCK_CHECK`.

**Contract** Check five sampled guesses as a block. Disabled. The distribution check passed but individual answers changed. Quality is unestablished.

**Port** Check acceptance probabilities and the residual distribution at each rejection position.

**Build** `one v41five`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41keys6

**Source** `kernels/v41keys6/keys6.cu` and [build recipe](kernels/v41keys6/build.sh).

**Switch** `KEYS6`.

**Contract** Write the compressed rows and index keys for six rows on the card that owns them.

**Port** Compare the changed cache rows and untouched neighbors across a page boundary.

**Build** `one v41keys6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41late6

**Source** `kernels/v41late6/settle.cu` and [build recipe](kernels/v41late6/build.sh).

**Switch** `LATE6`.

**Contract** Finish the four-card reduction while deferring coefficients to the next launch. UNIT6 selects the alternate router in this build.

**Port** Check the reduced row and next layer input against computing coefficients immediately.

**Build** `one v41late6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41late6_evict

**Source** `kernels/v41late6/settle.cu` and [build recipe](kernels/v41late6/build.sh).

**Switch** `LATE6 + EVICT6`.

**Contract** Finish the four-card reduction while deferring coefficients to the next launch. UNIT6 selects the alternate router in this build. This variant reads its weights so that they leave the second-level cache first and the kernels' programs stay in it. The results are the same bytes. On since December 28.

**Port** Check the reduced row and next layer input against computing coefficients immediately.

**Build** `one v41late6_evict`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41lean6

**Source** `kernels/v41lean6/lean6.cu` and [build recipe](kernels/v41lean6/build.sh).

**Switch** `LEAN6`.

**Contract** Use a common program for query, two output projections and the shared expert gate and up projection.

**Port** Check each matrix separately against its original operation, preserving accumulation order.

**Build** `one v41lean6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41open6

**Source** `kernels/v41open6/open6.cu` and [build recipe](kernels/v41open6/build.sh).

**Switch** `OPEN6`.

**Contract** Open up to six tokens and perform both Engram lookups.

**Port** Compare both tables and embeddings for each valid row count from one through six.

**Build** `one v41open6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41pf25_attn

**Source** `kernels/v41pf25/attn.cu` and [build recipe](kernels/v41pf25/build.sh).

**Switch** `ATTN_LANE`.

**Contract** Run packed prompt attention with a key per lane between query and output projections.

**Port** Check sparse positions, masks and partial final tiles against the original attention.

**Build** `one v41pf25_attn`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41pf25_norm

**Source** `kernels/v41pf25/norm.cu` and [build recipe](kernels/v41pf25/build.sh).

**Switch** `NORM_ONE`.

**Contract** Normalize prompt or turn rows with one launch per normalization.

**Port** Compare both forms with separate reductions, including the last partial chunk.

**Build** `one v41pf25_norm`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41plan6

**Source** `kernels/v41choose6/choose6.cu` and [build recipe](kernels/v41choose6/build.sh).

**Switch** `PLAN6`.

**Contract** Compile the router with PLAN6 and LATE6 to emit the grouped expert plan. Disabled. Quality is unestablished.

**Port** Compare group offsets and row order with the standalone grouping step.

**Build** `one v41plan6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41quick6

**Source** `kernels/v41quick6/quick6.cu` and [build recipe](kernels/v41quick6/build.sh).

**Switch** `QUICK6`.

**Contract** Run six-row target attention with the TURN_ATTEND6 interface and optional late coefficients.

**Port** Compare with turn6, including a delayed last score group. The qualification caught all 37 injected faults.

**Build** `one v41quick6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41seek6

**Source** `kernels/v41seek6/seek6.cu` and [build recipe](kernels/v41seek6/build.sh).

**Switch** `SEEK6`.

**Contract** Search the local part of the index before the four-card candidate merge.

**Port** Compare local scores and indices with the original search before communication.

**Build** `one v41seek6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41slimx_evict

**Source** `kernels/v41slimx/slim_experts.cu` and [build recipe](kernels/v41slimx/build.sh).

**Switch** `EVICT6`.

**Contract** Use evict-first reads in the grouped routed expert projection. This variant reads its weights so that they leave the second-level cache first and the kernels' programs stay in it. The results are the same bytes. On since December 28.

**Port** Compare outputs with ordinary slimx using identical packed panels and routes.

**Build** `one v41slimx_evict`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41turn6

**Source** `kernels/v41turn6/turn6.cu` and [build recipe](kernels/v41turn6/build.sh).

**Switch** `TURN_ATTEND6`.

**Contract** Run six-row attention between query and output projections. QUICK6 supersedes this launch on the default path.

**Port** Compare with the separate projections and attention on short and long prefixes.

**Build** `one v41turn6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41twice6

**Source** `kernels/v41twice6/twice6.cu` and [build recipe](kernels/v41twice6/build.sh).

**Switch** `TWICE6`.

**Contract** Apply optional second-pass corrections. Requires add-on weights and the second pass. Disabled. Quality is unestablished.

**Port** Compare corrected activations with the separate operations at each affected layer.

**Build** `one v41twice6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41twicemix

**Source** `kernels/v41twicemix/mix.cu` and [build recipe](kernels/v41twicemix/build.sh).

**Switch** `TWICE_MIX`.

**Contract** Prepare and select between two passes. Requires the optional second pass. Disabled. Quality is unestablished.

**Port** Compare the chosen rows and intermediate mixture for each decision.

**Build** `one v41twicemix`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41unit6

**Source** `kernels/v41late6/settle.cu` and [build recipe](kernels/v41late6/build.sh).

**Switch** `UNIT6`.

**Contract** Build the late path with the router in v41unit6/choose6.cu and attention in v41turn6/turn6.cu. A block handles one unit before selection.

**Port** Check all 384 scores, selected experts and next attention inputs against the ordinary late path.

**Build** `one v41unit6`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41unit6_evict

**Source** `kernels/v41late6/settle.cu` and [build recipe](kernels/v41late6/build.sh).

**Switch** `UNIT6 + EVICT6`.

**Contract** Build the late path with the router in v41unit6/choose6.cu and attention in v41turn6/turn6.cu. A block handles one unit before selection. This variant reads its weights so that they leave the second-level cache first and the kernels' programs stay in it. The results are the same bytes. On since December 28.

**Port** Check all 384 scores, selected experts and next attention inputs against the ordinary late path.

**Build** `one v41unit6_evict`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41unpack16

**Source** `kernels/v41unpack16/unpack16.cu` and [build recipe](kernels/v41unpack16/build.sh).

**Switch** `UNPACK16`.

**Contract** Expand resident Q5_K or eight-bit packed matrices to row-major FP16, singly or in pairs.

**Port** Compare every unpacked half with the original conversion, including tail blocks.

**Build** `one v41unpack16`

**Record** No isolated speed claim. See the [three-stage measurements](docs/speed-1214.md) for the complete default configuration.

### v41astra_ops

**Source** `kernels/v41astra/binding.cpp`, `kernels/v41astra/astra.h`, `kernels/v41astra/routing.cu`, `kernels/v41astra/attention.cu`, `kernels/v41astra/transition.cu`, `kernels/v41astra/projection.cu`, `kernels/v41astra/index.cu`, `kernels/v41astra/score.cu`, `kernels/v41astra/score6.cu` and `kernels/v41astra/chain.cu`.

**Switch** The profile enables `VLLM_V41_GATE6`, `GROUP6` and `GROUP_PREFILL` for gate projection and grouping.
`RETRY_GATE6` supersedes the projection.
`ROUTE6` picks experts separately in Triton.
`HC6_PARTS`, `HC6_FINISH`, `HC_PREFILL_PROJECT` and `HC_PREFILL_MIX` replace transition steps.
`ATTN_PREFILL_IDS`, `ATTN_HOT_TAIL`, `ATTN_PACKED_PREFILL`, `ATTN_WARP_PASS`, `ATTN_BANKS`, `ATTN_LAST60`, `ATTN_HOT_DECODE`, `ATTN_QK6` and `ATTN_PV_DECODE` select attention paths and tail scheduling.
`SCORE6`, `SCORE_PREFILL`, `SCORE_PAIRS`, `INDEX_SELECT`, `INDEX_SELECT_WIDE`, `INDEX_PREFILL`, `INDEX_SPARSE` and `INDEX_WARP` specialize scoring and selection.
These ship on.
References include native grouping, Triton, `k2attn`, `v41idx3` and `v41pidx` by step.

**Contract** FP16 six-row inputs of width 5120 times 384 BF16 gate rows give FP32 scores.
Group six int32 routes per row by slot.
Preserve the FP32 reduction tree for four residual streams and 24 mix coefficients.
Attention uses 16 heads of 512, 128 window and 512 picked keys, FP32 scores and FP16 probabilities and output.
Eight index heads of 128 give FP16 scores.
Return 512 int32 positions in ascending order with lower positions winning ties and −1 padding.

**Why** Keep matrix fragments in registers and combine small gathers and reductions.
One warp per selection segment lost on small tiles.
It needs ratio one, at least 128 rows, 172032 columns and 27 × 2²⁰ scores within the prompt selector’s limits.

**Record** In the V100 component test at 41–48 °C, `INDEX_WARP` gained 5.95–6.55% over `INDEX_SPARSE` on 160 × 180048 scores.
The library as a whole was not measured alone.

**Port** Replace the SM70 fragment mapping and check the device test in `kernels/v41astra/binding.cpp`.
Retune segment sizes against the Triton selector.
Newer six-row and packed paths can bypass these calls.

**Build** `one v41astra_ops`

**Proof** Proposed.
Compare selected IDs with a stable CPU sort on tied and masked real rows, grouping with the native plan, gate and mix bits with Triton and both decode products with `k2attn` configuration 1014.
Reject reversed tie priority or a half-rounded score.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
The prompt schedule follows philbert440’s Apache-2.0 sparse attention.

### v41pf23_layer

**Source** `kernels/v41pf23/v41pf23_layer.cu` and `engine/src/vllm/model_executor/kernels/v41_layer_sums.py`.

**Switch** `VLLM_V41_HC_FOLD=1` replaces `v41mhc.coefficient_partials` where `HC_PREFILL_PROJECT` does not take the rows.
`FFN_SUM=1` handles six-route native prompt sums passing `_sums_through_nccl` in `engine/src/vllm/models/deepseek_v41/model.py`.
Off, use `v41tiles.reduce_prefill` at 1024 through 4096 rows or `_mtp_weighted_reduce`, cast and add shared separately.

**Contract** From FP32 residuals [R,4,5120] and coefficients [24,20480] write FP32 dots [R,20,24] and squares [R,20].
For expert sums use six ordered FP32 fused multiply-adds on FP16 down rows and FP32 weights, round to FP16, add the shared FP16 row and round again.

**Why** Fold eight rows together in nine lane exchanges instead of forty.
Keep both expert roundings in one launch.

**Record** On a V100 at 185 W and 1053 MHz memory, the 4092-row layer test cut fold time by 8–10% and the native expert sum from 605 to 368 µs.

**Port** Keep `--fmad=false` and the explicit fused operations.
Retune the eight-row tile without changing the lane tree or the short final tile.

**Build** `one v41pf23_layer`

**Proof** For the proposed test, compare every partial against `v41mhc` and the final expert row against the three separate operations at about 900 and 4092 rows.
Reject the supplied `-DBREAK=3` missing shuffle and `-DBREAK=1` single rounding.

**Credit** PLI Labs, Apache-2.0.
The fold follows the register kernel adapted from yangzhuxinyzx, 1CatAI/1Cat-vLLM #1588, Apache-2.0.

### v41pf23_index

**Source** `kernels/v41pf23/v41pf23_index.cu` and `engine/src/vllm/model_executor/kernels/v41_index_push.py`.

**Switch** `VLLM_V41_INDEX_PUSH=1` needs `INDEX_ROWS=1`, `INDEX_OVERLAP=0` and four connected ranks.
The fused loop uses it with `INDEX_FUSE=ilp4`, ratio one or two and 512 picks.
Turn off `INDEX_LONG` before disabling it.
Off, score and reduce the full tile before splitting rows.

**Contract** Per rank take FP16 queries [R,8,128], weights [R,8] and expanded keys [K,128].
Zero the inactive tail.
Round dots and weighted rectified terms to FP16, pair heads four apart and add the four pairs in FP32.
Send half scores to the row owner.
Sum in cyclic rank order in FP32.
Start at rank zero below 512 KiB and otherwise at the quarter containing each eight-value pack.
Round to FP16 [R/4,K].

**Why** The old sum gave each rank four times the scores it needed.
An 8 × 1024 tile writes contiguous lines directly to the picker.
The gather of picked IDs separates successive uses of the same storage.

**Record** On four linked V100s at 185 W and 877.5 MHz memory, layer 2 selection at 4092 rows and 65472 keys fell from 28.3 to 18.6 ms per call.
The unused third push variant spills 136 bytes.

**Port** Preserve the system fence before each flag.
Check 256 through 1024 rows divisible by four, even K from 8192 through 131070 and at most 32 × 2²⁰ scores.
The sum tile height must divide into quarters and the actual tile must stay below the custom reduction limit.

**Build** `one v41pf23_index`

**Proof** Shipped `VLLM_V41_INDEX_PUSH=check` compares each owned score bit with the full reduction.
Confirm the short path runs.
Replay 1020 rows at 8194 keys with rank partials that cancel after rectification.
Reject `-DBREAK=2`, which misses the change of rank order within a row in the final short tile.
The original full-tile test missed it.

**Credit** PLI Labs, Apache-2.0.
The reduction follows vLLM and 1CatAI’s Apache-2.0 engine.

### v41pf23_long

**Source** `kernels/v41pf23/v41pf23_long.cu` includes `kernels/v41pf23/v41pf23_index.cu`.
Dispatch is in `engine/src/vllm/model_executor/kernels/v41_index_long.py`.

**Switch** `VLLM_V41_INDEX_LONG=1` needs `INDEX_PUSH`, `ROWS_EXCHANGE`, TP4 PyNCCL and an 8 MiB reduction threshold.
It takes at least 128 rows, 131072 through 524288 keys, 32-row sum tiles, ratio one or two and 512 picks.
Off, reduce full scores and run the usual selection.

**Contract** Use the same FP16 queries, weights, keys and partials as `v41pf23_index`.
At 8 MiB per tile and above, add four half scores left to right with half rounding after each addition in the order learned for each of 48 NCCL pieces.
Smaller tail tiles use the short FP32 order.
Pad an odd width with one zero.
Gather int32 picks into original row order.
Leave unhandled rows to the reference.

**Why** At long widths the earlier push stopped and every rank received all sums.
Batch several quarters for selection and exchange one int32 per rank between pushes to prevent early reuse.

**Record** On four linked V100s at 185 W and 1053 MHz memory, one 4092-row selection at 251130 keys fell from 93.5 to 67.6 ms.
The 250000-token server pair started at different temperatures and showed no gain despite identical saved rows.

**Port** Relearn the 12 channel boundaries and four orders per channel on the new topology.
Keep both libraries’ mailbox sizes identical.
Use the full collective if the order changes.

**Build** `one v41pf23_long`

**Proof** `engine/src/tests/models/test_deepseek_v41_index_push.py` covers grouping and error detection.
Run `VLLM_V41_INDEX_LONG=check` on four ranks at odd and even widths.
At 4092 rows test 149796 and 149798 keys so the 28-row tail crosses 8 MiB.
Reject the supplied `-DLBREAK=1` swap of the last two ranks and `-DLBREAK=5` half sum on a short tail.

**Credit** PLI Labs, Apache-2.0.
The flag order follows the vLLM and 1CatAI engine, Apache-2.0.
The measured addition order follows NVIDIA NCCL, BSD-3-Clause.

### v41decode_ops

**Source** `kernels/v41decode/tiles.cu`, `kernels/v41decode/score.cu`, `kernels/v41decode/decode.h`, `kernels/v41decode/score_layout.h` and `kernels/v41decode/binding.cpp`.

**Switch** `VLLM_V41_TILE_KV6=1` replaces row-major gather and attention products.
Disable `SLIM_ATTEND6` and `ATTEND6` to reach it.
`SCORE_PUSH6=1` replaces local `SCORE6` plus live reduction and needs `INDEX_TILED`, `INDEX_TC`, `SCORE6` and `INDEX_REDUCE`.
Disable `INDEX_OWN6` to reach that path.

**Contract** Gather a 128-key window and 512 selected 288-byte rows into FP16 [6,40,32,16,16] with a boolean mask.
A window refresh leaves 32 tiles intact.
FP16 queries [6,16,512] yield FP32 scores [6,16,640], then FP16 probabilities from the external sink softmax yield FP16 output shaped like the query.
Separately score 68-byte index keys with 48 FP16 heads of 128 and sum live partials in rank order 0 through 3 in FP32 before rounding to half.

**Why** Both products read consecutive 16 × 16 tiles.
Short searches pull four partials with alternating buffers up to 40960 live keys at ratio one or 81920 at ratio two, capped by the spare bank space in `kernels/v41decode/score_layout.h`.
Long ones send 128-key stripes to their owner and broadcast the sum.

**Record** Direct register loads lost.
On one 185 W V100 at 1530 MHz, 15 attention layers fell from 351.2 to 340.4 µs.
The index needed separate cutoffs for ratios one and two.

**Port** Remap both tile consumers together.
Recheck buffer overlap and benchmark the two exchange methods on the target links.

**Build** `one v41decode_ops`

**Proof** Shipped `kernels/v41decode/check_layout.cpp` checks buffer separation only.
For the proposed test, replay both ratios across the cutoff and compare live scores, masks and output bits with the separate paths.
Reject a refresh that overwrites the shared 512 keys.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
The tiles adapt `v41astra_ops` including the schedule from philbert440, Apache-2.0.

### v41retry

**Source** `kernels/v41retry/retry.cu` and `engine/src/vllm/model_executor/kernels/v41retry_bind.py`.
`kernels/build.py` extracts `dmv_load.cuh` from `engine/src/csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh`.

**Switch** `VLLM_V41_RETRY_QKV6=1` replaces `v41tiles.dense6` for unsplit Q8 when `SLIM6` is off.
The profile enables both `SLIM6` and `SPLIT_QKV6`.
`RETRY_GATE6=1` replaces `v41astra.gate6` for six rows.
Both alternative routers are off.

**Contract** Contiguous 16-byte aligned FP16 [6,5120] times Q8 code and scale planes gives FP16 [6,1280] and [6,512].
BF16 router weights [384,5120] give FP32 [6,384].
Combine Q8 chains 0 through 3 in order and retain the router’s twenty partials.

**Why** Fetching weights earlier cost 3–5 µs in a previous trial.
Variant 2 splits columns across 112 blocks instead of 56 and avoids spilled plane pointers.
Gate variant 7 folds 32 logical lanes into eight physical lanes.

**Record** Nine mirrored sets on one V100 at 185 W and 1530/1053 MHz took 55.488 versus 58.080 µs for four Q8 calls and 293.632 versus 405.248 µs for forty gates.
Server changes were within measurement noise.

**Port** Retune blocks per output before changing the sums.
Compare a native BF16 product only with the same input precision and reduction order.

**Build** `one v41retry`

**Proof** For the proposed test, replay captured rows into NaN-filled buffers against both operators above, comparing every output bit.
Reject a build swapping Q8 chains 1 and 2 or skipping a gate partial.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
Uses the engine’s Apache-2.0 DMV helpers.

### v41slim

**Source** `kernels/v41slim/slim.cu` and `engine/src/vllm/model_executor/kernels/v41slim_bind.py`.
`kernels/build.py` extracts the generated header `dmv_load.cuh` from `engine/src/csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh`.

**Switch** `VLLM_V41_SLIM6=1` replaces `v41tiles` projections for `QB6`, `WOA6`, `WOB6` and the `v41retry` path for `QKV6`.
`SPLIT_QKV6=1` takes captured target Q8 calls.
`SLIM_EXPERTS6=1` independently replaces the `SHARED6` gate and up projection.

**Contract** Six FP16 rows in and out.
Q8 maps 5120 to 1280 and 512.
Q5_K maps 1280 to 8192, two disjoint 4096 groups to 1024 each, 2048 to 5120 or 5120 to two sets of 576.
For N weights, code, high and scale planes occupy N/2, N/8 and N/8 bytes for Q5_K and N, zero and N/8 for Q8.

**Why** One loop serves several Q5_K shapes.
Smaller code survives more of a layer in the instruction cache.

**Record** A V100 at 1053 MHz memory took 55.6 versus 51.2 µs with four projections warm in isolation, yet the captured layer fell from 274.1 to 254.3 µs and 278.0 to 254.7 µs.

**Port** Keep the four-chain Q8 order.
Request 64 KiB dynamic shared memory for the grouped output and shared gate paths or split them.
Time the whole layer.

**Build** `one v41slim`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_slim6.py` checks dispatch and planes on CPU.
For the proposed test, compare all five forms bitwise against the replaced launches in graph replay.
Reject reading the other staging buffer on a later group.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
Retain Dennis Vertzyas’s MIT v100-skinny notice with the folder.

### v41slima

**Source** `kernels/v41slim/attend6_c.cu` includes `kernels/v41slim/attend6.cu` with `kernels/v41slim/draft.h` and `kernels/v41slim/mma.cuh`.

**Switch** `VLLM_V41_SLIM_ATTEND6=1` selects this form of `ATTEND6`, which requires `TILE_KV6`, `ATTN_POST_DECODE` and `STEP_ROPE`.
Off, `v41dk23.attend6` takes rotated queries.

**Contract** Use FP16 [6,16,512] queries, a [256,512] window ring, six new values, validity and positions, 512 int32 picks per row and 288-byte packed keys.
Preserve ascending groups of four in both products and the sink softmax group sum `(0+2)+1`.
Update the ring when requested and return inverse-rotated, rounded FP16 [6,16,512].

**Why** Expand keys during the products and reuse one instruction sequence across 256 threads.
The staged path wrote 3.75 MiB of half keys and read them twice.

**Record** Code shrank from 60.5 to 29.9 KB.
On one V100 at 1053 MHz memory, attention inside the layer took 24.6 and 24.7 µs against 30.1 and 30.4 µs.

**Port** Check the 94 KiB shared memory opt-in and whether all ten blocks of a row can progress.
Split scoring from output if waiting blocks could exclude a producer.

**Build** `one v41slima`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_slim_attend6.py` checks arguments on CPU.
For the proposed test, compare ring and output bits against `v41dk23.attend6` on replay.
Delay one score slice by 20 µs and reject waiting for nine arrivals instead of ten.

**Credit** PLI Labs, Apache-2.0.
The attention layout descends from the vLLM and philbert440 schedule, Apache-2.0.

### v41slimr

**Source** `kernels/v41slim/slim_route.cu` and `engine/src/vllm/model_executor/kernels/v41slimr_bind.py`.

**Switch** `VLLM_V41_SLIM_ROUTE6=0` leaves `v41retry.gate6` and the Triton `_astra_pick6` or `_live_pick6` active.
Enabling this pair needs `GATE6=1`, `ROUTE6=1`, `ROUTE_FAST=1` and `ROUTE_WARPS=4`.
Leave `ROUTE4` off.

**Contract** Multiply FP16 [6,5120] by BF16 [384,5120] to FP32 [6,384].
Combine four chains as `(0+2)+(1+3)`, fold lanes by XOR 4, 2, 1 and combine twenty groups in five ordered fours with the same pairing.
Rank square roots of softplus scores plus bias, breaking ties by lower ID.
Marked dead drafts use row zero.
Normalize six unbiased scores padded to eight by pairing four apart, then two, then one.
Divide by the total plus 1e−20 and multiply by 1.5.
Return FP32 weights and int32 IDs [6,6].

**Why** Loop over rows and picks to shrink the two programs from 20.8 to 5.7 KB.
The extra loop work cost more than the instruction cache saved.

**Record** On one V100 with 877.5 MHz memory, router time inside a layer rose from 15.1 to 19.2 µs despite identical outputs.
The smaller version stayed off.

**Port** Benchmark both launches in the layer.
Preserve the threshold at logit 20 and the approximate exponential, square root and division if the output must match.

**Build** `one v41slimr`

**Proof** `engine/src/tests/models/test_deepseek_v41_slim_route6.py` checks dispatch on CPU.
Proposed.
Compare logits, IDs and weights bitwise with the two reference steps on live and dead rows.
Reject adding bias into the normalization or preferring a higher tied ID.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
The selection follows the 1CatAI DeepSeek package by yangzhuxinyzx, Apache-2.0.

### v41slims

**Source** `kernels/v41slim/slim_settle.cu` and `engine/src/vllm/model_executor/kernels/v41slims_bind.py`.

**Switch** `VLLM_V41_SLIM_SETTLE6=1` needs `SETTLE6=1`.
Off, call `PushHC6.transition` after attention and `v41dk23.settle6` after experts with six separate routes per row.

**Contract** Start with FP16 [6,5120] projections or shared rows plus FP16 [36,5120] routes.
Apply six ordered FP32 fused multiply-adds per row, round to half and add shared in half.
Sum ranks 0 through 3 in FP32 and round once.
Update FP32 [6,4,5120] residuals, balance the 24 coefficients and write the next normalized FP16 rows and FP32 mix.

**Why** One 24 KB program replaces three totalling about 80 KB.
It mixes residuals during peer writes and reuses the push kernel’s alternating mailboxes.

**Record** On one V100 at 877.5 MHz memory, the two whole-layer trials fell from 326.4 and 325.9 to 318.8 and 320.6 µs.

**Port** The manifest uses CUDA 12.4.
Keep one ordered stream per rank and the shared mailbox offsets.
Verify progress for each group of twenty blocks or separate the reduction and finish launches.

**Build** `one v41slims`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_slim_settle6.py` checks both dispatches on CPU.
For the proposed test, alternate both halves in a four-rank graph and compare residual, mix and output bits against the separate steps.
Reject adding shared before rounding routes.

**Credit** PLI Labs, Apache-2.0.
The push and mix idea comes from potatoesndbacon’s MIT maya-volta-deepseek.
The protocol follows vLLM’s Apache-2.0 push reduction.

### v41slimx

**Source** `kernels/v41slim/slim_experts.cu`, `kernels/v41slim/fp4.cuh` and `engine/src/vllm/model_executor/kernels/v41slimx_bind.py`.

**Switch** `VLLM_V41_SLIM_EXPERTS6=1` requires `EXPERT6_W13=1` and `EXPERT6_W2=1`.
Off, use `v41tiles.w13_six` and `v41tiles.w2_six`.
The same switch also selects the shared gate and up in `v41slim`.

**Contract** With the int32 route permutation, IDs and offsets, read QPN bytes [384,N,K/2], scale bytes [384,N,K/32] and 384 FP32 factors.
Gate and up map FP16 [6,5120] to [36,1152].
After separate SwiGLU, down maps [36,576] to [36,5120].
Add eight FP32 warp partials in order 0 through 7 and scatter half pairs back by route.
Down assigns five 16-wide steps per warp except the last, which gets one.

**Why** The unrolled gate and up code occupied 34.6 KB.
The layer trial compared four loop variants.
The chosen bodies cover four steps for gate and up and one for down.

**Record** With `SLIM6` active on V100s at 1053 MHz memory, enabling the routed and shared changes together cut layer times from 271.6 and 273.9 to 263.8 and 263.6 µs.
The routed code was not measured alone in that pair.

**Port** Retile the SM70 fragments with the QPN prepack.
Keep the last down step, permutation and warp sum order.
Measure instruction reuse across a layer.

**Build** `one v41slimx`

**Proof** `engine/src/tests/models/test_deepseek_v41_slim_experts6.py` checks dispatch and planes.
Proposed.
Compare both outputs bitwise with the tile operators on repeated and distinct experts.
Reject losing step 35 or storing to the sorted slot.

**Credit** PLI Labs, vLLM and Peuqui’s 1CatAI #742 backend, Apache-2.0.
Preserve the MIT notice for Dennis Vertzyas’s v100-skinny.

### v41index

**Source** `kernels/v41slim/slim_index.cu`, `kernels/v41slim/slim_index_parts.cuh` and `kernels/v41slim/slim_index_score.cuh`.
`NEW_SCORE` would substitute `kernels/v41slim/slim_score.cuh`.
The launcher is `engine/src/vllm/model_executor/kernels/v41index_bind.py`.

**Switch** `VLLM_V41_INDEX_OWN6=1` replaces `SCORE_PUSH6` followed by `INDEX_SELECT` and requires both.
It takes six live-search rows with eight heads per row and 512 picks.
Switch it off for separate scoring, reduction and selection.

**Contract** Each rank takes 48 FP16 query heads of 128, 48 half weights, 68-byte keys, six positions and validity flags.
For ratio one or two sum FP16 partials in rank order in FP32 and round to half.
Rank +0 above −0 and prefer lower positions on ties.
Return int32 [6,512] in position order with −1 padding.

**Why** Each rank owns 128 positions per 512, sums them and sends only contenders.
All ranks must run identical searches in order for mailbox reuse.

**Record** On four linked 185 W V100s with 1053 MHz memory at 128000 positions, warm search fell from 103.5 to 68.2 µs at ratio two and 126.0 to 83.9 µs at ratio one.
An ordinary replay missed a signed-zero tie fault until the test supplied partials directly.

**Port** Build with CUDA 12.4.
Verify peer writes on all twelve directed links before running an isolated test.
Compare a full reduction and stable sort if remote writes cost more than repeating selection.

**Build** `one v41index`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_index_own6.py` checks dispatch and mailbox placement.
For the proposed test, compare every rank with a CPU sort, including both signs of zero at the cutoff supplied directly as partials.
Reject merging the two zeros.
Ordinary scorer output missed this fault.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
Scoring follows the guarded implementation on yangzhuxinyzx’s 1CatAI #1277 path.

### v41route4

**Source** `kernels/v41route4/slim_route4.cu`, `engine/src/vllm/model_executor/kernels/v41route4_bind.py` and `engine/src/vllm/models/deepseek_v41/six_rows.py`.

**Switch** `VLLM_V41_ROUTE4=0` keeps the separate gate, live or ordinary pick and `v41astra.group6`.
Enabling it needs graph capture, TP4 push mailboxes, all experts resident, unpruned routes, `SETTLE6`, `GATE6`, `ROUTE6`, `GROUP6`, `ROUTE_FAST=1` and `ROUTE_WARPS=4`.
Keep `PRED_STATS=0` and `SKIP_BELOW=0` so prediction statistics and route substitution stay inactive.

**Contract** Each rank computes 96 of 384 BF16 gate rows against FP16 [6,5120] and sends FP32 scores to all ranks.
Preserve the dot, dead-row, bias, tie and weight rules of `v41slimr`.
After all six rows, stably group 36 routes by expert slot.
Emit [6,6] IDs and weights, int32 permutation and group IDs [36] and offsets [37].
Pad unused groups with ID zero and offset 36.

**Why** Three serial launches blocked expert work.
Combine them and divide the gate across ranks.
A four-rank sum between calls protects the single-use mailbox.

**Record** Four V100s with 1053 MHz memory matched all 48 direct cases.
Warm loop time per layer rose from 36.6 to 38.9 µs and cold from 591.1 to 595.0 µs.
The trial stopped before serving.

**Port** Require concurrent progress for senders and waiters.
Compare against the three local steps if communication costs more than the saved gate work.

**Build** `one v41route4`

**Proof** `engine/src/tests/models/test_deepseek_v41_route4.py` checks plan ownership and routing on CPU.
Compare IDs, weights, permutation, group IDs and offsets with separate launches on every rank.
The historical five-of-six completion fault escaped when rows finished together.
Delay one row and require that broken build to fail.

**Credit** PLI Labs, Apache-2.0.
The reference router and push protocol follow the vLLM and 1CatAI engine, Apache-2.0.

### v41split

**Source** `kernels/v41slim/slim_split.cu`, `engine/src/vllm/model_executor/kernels/v41split_bind.py` and `engine/src/vllm/models/deepseek_v41/six_rows.py`.
`kernels/build.py` extracts the generated header `dmv_load.cuh` from `engine/src/csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh`.

**Switch** `VLLM_V41_SPLIT_QKV6=1` needs `QKV6` and TP4 push mailboxes.
It replaces the full Q8 projection and separate query RMS norm only for captured six-row target graphs.
Off, the supplied `SLIM6` computes both projections locally.

**Contract** Each rank computes 448 of 1792 columns from FP16 [6,5120] and two Q8 planes.
Add FP32 chains 0 through 3 in order, round to half and send to every rank.
On the 1280 query columns keep the two square sums per lane, XOR 16 down to 1, combine within each warp then add the two warp sums.
Divide by 1280, add 1e−20, take reciprocal square root and apply norm weights.
Return FP16 [6,1280] and unnormalized [6,512].

**Why** Each rank reads 2.6 MB of weights in place of 10.3 MB.
The selected `AHEAD=1` build reads one group ahead.
A single-card layer test with three quarters preloaded left out the wait for peers.

**Record** In one three-stage boot at 185 W and 1530 MHz with 500 greedy output tokens, paired round times fell 1.58% and 1.30% on prose.
The legal-text comparison was inconclusive because repeat controls differed by 0.54% against 0.37% allowed.

**Port** The 28 sending blocks must progress beside six waiting blocks.
Keep a TP4 sum on the same stream between uses of the mailbox.
Time local projection if peer traffic is costly.

**Build** `one v41split`

**Proof** `engine/src/tests/models/test_deepseek_v41_split_qkv6.py` checks graph routing and buffers.
Replay alternating layers on all four ranks against the local projection and norm.
Reject a build swapping chains 1 and 2 or including key columns in the norm.

**Credit** PLI Labs, Apache-2.0.
The DMV loader and push protocol follow the Apache-2.0 vLLM and 1CatAI engine.

### v41emc

**Source** `kernels/v41emc/coupling.cu`, `kernels/v41emc/card.h` and `engine/src/vllm/models/deepseek_v41/max_coupling.py`.

**Switch** `VLLM_V41_MAX_COUPLING=1` uses `DRAFT_TOKENS`, `ACCEPT_SHARD`, `COUPLED_DRAFTS` and `COUPLED_SHARD` for a single sampled request.
`COUPLED_DRAFT_TEMP=0.7` scales draft temperature.
Off, use shared keyed noise.
Multiple requests, grammars, log probabilities, top-k, top-p, min-p and penalties keep the existing checks.
Greedy rounds keep the shard checks.

**Contract** Draw five int64 guesses from four FP16 [5,local vocabulary] logit shards with a four-bit Markov correction.
Save the actual FP32 draft scores, token and position per request slot.
For target law p and proposal q keep x with probability `min(1,p(x)/q(x))`.
On refusal sample normalized `max(p−q,0)`.
After all accepted guesses draw from p.
Return int64 [1,width] and one int32 count.
Consume each saved draw once.

**Why** Shared noise can discard a guess that the two distributions could share.
Retaining q makes the rejection correction possible without gathering vocabulary rows.

**Record** On four linked V100s at 185 W and 1053 MHz memory, the draw took 69 versus 89 µs.
The kernel trial included 685 checked rounds and a million-round distribution test.
This timing excludes verification.

**Port** Preserve independent noise for drawing, accepting and replacing and the same rank order everywhere.
Check 16-byte packet visibility or use a collective.
Where two workers share a card, the loader requires `ONE_SPLIT=1`.

**Build** `one v41emc`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_max_coupling.py` checks routing and slot state.
For the proposed test with captured p and q, compare acceptance with `sum min(p,q)` and each output frequency with p using simultaneous 99% binomial intervals.
Reject the supplied `-DBREAK_NO_SUBTRACTION`.

**Credit** PLI Labs, Apache-2.0.
Speculative sampling follows Leviathan et al. and Chen et al. The shared-noise reference follows TensorFold contributors and Jay Leaton, Elevatormusic/TensorFold #25, under the Apache-2.0 and MIT notices in `engine/NOTICE`.

### v41dk23_ops

**Source** `kernels/v41dk23/binding.cpp`, `kernels/v41dk23/binding6.cpp`, `kernels/v41dk23/dense8.cu`, `kernels/v41dk23/attend.cu`, `kernels/v41dk23/experts.cu`, `kernels/v41dk23/open.cu`, `kernels/v41dk23/transition.cu`, `kernels/v41dk23/accept.cu`, `kernels/v41dk23/tokens.cu`, `kernels/v41dk23/settle6.cu` and `kernels/v41dk23/attend6.cu`.
See also `kernels/v41dk23/dense8.cuh`, `kernels/v41dk23/pick.cuh`, `kernels/v41dk23/fp4.cuh`, `kernels/v41dk23/mma.cuh` and `kernels/v41dk23/draft.h`.

**Switch** `VLLM_V41_DRAFT_CHAIN=1`, `DRAFT_TOKENS=1` and `ACCEPT_SHARD=1` replace regular draft layers, separate Markov picks and gathered greedy or keyed shard checks.
Picks need `MARKOV_SHARD`.
Disable `MAX_COUPLING` and change `LIVE_ROWS` from 0.03 to zero before disabling picks or checks.
Sampled rounds normally use `v41emc`.
`ATTEND6` and `SETTLE6` also use this library for the target when their slim replacements are off.
`engine/src/vllm/models/deepseek_v41/six_rows.py` loads it at preparation even when both slim paths run.

**Contract** Three draft layers take five FP16 rows of width 5120 through a 128 + 5 window, three MXFP4 routes per row and four FP32 residual streams.
E4M3 weights have one UE8M0 scale per 32 × 32 block.
Rescale FP32 accumulators between blocks, accumulate ascending K within each warp, combine in warp order and round once to FP16.
Sum TP4 transitions in rank order.
Pick the lower ID on ties and keep the matching prefix plus the target token.
The target attention and expert transition contracts are those of `v41slima` and `v41slims`.

**Why** Batch projections, compute router and shared work together and keep five dependent picks in one grid.
Screen Markov candidates in four bits and rescore contenders from BF16 rows.

**Record** On a TP4 V100 board at 1053 MHz memory, changing the pick grid from 127 blocks of 256 threads to 43 of 768 raised single-worker time from 64.9 to 89.1 µs but left room for concurrent work.
The library was not measured alone.

**Port** Rebuild the lane permutation in `engine/src/vllm/models/deepseek_v41/draft_pack.py` with the matrix instructions.
Prove all waiting blocks can run together or split the picks.
Check that every thread reaches each barrier.

**Build** `one v41dk23_ops`

**Proof** Proposed.
Compare picks with five separate Markov scans and acceptance with gathered logits including ties and invalid IDs.
Compare draft projections with the unpacked FP64 product under a declared error bound and target attention and transitions bitwise with the staged steps.
Reject a build admitting a padded vocabulary ID or reordering target rank sums.

**Credit** PLI Labs, vLLM and 1CatAI, Apache-2.0.
DeepSeek’s DSpark design is MIT.
Peuqui proposed the block FP8 approach in #2063.
The experts adapt Dennis Vertzyas’s MIT v100-skinny through Peuqui’s grouped QPN backend in #742.
The push and mix idea comes from potatoesndbacon’s MIT maya-volta-deepseek.

### v41lk23_exchange

**Source** `kernels/v41lk23/v41lk23_exchange.cu` and `engine/src/vllm/model_executor/kernels/v41_rows_exchange.py`.

**Switch** `VLLM_V41_ROWS_EXCHANGE=1` needs `HC_ROWS=1`, TP4 and NCCL arithmetic.
Disable `INDEX_LONG` before setting this to zero for full NCCL sum and gather.

**Contract** Split contiguous FP16 [R,5120] into four runs of ceil(R/4) rows and clip the last.
Scatter from 820 through 4096 rows overwrites only the local run.
Round each addition in `((a+b)+c)+d` to half using the 48 orders learned from NCCL.
Gather from 768 through 4096 rows concatenates without arithmetic.

**Why** The next layer needs only a quarter of the sum.
Send tiles before waiting, fence before signalling and await acknowledgement before reuse.

**Record** In 4092-row tests on the three linked V100 quartets at 185 W, scatter took 0.38–0.40 ms against 0.62–0.64 ms for NCCL.
Gather lost at 0.42 against 0.37 ms.
Core clocks varied, so compare within each board.

**Port** Check all twelve channel boundaries and the measured orders again.
Prefer stock collectives if the topology or NCCL algorithm changes.

**Build** `one v41lk23_exchange`

**Proof** `engine/src/tests/v1/worker/test_v41_rows_exchange.py` checks order learning and row splits.
Shipped `VLLM_V41_ROWS_EXCHANGE=check` compares words with the reference.
At 4091 and 4092 rows reject the supplied `-DBREAK=1` rank swap and `-DBREAK=2` missing tile.

**Credit** PLI Labs, Apache-2.0.
Flag order follows the Apache-2.0 vLLM, 1CatAI and SGLang push code.
The measured sum order comes from NVIDIA NCCL 2.27.5, BSD-3-Clause.

### v41lk23_hop

**Source** `kernels/v41lk23/v41lk23_hop.cu`, `engine/src/vllm/v1/worker/gpu/v41_hop.py`, `engine/src/vllm/v1/worker/gpu/v41_pp_handoff.py` and `engine/src/vllm/v1/worker/gpu/pp_utils.py`.

**Switch** `VLLM_V41_PP_HOP6=1` uses `PP_LEAN_HANDOFF=1`, five draft tokens and `PP_GATHER6=0`.
The profile’s `READ_SLICES=30` requires both this path and `PP_BULK=1`.
In three stages set `READ_SLICES=0` before switching the hop off for NCCL transfers and result broadcasts.

**Contract** Move six rows byte for byte.
Each TP rank sends its quarter of FP32 [6,4,5120] residual and [6,4] pre weights.
A mirror boundary adds FP16 [6,512] KV and [6,128] index keys together.
A boundary carrying packed Engram adds int32 [6,864].
Reassemble quarters in rank order.
The separate return path delivers up to six chosen IDs and five drafts as int64 [1,11] and two int32 counts.

**Why** Separate receives, gathers and copies delayed each round.
Land tiles directly under one PCIe switch or in pinned host memory across switches.
The receiver distributes each tile over NVLink.
Return tokens through pinned host memory in both cases.

**Record** At 185 W on V100s, 10000 transfers each way per rank matched on both direct and host routes.
One full-clock host route measured 246 versus 354 µs median round trip.
Mixed clocks made the overall speed result inconclusive.

**Port** The manifest uses CUDA 12.4.
Check the PCI tree and copy bits before permitting direct writes.
Keep the system fence before the numbered flag and require acknowledgement before reusing any of eight slots.
Prefer NCCL if topology or progress cannot be established.

**Build** `one v41lk23_hop`

**Proof** `engine/src/tests/v1/worker/test_v41_pp_wire.py` checks selection and PCI routing.
Compare changing payloads and return counts with NCCL beyond eight rounds with a late receiver.
Reject `-DBREAK=3` reading the same peer twice or `-DBREAK=4` dropping remote pre weights.

**Credit** PLI Labs, Apache-2.0.
The three-stage layout and KV mirror follow PLI Labs’ 1CatAI/1Cat-vLLM #1031.
The collective reference is NVIDIA NCCL, BSD-3-Clause.

### v41_push_hc6_sm70

**Source** `kernels/v41_push_hc6/v41_push_hc6.cu` and `engine/src/vllm/model_executor/kernels/v41_push_hc6.py`.

**Switch** `VLLM_V41_PUSH_HC6=1` needs `HC_FUSED`, `HC6_PARTS` and `HC6_FINISH` in the six-row target graph.
`SLIM_SETTLE6` and `SETTLE6` take the work while sharing its allocation.
Disable those in that order to exercise push directly.
Off, reduce then run the transition.

**Contract** Add local routed and shared FP16 [6,5120] rows in half if separate.
Sum four ranks in order in FP32 and round to half.
Mix FP32 [6,4,5120] residuals and form [6,20,24] dots and [6,20] squares.
Preserve `(0+2)+(1+3)` across four warps.
Astra finishes the normalized FP16 rows and next mix.

**Why** Overlap peer writes with residual work.
Two alternating mailboxes carry 16-byte packets on one ordered stream per rank.

**Record** In a three-stage single-request test with four V100s per stage at 185 W and 1530 MHz, steady generation across about 900, 61440 and 128000 prompt tokens rose 1.99% from 168.84 to 172.20 tokens/s.
The read result was inconclusive.

**Port** Require full peer access and verify packet visibility and the `0x7f7f7f7f` empty marker.
Otherwise time a collective followed by the same transition.

**Build** `one v41_push_hc6_sm70`

**Proof** The proposed test replays at least three rounds and compares residuals, partials and normalized output bitwise with separate reduction and `hc6_parts` plus `hc6_finish`.
Reject rounding between ranks or pairing adjacent warps.

**Credit** PLI Labs, Apache-2.0.
The push and mix idea comes from potatoesndbacon’s MIT maya-volta-deepseek.
The protocol follows vLLM and 1CatAI’s Apache-2.0 push code.

### v41tiles

**Source** `kernels/v41tiles/tiles.cu`, `kernels/v41tiles/panels.cu`, `kernels/v41tiles/decode.cu`, `kernels/v41tiles/woa.cu`, `kernels/v41tiles/dense.cu`, `kernels/v41tiles/shared.cu`, `kernels/v41tiles/act.cu`, `kernels/v41tiles/tiles.h`, `kernels/v41tiles/fp4.cuh` and `kernels/v41tiles/binding.cpp`.
`kernels/build.py` prepares `dmv_load.cuh` and the fragment header from `engine/src/csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh` and `engine/src/csrc/sm70_turbomind/ops/mma_fragments_sm70.cuh`.

**Switch** `VLLM_V41_EXPERT_DECODE=1` from six rows and `EXPERT_PREFILL=1` above six replace grouped QPN.
Expert tiles need all 384 packed experts and eight splits.
`EXPERT6_W13` and `EXPERT6_W2` specialize six rows before `SLIM_EXPERTS6` takes both.
`EXPERT_PANELS` handles 192 through 4096 prompt rows with `EXPERT_W13_K64` and `EXPERT_W2_K80` taking precedence.
The latter uses `v41pfw2`.
`SWIGLU6` and `SWIGLU_TAIL` replace the activation at six and 7–36 rows.
`EXPERT_REDUCE_PREFILL` replaces the weighted sum at 1024–4096 rows unless `FFN_SUM` takes it.
`QKV6`, `QB6`, `WOA6`, `WOB6` and `SHARED6` replace dense DMV calls before slim and split paths.

**Contract** For M FP16 rows of 5120 group six routes each by int32 permutation, IDs and offsets.
Use QPN byte planes [384,N,K/2] and [384,N,K/32] and 384 FP32 scales.
Gate and up give [6M,1152], clipped SwiGLU gives [6M,576] and down gives [6M,5120] in FP16.
Keep the eight ordered FP32 partials per product and six FP32 weighted contributions in route order.
Dense six-row Q8 and Q5_K use the shapes under `v41slim`.

**Why** Earlier grouped launches reread weights across prompt rows.
Share them over panels and handle a short panel separately.
For six rows specialize the 36 slots instead.

**Record** On one V100 at 36–38 °C the 4092-row layer 5 native expert test fell from 9.227 to 8.084 ms with panels.

**Port** Remap the QPN fragments with their prepack and recheck the SM70 guard.
Compare grouped GEMM at actual route counts including partial panels.

**Build** `one v41tiles`

**Proof** The proposed test replays six and 4092 real rows against the native projections and dense DMV.
Compare each slot before the FP32 sum and the final bits.
Reject a down projection in sorted slot order or a dropped partial panel.

**Credit** Dennis Vertzyas’s v100-skinny kernels and prepack, MIT.
Preserve the folder notice.
Peuqui’s 1CatAI/1Cat-vLLM #742 backend, vLLM and PLI Labs, Apache-2.0.

### v41qpn576

**Source** `kernels/build.py` patches `engine/src/csrc/sm70_turbomind/ops/skinny_moe_qpn_sm70.cu` with `kernels/v41qpn576/compact.patch`, appends `kernels/v41qpn576/w2.cu` and stages `engine/src/csrc/sm70_turbomind/ops/mma_fragments_sm70.cuh` to compile `v41qpn576.cu`.
Dispatch is in `engine/src/vllm/model_executor/layers/fused_moe/experts/nvfp4_8r_native.py`.

**Switch** `VLLM_V41_EXPERT_PACKED576=1` loads the down operator for all-resident experts.
Decode and prompt use it where specialized tiles do not take down.
The reference is the engine’s `skinny_moe_qpn_sm70` on zero-padded 640-wide inputs and weights.
Switching layouts also needs matching packs, `LOAD_AHEAD=0` and the packed-only tile paths disabled.
Compare the operators directly to avoid changing the pack.

**Contract** FP16 [6M,576] to [6M,5120] by int32 route plan.
Each expert stores QPN codes [5120,288], 18 scale bytes per output and one FP32 factor.
Address 36 groups of 16 but compute eight warp partials of five groups, supplying positive zeros for groups 36 through 39.
Add partials in warp order in FP32 and round to half once.

**Why** Padding wasted 64 channels per down row.
The patch separates the stored stride from the arithmetic width so existing split boundaries survive.

**Record** In the 175 W three-stage packed-layout trial c7a in `docs/measurements.md`, memory fell by 756 to 878 MiB per card on comparable samples.
The two long-context rounds grew by 0.095 and 0.155 ms.
This missed the speed target.
Trial x2 later brought the layout into service.
The kernel was not measured alone.

**Port** Remap the prepack and fragments together.
Keep the same virtual zero tail and test both single and multiple row blocks.
Recheck 16-byte alignment and the 65535-slot grid limit.

**Build** `one v41qpn576`

**Proof** Proposed.
Use one rank’s real experts in both layouts.
Compare every routed down bit against padded QPN for one, six and 4092 rows including repeats.
Reject a patch using four groups per warp or dropping the sole real group of warp seven.

**Credit** PLI Labs, vLLM and Peuqui’s 1CatAI #742 backend, Apache-2.0.
Retain Dennis Vertzyas’s MIT v100-skinny notice.

### v41pfw2

**Source** `kernels/v41pfw2/w2.cu`, `kernels/v41pfw2/w2.h`, `kernels/v41pfw2/fp4.cuh`, `kernels/v41pfw2/binding.cpp` and `engine/src/vllm/model_executor/layers/fused_moe/experts/nvfp4_8r_native.py`.

**Switch** `VLLM_V41_EXPERT_W2_K80=1` needs `EXPERT_PANELS=1`.
It replaces `v41tiles.w2_panels` for 192 through 4096 prompt rows.
Decode keeps its own down projection.

**Contract** Use the packed QPN down planes and int32 route plan of `v41qpn576`.
Map FP16 [6M,576] to [6M,5120].
For each 128-column tile accumulate seven 80-wide FP32 partials followed by one of width 16.
Add in that order and round once.
Odd tiles begin halfway through a 32-weight scale group.
Scatter by the original route.

**Why** Staging 64 inputs cost 166–178 µs more per layer.
Matching the five-group sums removed conditional merges.
A four-block register target spilled.
The selected 128-thread block handles one through four panels of eight rows with all warps at each barrier.

**Record** In nine mirrored sets on V100s at 185 W and 1530/1053 MHz, layer 5 at 192 tokens fell from 460.800 to 432.640 µs.
Savings of 1.77% at 4092 rows and 1.35% at 4096 stayed within the 1.8% noise band.

**Port** Retune register pressure and the double buffer together.
Preserve the half-scale overlap and the shuffle before masking the final panel.
Compare the stock grouped product on real route counts.

**Build** `one v41pfw2`

**Proof** Proposed.
Compare all output bits with both `w2_panels` and packed QPN at 192, about 900, 4092 and 4096 tokens.
Reject a build starting each odd tile at the next scale or dropping group 35.

**Credit** Adapted from the v41tiles panels by PLI Labs and vLLM contributors, Apache-2.0.
Peuqui’s 1CatAI #742 carries Dennis Vertzyas’s MIT v100-skinny.
Keep its notice.

### v41pf20

**Source** `kernels/v41pf20/payload.cu`, `kernels/v41pf20/payload.h`, `kernels/v41pf20/binding.cpp` and `engine/src/vllm/model_executor/layers/deepseek_v41_engram_io.py`.

**Switch** `VLLM_V41_ENGRAM_DMA=1` replaces Triton `_copy_request` with a split and two stream-ordered host copies.
`ENGRAM_UNPACK=1` replaces `_decode_rows`.
Both require MXFP4 and apply at 256 through 4096 tokens.

**Contract** Split int64 hashes [T,2,24] into contiguous [2,24T].
Per table expand uint8 [24T,144] to FP16 [24T,256].
Read 128 code bytes low nibble before high, then eight exponent bytes for groups of 32.
Preserve signed zero, multiply in FP32 and round once to half.

**Why** Scattered writes to host memory were erratic.
For decoding, stage eight rows in nine 128-byte transactions and assign a warp to each row.

**Record** For 4092 tokens on one V100 at 1530/877 MHz, unpacking the two tables took 2.2733 and 2.2764 ms against 6.9939 and 7.3027 ms separately.

**Port** Keep 16-byte alignment and disjoint buffers.
Check copy overlap, publication order and the cost of staging against direct reads.

**Build** `one v41pf20`

**Proof** The proposed test compares both host planes to the input slices and every decoded half bit with `_decode_rows` on real table rows at both limits.
Reject a channel swap or reversed nibble pair.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
DeepSeek’s Engram design is MIT.
The 1214 weights come from LibertAIDAI.
ISTA-DASLab supplied the four integer tables.

### v41mhc

**Source** `kernels/v41mhc/v41mhc.cu` and `engine/src/vllm/model_executor/kernels/mhc/deepseek_v41_regs.py`.

**Switch** `VLLM_V41_MHC_PREFILL=1` defaults on from 30 rows.
Off, use the Triton transition.
`MHC_LIB` overrides the library path.
`HC_PREFILL_PROJECT` handles coefficient partials at 30–64 and 1024–4096 rows and `HC_FOLD` takes the rest.
`HC_PREFILL_MIX` can finish the mix through 4096 rows.
Expansion and normalization still run here.

**Contract** Update FP32 [R,4,5120] residuals in place from [R,5120] branch rows, four post weights and a 4 × 4 mix per row.
Collapse with four weights and normalize before rounding to FP16 [R,5120].
The optional FP32 [24,20480] projection produces twenty partials per coefficient and twenty square sums per row.

**Why** Keep five four-float vectors per thread in registers.
A changed reduction moved half outputs by one unit in the last place.
Restoring the Triton lane order also made the coefficients exact.

**Record** One V100 replay matched residuals and output on 776 captured calls and coefficients on all 768 mixed calls.
Median time at 4092 mixed rows fell from 3.4171 to 2.0480 ms.

**Port** Keep `--fmad=false` and the virtual lane pairings.
Inspect register spills with 256 threads per row before changing the tile.

**Build** `one v41mhc`

**Proof** Proposed.
Disable `HC_PREFILL_PROJECT`, `HC_FOLD` and `HC_PREFILL_MIX`.
Compare output, residual, pre, post and mix bits with Triton at 30, 1816 and 4092 rows.
Reject a reordered collapse or rounding before normalization.

**Credit** Adapted from yangzhuxinyzx’s 1CatAI/1Cat-vLLM #1588.
vLLM contributors and PLI Labs, Apache-2.0.

### v41lk23_engram and v41bt23_engram

**Source** Both build `kernels/v41lk23/engram_reader.cpp` with `kernels/v41lk23/engram_reader.h`.
`engine/src/vllm/model_executor/layers/v41_engram_reader.py` and `engine/src/vllm/model_executor/layers/deepseek_v41_engram_io.py` select them.

**Switch** `VLLM_V41_ENGRAM_QUICK=1` selects `v41lk23_engram` for rounds.
`READ_SLICES=30` gives prompt chunks a separate `v41bt23_engram` reader.
Set `READ_SLICES=0` for a single reader, then `ENGRAM_QUICK=0` for `SharedEngramReader`.

**Contract** Four ranks must submit matching counts and int64 IDs to each of two tables, 24 IDs per token per table.
Sort and read unique IDs, restore repeats in request order and publish 144-byte rows.
Wait for all consumers before reuse.
Fail on mismatch, invalid ID or short read.

**Why** Waking 64 helpers for 144 rows delayed 15 of 65 profiled rounds by 0.3 to 2.6 ms even with resident tables.
The coordinator handles up to 1024 requested rows using nonblocking reads and sends misses and longer lists to the pool.
The chunk build increases idle sleep from 5 to 200 µs.

**Record** The quick reader passed alongside other changes in a twelve-card trial.
Throughput gain for either reader was not measured alone.

**Port** These are CPU libraries.
Check Linux `preadv2` with `RWF_NOWAIT` on the actual filesystem, offsets and ready flags.
Measure idle CPU use separately from latency.

**Build** `one v41lk23_engram` and `one v41bt23_engram`

**Proof** `engine/src/tests/models/gguf/test_v41_engram_reader.py` builds both idle settings from the matching copy under `engine/src/csrc/v41lk23/engram_reader.cpp`.
It checks file bytes, repeated IDs, errors and idle chunk CPU below 6% of a core.
Repeat on the manifest sources and reject a build using table zero’s offset for both channels.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
The reader follows the engine’s shared Engram protocol.
DeepSeek’s Engram design is MIT.
The separate gather proposal is squibloads’ 1CatAI #1342.

### v41k

**Source** `kernels/v41k/v41k.cu` includes `kernels/v41k/v41k_batch.cuh`, `kernels/v41k/v41k_diet.cuh`, `kernels/v41k/v41k_dmv_xb.cuh`, `kernels/v41k/v41k_fast.cuh`, `kernels/v41k/v41k_fast_gu.cuh`, `kernels/v41k/v41k_fp8_xb.cuh`, `kernels/v41k/v41k_idx_varlen.cuh`, `engine/src/csrc/sm70_turbomind/ops/gguf_dp4a.cuh` and `engine/src/csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh`.

**Switch** `VLLM_V41K_LIB` gives the file and `VLLM_V41_EM=1` permits loading.
The profile sets `DMV_X=1` over `dmv13`, `INDEX_REDUCE=1` over full all-reduce, `INDEX_TILED=1` over the base decode scorer and `DRAFT_GEMV2=1` over `fp8_gemv`.
The small-row transition uses `HC_V3=1` with `HC_CUDA=0`.
The original IQ path with `EM=0` only supports TP1.

**Contract** For one to eight FP16 rows, multiply Q5_K or Q8_0 dense planes or block-scaled FP8 weights into FP16 rows.
Separate stacked kernels handle up to 24 rows.
Reduce only live FP16 index scores across four ranks in FP32 order 0 through 3 and round once.
The IQ expert operators group six routes by encounter order, use Q8_1 activations and integer dots and can gather four 576-wide shards for a 1280-row down partition.

**Why** Grouping avoids repeated weight decoding.
The live reduction saves moving unused capacity.
Each block owns its own epoch flags.

**Record** The grouped IQ path decodes each distinct expert once per layer.
The old decode scorer spent 25.6 or 48.9 µs per call at zero live keys in the capacity tests in `kernels/v41idx/v41idx.cu`.
The whole library was not measured alone.

**Port** Use the manifest’s CUDA 12.6 and TurboMind includes.
Keep warp and split counts fixed for dense comparisons.
For full index reduction on a group without complete peer access, turn off `INDEX_OWN6`, `SCORE_PUSH6` and then `INDEX_REDUCE`.

**Build** `one v41k`

**Proof** The proposed test compares `dmv13_x` with `dmv13` at identical splits and the live prefix with four ordered FP32 additions rounded to half.
Replay successive lengths on four ranks.
Reject swapped ranks or a stale final live column.

**Credit** PLI Labs, vLLM and yangzhuxinyzx’s 1CatAI/1Cat-vLLM #1277, Apache-2.0.
OpenMMLab and Shanghai AI Laboratory’s TurboMind is Apache-2.0.
The ggml authors’ llama.cpp integer formulas and codebooks are MIT.

### v41idx

**Source** `kernels/v41idx/v41idx.cu`, `kernels/v41idx/v41idx_ref.cuh`, `engine/src/vllm/models/deepseek_v41/index_tiled.py` and `engine/src/vllm/models/deepseek_v41/attention_ops.py`.

**Switch** `VLLM_V41_INDEX_TILED=1` loads `INDEX_TILED_LIB`.
The shipped `INDEX_TC=1` supersedes the tiled calculation.
Disable `INDEX_OWN6`, `SCORE_PUSH6` and then `INDEX_TC` for this scorer.
Also disable `INDEX_TILED` for `v41k.index_scores_decode`.

**Contract** For H of 4 or 8 and T × H at most 64 use FP16 queries [T×H,128] and weights [T×H].
Each 68-byte key holds 64 low-nibble-leading E2M1 pairs and four biased exponents.
Round keys to half.
Accumulate 128 FP32 fused products in order, round to half, rectify, weight and round to half.
Sum heads in order in FP32.
Write FP16 [T,N] only below `(positions[T−1]+1) // ratio` using int64 positions.

**Why** A block per 32 allocated keys wasted launches.
At most two blocks per SM loop over live 64-key tiles.
Each thread scores four keys across all heads.

**Record** The capacity grid took 25.6 or 48.9 µs per call at zero live keys and 497 or 1061 µs at 300000 keys.
The tiled replacement matched the deployed scorer on GPU.
Its gain was not measured alone.

**Port** Retune resident blocks and shared loads while keeping a single dot chain.
Preserve the row stride even when the bank is wider than the key store.

**Build** `one v41idx`

**Proof** The library ships `index_scores_ref`.
The proposed test compares both scorers with `v41k` for both head counts and live widths 0, 63, 64 and 65.
Check untouched tail bits and reject a full final tile write.

**Credit** PLI Labs and vLLM contributors, Apache-2.0, on yangzhuxinyzx’s 1CatAI/1Cat-vLLM #1277 path.

### v41idx3

**Source** `kernels/v41idx3/v41idx3.cu` and `engine/src/vllm/models/deepseek_v41/index_tiled.py`.

**Switch** `VLLM_V41_INDEX_TC=1` requires `INDEX_TILED=1`.
`INDEX_TC_LIB` overrides the sibling path.
Six-row calls prefer `INDEX_OWN6` for 512 picks, then `SCORE_PUSH6` with a live bank, then `SCORE6`.
All three ship on.
Disable them to isolate this scorer and turn off `INDEX_TC` for `v41idx`.

**Contract** Keep the live prefix, 68-byte keys, half roundings and head sum of `v41idx` for one to eight tokens with eight heads.
Four int64 counters track cells needing closer checks, heads recomputed, nonempty calls and live cells.

**Why** Volta tensor cores add four products at once.
Use exponent bounds to prove all partial sums exact.
Recheck doubtful cells by head and recompute unproved heads with the sequential fused chain.

**Record** In the 175 W three-stage V100 trial in `docs/measurements.md` under p6b, a single request at about 128000 tokens cut median round time from 26.633 to 25.829 ms after a short follow-up and 26.677 to 25.719 ms after a cold read.
The guard recomputed 8544 heads across the trial.

**Port** The manifest uses CUDA 12.6.
Verify the target’s fragment mapping and accumulator precision.
Keep the sequential path wherever the bound cannot prove equality.

**Build** `one v41idx3`

**Proof** The proposed test compares shipped variant 0 and forced sequential variant 2 with `v41idx` on captured rows that trigger recomputation.
Reject unguarded variant 1 on a rounding-sensitive head where it disagrees and check all tail bits.

**Credit** PLI Labs and vLLM contributors, Apache-2.0, on yangzhuxinyzx’s 1CatAI/1Cat-vLLM #1277 path.

### v41pidx

**Source** `kernels/v41pidx/v41pidx.cu`, `engine/src/vllm/models/deepseek_v41/index_fuse.py` and `engine/src/vllm/models/deepseek_v41/attention_ops.py`.

**Switch** `VLLM_V41_INDEX_FUSE=ilp4` needs `INDEX_TOPK=1` and `INDEX_FUSE_LIB`.
The profile sets `INDEX_TILE_MB=32`.
Zero the fusion switch for `torch.mm`, ReLU, multiply and sum.
With fusion on, distributed scoring can take whole blocks.
On eligible wide tiles `SCORE_PAIRS=1` takes even widths before `SCORE_PREFILL=1`.

**Contract** FP16 queries [R,8,128], weights [R,8] and expanded keys [N,128] give FP16 [R,N] with positive zero beyond the live prefix.
Accumulate K quads in order, round scores and weighted rectified products to half separately.
For `ilp4` pair heads four apart and add pairs 0 through 3 in FP32 before rounding.

**Why** Hold eight head scores in registers.
Write two bytes per pair instead of passing a [R,8,N] intermediate through memory.
Preserve collective tile boundaries.

**Record** A top-k batching trial used one 150 W V100, 4092 rows, eight heads, ratio one and 250000 keys.
Before changing top-k batching the whole index call took 122.6 ms with `ilp4`, a 32 MiB tile and 64 MiB block budget against 349.3 ms unfused.
The scorer was not measured alone.

**Port** Check the new cuBLAS dot order and PyTorch reduction.
Try `seq`, `ilp2`, `ilp4` and `tree` against them.
Keep fusion off if none matches.

**Build** `one v41pidx`

**Proof** The proposed test compares shipped `index_head_scores` with `torch.mm` and `index_head_sum` with the four separate operations on real tiles.
Check live bits and positive zero padding.
Reject a tree reduction on a tile where `ilp4` and `tree` differ.

**Credit** PLI Labs’ 1CatAI/1Cat-vLLM #1388 on yangzhuxinyzx’s #1277 path and vLLM contributors, Apache-2.0.
The fusion idea follows Peuqui’s #1280 and #1282 and Phil Tompkins’s `philbert440/deepseek-v4.1-v100` scorer.

### v41draft

**Source** `kernels/v41draft/v41draft.cu` and `engine/src/vllm/models/deepseek_v41/draft_gemv.py`.

**Switch** `VLLM_V41_DRAFT_GEMV2=1` replaces `v41k.fp8_gemv` for `FP8_GEMV=1`.
`DRAFT_GEMV2_LAYOUT=0` uses two warp groups from four rows.
`DRAFT_MP_SHARD=1` computes a quarter of the main projection then gathers.
Disable it for the replicated call.
`DRAFT_CHAIN=1` uses separate dense kernels inside draft layers.

**Contract** FP16 [M,K] times E4M3 bytes [N,K] with UE8M0 scales per 32 × 32 block gives FP16 [M,N].
M is 1 through 8 and K a multiple of 32.
Accumulate 16 products in FP32, apply scale and combine lanes by XOR 16, 8, 4, 2, 1.
Add splits in order, then optional bias, and round once.

**Why** At six rows the original used 162 registers and fit one block per SM.
Two warp groups allowed two blocks.
Prefetch the next codes and decode in pairs.
The last block sums partials and resets its counter, removing a second launch.

**Record** The p3c trial on three stages of V100s at 200 W added this switch after the pipeline scheduling changes and found no regression.
The kernel gain was not measured alone.

**Port** Preserve the full matrix’s split count when sharding.
Give each weight exclusive zeroed int32 counters and FP32 [split,M,N] scratch for split or biased calls.
Compare native FP8 only at matching scale and rounding boundaries.

**Build** `one v41draft`

**Proof** The proposed test replays one, five and eight rows against `v41k.fp8_gemv` with the same split.
Check all output bits, gathered column order and zero counters after reuse.
Reject summing splits by arrival or computing the split count from shard width.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
The reference is yangzhuxinyzx’s 1CatAI/1Cat-vLLM #1277.
DeepSeek’s DSpark is MIT.

### ds41_sparse_prefill

**Source** `kernels/sparse_prefill/ds41_sparse_prefill_sm70.cu` and `engine/src/vllm/models/deepseek_v41/prefill_fused_attn.py`.

**Switch** `VLLM_V41_PREFILL_FUSED_ATTN=1` uses `PREFILL_FUSED_SO` for eager ring prompts from 17 rows.
`PREFILL_FUSED_MODE=3` needs `ATTN_FUSED=1`.
Off, gather then run the two batched products and sink softmax.
For packed 16-head calls `ATTN_PACKED_PREFILL=1` selects Astra.
`ATTN_BANKS=1` precedes `ATTN_WARP_PASS=1` on eligible large slices.
`ATTN_LAST60=1` includes the 60-row tail at 4092 rows.

**Contract** FP16 queries and output [T,H,512] use groups of 16 heads.
Int64 IDs select 128 FP16 window rows and optionally 512 resident 288-byte FP4 records.
Treat −1 as masked.
K equals V.
Mode 3 computes ascending FP32 dot chains, runs the Triton softmax with the sink only in the denominator, then multiplies FP16 probabilities by V in slot order and rounds once to half.

**Why** Avoid materializing [64,640,512] half keys.
Four warps pass along one accumulator instead of adding four rounded partials.
Short tails normally keep the original gather path.

**Record** In a V100 replay with random inputs, 8188 rows and 64K context, mode 3 cut median layer time over 20 samples from 42.7 to 21.2 ms at ratio two, 41.3 to 21.5 at ratio one and 13.6 to 2.66 for windows alone.
Mode 2 changed bits on all 40 cases.
Prefetching the next 16 keys spilled registers and lost time.

**Port** Probe both batched products again at full and partial pass sizes.
Keep the 32-byte query alignment and require the entire reachable compressed range in the hot ring.

**Build** `one ds41_sparse_prefill`

**Proof** The proposed test compares mode 3 scores and output bits with gathered `torch.bmm` and `_sink_softmax` at 64, 65 and 4092 rows, including invalid IDs and ring wrap.
Exercise the extension directly to exclude Astra.
Reject splitting the dot into four independent sums.

**Credit** Adapted from Phil Tompkins’s `philbert440/deepseek-v4.1-v100`.
The original and the changes by vLLM contributors and PLI Labs are Apache-2.0.

### k2attn

**Source** `kernels/k2attn/k2_attn.cu` and `engine/src/vllm/models/deepseek_v41/attention_ops.py`.

**Switch** `VLLM_V41_ATTN_CHAIN=1` selects configuration 1014 and order 0 inside `_attend_fused`.
Turn off `SLIM_ATTEND6`, `ATTEND6` and `TILE_KV6` in order to reach the gathered six-row path.
Then disable `ATTN_QK6` for its six-row query product and `ATTN_PV_DECODE` for its output product through six rows.
All ship on.
Disable `ATTN_CHAIN` for both `torch.bmm` calls.

**Contract** For 2 through 8 rows multiply FP16 [R,16,512] by gathered FP16 [R,640,512] transposed to get FP32 [R,16,640].
The external sink softmax gives FP16 probabilities.
Multiply by the same keys for FP16 [R,16,512].
Start each 16 × 16 tile at zero and accumulate in ascending K order.

**Why** One warp stages 16-byte loads four steps ahead without splitting the sum.
At one row or width 128 the reference chooses other algorithms.

**Record** On a V100 with six real rows in graph replay the installed module saved 14.56 and 15.56 µs per step at layers 4 and 22.
Extending the dispatch to one row failed all six such cases.

**Port** Use CUDA 12.6 for the recorded build.
The manifest allows a 20-byte spill for a four-way variant.
Recheck the cuBLAS chain before tuning load depth.

**Build** `one k2attn`

**Proof** The proposed test compares both products bitwise with the two batched calls on captured layers in eager mode and graph replay.
Test configuration 11 with order 0 and reject its shipped order 1 even and odd split.
Configuration 1014 refuses order 1.

**Credit** PLI Labs, Apache-2.0.
The adapter is part of the Apache-2.0 vLLM and 1CatAI engine.

### v41prefmoe

**Source** `kernels/v41prefmoe/prefill_iq.cu`, `kernels/v41prefmoe/schedule.h`, `engine/src/csrc/sm70_turbomind/lmdeploy/src/turbomind/kernels/gemm/arch/config_sm70_s884.h`, `engine/src/vllm/model_executor/layers/quantization/gguf_prefill_iq.py` and `engine/src/vllm/model_executor/layers/quantization/gguf_shared_prefill.py`.

**Switch** `VLLM_V41_PREFILL_IQ_GEMM=1`, `PREFILL_IQ_GRID=160` and `PREFILL_IQ_TILES=4,4,4,4,4,4` select 64 × 128 tiles for both projections of all three IQ formats.
This needs GGUF IQ experts, more than six rows and TP4 row-split down.
The resident NVFP4 experts bypass it.
Off, use `_C.gguf_grouped_prefill_gemm_sm70_out` on the same IQ banks.

**Contract** Use int32 offsets for 1 to 32 experts and 16-byte pointer and stride entries for each prepared weight and scale table.
IQ1_M, IQ2_XXS and IQ2_XS use groups of 16, 32 and 16.
Int32 indices select FP16 [M,5120] rows for FP16 [R,1152].
After activation and gather, down maps contiguous FP16 [R,2304] to FP16 [R,1280].
R is at most 98304.
Keep the unsplit TurboMind K order.
The caller sums in FP32 by tile and then by route within the tile.

**Why** A separate launch builds a list of nonempty row tiles from offsets.
Adjacent blocks work down groups of up to four list entries for the same column tile to reuse weights.
Each block advances by the grid size.

**Record** An earlier V100 trial with real GGUF weights and substitute activations and indices summed planner and product times over 46 stage-zero cases of 8188 and 2616 tokens.
Retuning alone saved 9.44%.
A full weight iterator and grouped schedule with that tuning saved 10.85% against the original setup.
Two-step lookahead lost time.
The kernel was not measured alone on this profile.

**Port** Replace the SM70 main loop and validate the codebooks and strides before changing the device check.
Compare grids 0, 80 and 160 against the target’s grouped GEMM.
Keep the plan private to one forward and stream.

**Build** `one v41prefmoe`

**Proof** Proposed.
Replay real IQ banks, route IDs and activations against both reference projections.
Include empty experts and a final group shorter than four tiles.
Compare every live half and untouched guard row.
Reject a build that drops the partial group or uses sorted slots as input indices.

**Credit** PLI Labs’ 1CatAI/1Cat-vLLM #1387, vLLM contributors and OpenMMLab’s lmdeploy TurboMind, Apache-2.0.
The ggml authors’ llama.cpp IQ tables are MIT.

### v41qpnrb4

**Source** `kernels/build.py` appends `kernels/v41qpnrb4/qpn_rb4_append.cu` to `engine/src/csrc/sm70_turbomind/ops/skinny_moe_qpn_sm70.cu` and stages `engine/src/csrc/sm70_turbomind/ops/mma_fragments_sm70.cuh` to compile `v41qpnrb4.cu`.
See `engine/src/vllm/model_executor/layers/fused_moe/experts/nvfp4_8r_qpn_rb.py` and `engine/src/vllm/model_executor/layers/fused_moe/experts/nvfp4_8r_native.py`.

**Switch** `config/serve.yaml.in` sets the required `nvfp4_8r_prefill_rb` to `rb4`.
This loads and checks the library even when the shipped prompt tiles take the work.
`EXPERT_W13_K64` and `EXPERT_W2_K80` precede `EXPERT_PANELS`, then `EXPERT_PREFILL`, then QPN.
Packed down uses `v41qpn576` with its own row count control.
For ordinary QPN, `rb2` calls `_C.skinny_moe_qpn_sm70`.
Decode is unchanged.

**Contract** FP16 [M,5120] gives [6M,1152] gate and up.
Padded down maps [6M,640] to [6M,5120].
Use int32 permutation, expert IDs and offsets.
Each N × K expert has NK/2 QPN code bytes, NK/32 E8M0 scale bytes and one FP32 factor.
Eight warps take equal runs of K/16 groups.
Add FP32 partials in warp order and round once to half at the original slot.

**Why** Skewed routing forced repeated weight reads and dequantization.
When the ceiling of slots divided by experts exceeds eight, each block reuses weights for four groups of eight rows instead of two.
Otherwise both launchers use one group.

**Record** In a single-card V100 prompt QPN trial, four groups matched the reference in 30 cases and used 11 to 15% fewer cycles.
Eight groups failed.
A gain on the shipped server was not measured alone.

**Port** Retarget the SM70 m8n8k4 fragments and pack together.
Keep K divisible by 128, N divisible by 64 and at most 65535 slots.
Check the register cost of two adjacent column tiles.
The manifest records an 8-byte spill for this variant.

**Build** `one v41qpnrb4`

**Proof** Proposed.
Run the two launchers directly with the same real groups on both sides of the eight-row threshold, including an expert with more than 32 slots.
Compare every slot bit for both projections.
Reject skipping the fourth eight-row group or adding warp partials in reverse.

**Credit** PLI Labs, vLLM and Peuqui’s 1CatAI #742 backend, Apache-2.0.
Retain Dennis Vertzyas’s MIT v100-skinny notice.

### k3s4_blas

**Source** `kernels/build.py` copies `engine/src/vllm/models/deepseek_v41/s4_blas.cpp`.
Dispatch is in `engine/src/vllm/models/deepseek_v41/dense_tm.py` and `engine/src/vllm/models/deepseek_v41/prefill_dense_blas.py`.

**Switch** `VLLM_V41_PREFILL_WOA_BATCHED=1` admits 8188 rows.
`WO_A_BATCHED_4K=1` independently admits 4092 and 4096 target prompt rows.
The shipped 4096-token budget reaches the latter sizes.
Turn both off for the grouped Q5_K projection or the per-group projection and slice in `engine/src/vllm/models/deepseek_v41/model.py`.

**Contract** Restore Q5_K weights to contiguous FP16 [4096,2048] or reuse them from `PROMPT_CACHE`.
Each group of FP16 [M,2,4096] uses its own 1024 columns.
Mode 2 uses one strided batched call with FP32 accumulation, disallows reduced-precision reduction and repacks disjoint results into independent FP16 [M,2048].

**Why** Computing all 2048 columns for each group wasted half the work.
A failed allocation once left the borrowed cuBLAS handle in the wrong math mode.
The wrapper now restores it on every exit.

**Record** The 8188-row wrapper passed 160 layer and rank cases with cuBLAS 120804.
In the 175 W three-stage V100 trial c2a in `docs/measurements.md`, enabling the 4K path raised single-request cold read throughput by 4.2, 4.0, 4.0 and 7.0% at 60705, 93025, 247948 and 425779 tokens.
Rounding changed.
Only one of seven served answers was identical.

**Port** Requalify algorithm −1 and both vendor libraries.
The builder records version 120804 and the historical 8188-row qualification literally in the JSON.
Keep graph capture off and the 22 MiB of scratch private per stream.

**Build** `one k3s4_blas`

**Proof** Proposed.
Compare both groups with the original Q5_K projection at 4092, 4096 and 8188 rows and check that 2616 stays outside.
Require exact 8188-row bits and document a bound before accepting changed 4K rounding.
Retain results across two streams and check the handle after allocation failure.
Reject using group zero’s weight offset twice or omitting math-mode restoration.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
NVIDIA cuBLAS is supplied under the CUDA Toolkit licence.

## Engine extensions

These are the other native libraries in the sm_70 engine wheel.
They are selected by `engine/src/setup.py` and `engine/src/CMakeLists.txt`.
Some belong to other models supported by the fork.
Their presence does not show that DeepSeek calls them.
There is no per-library off switch in the build recipe.
For a failing operation isolate the dispatcher call, omit it from the test and use the reference below.
Look up each registered operator and its full signature with `git grep -n -F 'OPERATOR' -- engine/src`.
The paths in this section start under `engine/src/`.
`ops/` below means `csrc/sm70_turbomind/ops/`.

After the wheel's CMake configure step use a disposable build tree.
Define this function once after sourcing `scripts/common.sh`.

```bash
wheel_target() (
  set -eu
  target=$1
  set -- "$BUILD_DIR"/engine/build/temp.*/CMakeCache.txt
  test "$#" -eq 1 && test -f "$1" || exit 2
  PATH="$VENV/bin:$CUDA_128/bin:$PATH" CUDA_VISIBLE_DEVICES= \
    "$VENV/bin/cmake" --build "$(dirname "$1")" --target "$target" -j 1
)
```

This compiles a target and its dependencies.
It does not install a wheel.
Use the full build for an integrated test.
`triton_kernels` is a fetched package.
JIT programs compile when specialized.
Trace a JIT failure to the decorated Python function and the exact argument types and strides.
Run it against the unfused operation before and after graph capture.
Poison a masked lane and check that it cannot change a live result.
The package is MIT.
The installed compiler version is pinned separately in `config/requirements.txt`.

Three more libraries enter the wheel through `bundle_flash_attn_v100` and `bundle_flash_qla_sm70` in `engine/src/setup.py`.
They use separate builds.
From the root, after sourcing `scripts/common.sh`, use this helper on the original target.
It selects one extension in a temporary copy of the package and prints the output directory.
Use the complete wheel build to package it and remove build paths.

```bash
bundle() (
  set -eu
  export CUDA_HOME="$CUDA_128" PATH="$VENV/bin:$CUDA_128/bin:$PATH"
  export CC=gcc-14 CXX=g++-14 CUDA_VISIBLE_DEVICES= MAX_JOBS=1 TORCH_CUDA_ARCH_LIST=7.0
  stage=$(mktemp -d)
  echo "$stage"
  case "$1" in
    flash_attn_v100_cuda|paged_kv_utils)
      cp -R engine/src/flash-attention-v100 "$stage/flash"
      cd "$stage/flash"
      grep -Fq 'ext_modules=get_ext_modules(),' setup.py
      sed -i 's/ext_modules=get_ext_modules(),/ext_modules=[e for e in get_ext_modules() if e.name == os.environ["ONE_EXT"]],/' setup.py
      ONE_EXT="$1" "$PY" setup.py build_ext --inplace
      ls "$PWD/$1"*.so ;;
    flash_qla_sm70_gdn_strided)
      "$PY" - "$stage" "$1" <<'PY'
import sys
from torch.utils.cpp_extension import load
src = "engine/src/flash_qla/ops/gated_delta_rule/chunk/sm70/csrc/gdn_forward.cu"
mod = load(name=sys.argv[2], sources=[src], build_directory=sys.argv[1],
           extra_cuda_cflags=["-O3"], extra_cflags=["-O3"], with_cuda=True)
print(mod.__file__)
PY
      ;;
    *) exit 2 ;;
  esac
)
```

### _C


**Source** `csrc/torch_bindings.cpp`, `csrc/custom_all_reduce.cuh`, `ops/gguf_dense_segments_sm70.cuh` and `ops/gguf_dequant_sm70.cu`.

**Switch** Core registration.
Use direct Torch arithmetic and explicit rank gathers for the tested call.

**Contract** The dense restore consumes packed codes and statistics and emits FP16 `[K,N]`.
The peer sum consumes one equal-sized contribution per rank.
Keep its exact reduction tree and stream fences.

**Why** Direct loads avoid unpack buffers.
Peer stores avoid an extra collective launch.

**Record** The fork added Volta-specific paths to the vLLM operators.
Separate history not recorded.
Gain not measured alone.

**Port** Check the `_C` dispatch before changing a side library.
Try library GEMM and an ordered gather on devices without peer access.

**Build** `wheel_target _C`

**Proof** Compare a whole matrix and a four-rank cancellation case with the independent references.
Reject swapped high bits or an omitted rank.

**Credit** vLLM, 1CatAI, OpenMMLab, Shanghai AI Laboratory and SGLang Team, Apache-2.0.
Dennis Vertzyas and v100-skinny contributors and ggml, MIT.

### _C_stable_libtorch


**Source** `csrc/libtorch_stable/torch_bindings.cpp` and `csrc/libtorch_stable/activation_kernels.cu`.

**Switch** Registered stable Torch operations.
Isolate the selected op and compare its Torch expression.

**Contract** For gated SiLU, split the last dimension `2D` into gate and value and return `silu(gate)*value` with width D in the input dtype.

**Why** The fused pointwise pass avoids materializing the activation.

**Record** Stable API registration.
Tuning history not recorded.
Gain not measured alone.

**Port** Match the Torch ABI and vector alignment.
Try compiled Torch for odd widths.

**Build** `wheel_target _C_stable_libtorch`

**Proof** Compare against separate activation and multiplication at real widths.
Reject swapping the halves.

**Credit** vLLM and 1CatAI, Apache-2.0.
Individual imported operators retain the licences in engine/NOTICE.

### _C_gguf


**Source** `csrc/libtorch_stable/quantization/gguf_upstream/torch_bindings.cpp`, `runtime.cu` and `runtime_dense.cu` there.

**Switch** GGUF registrations.
Use the matching ggml block decoder and a dense multiply as the reference.

**Contract** Decode exactly the requested GGUF block type.
For logical weights `[N,K]` and activations `[M,K]` the dense product has shape `[M,N]`.
Keep block statistics separate from native resident planes.

**Why** A quantized multiply saves the expanded weight read.

**Record** Imported GGUF operators.
Tuning history not recorded.
Gain not measured alone.

**Port** Test the target's unpack-and-GEMM path with conversion counted.

**Build** `wheel_target _C_gguf`

**Proof** Compare every decoded weight before products.
Reject a changed block scale.

**Credit** vllm-gguf-plugin and vLLM, Apache-2.0.
ggml and llama.cpp authors, MIT.

### _moe_C


**Source** `csrc/moe/torch_bindings.cpp`, `csrc/moe/moe_align_sum_kernels.cu` and `csrc/moe/topk_softmax_kernels.cu`.

**Switch** Generic MoE ops.
Compare separate routing, gather, per-expert multiplication and ordered accumulation.

**Contract** Align token-choice IDs by expert into padded blocks.
Exclude padding when reducing routed `[M,choices,H]` rows to `[M,H]`.

**Why** Grouping lets a block reuse an expert's weights.

**Record** Generic vLLM path.
Separate tuning history not recorded.
Gain not measured alone.

**Port** Benchmark a native grouped GEMM with the same route order and padding.

**Build** `wheel_target _moe_C`

**Proof** Compare IDs and sums with a direct loop.
Reject counting the last padded item.

**Credit** vLLM and 1CatAI, Apache-2.0.
Marlin components by Elias Frantar, Apache-2.0.

### _sm70_sampler_C


**Source** `ops/sm70_top20_philox_fragment.cpp`, `ops/sm70_top20_philox_sampler.cu` and `ops/sm70_sampler_graph_branch.cu`.

**Switch** Specialized sampler dispatch.
Compare the original sampler at the same Philox state.

**Contract** The batch-one top-20 path takes values and token indices, writes sampled token and sparse IDs and probabilities and advances the generator.

**Why** A short candidate list avoids processing a full vocabulary again.

**Record** Model-specific graph branch.
Earlier trials not recorded.
Gain not measured alone.

**Port** Preserve random-number consumption under replay or use the reference sampler.

**Build** `wheel_target _sm70_sampler_C`

**Proof** Compare IDs, probabilities and next draw.
Reject advancing the counter twice.

**Credit** vLLM and 1CatAI, Apache-2.0.

### _sm70_qsa_indexer_C


**Source** `ops/qsa_indexer_sm70.cu`.

**Switch** Shared-key query dispatch.
Use explicit paged key gathers and the score formula in `mqa_multiquery`.

**Contract** FP16 `[M,4,128]` for M=1…64 and FP16 pages `[P,B,1,128]` produce FP32 `[M,columns]` scores.
Keep request rows contiguous and honor position limits.

**Why** A block reuses compressed keys across queries of one request.

**Record** Volta MMA implementation.
Earlier trials not recorded.
Gain not measured alone.

**Port** Retile the four heads with target MMA or use batched dot products.

**Build** `wheel_target _sm70_qsa_indexer_C`

**Proof** Compare scores at page boundaries.
Reject a table lookup from the preceding request.

**Credit** vLLM and 1CatAI, Apache-2.0.

### _sm70_qsa_device_C


**Source** `ops/qsa_device_history_sm70.cu`.

**Switch** Device history dispatch.
Gather indexed K and V into a dense reference.

**Contract** FP16 queries `[M,6,256]` read byte or half history `[pages,2,rows,1,256]`, FP32 scales and int32 selection rows of at most 4096 entries.
Preserve page, position and request mapping in attention output.

**Why** Resolve selected history on device instead of staging every past row.

**Record** Indexed history implementation.
Earlier trials not recorded.
Gain not measured alone.

**Port** Try a paged attention backend only if its indexing, masking and scaling match.

**Build** `wheel_target _sm70_qsa_device_C`

**Proof** Compare decoded pages and attended values.
Reject exchanging K and V.

**Credit** vLLM and 1CatAI, Apache-2.0.

### _sm70_router_C


**Source** `ops/sm70_router.cu`.

**Switch** Specialized `top10` or `select_quantize`.
Compare the separate selector and Q8_1 packer.

**Contract** FP16 logits `[1…20,512]` yield ten FP32 weights and int32 IDs and source indices per row.
The fused variant also packs FP16 `[M,2560]` into bytes `[M,80,36]`.

**Why** Fuse route selection with input packing for small batches.

**Record** Fixed shapes exclude the 384-expert router.
Earlier trials not recorded.
Gain not measured alone.

**Port** Preserve tie and quantization rules.
Use stock selection for other shapes.

**Build** `wheel_target _sm70_router_C`

**Proof** Check every index and Q8_1 block.
Reject reversing a tie or dropping the last block.

**Credit** vLLM and 1CatAI, Apache-2.0.
Q8_1 from ggml, MIT.

### _sm70_exact_reduce_C


**Source** `ops/exact_row_reduce.cu`.

**Switch** Direct four-peer reducer.
Gather the four tensors and evaluate `tree` independently.

**Contract** One byte per FP32 output selects a parenthesization of four FP32 rank values.
Code 0 is `x0+(x1+(x2+x3))`, code 3 is `(x0+x1)+(x2+x3)`.
Round each addition.

**Why** Per-element trees reproduce rank ordering in one peer pass.

**Record** Uses 80 blocks and two epoch barriers.
Earlier trials not recorded.
Gain not measured alone.

**Port** Require progress and system-scope visibility for all peers.
Use ordered local sums after a collective gather otherwise.

**Build** `wheel_target _sm70_exact_reduce_C`

**Proof** Compare bits for every used code.
Reject a wrong tree on cancellation-sensitive elements.

**Credit** vLLM and 1CatAI, Apache-2.0.

### _gguf_expert_cache_C


**Source** `csrc/gguf_expert_cache.cpp`.

**Switch** Host cache planner.
Compare with a fully resident expert bank in a small replay.

**Contract** Consume routed IDs in ring order and publish copy and eviction decisions.
A slot must equal the expert's original bytes.

**Why** Host-side planning avoids queuing the release behind a GPU wait.

**Record** The source explains this queue deadlock.
Gain not measured alone.

**Port** Validate mapped host memory and release order.
Use resident storage when it fits.

**Build** `wheel_target _gguf_expert_cache_C`

**Proof** Replay misses and evictions and inspect every slot.
Reject a stale ID after reuse.

**Credit** vLLM and 1CatAI, Apache-2.0.

### _h3_w8a16_C


**Source** `ops/h3_w8a16.cu`.

**Switch** H3 weight preparation and GEMM.
Compare explicit dequantization then cuBLAS.

**Contract** INT8 logical `[N,K]` and FP32 channel scales give FP16 weights for `[M,K]` input.
Preserve physical orientation and the requested FP16 or FP32 result.

**Why** Keep weights compressed until the projection needs them.

**Record** Row and column representations are supported.
Earlier trials not recorded.
Gain not measured alone.

**Port** Compare native scaled GEMM including transposes and casts.

**Build** `wheel_target _h3_w8a16_C`

**Proof** Compare per-channel weights and products.
Reject applying scales along K.

**Credit** 1CatAI and vLLM contributors, Apache-2.0.

### _h3_flashinfer_C and _h3_flashattn_C


**Source** `flashinfer-sm70/csrc/h3_noncausal_sm70.cu` and `flash-attention-v100/kernel/h3/forward.cu`.

**Switch** Alternative H3 noncausal attention backends.
Compare unmasked Torch scaled dot-product attention with the same scale.

**Contract** FP16 `[batch,sequence,heads,128]` Q, K and V give output shaped like Q.
FlashInfer requires matching contiguous shapes.
The FlashAttention entry accepts a different key length.

**Why** Tiled attention avoids the full matrix of scores.

**Record** H3 Volta specializations.
Earlier trials not recorded.
Gain not measured alone.

**Port** Try stock attention with the correct transpose and causal flag before retuning tile sizes.

**Build** `wheel_target _h3_flashinfer_C` or `wheel_target _h3_flashattn_C`

**Proof** Compare with an FP32 softmax reference on full and partial tiles.
Reject applying a causal mask.

**Credit** FlashInfer community and NVIDIA, Apache-2.0.
FlashAttention contributors, D.
Skryabin, 1CatAI and NVIDIA CUTLASS, BSD-3-Clause for the adapted attention sources.

### _sm70_sparse_attention_C


**Source** `flash-attention-v100/kernel/h3/forward_sparse.cu`.

**Switch** Block-sparse H3 dispatch.
Compare dense attention with the block map expanded explicitly.

**Contract** Contiguous FP16 `[B,S,H,128]` Q/K/V, S divisible by 64, plus a per-batch and per-head block map and block sizes.
Return the attended rows with the same layout.

**Why** Exclude unmapped blocks before forming scores.

**Record** Volta sparse specialization.
Earlier trials not recorded.
Gain not measured alone.

**Port** Try native block-sparse attention with identical handling of partially live blocks.

**Build** `wheel_target _sm70_sparse_attention_C`

**Proof** Compare every live row.
Reject admitting a masked block with a nonzero value.

**Credit** 1CatAI, FlashAttention contributors, D.
Skryabin and NVIDIA CUTLASS, BSD-3-Clause.

### _vllm_fa2_C


**Source** `cmake/external_projects/vllm_flash_attn.cmake` and `cmake/patches/sm70_flash_attn_d256_pipeline.patch`.
The patch applies to `csrc/flash_attn/flash_api.cpp` inside the FlashAttention-V100 checkout fetched during configuration.

**Switch** Attention backend dispatch.
Compare Torch attention with identical masks, sequence offsets and scale.

**Contract** Match Q/K/V head geometry and output shape to the registered forward variant.
For variable lengths preserve packed token order and cumulative sequence boundaries.

**Why** Fuse the score, online softmax and value passes to limit memory traffic.

**Record** The engine fetches a Volta fork for sm_70.
Earlier trials not recorded.
Gain not measured alone.

**Port** Use the backend supported by the target and Torch version when masks and head widths match.

**Build** `wheel_target _vllm_fa2_C`

**Proof** Compare unequal lengths and boundary rows.
Reject moving a sequence offset by one.

**Credit** FlashAttention contributors and D.
Skryabin, BSD-3-Clause.
vLLM and 1CatAI integration, Apache-2.0.

### cumem_allocator and spinloop


**Source** `csrc/cumem_allocator.cpp` and `csrc/spinloop.cpp`.

**Switch** Engine support libraries.
Compare an ordinary tensor allocation and a direct host callback loop separately.

**Contract** Preserve allocation size, device, address lifetime and release.
The host wait takes a buffer, callback and timeout and reports whether the callback succeeded.

**Why** Device virtual memory controls residency.
The host loop reduces polling overhead.

**Record** These are engine infrastructure.
Earlier trials not recorded.
Gain not measured alone.

**Port** Check driver virtual memory support and CPU wait instructions independently.
Use standard allocation and waiting where they satisfy the lifetime and latency rules.

**Build** `wheel_target cumem_allocator` and `wheel_target spinloop`

**Proof** Read back a live allocation across the supported mapping cycle and test both wait outcomes.
Reject publishing a stale value or returning success on timeout.

**Credit** vLLM and 1CatAI, Apache-2.0.

### flash_attn_v100_cuda


**Source** `flash-attention-v100/setup.py` and `flash-attention-v100/flash_attn_v100/flash_attn_interface.py`.
In `flash-attention-v100/kernel/` see `fused_mha_api.cpp`, `fused_mha_forward.cu`, `fused_mha_forward_paged.cu`, `fp8_kv_bridge.cu`, `flash_decode_paged.cu`, `flash_decode_turboquant.cu` and `fused_mha_backward.cu`.

**Switch** Bundled for CUDA.
Check which binding is called.
Compare plain attention with a masked FP32 calculation on the same Q, K and V.

**Contract** Native `fwd` requires contiguous FP16 Q [B,H,M,D], K,V [B,Hkv,N,D] and any supplied output [B,H,M,D].
A unit last stride alone passes the stride check but does not ensure correct head and row addresses.
Hkv divides H.
D must be 16, 32, 64, 128 or 256.
The Python wrapper takes Q [B,M,H,D] and K,V [B,N,Hkv,D].
It permutes and materializes them, then returns time before heads.
For a causal mask align query i with key `i + max(N-M,0)`.
Apply the specified scale and mask before softmax.
Return FP16 output like Q and FP32 log sums [B,H,M].
Keep dropout zero.
Test the paged, compressed and backward calls separately using the signatures in `kernel/fused_mha_api.cpp` within the package.

**Why** Storing a full score matrix costs memory and another read.
Tile Q and K with Volta WMMA and update the softmax and value sum a piece at a time.

**Record** The source specializes the tile by D.
Earlier attempts not recorded.
Gain not measured alone.

**Port** The package builder accepts 7.0 and 7.2 but plain forward checks for 7.0.
The code contains 80-SM and 96 KiB assumptions.
Start with stock scaled dot product attention on a supported target.
Test causal alignment for M unequal to N.

**Build** `bundle flash_attn_v100_cuda`

**Proof** Compare output and log sums under a declared bound on captured rows.
Reject a variant that drops the causal mask on live rows with future keys.

**Credit** D.
Skryabin and FlashAttention contributors, BSD-3-Clause.
The vLLM and 1CatAI integration is Apache-2.0.

### paged_kv_utils


**Source** `flash-attention-v100/kernel/paged_to_contiguous.cu` and `flash-attention-v100/setup.py`.

**Switch** Bundled with Flash-V100.
Compare `paged_to_contiguous` and `paged_kv_to_contiguous` with direct indexed gathers.

**Contract** FP16 cache [blocks,P,H,D] uses explicit block, token and head strides with consecutive channels.
Use an int32 page table [B,L] and int32 sequence lengths [B].
Copy live tokens in sequence order, then token order, into [B×L×P,H,D] with a zero tail.
Use matching offsets for K and V.

**Why** A page table can point to unrelated physical blocks.
One block per sequence walks the pages and copies the live heads directly, avoiding an intermediate list of rearranged pages.

**Record** The kernel computes earlier lengths in each block and uses 256 threads.
Earlier history not recorded.
Gain not measured alone.

**Port** Check default-stream ordering with the producer and consumer.
Try a prefix sum and parallel gather for a long batch.
Prefer direct paged attention when conversion dominates.

**Build** `bundle paged_kv_utils`

**Proof** Compare every byte including the zero tail with a gather on a real nonconsecutive page table, an empty sequence and a partial page.
Reject a build using the logical page number as a physical one.

**Credit** D.
Skryabin and FlashAttention contributors, BSD-3-Clause.
See `engine/NOTICE` at the repository root.

### flash_qla_sm70_gdn_strided


**Source** `flash_qla/ops/gated_delta_rule/chunk/sm70/fused_fwd.py` and `flash_qla/ops/gated_delta_rule/chunk/sm70/csrc/gdn_forward.cu`.

**Switch** The wheel calls `bundle_flash_qla_sm70` for Volta targets.
For the gated delta rule compare with a direct per-token recurrence.
Check `_load_ext` for a prebuilt override.

**Contract** For the fixed-length forward call use contiguous Q,K [B,T,Hq,128] and V [B,T,Hv,128] of the same FP16, BF16 or FP32 type.
Hv is a multiple of Hq.
Gates and beta are [B,T,Hv].
State S is [B,Hv,128,128].
Take a = exp(g) or a = g for an already exponentiated gate.
In token order compute `delta = beta * (v - a * (k @ S))` then `S = a*S + outer(k,delta)`.
Project with the scaled query using the updated state.
Return output shaped like V and optionally the final state.

**Why** Saving a full state between tokens is costly.
Lanes keep columns in registers and share the dot products with subgroup reductions.

**Record** The bundle compiles ahead of time to avoid nvcc at runtime.
Earlier attempts not recorded.
Gain not measured alone.

**Port** Keep the FP32 state updates, fused operations and subgroup sum order for exact replay.
Retune the columns per group for register pressure.
Compare a supported recurrent implementation at the actual sequence lengths.

**Build** `bundle flash_qla_sm70_gdn_strided`

**Proof** Compare every output and the carried state with an FP64 recurrence under a stated bound, including a split sequence with nonzero initial state.
Reject applying the exponential twice.
Check the alternate state strides separately for variable lengths.

**Credit** Qwen, Alibaba, Flash-QLA, MIT.
See `engine/LICENSES/LICENSE.flash-qla`.
