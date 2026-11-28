# collector_261128_qwen_3.8_mono_all_p7lat2

The image of [`collector_261128_qwen_3.8_mono_all_p7lat`](https://github.com/amd-oshkarav/sglang/tree/collector_261128_qwen_3.8_mono_all_p7lat) plus four plugin commits for the latency of the streamed GEMM of the wide launches (17 to 32 rows). No SGLang change.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261128_qwen_3.8_mono_all_p7lat2@sha256:ff74912d47a96f64cd3ae738c58ddbe8b528db00cb1cd97092b4533c52393805` (built from `d77cca36e9`, pushed 2026-11-28 19:36 UTC) |
| Base image | `rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261127@sha256:235b2a4f83ac071b081324bb338dc87210263f997448666ad489141c3594d777` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt) (the freeze of the pushed image) |
| Runs | ITT YAMLs [`weekend_1128/allfse/` and `weekend_1128/allnofse/`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/tree/olga/qwen38/spec_decode_mi355/mono_plugin/weekend_1128), arm `l`. The MLflow parent runs are in `weekend_1128/PLAN.md` (section 6.3.4). |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `102a17d4df` (2026-11-27) | base image | none |
| AITER | `581579ab51` (2026-11-27) | base image | none |
| FlyDSL | 0.4.2 | base image | none |
| sgl-amd-mono | `5eb375e1938d1d66ae292da0915788f39d746c86` | [omirosh/sgl-amd-mono](https://github.com/omirosh/sgl-amd-mono/tree/q38v3/27-p7lat2), branch `q38v3/27-p7lat2` | `17ba77f` (the image of `..._mono_all_p7lat`) plus 4 commits, section "sgl-amd-mono" |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton | 3.8.0+git669b31ac.rocm10.0.0 | base image | none |
| ROCm | 10.0.0 | base image | none |

## sgl-amd-mono

The branch is `17ba77f` (`q38v3/26-p7lat`, the plugin of `collector_261128_qwen_3.8_mono_all_p7lat`) with the commits below. The source commits are on `q38v3/25-recur`. That branch also has the chunk rotation `639ef89`, which made the in-projection slower, so this branch does not have it. Thus `9a331e8` and `5eb375e` do not have the patch ids of their source commits: they have no rotation term in the chunk order.

| Commit | PR | Source | What it does |
| --- | --- | --- | --- |
| up to `17ba77f` | see the README of [`collector_261128_qwen_3.8_mono_all_p7lat`](https://github.com/amd-oshkarav/sglang/tree/collector_261128_qwen_3.8_mono_all_p7lat) | `q38v3/26-p7lat` | the stack, item 1, K1v, Hadamard-32, no-FSE, the route and recurrence fixes |
| `dbbce61` | none yet | `6ef29ef` | `mma_tiles` puts a `sched_barrier` after the LDS reads of the first two token tiles, so the 8 `ds_read_b128` of a chunk issue ahead of its MFMAs |
| `39a6596` | none yet | `4a527f6` | `mma_tiles` takes the weight operands as a function and converts them after the LDS reads are issued |
| `9a331e8` | none yet | `f277d93` | the native MXFP4 MFMA `v_mfma_scale_f32_16x16x128_f8f6f4` in the streamed GEMM: 2 MFMAs a chunk in place of 8, and no FP4 converts |
| `5eb375e` | none yet | `9cfc2fa` | the first weights of the out GEMM (after `gdn_recur` and `core_quant`) and of the router (after the combine) load inside the grid barrier before them (`tiled.issue_streamed`) |

The kernel tests of the source commits on the 20261127 nightly (8 ranks, traced launches at 32 rows, FSE on, in us):

| Test | Plugin | `gdn` | `gdn_back` | `attn` |
| --- | --- | --- | --- | --- |
| `1128g` | `662dc68` (the plugin of `..._p7lat`, with the test stamps) | 228.2 | | |
| `1128m2` | `4a527f6` | 226.7 | 198.6 | 190.0 |
| `1128m4` | `f277d93` (with the rotation) | 223.6 | 194.7 | 191.7 |
| `1128m5` | `9cfc2fa` (with the rotation) | 221.5 | 192.6 | 192.0 |
| `1128m6` | `33b0992` (`9cfc2fa` without the rotation: the tree of this branch with the test stamps) | 222.2 | 192.3 | 191.6 |

With FSE off, `1128m6` gives 220.9, 194.8 and 196.1 us. The two tests of `1128m6` (`test_wide32_trace`, `test_wide32`) pass. `1128m6` and `1128m5` are the same within 1 us: the rotation has no effect on top of the native MFMA.

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_USE_FLYDSL_MOE_SORTING=1`, `ROCM_QUICK_REDUCE_QUANTIZATION=INT4`, `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`.
- Flags: `--enable-amd-monokernel --tp-size 8 --attention-backend aiter --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 --page-size 16 --disable-radix-cache --chunked-prefill-size 16384 --mem-fraction-static 0.9`, and the run's `--max-running-requests` and CUDA graph sizes.
- NEXTN: `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec`. K1v needs the ReplaySSM ring.
- The image runs with and without `--enforce-shared-experts-fusion`. The `allfse` arms set the flag, the `allnofse` arms do not.
- `SGLANG_AMD_MONO_K1V=0` turns K1v off.

## Build again

```bash
git clone --depth 1 --branch collector_261128_qwen_3.8_mono_all_p7lat2 https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261128_qwen_3.8_mono_all_p7lat2 collector/
```

## Warnings

- [sglang#46059](https://github.com/sgl-project/sglang/pull/46059) (rotated GDN projections) is not in this image. The Hadamard-32 path runs only in the kernel tests.
- K1v runs only in verify steps of 1 to 8 rows: 1 and 2 requests with 4 draft tokens.
- The native MXFP4 MFMA and the first weights in the barrier act only in the streamed GEMM of the wide launches (steps of 17 to 32 rows: no-MTP decode at 32 requests, NEXTN verify at 8 requests). The two LDS commits also act in the resident GEMM of the split launch (decode at 9 to 16 rows). Steps of 1 to 8 rows run the code of `..._mono_all_p7lat`.
