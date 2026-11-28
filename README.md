# collector_261128_qwen_3.8_mono_all_k1v16

The image of [`collector_261128_qwen_3.8_mono_all_p7lat2`](https://github.com/amd-oshkarav/sglang/tree/collector_261128_qwen_3.8_mono_all_p7lat2) plus one plugin commit: K1v in the NEXTN verify steps of 16 rows (4 requests of 4 draft tokens). No SGLang change.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261128_qwen_3.8_mono_all_k1v16@sha256:5eb14fedb793d8194f018777d7f8d568a0126dbbdee52e2a63aca4de6ded61d4` (built from `7b407dda8b`, pushed 2026-11-28 21:37 UTC) |
| Base image | `rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261127@sha256:235b2a4f83ac071b081324bb338dc87210263f997448666ad489141c3594d777` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt) (the freeze of the pushed image; the same as the freeze of `..._mono_all_p7lat2`) |
| Runs | ITT YAMLs [`weekend_1128/allfse/nextn_k_r1.yaml` and `weekend_1128/allnofse/nextn_k_r1.yaml`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/tree/olga/qwen38/spec_decode_mi355/mono_plugin/weekend_1128), arm `k`. The MLflow parent runs are in `weekend_1128/PLAN.md` (section 6.4.8). |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `102a17d4df` (2026-11-27) | base image | none |
| AITER | `581579ab51` (2026-11-27) | base image | none |
| FlyDSL | 0.4.2 | base image | none |
| sgl-amd-mono | `b75b1c398e94469f40b05feac48d6914ff6dfabc` | [omirosh/sgl-amd-mono](https://github.com/omirosh/sgl-amd-mono/tree/q38v3/32-p7k1v16), branch `q38v3/32-p7k1v16` | `5eb375e` (the image of `..._mono_all_p7lat2`) plus 1 commit, section "sgl-amd-mono" |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton | 3.8.0+git669b31ac.rocm10.0.0 | base image | none |
| ROCm | 10.0.0 | base image | none |

## sgl-amd-mono

The branch is `5eb375e` (`q38v3/27-p7lat2`, the plugin of `collector_261128_qwen_3.8_mono_all_p7lat2`) with the commit below.

| Commit | PR | Source | What it does |
| --- | --- | --- | --- |
| up to `5eb375e` | see the README of [`collector_261128_qwen_3.8_mono_all_p7lat2`](https://github.com/amd-oshkarav/sglang/tree/collector_261128_qwen_3.8_mono_all_p7lat2) | `q38v3/27-p7lat2` | the stack, item 1, K1v at 4 and 8 rows, Hadamard-32, no-FSE, the P7 latency changes |
| `b75b1c3` | none yet | `a6c15a4` (`q38v3/31-k1v16`, on the K1v branch `q38v3/16-k1v`) | a verify step of 16 rows runs the 8-row K1v launch twice, on rows 0 to 7 and 8 to 15. Each launch gets the views of its rows and of its requests. The second launch takes the tag slot `layer + 128` of the shared scratch. Check mode compares the 16 rows against SGLang's GDN path. The e2e verify tests also send 4 requests |

`b75b1c3` is a cherry-pick. The branch does not have `49cd351` of the K1v branch (the check-mode K1v core bound 0.999 in place of 0.9999). Only check mode reads that bound, so the server path is the same.

The check-mode e2e tests of `b75b1c3` on the image of `..._mono_all_p7lat2` (`1128k`, 8 ranks, NEXTN 3/1/4): the smallest cosine against SGLang's GDN path.

| Check | Rows | FSE off | FSE on |
| --- | ---: | ---: | ---: |
| `k1v` core | 4 | 0.999894 | 0.999781 |
| `k1v` core | 8 | 0.999932 | 0.999922 |
| `k1v` core | 16 (the two launches) | 0.999950 | 0.999938 |
| `k2` | 16 | 0.999917 | 0.999915 |

The two verify tests fail on the 4-row values against the old bound 0.9999. The 4-row path is the same as in `..._mono_all_p7lat2`. With the bound 0.999 of `49cd351`, each check passes.

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_USE_FLYDSL_MOE_SORTING=1`, `ROCM_QUICK_REDUCE_QUANTIZATION=INT4`, `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`.
- Flags: `--enable-amd-monokernel --tp-size 8 --attention-backend aiter --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 --page-size 16 --disable-radix-cache --chunked-prefill-size 16384 --mem-fraction-static 0.9`, and the run's `--max-running-requests` and CUDA graph sizes.
- NEXTN: `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec`. K1v needs the ReplaySSM ring.
- The image runs with and without `--enforce-shared-experts-fusion`. The `allfse` arms set the flag, the `allnofse` arms do not.
- `SGLANG_AMD_MONO_K1V=0` turns K1v off at 4, 8 and 16 rows.

## Build again

```bash
git clone --depth 1 --branch collector_261128_qwen_3.8_mono_all_k1v16 https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261128_qwen_3.8_mono_all_k1v16 collector/
```

## Warnings

- [sglang#46059](https://github.com/sgl-project/sglang/pull/46059) (rotated GDN projections) is not in this image. The Hadamard-32 path runs only in the kernel tests.
- K1v runs in verify steps of 4, 8 and 16 rows: 1, 2 and 4 requests with 4 draft tokens. A step of 16 rows runs two 8-row launches. Steps of 32 rows and more run SGLang's GDN front, as before.
- The native MXFP4 MFMA and the first weights in the barrier act only in the streamed GEMM of the wide launches (steps of 17 to 32 rows: no-MTP decode at 32 requests, NEXTN verify at 8 requests). The two LDS commits also act in the resident GEMM of the split launch (decode at 9 to 16 rows). Steps of 1 to 8 rows run the code of `..._mono_all_p7lat`.
