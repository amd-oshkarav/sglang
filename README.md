# collector_261202_qwen_3.8_mono_156_k1b

The image of `collector_261201_qwen_3.8_mono_156_k1` with the sgl-amd-mono plugin at `ca050d2`: the K1 fix with a threshold (one lane rotates a whole Hadamard-32 block only when each lane has a block) on [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156) at `9655f39`.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261202_qwen_3.8_mono_156_k1b@sha256:abb21a66b3b3dcbe1bcfcc94ee707cb3896e7b17bdc12fd9708fc84c22284162` |
| Base image | `rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261127@sha256:235b2a4f83ac071b081324bb338dc87210263f997448666ad489141c3594d777` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt) |
| Runs | ITT YAMLs [`gdn_formats/r1202/`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/tree/68b25c418fc0b7d41d350bd1b5104f4debe4f12a/qwen38/spec_decode_mi355/mono_plugin/gdn_formats/r1202), arms `k1b_on` and `k1b_mx`. MLflow: [k1b_on, no MTP, r1](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/1169297213372844/runs/7cfbfcfdaeb24174bfd1d91384475109). The other parent runs and the results are in `gdn_formats/PLAN.md`, section "Round 1202". |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `8d612e062a` (this branch) on main `102a17d4df` (2026-11-27) | this branch | 1 commit, section "SGLang" |
| AITER | `581579ab51` (2026-11-27) | base image | none. It has the rotation of `per_1x32_f4_quant_hip` ([aiter#6734](https://github.com/ROCm/aiter/pull/6734)). |
| FlyDSL | 0.4.2 | base image | none |
| sgl-amd-mono | `ca050d28757f44f8e345ae7987fa7f1ff26cf36e` | [omirosh/sgl-amd-mono](https://github.com/omirosh/sgl-amd-mono/tree/q38v3/7b-hadamard-k1), branch `q38v3/7b-hadamard-k1` | section "sgl-amd-mono" |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton | 3.8.0+git669b31ac.rocm10.0.0 | base image | none |
| ROCm | 10.0.0 | base image | none |

## SGLang

| Commit | PR | PR head used | Change | Port | State on main (2026-12-03) |
| --- | --- | --- | --- | --- | --- |
| `8d612e062a` | [sglang#46059](https://github.com/sgl-project/sglang/pull/46059) | `122da99f69` | Rotate the online MXFP4 GDN projections by Hadamard-32. On by default (`SGLANG_ROCM_GDN_ONLINE_MXFP4_HADAMARD`). | full | open |

## sgl-amd-mono

| Commit | PR | PR head used | State (2026-12-03) |
| --- | --- | --- | --- |
| `9655f39` | [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156) | `9655f39` | open |
| `eaae5c4` | none yet: the follow-up of [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156) | `eaae5c4` | the K1 fix. A rotated `quant_x` of K1, K2 and `layer_block` puts a whole 1 x 32 block on one lane. |
| `ca050d2` | none yet: the same follow-up | `ca050d2` | the threshold `s * k // 32 >= THREADS`. K1 uses the one-lane form from 2 rows, and K2 and `layer_block` from 8 rows. K1 at 1 row and K2 at 4 rows keep the 4-lane form of [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156). |

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_USE_FLYDSL_MOE_SORTING=1`, `ROCM_QUICK_REDUCE_QUANTIZATION=INT4`, `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`.
- `SGLANG_ROCM_GDN_ONLINE_MXFP4_HADAMARD=1` (the default) rotates the GDN projections. `0` gives plain MXFP4.
- Flags: `--enable-amd-monokernel --enforce-shared-experts-fusion --tp-size 8 --attention-backend aiter --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 --page-size 16 --disable-radix-cache --chunked-prefill-size 16384 --mem-fraction-static 0.9`. Without MTP: `--max-running-requests 64` and CUDA graphs to 64 rows.
- NEXTN: `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec`, `--max-running-requests 16` and CUDA graphs to 16 rows.

## Build again

```bash
git clone --depth 1 --branch collector_261202_qwen_3.8_mono_156_k1b https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261202_qwen_3.8_mono_156_k1b collector/
```

## Warnings

- `pip_freeze.txt` gives `sglang==0.5.23.dev20261127+g102a17d4df`. The editable install of the base image keeps that version. The code is `8d612e062a`.
- `pip_freeze.txt` is the same as that of `collector_261201_qwen_3.8_mono_156_k1`, because `sgl-amd-mono==0.1.0.dev0` does not show the commit. The image label `ai.amd.sgl_amd_mono` and `/etc/sglang-build` give the commit `ca050d2`.
- A plugin without the builds of [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156) refuses the rotated GDN projections, and the server does not start. For such a plugin, set `SGLANG_ROCM_GDN_ONLINE_MXFP4_HADAMARD=0`.
