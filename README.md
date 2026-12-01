# collector_261201_qwen_3.8_mono_156_k1

The image of `collector_261130_qwen_3.8_mono_156` with the sgl-amd-mono plugin at `eaae5c4`: the K1 fix (one lane rotates a whole Hadamard-32 block) on [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156) at `9655f39`.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261201_qwen_3.8_mono_156_k1@sha256:1fcb905bae149e5d6de81f1ff7ac538cbe29734a42b194a1cbe102d85f12c619` |
| Base image | `rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261127@sha256:235b2a4f83ac071b081324bb338dc87210263f997448666ad489141c3594d777` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt) |
| Runs | ITT YAMLs [`gdn_formats/r1201/`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/tree/65e0f1738b070e23ce3a41625043890b835a0667/qwen38/spec_decode_mi355/mono_plugin/gdn_formats/r1201), arms `k1_on` and `k1_mx`. The MLflow parent runs are in `gdn_formats/PLAN.md`, section "Round 1201". |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `8d612e062a` (this branch) on main `102a17d4df` (2026-11-27) | this branch | 1 commit, section "SGLang" |
| AITER | `581579ab51` (2026-11-27) | base image | none. It has the rotation of `per_1x32_f4_quant_hip` ([aiter#6734](https://github.com/ROCm/aiter/pull/6734)). |
| FlyDSL | 0.4.2 | base image | none |
| sgl-amd-mono | `eaae5c420fb1239f1757af319373b06c5e5f524f` | [omirosh/sgl-amd-mono](https://github.com/omirosh/sgl-amd-mono/tree/q38v3/7b-hadamard-k1), branch `q38v3/7b-hadamard-k1` | section "sgl-amd-mono" |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton | 3.8.0+git669b31ac.rocm10.0.0 | base image | none |
| ROCm | 10.0.0 | base image | none |

## SGLang

| Commit | PR | PR head used | Change | Port | State on main (2026-12-01) |
| --- | --- | --- | --- | --- | --- |
| `8d612e062a` | [sglang#46059](https://github.com/sgl-project/sglang/pull/46059) | `122da99f69` | Rotate the online MXFP4 GDN projections by Hadamard-32. On by default (`SGLANG_ROCM_GDN_ONLINE_MXFP4_HADAMARD`). | full | open |

## sgl-amd-mono

| Commit | PR | PR head used | State (2026-12-01) |
| --- | --- | --- | --- |
| `9655f39` | [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156) | `9655f39` | open |
| `eaae5c4` | none yet: the follow-up of [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156) | `eaae5c4` | the K1 fix. A rotated `quant_x` of K1, K2 and `layer_block` puts a whole 1 x 32 block on one lane when the rows have a block for each 2 lanes or more. |

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_USE_FLYDSL_MOE_SORTING=1`, `ROCM_QUICK_REDUCE_QUANTIZATION=INT4`, `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`.
- `SGLANG_ROCM_GDN_ONLINE_MXFP4_HADAMARD=1` (the default) rotates the GDN projections. `0` gives plain MXFP4.
- Flags: `--enable-amd-monokernel --enforce-shared-experts-fusion --tp-size 8 --attention-backend aiter --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 --page-size 16 --disable-radix-cache --chunked-prefill-size 16384 --mem-fraction-static 0.9`. Without MTP: `--max-running-requests 64` and CUDA graphs to 64 rows.
- NEXTN: `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec`, `--max-running-requests 16` and CUDA graphs to 16 rows.

## Build again

```bash
git clone --depth 1 --branch collector_261201_qwen_3.8_mono_156_k1 https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261201_qwen_3.8_mono_156_k1 collector/
```

## Warnings

- `pip_freeze.txt` gives `sglang==0.5.23.dev20261127+g102a17d4df`. The editable install of the base image keeps that version. The code is `8d612e062a`.
- A plugin without the builds of [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156) refuses the rotated GDN projections, and the server does not start. For such a plugin, set `SGLANG_ROCM_GDN_ONLINE_MXFP4_HADAMARD=0`.
