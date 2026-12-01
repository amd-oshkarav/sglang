# collector_261130_qwen_3.8_mono_156

The 20261127 nightly with [sglang#46059](https://github.com/sgl-project/sglang/pull/46059) (the Hadamard-32 rotation of the online MXFP4 GDN projections) and the sgl-amd-mono plugin at `84d5261`, the head of [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156) on 2026-11-30 (the Hadamard-32 builds of K1, K2 and `layer_block`).

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261130_qwen_3.8_mono_156@sha256:3181ee5b04893fbaf919f86fa63a252b4a98cf6d9a4ffd41223b71e056bfd0c4` |
| Base image | `rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261127@sha256:235b2a4f83ac071b081324bb338dc87210263f997448666ad489141c3594d777` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt) |
| Runs | ITT YAMLs [`gdn_formats/r1130/`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/tree/75c06a829411d1b8ff795c116d54393681e86342/qwen38/spec_decode_mi355/mono_plugin/gdn_formats/r1130). The MLflow parent runs are in `gdn_formats/PLAN.md`, section "Round 1130". |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `8d612e062a` (this branch) on main `102a17d4df` (2026-11-27) | this branch | 1 commit, section "SGLang" |
| AITER | `581579ab51` (2026-11-27) | base image | none. It has the rotation of `per_1x32_f4_quant_hip` ([aiter#6734](https://github.com/ROCm/aiter/pull/6734)). |
| FlyDSL | 0.4.2 | base image | none |
| sgl-amd-mono | `84d52617f02c81c3f9f2f9d5e8cf34b530263f6e` | [omirosh/sgl-amd-mono](https://github.com/omirosh/sgl-amd-mono/tree/backup/q38v3-7-hadamard-84d5261), branch `backup/q38v3-7-hadamard-84d5261` | section "sgl-amd-mono" |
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
| `84d5261` | [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156) on [sgl-amd-mono#154](https://github.com/sgl-project/sgl-amd-mono/pull/154) `aaed556` | `84d5261` | open. The head is now `9655f39`, the rebase onto main. It has the same `qwen38_a95b_mxfp4` code. |

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_USE_FLYDSL_MOE_SORTING=1`, `ROCM_QUICK_REDUCE_QUANTIZATION=INT4`, `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`.
- `SGLANG_ROCM_GDN_ONLINE_MXFP4_HADAMARD=1` (the default) rotates the GDN projections. `0` gives plain MXFP4.
- Flags: `--enable-amd-monokernel --enforce-shared-experts-fusion --tp-size 8 --attention-backend aiter --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 --page-size 16 --disable-radix-cache --chunked-prefill-size 16384 --mem-fraction-static 0.9`. Without MTP: `--max-running-requests 64` and CUDA graphs to 64 rows.
- NEXTN: `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec`, `--max-running-requests 16` and CUDA graphs to 16 rows.

## Build again

```bash
git clone --depth 1 --branch collector_261130_qwen_3.8_mono_156 https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261130_qwen_3.8_mono_156 collector/
```

## Warnings

- `pip_freeze.txt` gives `sglang==0.5.23.dev20261127+g102a17d4df`. The editable install of the base image keeps that version. The code is `8d612e062a`.
- A plugin without the builds of [sgl-amd-mono#156](https://github.com/sgl-project/sgl-amd-mono/pull/156) refuses the rotated GDN projections, and the server does not start. For such a plugin, set `SGLANG_ROCM_GDN_ONLINE_MXFP4_HADAMARD=0`.
