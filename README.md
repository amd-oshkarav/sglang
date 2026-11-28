# collector_261128_qwen_3.8_mono_all_p7lat

The image of [`collector_261128_qwen_3.8_mono_all`](https://github.com/amd-oshkarav/sglang/tree/collector_261128_qwen_3.8_mono_all) plus two plugin commits for the latency of the wide launches (32 rows): `route` of the wide MoE takes one round trip, not two, and the loads of a GDN recurrence unit take one round trip, not three. No SGLang change.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261128_qwen_3.8_mono_all_p7lat@sha256:05d034c2001dfee4cf6cff8dc2c160047a3a06f064822b893210237570e43787` |
| Base image | `rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261127@sha256:235b2a4f83ac071b081324bb338dc87210263f997448666ad489141c3594d777` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt) |
| Runs | ITT YAMLs [`weekend_1128/allfse/` and `weekend_1128/allnofse/`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/tree/olga/qwen38/spec_decode_mi355/mono_plugin/weekend_1128), arm `r`. The MLflow parent runs are in `weekend_1128/PLAN.md` (sections 6.3.3 and 6.3.4). |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `102a17d4df` (2026-11-27) | base image | none |
| AITER | `581579ab51` (2026-11-27) | base image | none |
| FlyDSL | 0.4.2 | base image | none |
| sgl-amd-mono | `17ba77f870a3dc36d4f4933fd4ddd8b067af7797` | [omirosh/sgl-amd-mono](https://github.com/omirosh/sgl-amd-mono/tree/q38v3/26-p7lat), branch `q38v3/26-p7lat` | `e65acb9` (the image of `..._mono_all`) plus 2 commits, section "sgl-amd-mono" |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton | 3.8.0+git669b31ac.rocm10.0.0 | base image | none |
| ROCm | 10.0.0 | base image | none |

## sgl-amd-mono

The branch is `e65acb9` (`q38v3/19-all`, the plugin of `collector_261128_qwen_3.8_mono_all`) with `git cherry-pick` of two commits. The patch ids are the same as the source commits.

| Commit | PR | Source | What it does |
| --- | --- | --- | --- |
| up to `e65acb9` | see the README of [`collector_261128_qwen_3.8_mono_all`](https://github.com/amd-oshkarav/sglang/tree/collector_261128_qwen_3.8_mono_all) | `q38v3/19-all` | the stack, item 1, K1v, Hadamard-32 in the split and wide launches, no-FSE |
| `9859ed9` | none yet | `de712de` on `q38v3/23-route1` | `route` of the wide MoE: lane `s` loads the shared gate of router split `s` with the expert loads, and a wave sum adds them. Before, the compiler moved the per-split loads into the `lane == 0` branch, after the top-k: a second round trip in each 32-row launch |
| `17ba77f` | none yet | `662dc68` on `q38v3/25-recur` | the GDN recurrence of the wide and split launches: the state slots, `a_log` and `dt_bias` load with the gate partials, and the first unit's state loads inside the grid barrier before the recurrence. Before, a `readfirstlane` on the slot and the loads in the gate branch made three round trips a unit |

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_USE_FLYDSL_MOE_SORTING=1`, `ROCM_QUICK_REDUCE_QUANTIZATION=INT4`, `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`.
- Flags: `--enable-amd-monokernel --tp-size 8 --attention-backend aiter --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 --page-size 16 --disable-radix-cache --chunked-prefill-size 16384 --mem-fraction-static 0.9`, and the run's `--max-running-requests` and CUDA graph sizes.
- NEXTN: `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec`. K1v needs the ReplaySSM ring.
- The image runs with and without `--enforce-shared-experts-fusion`. The `allfse` arms set the flag, the `allnofse` arms do not.
- `SGLANG_AMD_MONO_K1V=0` turns K1v off.

## Build again

```bash
git clone --depth 1 --branch collector_261128_qwen_3.8_mono_all_p7lat https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261128_qwen_3.8_mono_all_p7lat collector/
```

## Warnings

- [sglang#46059](https://github.com/sgl-project/sglang/pull/46059) (rotated GDN projections) is not in this image. The Hadamard-32 path runs only in the kernel tests.
- K1v runs only in verify steps of 1 to 8 rows: 1 and 2 requests with 4 draft tokens.
- The route change acts only in the wide launches (steps of 32 rows: no-MTP decode at 32 requests, NEXTN verify at 8 requests). The recurrence change also acts in the split launch (decode at 9 to 16 rows). The other widths run the code of `..._mono_all`.
