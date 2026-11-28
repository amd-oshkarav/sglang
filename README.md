# collector_261128_qwen_3.8_mono_draft

The image of `collector_261128_qwen_3.8_mono_all` plus the MTP draft spec of the plugin and [sglang#53137](https://github.com/sgl-project/sglang/pull/53137), which a server with a plugin draft spec needs to start. The plugin is at `c238cff81b` (`q38v3/21-draft`).

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261128_qwen_3.8_mono_draft@sha256:a017ea8126c60f73e984f774a3c7c950f2b6be26413c264b651c13c5997f8f31` |
| Base image | `rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261127@sha256:235b2a4f83ac071b081324bb338dc87210263f997448666ad489141c3594d777` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt) |
| Runs | ITT YAMLs [`weekend_1128/allfse/nextn_d_r1.yaml`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/blob/olga/qwen38/spec_decode_mi355/mono_plugin/weekend_1128/allfse/nextn_d_r1.yaml) (FSE on, with 2 profile cells) and [`weekend_1128/allnofse/nextn_d_r1.yaml`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/blob/olga/qwen38/spec_decode_mi355/mono_plugin/weekend_1128/allnofse/nextn_d_r1.yaml) (FSE off), arm `d`. Arm `a` (the all image) is the control. The MLflow parent runs are in `weekend_1128/PLAN.md`. |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `032ce33b73` | this branch: `102a17d4df` (2026-11-27) plus 1 port | section "SGLang PRs" |
| AITER | `581579ab51` (2026-11-27) | base image | none |
| FlyDSL | 0.4.2 | base image | none |
| sgl-amd-mono | `c238cff81b73dd6107e1f5c5a2cf9b45971389f2` | [omirosh/sgl-amd-mono](https://github.com/omirosh/sgl-amd-mono/tree/q38v3/21-draft), branch `q38v3/21-draft` | the plugin of `collector_261128_qwen_3.8_mono_all` (`5613568`) plus 5 commits |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton | 3.8.0+git669b31ac.rocm10.0.0 | base image | none |
| ROCm | 10.0.0 | base image | none |

`pip_freeze.txt` gives `sglang==0.5.23.dev20261127+g102a17d4df`: the version string of the editable install of the base. The build applies the port to that tree and checks the 2 changed files against `032ce33b73`.

## SGLang PRs

| Commit | PR | Head | Port | What it does |
| --- | --- | --- | --- | --- |
| `032ce33b73` | [sglang#53137](https://github.com/sgl-project/sglang/pull/53137) | `8beb60f9be` | full | `_CaptureCheck` of the AMD kernel-plugin binding returns on a draft worker. Since [sglang#46210](https://github.com/sgl-project/sglang/pull/46210), the draft CUDA graph runners run the capture tail hooks, and the check of the target's keys raises on the draft's 1-token decode graphs. The draft spec routes and reports its own steps. |

## sgl-amd-mono

The 5 commits of `q38v3/21-draft` after `5613568`:

| Commit | What it does |
| --- | --- |
| `ff99c7e` | Moves the guard block and the peer buffer setup into helpers (no change of behavior) |
| `3ddb968` | Runs K2 as the tail of the MTP draft layer (1 to 8 rows, FSE on and off) |
| `0098675` | Runs the rope of a routed draft step on the fused Triton mrope kernel: the 1-D text positions get the same position on each axis |
| `4140b62` | Splits the `fc` of a routed draft step over the TP ranks: each rank multiplies its columns, then one all-reduce |
| `c238cff` | Gives the draft's Triton rope a token stride of 1 (`positions.contiguous().expand(3, -1)`) |

The Dockerfile greps for each of these changes and for the K1v, item 1, h32 and no-FSE code of the all image.

## Tests

On this image (2026-11-28, 14:26 to 14:33 UTC): 49 pass. They are the draft unit tests `test/unit/test_qwen38_a95b_mxfp4_draft.py` (with the 2 GPU rope tests) and the 2 NEXTN check-mode tests `TestMonokernelCheck::test_verify_steps_on_the_replayssm_ring` and `..._with_the_fused_shared_expert` of `test/e2e/test_qwen38_a95b_mxfp4_server.py` (FSE off and on). The draft spec runs in the draft steps of these servers: the server logs show "MTP draft runs" for draft extend at 4 and 8 rows and draft decode at 1 and 2 rows, with K2 as the draft layer tail and `fc` split over 8 ranks, with FSE off and on.

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_USE_FLYDSL_MOE_SORTING=1`, `ROCM_QUICK_REDUCE_QUANTIZATION=INT4`, `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`.
- Flags: `--enable-amd-monokernel --tp-size 8 --attention-backend aiter --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 --page-size 16 --disable-radix-cache --chunked-prefill-size 16384 --mem-fraction-static 0.9`, `--enforce-shared-experts-fusion` for FSE on, and the run's `--max-running-requests` and CUDA graph sizes.
- NEXTN: `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec`. The draft spec runs only with NEXTN.
- `SGLANG_AMD_MONO_K1V=0` turns K1v off.

## Build again

```bash
git clone --depth 1 --branch collector_261128_qwen_3.8_mono_draft https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261128_qwen_3.8_mono_draft collector/
```

## Warnings

- [sglang#53137](https://github.com/sgl-project/sglang/pull/53137) is open. Without it, a server with `--enable-amd-monokernel`, NEXTN and this plugin does not start: the capture check raises during the draft decode graph capture.
- [sglang#46059](https://github.com/sgl-project/sglang/pull/46059) (rotated GDN projections) is not in this image.
