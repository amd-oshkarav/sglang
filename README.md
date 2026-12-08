# collector_261208_qwen_4_d2e1v2_n51915

D-2/E-1 arm v2 of the Qwen4 MXFP4 uplift: `collector_261208_qwen_4_n51915` plus a one-launch MoE sort with the MXFP4 quant and a one-launch router, with gates from the MI355X microbenchmark.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261208_qwen_4_d2e1v2_n51915@sha256:4a8010515046ace00e0b0f0a52f6108573a5ea3bab3004a716ca8164f03aaf24` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261207@sha256:9917a41254b59a77e7c5dd98da940f2de1052f42350084c46784a887ab2154a8` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt) |
| Runs | [MLflow parent MTP](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/1859104288454213/runs/a9ca6456018c4967a68f332c09fa3d64), [MLflow parent non-MTP](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/1859104288454215/runs/523dd7557a7c4bc48709754a112efdb9), ITT YAML [`d2e1v2_base.yaml`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/blob/edf7ae4e2d59dacd4612bf76802e95e71ad5a63c/qwen4/Qwen4-35B-A3B-Quark-MXFP4/uplift_261207/arms_p/d2e1v2_base.yaml), [`d2e1v2_base_nomtp.yaml`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/blob/edf7ae4e2d59dacd4612bf76802e95e71ad5a63c/qwen4/Qwen4-35B-A3B-Quark-MXFP4/uplift_261207/arms_p/d2e1v2_base_nomtp.yaml) |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `0b7ea5158e` (this branch) on main `ed38c9bb8b` (2026-12-07 11:05 Helsinki) | this branch | 10 commits, section "SGLang" |
| sglang-kernel | 0.4.12 | base image | none (Python-only changes) |
| AITER | `09497204a2` (2026-11-21 17:55 Helsinki) | base image | none |
| FlyDSL | 0.5.0 | base image | none |
| sgl-amd-mono | 0.1.0.dev0 | base image | none |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton, triton-kernels | 3.9.0+gitb7ddcf86, 1.0.0 | base image | none |
| ROCm | 10.0.0 (torch build) | base image | none |

## SGLang

The build applies the diff `ed38c9bb8b..0b7ea5158e` of this branch on the SGLang tree of the base image. That tree has 3 changed packaging files from the nightly build; the Dockerfile checks them.

| Commit | PR | PR head used | Change | Port | State on main (2026-12-08 14:35 Helsinki) |
| --- | --- | --- | --- | --- | --- |
| `ed5e9ce0dd` | [sglang#55674](https://github.com/sgl-project/sglang/pull/55674) | `c5c14c324d` | load qwen4 and qwen4_moe checkpoints | full | merged 2026-12-08 00:34 Helsinki at head `e834fd4101`, not at the ported head |
| `b6c970e494` | [sglang#55675](https://github.com/sgl-project/sglang/pull/55675) | `8a4e0c60f7` | Qwen4 reasoning parser | full | merged 2026-12-08 00:49 Helsinki |
| `9a1ba2d510` | [sglang#55676](https://github.com/sgl-project/sglang/pull/55676) | `fe466c4e96` | Qwen4 tool-call detector | full | merged 2026-12-08 00:48 Helsinki at head `7c2b23a6b6`, not at the ported head |
| `a3fc83a7ee` | [sglang#55683](https://github.com/sgl-project/sglang/pull/55683) | `6e5c7af651` | Qwen4 thinking kwargs and tool-call errors (OpenAI server) | partial | open |
| `dd681923cc` | [sglang#55677](https://github.com/sgl-project/sglang/pull/55677) | `ca95478746` | GDN target-verify precision | full | open |
| `733cc1edaa` | [sglang#55678](https://github.com/sgl-project/sglang/pull/55678) | `84700ac525` | QSA index-key ring for speculative steps | full | open |
| `41c29f05bb` | [sglang#51915](https://github.com/sgl-project/sglang/pull/51915) | `a8a3b40688` | QSA-aligned chunked prefill cuts (ignore_eos path) | partial | open |
| `5c6b194b3c` | none (own change) | | `moe_sort_quant` for the Qwen4 shapes (E 257 top-9 and E 256 top-8, hidden 2048): one launch sorts the routes and writes the MXFP4 input of moe1 (D-2) | | not upstream |
| `7a14dfcd63` | none (own change) | | `smallm_router_gfx950` for Qwen4 (E 256, hidden 2048): gate GEMM, softmax top-8 and the shared slot in one launch (D-2, E-1) | | not upstream |
| `0b7ea5158e` | none (own change) | | gates from the MI355X microbenchmark: router only with shared-expert fusion and up to 12 tokens; `moe_sort_quant` up to 192 tokens (E 257) and 256 tokens (E 256), before the small sort above 64 pairs at E 256 | | not upstream |

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_FLYDSL_FORCE=1`, `AITER_ONLINE_TUNE=0`, `SGLANG_MAMBA_SSM_DTYPE=bfloat16`.
- Flags: `--tp 1`, `--attention-backend aiter`, `--max-running-requests 256`, `--disable-radix-cache`, `--context-length 262144`, `--reasoning-parser qwen4`, `--tool-call-parser qwen4`.
- MTP arm, more flags: `--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --linear-attn-verify-backend aiter`.

## Build again

```bash
git clone --depth 1 --branch collector_261208_qwen_4_d2e1v2_n51915 https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261208_qwen_4_d2e1v2_n51915 collector/
```

## Warnings

- The image is a layer on a nightly image. A new nightly moves SGLang, AITER and the packaging files, and the Dockerfile then stops at its checks.
- `pip_freeze.txt` shows `sglang==1.0.0.dev20261207+ged38c9bb8b`: the editable install keeps the version string of the base. The commit is in `/etc/sglang-build/manifest.txt` of the image.
- The router hook runs only with `--enforce-shared-experts-fusion` and up to 12 tokens. Without fusion, the router is slower than the base router (5.5 against 4.8 us).
