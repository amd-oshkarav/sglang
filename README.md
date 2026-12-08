# collector_261208_qwen_4_stack2_n_noap_k1

`collector_261208_qwen_4_stack2_n_noap` plus K-1: the decode HC combine of a site fused with the down GEMM and reduce of the next site, in 2 FlyDSL launches, not 4 (own patch, up to 8 rows). Parent: stack v2 of the Qwen4 MXFP4 uplift (non-MTP): the same as `collector_261208_qwen_4_stack2_n`, without [sglang#45529](https://github.com/sgl-project/sglang/pull/45529).

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261208_qwen_4_stack2_n_noap_k1@sha256:80b838d9ffaf62cf3b2173d61e996a07a4087a11b05c53a85a5d3abdb4e53977` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261207@sha256:9917a41254b59a77e7c5dd98da940f2de1052f42350084c46784a887ab2154a8` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt), [`aiter_pr9276.patch`](collector/aiter_pr9276.patch) |
| Runs | [MLflow parent non-MTP](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/1859104288454215/runs/8b984bc40cc24fb080e94e952847ece5), ITT YAML [`stack2_k1_nomtp.yaml`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/blob/e2a6d1dc/qwen4/Qwen4-35B-A3B-Quark-MXFP4/k1_hc_fuse_261208/arms/stack2_k1_nomtp.yaml), write-up [`PLAN.md`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/blob/e2a6d1dc/qwen4/Qwen4-35B-A3B-Quark-MXFP4/k1_hc_fuse_261208/PLAN.md) |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `4541057554` (this branch) on main `ed38c9bb8b` (2026-12-07 11:05 Helsinki) | this branch | 14 commits, section "SGLang" |
| sglang-kernel | 0.4.12 | base image | none (Python-only changes) |
| AITER | `09497204a2` (2026-11-21 17:55 Helsinki) | base image | 1 patch, section "AITER" |
| FlyDSL | 0.5.0 | base image | none |
| sgl-amd-mono | 0.1.0.dev0 | base image | none |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton, triton-kernels | 3.9.0+gitb7ddcf86, 1.0.0 | base image | none |
| ROCm | 10.0.0 (torch build) | base image | none |

## SGLang

The build applies the diff `ed38c9bb8b..4541057554` of this branch on the SGLang tree of the base image. That tree has 3 changed packaging files from the nightly build; the Dockerfile checks them.

| Commit | PR | PR head used | Change | Port | State on main (2026-12-08 14:35 Helsinki) |
| --- | --- | --- | --- | --- | --- |
| `ed5e9ce0dd` | [sglang#55674](https://github.com/sgl-project/sglang/pull/55674) | `c5c14c324d` | load qwen4 and qwen4_moe checkpoints | full | merged 2026-12-08 00:34 Helsinki at head `e834fd4101`, not at the ported head |
| `b6c970e494` | [sglang#55675](https://github.com/sgl-project/sglang/pull/55675) | `8a4e0c60f7` | Qwen4 reasoning parser | full | merged 2026-12-08 00:49 Helsinki |
| `9a1ba2d510` | [sglang#55676](https://github.com/sgl-project/sglang/pull/55676) | `fe466c4e96` | Qwen4 tool-call detector | full | merged 2026-12-08 00:48 Helsinki at head `7c2b23a6b6`, not at the ported head |
| `a3fc83a7ee` | [sglang#55683](https://github.com/sgl-project/sglang/pull/55683) | `6e5c7af651` | Qwen4 thinking kwargs and tool-call errors (OpenAI server) | partial | open |
| `dd681923cc` | [sglang#55677](https://github.com/sgl-project/sglang/pull/55677) | `ca95478746` | GDN target-verify precision | full | open |
| `733cc1edaa` | [sglang#55678](https://github.com/sgl-project/sglang/pull/55678) | `84700ac525` | QSA index-key ring for speculative steps | full | open |
| `41c29f05bb` | [sglang#51915](https://github.com/sgl-project/sglang/pull/51915) | `a8a3b40688` | QSA-aligned chunked prefill cuts (ignore_eos path) | partial | open |
| `e2f9ed2a33` | none (own patch) | | online MXFP4 shared-expert fusion for `qwen4_moe` (`--enforce-shared-experts-fusion`) | | not upstream |
| `a8bc3f48da` | [sglang#55191](https://github.com/sgl-project/sglang/pull/55191) | `10e61489f7` | HC combine fused with the next norm, BLAS prefill mix | partial | open |
| `07d00cd9d5` | [sglang#44103](https://github.com/sgl-project/sglang/pull/44103) | `ba13c58b2e` | fused FlyDSL GDN prefill backend | partial | open |
| `200d367ab3` | none (own patch, K-1) | | kernel `_hc_combine_down_fused` and the `HcPremixed` hand-off | own | not upstream |
| `cf85cbfeaa` | none (own patch, K-1) | | one CTA for each 16-row tile | own | not upstream |
| `4406339ce8` | none (own patch, K-1) | | row limit 4, reduce for the rows of M only | own | not upstream |
| `4541057554` | none (own patch, K-1) | | row limit 8 (`HC_COMBINE_MIX_MAX_ROWS`) | own | not upstream |

## AITER

| Edit | Files | Patch | On AITER main |
| --- | --- | --- | --- |
| [aiter#9276](https://github.com/ROCm/aiter/pull/9276) at head `144b5fc70f`: MXFP4 MoE aux sort instance (E256, H2048, I512, top-8) and gfx950 decode fMoE rows for Qwen4-35B-A3B | `aiter/configs/model_configs/qwen4_35b_a3b_a4w4_{tuned,untuned}_fmoe.csv`, `aiter/ops/moe_mxfp4_aux.py`, `csrc/kernels/mxfp4_moe/moe_aux/codegen/gen_instances.py`. The build removes the old `module_moe_mxfp4_aux` JIT build, so the instance builds again at the first use. | [`collector/aiter_pr9276.patch`](collector/aiter_pr9276.patch) | open (2026-12-08 14:35 Helsinki) |

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_FLYDSL_FORCE=1`, `AITER_ONLINE_TUNE=0`, `SGLANG_MAMBA_SSM_DTYPE=bfloat16`, `SGLANG_ROCM_OPT_QWEN4_FUSED_HC=1`.
- Flags: `--tp 1`, `--attention-backend aiter`, `--max-running-requests 256`, `--disable-radix-cache`, `--context-length 262144`, `--reasoning-parser qwen4`, `--tool-call-parser qwen4`, `--linear-attn-prefill-backend flydsl`, `--enforce-shared-experts-fusion`, `--mamba-ssm-dtype bfloat16`.


## Build again

```bash
git clone --depth 1 --branch collector_261208_qwen_4_stack2_n_noap_k1 https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261208_qwen_4_stack2_n_noap_k1 collector/
```

## Warnings

- The image is a layer on a nightly image. A new nightly moves SGLang, AITER and the packaging files, and the Dockerfile then stops at its checks.
- `pip_freeze.txt` shows `sglang==1.0.0.dev20261207+ged38c9bb8b`: the editable install keeps the version string of the base. The commit is in `/etc/sglang-build/manifest.txt` of the image.
- K-1 runs only at 8 decode rows or fewer. MTP decode has 16 rows or more at each sweep cell (4 tokens for each request), so MTP does not use it.
