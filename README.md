# collector_261211_qwen_4_pr57263

The image for fresh numbers of [sglang#57263](https://github.com/sgl-project/sglang/pull/57263) (Qwen4 MXFP4 shared-expert fusion): the nightly ROCm image 20261211 with the head of that PR, and the TileLang of the nightly 20261208.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261211_qwen_4_pr57263@sha256:4db30178a6b278585d0943daa3d370ef98948f744896f50584eac5d5fd5667d2` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261211@sha256:e1814a511f7ef425a135479d73e0743b1b43e1c444ccfd51f307d3ebf14fa232` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt) |
| Runs | Test: [MLflow parent](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/1859104288454213/runs/60e413a38fd24f288e1343a1048a1ab6) of ITT YAML [`pr.yaml`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/blob/9dc4e522/qwen4/Qwen4-35B-A3B-Quark-MXFP4/pr57263_261211/arms_m15/pr.yaml). All arms: [`arms_m15/`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/tree/9dc4e522/qwen4/Qwen4-35B-A3B-Quark-MXFP4/pr57263_261211/arms_m15) (`pr*` with the flag, `base*` without it) |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `d9a90cc9f3` (this branch) on main `dc392032c2` (2026-12-11 11:04 Helsinki) | this branch | 1 commit, section "SGLang" |
| sglang-kernel | 0.4.12 | base image | none (Python-only changes) |
| AITER | `09497204a2` (2026-11-21 17:55 Helsinki) | base image | none |
| TileLang | `2d63708c8a` (`0.1.12+cuda.git2d63708c`) | `/opt/tilelang` of `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261208@sha256:0e09224b661b13d3a678013a420cb1473ed01d222cde39d65c53d402269eb1e0` | replaces `7e3bbf3703`, which fails on Qwen4 |
| FlyDSL | 0.5.0 | base image | none |
| sgl-amd-mono | 0.1.0.dev0 | base image | none |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton, triton-kernels | 3.9.0+gitb7ddcf86, 1.0.0 | base image | none |
| ROCm | 10.0.0 (torch build) | base image | none |

## SGLang

The build applies the diff `dc392032c2..d9a90cc9f3` of this branch on the SGLang tree of the base image. The base of the PR is `dc392032c2`, the SGLang commit of the nightly. That tree has 3 changed packaging files from the nightly build; the Dockerfile checks them.

| Commit | PR | PR head used | Change | Port | State on main (2026-12-11 15:05 Helsinki) |
| --- | --- | --- | --- | --- | --- |
| `d9a90cc9f3` | [sglang#57263](https://github.com/sgl-project/sglang/pull/57263) | `995f6a4147` | `qwen4_exp` in the online MXFP4 shared-expert list, and the `scheduler.py` part of [sglang#51915](https://github.com/sgl-project/sglang/pull/51915) | full | open, draft |

The admission part of [sglang#51915](https://github.com/sgl-project/sglang/pull/51915) is on main since [sglang#56979](https://github.com/sgl-project/sglang/pull/56979), so the base image has it.

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_FLYDSL_FORCE=1`, `AITER_ONLINE_TUNE=0`, `SGLANG_MAMBA_SSM_DTYPE=bfloat16`, `HF_HUB_OFFLINE=1`.
- Flags: `--tp 1`, `--attention-backend aiter`, `--max-running-requests 256`, `--disable-radix-cache`, `--context-length 262144`, `--reasoning-parser qwen4`, `--tool-call-parser qwen4`.
- MTP arm, more flags: `--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --linear-attn-verify-backend aiter`.
- PR arm, one more flag: `--enforce-shared-experts-fusion`.

## Build again

```bash
git clone --depth 1 --branch collector_261211_qwen_4_pr57263 https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261211_qwen_4_pr57263 collector/
```

## Warnings

- The image is a layer on a nightly image. A new nightly moves SGLang, AITER and the packaging files, and the Dockerfile then stops at its checks.
- `pip_freeze.txt` shows `sglang==1.0.0.dev20261211+gdc392032c2`: the editable install keeps the version string of the base. The commit is in `/etc/sglang-build/manifest.txt` of the image.
- `pip_freeze.txt` shows `tilelang==0.1.14+cuda.git7e3bbf37`: the package metadata of the base stays. Python imports `/opt/tilelang` at `2d63708c8a`. The Dockerfile checks the import path and `tilelang.__version__`.
- huggingface_hub 1.33.0 needs the tree cache (`trees/`) of the model revision for an offline start with a commit hash. Download the model with this huggingface_hub, or run one online `snapshot_download` in the image.
- Each server start builds the Rust radix tree with `cargo` (from the base image). The build needs access to crates.io.
