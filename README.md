# collector_261208_qwen_4_e257dec_stack2_n

E 257 / top-9 decode item of the Qwen4 MXFP4 uplift (MTP): `collector_261208_qwen_4_stack2_n` plus tuned MXFP4 MoE decode rows and their aux instance.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261208_qwen_4_e257dec_stack2_n@sha256:40fefb834474030fc96d4148fff472295081ea9a3a2a1b739e2cd76714087578` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261207@sha256:9917a41254b59a77e7c5dd98da940f2de1052f42350084c46784a887ab2154a8` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt), [`aiter_pr9276.patch`](collector/aiter_pr9276.patch), [`aiter_e257dec_stack2.patch`](collector/aiter_e257dec_stack2.patch) |
| Runs | [MLflow parent MTP](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/1859104288454213/runs/43b7c50f03854285833df5d836181b80), ITT YAML [`dec_stack2.yaml`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/blob/0a02789c/qwen4/Qwen4-35B-A3B-Quark-MXFP4/p4_moe_tiles_261208/arms/dec_stack2.yaml) |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `e6a127b209` (this branch) on main `ed38c9bb8b` (2026-12-07 11:05 Helsinki) | this branch | 11 commits, section "SGLang" |
| sglang-kernel | 0.4.12 | base image | none (Python-only changes) |
| AITER | `09497204a2` (2026-11-21 17:55 Helsinki) | base image | 2 patches, section "AITER" |
| FlyDSL | 0.5.0 | base image | none |
| sgl-amd-mono | 0.1.0.dev0 | base image | none |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton, triton-kernels | 3.9.0+gitb7ddcf86, 1.0.0 | base image | none |
| ROCm | 10.0.0 (torch build) | base image | none |

## SGLang

The build applies the diff `ed38c9bb8b..e6a127b209` of this branch on the SGLang tree of the base image. That tree has 3 changed packaging files from the nightly build; the Dockerfile checks them.

| Commit | PR | PR head used | Change | Port | State on main (2026-12-08 14:35 Helsinki) |
| --- | --- | --- | --- | --- | --- |
| `ed5e9ce0dd` | [sglang#55674](https://github.com/sgl-project/sglang/pull/55674) | `c5c14c324d` | load qwen4 and qwen4_moe checkpoints | full | merged 2026-12-08 00:34 Helsinki at head `e834fd4101`, not at the ported head |
| `b6c970e494` | [sglang#55675](https://github.com/sgl-project/sglang/pull/55675) | `8a4e0c60f7` | Qwen4 reasoning parser | full | merged 2026-12-08 00:49 Helsinki |
| `9a1ba2d510` | [sglang#55676](https://github.com/sgl-project/sglang/pull/55676) | `fe466c4e96` | Qwen4 tool-call detector | full | merged 2026-12-08 00:48 Helsinki at head `7c2b23a6b6`, not at the ported head |
| `a3fc83a7ee` | [sglang#55683](https://github.com/sgl-project/sglang/pull/55683) | `6e5c7af651` | Qwen4 thinking kwargs and tool-call errors (OpenAI server) | partial | open |
| `dd681923cc` | [sglang#55677](https://github.com/sgl-project/sglang/pull/55677) | `ca95478746` | GDN target-verify precision | full | open |
| `733cc1edaa` | [sglang#55678](https://github.com/sgl-project/sglang/pull/55678) | `84700ac525` | QSA index-key ring for speculative steps | full | open |
| `41c29f05bb` | [sglang#51915](https://github.com/sgl-project/sglang/pull/51915) | `a8a3b40688` | QSA-aligned chunked prefill cuts (ignore_eos path) | partial | open |
| `b036c1cca9` | [sglang#45529](https://github.com/sgl-project/sglang/pull/45529) | `8881bdcc45` | fused self-attn prepare on gfx950 | full | open |
| `787766f6c8` | none (own patch) | | online MXFP4 shared-expert fusion for `qwen4_moe` (`--enforce-shared-experts-fusion`) | | not upstream |
| `a7354079d5` | [sglang#55191](https://github.com/sgl-project/sglang/pull/55191) | `10e61489f7` | HC combine fused with the next norm, BLAS prefill mix | partial | open |
| `e6a127b209` | [sglang#44103](https://github.com/sgl-project/sglang/pull/44103) | `ba13c58b2e` | fused FlyDSL GDN prefill backend | partial | open |

## AITER

| Edit | Files | Patch | On AITER main |
| --- | --- | --- | --- |
| [aiter#9276](https://github.com/ROCm/aiter/pull/9276) at head `144b5fc70f`: MXFP4 MoE aux sort instance (E256, H2048, I512, top-8) and gfx950 decode fMoE rows for Qwen4-35B-A3B | `aiter/configs/model_configs/qwen4_35b_a3b_a4w4_{tuned,untuned}_fmoe.csv`, `aiter/ops/moe_mxfp4_aux.py`, `csrc/kernels/mxfp4_moe/moe_aux/codegen/gen_instances.py`. The build removes the old `module_moe_mxfp4_aux` JIT build, so the instance builds again at the first use. | [`collector/aiter_pr9276.patch`](collector/aiter_pr9276.patch) | open (2026-12-08 14:35 Helsinki) |
| Own patch: MXFP4 MoE aux instance `(257, 2048, 512, 9)` and tuned gfx950 decode fMoE rows (tokens 1 to 512) for Qwen4-35B-A3B E 257 / top-9, from `gemm_moe_tune.py --mxfp4-flydsl` | `aiter/configs/model_configs/qwen4_35b_a3b_e257_decode_tuned_fmoe.csv`, `aiter/ops/moe_mxfp4_aux.py`, `csrc/kernels/mxfp4_moe/moe_aux/codegen/gen_instances.py`. The build removes the old `module_moe_mxfp4_aux` JIT build. | [`collector/aiter_e257dec_stack2.patch`](collector/aiter_e257dec_stack2.patch) | not upstream |

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_FLYDSL_FORCE=1`, `AITER_ONLINE_TUNE=0`, `SGLANG_MAMBA_SSM_DTYPE=bfloat16`, `SGLANG_ROCM_OPT_QWEN4_FUSED_HC=1`.
- Flags: `--tp 1`, `--attention-backend aiter`, `--max-running-requests 256`, `--disable-radix-cache`, `--context-length 262144`, `--reasoning-parser qwen4`, `--tool-call-parser qwen4`, `--linear-attn-prefill-backend flydsl`, `--enforce-shared-experts-fusion`, `--mamba-ssm-dtype bfloat16`.
- MTP arm, more flags: `--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --linear-attn-verify-backend aiter`.

## Build again

```bash
git clone --depth 1 --branch collector_261208_qwen_4_e257dec_stack2_n https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261208_qwen_4_e257dec_stack2_n collector/
```

## Warnings

- The image is a layer on a nightly image. A new nightly moves SGLang, AITER and the packaging files, and the Dockerfile then stops at its checks.
- `pip_freeze.txt` shows `sglang==1.0.0.dev20261207+ged38c9bb8b`: the editable install keeps the version string of the base. The commit is in `/etc/sglang-build/manifest.txt` of the image.
- The tuned rows fail the `checkAllclose` of the tuner (atol and rtol 0.01), and the stock path passes it. The evals of the arm decide: see `qwen4/Qwen4-35B-A3B-Quark-MXFP4/p4_moe_tiles_261208/PLAN.md` in the tiger-teams repo.
- The MXMOE rows run only with the aux instance `(257, 2048, 512, 9)`. Without it, `fused_moe` discards them and runs the heuristic.
