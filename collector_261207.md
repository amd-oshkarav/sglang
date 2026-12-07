# collector_261207

`lmsysorg/sglang:v1.0.0-rocm10-mi35x` with SGLang main of 2026-12-07 and AITER main of 2026-12-07, plus [sglang#55182](https://github.com/sgl-project/sglang/pull/55182) without its OpenAI serving changes (the loading of the released Qwen4 checkpoints and the qwen4 parsers). This image runs `Qwen/Qwen4-35B-A3B-FP8` on MI355X. It replaces [`collector_261204_qwen_4_parsers`](https://github.com/amd-oshkarav/sglang/tree/collector_261204_qwen_4_parsers).

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261207`. **Not built or pushed yet.** Pin the digest here and in the ITT YAMLs after the push. |
| Base image | `lmsysorg/sglang:v1.0.0-rocm10-mi35x` (tag only, no digest pinned) |
| Build files | [`collector/Dockerfile`](collector/Dockerfile), [`collector/Dockerfile.dockerignore`](collector/Dockerfile.dockerignore). ITT builds the same steps from `docker/collector_261207/Dockerfile` of inference-testing, which clones this branch. |
| Runs | ITT YAMLs in `docs/examples/qwen4/` of inference-testing: `qwen4_35b_a3b_fp8.yaml`, `qwen4_35b_a3b_fp8_tap.yaml`, `qwen4_35b_a3b_fp8_profile.yaml`. |

## Versions

The versions of the base image were not read for this base. Read them from `pip_freeze.txt` of the built image.

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | main [`ed38c9bb8b`](https://github.com/sgl-project/sglang/commit/ed38c9bb8bee73240f86fadb3f87cc0fd90c024c) (2026-12-07) plus 2 commits of [sglang#55182](https://github.com/sgl-project/sglang/pull/55182), `0.5.23.dev20261207+ged38c9bb8b.collector261207` | this branch | replaced |
| sglang-kernel | the version main pins | rebuilt from this checkout | rebuilt. The version of the built wheel is not checked yet |
| AITER | [`5353593cde`](https://github.com/ROCm/aiter/commit/5353593cdee90bde640dac11c358ada6575747f2) (main, 2026-12-07 08:52 UTC) | built in the Dockerfile | replaced |
| FlyDSL | the version in `requirements.txt` of that AITER (0.5.5 on this commit), checked by the Dockerfile | pip | may change |
| xgrammar | the pin of main | pip | may change |
| torch, torchvision, torchaudio, Triton, apache-tvm-ffi, ROCm | as in the base image | base image | none. The Dockerfile pins them with a constraint file (ROCm is not touched) |
| sgl-amd-mono (monokernels) | not installed by the extras | - | `srt_hip` and `srt_hip_rocm724` no longer pull `sglang[monokernels_hip]` |

## SGLang

Main has Qwen4 model code (`qwen4_exp.py`, `qwen4_exp_mtp.py`, the QSA indexer and the Qwen4 kernels), but only for model type `qwen4_exp`. The checkpoint has `model_type: qwen4_moe` and the architecture `Qwen4MoeForConditionalGeneration`, which transformers does not know: with the parsers alone, the server stopped in `get_config` (`AutoConfig.from_pretrained`). Main also has no qwen4 parsers. The branch is main plus two commits:

| Commit | PR | PR head used | Change | Port |
| --- | --- | --- | --- | --- |
| `46e724ce90` | [sglang#55182](https://github.com/sgl-project/sglang/pull/55182) | `b69214f35e` | qwen4 reasoning parser, qwen4 tool-call detector, Qwen4 template detection | partial (`python/sglang/srt/function_call`, `python/sglang/srt/parser`). Cherry-pick of `collector_261204_qwen_4_parsers` `f7cd8fbd49`, applied without a conflict |
| `4215236d1c` | [sglang#55182](https://github.com/sgl-project/sglang/pull/55182) | `b69214f35e` | `qwen4_moe` and `qwen4` configs mapped onto `qwen4_exp`, the KV FP4 round trip, QSA FP4 KV reads, GDN packed-verify precision, FP4 compressed KV, paged experts | the rest of `python/`, except the OpenAI serving files. Conflicts in 7 files resolved against main; the commit message lists them |

Not ported: the OpenAI serving changes (`serving_chat.py`, `serving_responses.py`, `protocol.py`: the `reasoning_effort` tiers, `enable_thinking` and `preserve_thinking`), the tests of the PR, and the two later commits on the PR head ([sglang#55370](https://github.com/sgl-project/sglang/pull/55370), [sglang#55371](https://github.com/sgl-project/sglang/pull/55371), both NVIDIA SM120).

Monokernels are left out, as in `collector_261204_qwen_4_parsers`: `python/pyproject_other.toml` no longer lists `sglang[monokernels_hip]` in `srt_hip` and `srt_hip_rocm724`, so `sglang[all_hip_rocm724]` does not install `sgl-amd-mono`. The `monokernels_hip` extra is still defined; install it by name for a run with `--enable-amd-monokernel`. The ITT YAMLs do not set that flag.

`collector_261204_qwen_4_parsers` patched the SGLang of its base image (`collector/pr55182_parsers.patch`). This branch does not patch: the Dockerfile installs this checkout over the SGLang of the base image, following `docker/rocm.Dockerfile` (stage `gfx950-rocm1000`).

## Server

- Flags: `--reasoning-parser qwen4 --tool-call-parser qwen4` select the parsers. The other flags of the ITT YAMLs (`--linear-attn-verify-backend`, `--cuda-graph-config`, `--model-loader-extra-config`, the EAGLE flags) and their environment variables are all still known to main.

## Build

```bash
git clone --branch collector_261207 https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -f collector/Dockerfile -t amdsiloai/sglang-private:collector_261207 .
```

The build context is the SGLang source of the image, so build from a clean clone. The AITER prebuild takes a long time. `--build-arg BUILD_AITER_ALL=0` skips it and compiles kernels on first use. The Dockerfile ends with checks (torch stack unchanged, no CUDA wheels, the AITER commit, the FlyDSL version AITER asks for, the SGLang version, and the qwen4 parsers accepted by the server arguments) and writes `/sgl-workspace/pip_freeze.txt` and `/etc/sglang-build/manifest.txt`.

## Warnings

- **The image was not built or run.** The Dockerfile passed a syntax check of its shell steps only. Build it, run the server check (one chat request with a tool and thinking on) and commit the `pip_freeze.txt` from the image before using it.
- This image is a different base and a different SGLang and AITER than `collector_261204_qwen_4_parsers`, so throughput and accuracy can differ. Compare against that image before trusting numbers.
- Main builds its ROCm 10 image with a newer Triton override (`3.8.0+git669b31ac`, a fix for NaNs in an AITER fp4 GEMM, ROCm/aiter#7595). This image keeps the Triton of the base image, which was not compared with that override. The FP8 model is not expected to hit that kernel, which was not checked.
- Same as for `collector_261204_qwen_4_parsers`: the `reasoning_effort` and `enable_thinking` mapping of [sglang#55182](https://github.com/sgl-project/sglang/pull/55182) is not in the image, and offline the processor loader of SGLang needs `refs/main` in the HF cache.
