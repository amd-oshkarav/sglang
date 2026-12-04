# collector_261204_qwen_4_parsers

The ROCm MI35x image of the Qwen4 cookbook, plus the qwen4 reasoning and tool-call parsers of [sglang#55182](https://github.com/sgl-project/sglang/pull/55182). This image runs `Qwen/Qwen4-35B-A3B-FP8` on MI355X.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261204_qwen_4_parsers@sha256:b217a38290e1844e974c8fce8b86a0ae81a72a0a4f2aa747597a42b52c2264ee` |
| Base image | `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4@sha256:13d190d037b72a0e85e65f80b2b2ae81c0d54419338900186432be0bb85c7642` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt), [`pr55182_parsers.patch`](collector/pr55182_parsers.patch) |
| Runs | ITT YAMLs [`mi355_mtp.yaml`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/blob/6c328249cf7f77be44aaa861da3216df279910d3/qwen4/Qwen4-35B-A3B-FP8/bringup_261204/mi355_mtp.yaml) and the other `mi355_*` YAMLs in that folder. MLflow experiments `/oob--qwen--Qwen4-35B-A3B-FP8--mtp` and `/oob--qwen--Qwen4-35B-A3B-FP8`. |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `0.5.23.dev20261122+g4cbe4cbf43`: perf branch `perf/qwen4-35b-a3b-sglang` (`0cdd6a3566`, not public) on main `4cbe4cbf43` (2026-11-22) | base image | 1 patch, section "SGLang" |
| sglang-kernel | 0.4.11 | base image | none |
| AITER | `581579ab5` (amd-aiter 0.1.29.dev156) | base image | none |
| FlyDSL | 0.4.2 | base image | none |
| sgl-amd-mono | none | | |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton | 3.8.0+git4cff872c | base image | none |
| ROCm | 10.0.0 | base image | none |

## SGLang

The SGLang of the base image is a non-public perf-branch build. Thus the Dockerfile does not check out this branch. It applies [`pr55182_parsers.patch`](collector/pr55182_parsers.patch) to `/sgl-workspace/sglang` of the base image. The patch is the diff of the branch commit against `4cbe4cbf43`. The build checks that the 7 patched files of the base image are the `4cbe4cbf43` blobs.

| Commit | PR | PR head used | Change | Port | State on main (2026-12-04) |
| --- | --- | --- | --- | --- | --- |
| `f7cd8fbd49` | [sglang#55182](https://github.com/sgl-project/sglang/pull/55182) | `b69214f35e` | qwen4 reasoning parser, qwen4 tool-call detector, Qwen4 template detection | partial (`python/sglang/srt/function_call`, `python/sglang/srt/parser`) | open |

Not ported from [sglang#55182](https://github.com/sgl-project/sglang/pull/55182):

- The model, config, attention, QSA, GDN and KV-cache changes. The base image has its own Qwen4 model code from the perf branch (`Qwen4ExpForConditionalGeneration`, `qwen4_exp_mtp`). These parts of the PR do not apply to it.
- The OpenAI serving changes (`serving_chat.py`, `protocol.py`, `serving_responses.py`): the Qwen4 `reasoning_effort` tiers, `enable_thinking` and `preserve_thinking`, `skip_special_tokens=False` for `Qwen4Tokenizer`, and the error for an unparsed tool call. The diff conflicts with `4cbe4cbf43`. The server check below passes without these changes.
- FP4 compressed KV, NVFP4 MoE scales and paged experts: our arms do not use them.

## Server

- Flags: `--reasoning-parser qwen4 --tool-call-parser qwen4`, and the cookbook MI355X recipe in the ITT YAMLs.
- Check (`server_check.sh` in the YAML folder, job 383346 on `crsuse2-m2m-v3-211`, 1 GPU):
  - The `mi355_mtp` and `mi355_nomtp` servers start and capture decode graphs from bs 1 to 256.
  - One chat request with a tool and thinking on returns `reasoning_content` and the tool call `get_weather({"city": "Helsinki"})`.

## Build again

```bash
git clone --depth 1 --branch collector_261204_qwen_4_parsers https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261204_qwen_4_parsers collector/
```

## Warnings

- The image does not have the Qwen4 mapping of `reasoning_effort` and `enable_thinking` from the serving changes of [sglang#55182](https://github.com/sgl-project/sglang/pull/55182). A request that sets them was not tested. The check above uses the default thinking mode.
- Offline, the processor loader of SGLang calls `snapshot_download` with no revision. The HF cache needs `refs/main`.
