# collector_261214_qwen_4_tilelang_v0116

The ROCm nightly 20261213 with TileLang v0.1.16 in place of v0.1.14, and no other change. The bump arm of the TileLang v0.1.16 A/B. v0.1.16 has [tilelang#3356](https://github.com/tile-ai/tilelang/pull/3356) and [tilelang#3547](https://github.com/tile-ai/tilelang/pull/3547), which fix the QSA compile error of v0.1.14.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261214_qwen_4_tilelang_v0116@sha256:c31ce8545a6573cb02cda71038b45fa25fff3914e58d7c48382a5156356bcd92` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261213@sha256:d55e4997c9e3ef596ead1cabec657363f840aa33a2ad60cf2bee1dbde5225e18` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`tilelang_qsa_compile_check.py`](collector/tilelang_qsa_compile_check.py), [`pip_freeze.txt`](collector/pip_freeze.txt) |
| Runs | ITT YAMLs in [`bump_v0116/arms/`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/tree/665d2884/qwen4/Qwen4-35B-A3B-Quark-MXFP4/nightly_oob_261214/bump_v0116/arms) (`*_v0116.yaml`). The MLflow runs are in the PLAN.md of that experiment. |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `a01b39a433` (2026-12-13), the nightly | base image | none; this branch adds only `collector/` and this README |
| TileLang | `640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1` (v0.1.16), TVM submodule at that commit | tile-ai/tilelang | rebuilt in `/opt/tilelang` with Ninja; base has v0.1.14 `7e3bbf3703` |
| AITER | `09497204a2` | base image | none |
| FlyDSL | 0.5.0 | base image | none |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton | 3.9.0+gitb7ddcf86 | base image | none |
| apache-tvm-ffi, z3-solver | 0.1.11, 4.15.4.0 | base image | none |
| ROCm | 10.0.0 | base image | none |

## Build again

```bash
git clone --depth 1 --branch collector_261214_qwen_4_tilelang_v0116 https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261214_qwen_4_tilelang_v0116 collector/
```

The build fails when the QSA compile check of `collector/tilelang_qsa_compile_check.py` fails on gfx950. It needs no GPU.

## Warnings

- `pip_freeze.txt` shows `tilelang==0.1.14+cuda.git7e3bbf37`. The build rebuilds the editable install in place, so pip keeps the old metadata. `python3 -c "import tilelang; print(tilelang.__version__)"` gives `0.1.16+git640fdcae`.
- The nightly does not have [sglang#51915](https://github.com/sgl-project/sglang/pull/51915). Qwen4 with chunked prefill aborts at a long prefill. Use `--chunked-prefill-size -1` or the radix cache.
