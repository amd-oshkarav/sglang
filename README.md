# collector_261208_qwen_3.8_gdn_quant_gate

The SGLang nightly 20261208 plus the narrower online MXFP4 GDN gate: the GDN `in_proj_qkvz` and `out_proj` get online MXFP4 only when the checkpoint has a `quant_config`.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261208_qwen_3.8_gdn_quant_gate`, not pushed (the user, 2026-12-08). Build it again from this branch. |
| Base image | `rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261208@sha256:0e09224b661b13d3a678013a420cb1473ed01d222cde39d65c53d402269eb1e0` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile), [`pip_freeze.txt`](collector/pip_freeze.txt) |
| Runs | [MLflow parent](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/4204262422411969/runs/c676f6e13de44c9cb9a5b6e25dd00b28), ITT YAML [`gate.yaml`](https://github.com/AMD-AGI/amd-silo-ai-tiger-teams-sglang/blob/7e88a15405fc7a234c2fcdb48bfd720baa82f5fe/qwen38/spec_decode_mi355/gdn_quant_gate_261208/gate.yaml) |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `b873436953` (this branch) on main `994642fbc8` (2026-12-08) | this branch | 1 commit, section "SGLang" |
| sgl-kernel | `sglang-kernel` 0.4.12 | base image | none |
| AITER | `09497204a2` | ROCm/aiter | none |
| FlyDSL | 0.5.0 | base image | none |
| sgl-amd-mono | 0.1.0.dev0 | base image | none |
| torch | 2.11.0+rocm10.0.0 | base image | none |
| Triton, triton-kernels | 3.9.0+gitb7ddcf86, 1.0.0 | base image | none |
| ROCm | 10.0.0 | base image | none |

## SGLang

| Commit | PR | PR head used | Change | Port | State on main (2026-12-08) |
| --- | --- | --- | --- | --- | --- |
| `b873436953` | not opened; fork branch [`omirosh/sglang:rocm/qwen35-gdn-mxfp4-quantized-only`](https://github.com/omirosh/sglang/tree/rocm/qwen35-gdn-mxfp4-quantized-only) | `8376340943` | Online MXFP4 GDN only for a checkpoint with a `quant_config`, and a CPU test | full | not on main |

## Server

- Environment: `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `ROCM_QUICK_REDUCE_QUANTIZATION=INT4`, `AITER_USE_FLYDSL_MOE_SORTING=1`, `SAFETENSORS_FAST_GPU=1`, `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`.
- Flags: `--tp-size 8`, `--attention-backend aiter`, `--kv-cache-dtype fp8_e4m3`, `--page-size 16`, `--speculative-algorithm NEXTN`, `--speculative-num-steps 3`, `--speculative-num-draft-tokens 4`, `--speculative-eagle-topk 1`, `--mem-fraction-static 0.9`. The full list is in the ITT YAML.

## Build again

```bash
git clone --depth 1 --branch collector_261208_qwen_3.8_gdn_quant_gate https://github.com/amd-oshkarav/sglang.git && cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261208_qwen_3.8_gdn_quant_gate collector/
```

## Warnings

- The nightly 20261208 logs `HIPBLAS_STATUS_INTERNAL_ERROR` for a BF16 GEMM with N 4608 and K 8192. PyTorch then uses hipBLAS. The stock nightly does the same.
