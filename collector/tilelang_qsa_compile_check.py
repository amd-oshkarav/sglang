"""Compile-only check of the QSA MQA prefill-relative kernel for gfx950.

Lowers the kernel of the image's SGLang with the Qwen4-35B-A3B indexer shape
(4 heads, head_dim 128) and prints, for each case, OK or the error plus the
ptx_wait_group calls of the device IR. No GPU is used:

  docker run --rm -v $PWD:/w --entrypoint python3 <image> /w/tilelang_qsa_compile_check.py
"""

import re
import sys

import tilelang
import tvm_ffi

from sglang.srt.layers.attention.qsa import mqa

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}
TARGET = {"kind": "hip", "mcpu": "gfx950"}

_get_global_func = tvm_ffi.get_global_func
_last_device_ir = []


def _spy(name, *args, **kwargs):
    fn = _get_global_func(name, *args, **kwargs)
    if "build" not in name or "hip" not in name.lower():
        return fn

    def wrapped(mod, target):
        _last_device_ir[:] = [str(mod)]
        return fn(mod, target)

    return wrapped


tvm_ffi.get_global_func = _spy
import tvm  # noqa: E402

tvm.ffi.get_global_func = _spy


def check(num_stages, key_splits, dtype="bfloat16"):
    _last_device_ir.clear()
    func = mqa._tilelang_qsa_mqa_prefill_relative_kernel.get_tir(
        heads=4,
        head_dim=128,
        block_n=64,
        block_q=32,
        num_stages=num_stages,
        threads=512,
        key_splits=key_splits,
        dtype=dtype,
    )
    tag = f"num_stages={num_stages} key_splits={key_splits} dtype={dtype}"
    try:
        tilelang.compile(func, target=TARGET, pass_configs=PASS_CONFIGS)
        result = "OK"
    except Exception as exc:  # noqa: BLE001
        result = f"FAIL {type(exc).__name__}: {str(exc).strip().splitlines()[-1]}"
    waits = sorted(
        set(re.findall(r"ptx_wait_group\([^)]*\)", "".join(_last_device_ir)))
    )
    print(f"{tag}: {result}; waits={waits}", flush=True)
    return result == "OK"


if __name__ == "__main__":
    print(tilelang.__version__, flush=True)
    results = [check(s, k) for s in (3, 2, 1) for k in (1, 8)]
    results.append(check(3, 1, "float8_e4m3fn"))
    sys.exit(0 if all(results) else 1)
