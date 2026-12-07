# collector_261207: lmsysorg/sglang:v1.0.0-rocm10-mi35x with SGLang main of 2026-12-07 (ed38c9bb8b) plus the qwen4
# reasoning and tool-call parsers of sgl-project/sglang#55182, and AITER main of 2026-12-07 (5353593cde).
#
# This file replaces the SGLang and the AITER of the base image. The steps follow docker/rocm.Dockerfile (stage
# gfx950-rocm1000): AITER is cloned and built at AITER_COMMIT, sglang-kernel is rebuilt from this checkout, and SGLang
# is installed from this checkout with torch, triton and apache-tvm-ffi pinned to what the base image already has
# (the tvm pin keeps tilelang working: it must match the tvm that tilelang was built against in the base image).
#
# Build from the root of a clean clone of this branch (the checkout is the SGLang source of the image):
#   docker build --network=host -f collector/Dockerfile -t amdsiloai/sglang-private:collector_261207 .
# The AITER prebuild of all kernels (BUILD_AITER_ALL=1) takes a long time. --build-arg BUILD_AITER_ALL=0 builds the
# kernels on first use instead.

ARG BASE_IMAGE=lmsysorg/sglang:v1.0.0-rocm10-mi35x

# The checkout of this branch, used as the SGLang source.
FROM scratch AS local_src
COPY . /src

FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG GPU_ARCH_LIST=gfx950
ARG BUILD_AITER_ALL=1
ARG AITER_REPO=https://github.com/ROCm/aiter.git
ARG AITER_COMMIT=5353593cdee90bde640dac11c358ada6575747f2
# main of sgl-project/sglang that the branch starts from; the branch adds the qwen4 parsers on top of it.
ARG SGLANG_MAIN=ed38c9bb8bee73240f86fadb3f87cc0fd90c024c
ARG SGLANG_VERSION=0.5.23.dev20261207+ged38c9bb8b.collector261207
ARG SGLANG_EXTRAS=all_hip_rocm724
ARG PR=https://github.com/sgl-project/sglang/pull/55182
ARG PR_HEAD=b69214f35e86050e9e7663fefb0836c2b630b323
LABEL ai.amd.base_image="${BASE_IMAGE}" ai.amd.sglang="${SGLANG_MAIN} + qwen4 parsers" \
      ai.amd.aiter="${AITER_COMMIT}" ai.amd.sglang_pr="${PR}@${PR_HEAD} (parsers only)"

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]
WORKDIR /sgl-workspace

# Constraint file: the torch stack and apache-tvm-ffi of the base image must survive the AITER and SGLang installs.
# torchcodec and the like are left out on purpose, SGLang main pins its own.
RUN pip list --format=freeze | grep -E '^(torch|torchvision|torchaudio|triton|apache-tvm-ffi)==' | tee /tmp/constraints.txt

# AITER, built at AITER_COMMIT. Compiled against the Triton of the base image.
# The two patches are those of docker/rocm.Dockerfile: the fp4 indexer needs functools.cache, and torch 2.11 Dynamo may
# pass a base torch.Stream (drop after ROCm/aiter#4817). Both are no-ops once AITER has the fix.
ENV SETUPTOOLS_SCM_PRETEND_VERSION=
ENV AITER_USE_SYSTEM_TRITON=1
RUN pip uninstall -y amd-aiter aiter; \
    rm -rf /sgl-workspace/aiter; \
    git clone "${AITER_REPO}" aiter; \
    cd aiter; \
    git checkout -f "${AITER_COMMIT}"; \
    f=aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py; \
    if [ -f "$f" ]; then \
      sed -i 's/from functools import lru_cache/from functools import cache/; s/@lru_cache(maxsize=32)/@cache/' "$f"; \
    fi; \
    git submodule update --init --recursive; \
    pip install -c /tmp/constraints.txt -r requirements.txt; \
    if [ "${BUILD_AITER_ALL}" = "1" ]; then \
      PREBUILD_KERNELS=1 GPU_ARCHS="${GPU_ARCH_LIST}" python setup.py build_ext --inplace; \
    fi; \
    GPU_ARCHS="${GPU_ARCH_LIST}" pip install -c /tmp/constraints.txt --config-settings editable_mode=compat -e .
RUN python3 <<'PY'
from pathlib import Path

p = Path("/sgl-workspace/aiter/csrc/cpp_itfs/torch_utils.py")
s = p.read_text()
old = """        elif isinstance(arg, torch.cuda.Stream):
            c_args.append(ctypes.cast(arg.cuda_stream, ctypes.c_void_p))
"""
new = """        elif isinstance(arg, torch.Stream):
            handle = getattr(arg, "cuda_stream", None)
            if handle is None:
                handle = torch.cuda.Stream(
                    stream_id=arg.stream_id,
                    device_index=arg.device_index,
                    device_type=arg.device_type,
                ).cuda_stream
            c_args.append(ctypes.cast(handle, ctypes.c_void_p))
"""
if old in s:
    p.write_text(s.replace(old, new))
PY

# SGLang: this checkout replaces the SGLang of the base image. Rust is needed for the sglang-mm extension.
ENV PATH="/root/.cargo/bin:${PATH}"
ENV CARGO_BUILD_JOBS=4
RUN command -v cargo >/dev/null || curl --proto '=https' --tlsv1.2 --retry 5 --retry-delay 3 --retry-all-errors -sSf https://sh.rustup.rs | sh -s -- -y; \
    rustc --version; cargo --version
RUN pip uninstall -y sgl_kernel sglang-kernel sglang; rm -rf /sgl-workspace/sglang
COPY --from=local_src /src /sgl-workspace/sglang
# sglang-kernel is rebuilt from this checkout (AOT kernels), then SGLang is installed on the ROCm pyproject.
RUN cd /sgl-workspace/sglang/python/sglang/kernels/aot; \
    rm -f pyproject.toml; \
    mv pyproject_rocm.toml pyproject.toml; \
    AMDGPU_TARGET="${GPU_ARCH_LIST}" python setup_rocm.py install
RUN cd /sgl-workspace/sglang; \
    cp python/pyproject_other.toml python/pyproject.toml; \
    SETUPTOOLS_SCM_PRETEND_VERSION="${SGLANG_VERSION}" python -m pip --no-cache-dir install -c /tmp/constraints.txt \
      -e "python[${SGLANG_EXTRAS}]"; \
    python -m pip cache purge

# Checks: the pinned packages are unchanged, no CUDA wheels came in, AITER, FlyDSL (the version AITER requires) and
# SGLang are the requested ones, and the qwen4 parsers load and are accepted by the server arguments. pip check is only
# printed: the base image may carry conflicts of its own.
RUN pip list --format=freeze | grep -E '^(torch|torchvision|torchaudio|triton|apache-tvm-ffi)==' | diff - /tmp/constraints.txt; \
    if pip list --format=freeze | grep -Eq '^nvidia-.*-cu[0-9]+'; then echo "CUDA wheels in a ROCm image"; exit 1; fi; \
    pip check || true; \
    cd /tmp; \
    FLYDSL_WANT="$(sed -n 's/^flydsl==\([0-9.]*\).*/\1/p' /sgl-workspace/aiter/requirements.txt)" \
    python3 -c "import importlib.metadata as m, os; \
v = m.version('amd-aiter'); assert '${AITER_COMMIT:0:9}' in v, v; \
f = m.version('flydsl'); assert f == os.environ['FLYDSL_WANT'], (f, os.environ['FLYDSL_WANT']); \
s = m.version('sglang'); assert s.startswith('${SGLANG_VERSION%%+*}'), s; \
import torch; assert torch.version.hip, torch.__version__; \
from sglang.srt.function_call.function_call_parser import FunctionCallParser as F; \
from sglang.srt.parser.reasoning_parser import ReasoningParser as R; import sglang.srt.function_call.qwen4_detector; \
assert 'qwen4' in F.ToolCallParserEnum; R('qwen4'); \
from sglang.srt.server_args import prepare_server_args; \
a = prepare_server_args(['--model-path', 'x', '--reasoning-parser', 'qwen4', '--tool-call-parser', 'qwen4']); \
assert (a.reasoning_parser, a.tool_call_parser) == ('qwen4', 'qwen4'); \
print('versions:', v, f, s, torch.__version__)"; \
    mkdir -p /etc/sglang-build; \
    { \
      echo "base_image=${BASE_IMAGE}"; \
      echo "sglang_main=${SGLANG_MAIN} (version ${SGLANG_VERSION})"; \
      echo "sglang_pr=${PR}@${PR_HEAD} parsers only"; \
      echo "aiter=${AITER_REPO}@${AITER_COMMIT}"; \
    } >> /etc/sglang-build/manifest.txt; \
    cat /etc/sglang-build/manifest.txt; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt
