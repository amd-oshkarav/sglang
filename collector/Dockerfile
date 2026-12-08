# collector_261208_qwen_3.8_gdn_quant_gate: the 20261208 SGLang nightly plus the narrower online MXFP4 GDN gate
# (omirosh/sglang rocm/qwen35-gdn-mxfp4-quantized-only, 8376340943): Qwen3_5GatedDeltaNet sets
# AiterMxfp4OnlineLinearMethod only when the checkpoint has a quant_config. Qwen3.8 Quark MXFP4 keeps the path.
# SGLANG_REV is the [Port] commit on this branch, on SGLANG_BASE of the base image. The build applies the python/ and
# test/ part of SGLANG_BASE..SGLANG_REV to the editable SGLang tree of the base, which keeps the ROCm pyproject files of
# the nightly build, and checks that the 3 files are SGLANG_REV's. --index stages the new test file, so the check sees it.
# Build: docker build --network=host -t amdsiloai/sglang-private:collector_261208_qwen_3.8_gdn_quant_gate collector/
ARG BASE_IMAGE=rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261208@sha256:0e09224b661b13d3a678013a420cb1473ed01d222cde39d65c53d402269eb1e0
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG SGLANG_BASE=994642fbc8dbae7c9e8ebdb1dbcc9d258f4a0b34
ARG SGLANG_REPO=https://github.com/amd-oshkarav/sglang.git
ARG SGLANG_REV=b873436953aaa78ebfddda0ca5c10f8b09a90fe5
ARG FORK_HEAD=837634094356c3abc14e04536a8cf6c119086094
ARG AITER_REV=09497204a230a265b419f27965563ed5325c9562
LABEL ai.amd.base_image="${BASE_IMAGE}" ai.amd.sglang="${SGLANG_REPO}@${SGLANG_REV}" ai.amd.aiter="${AITER_REV}" \
      ai.amd.sglang_gdn_quant_gate="https://github.com/omirosh/sglang@${FORK_HEAD}"

RUN set -eux; \
    git config --global --add safe.directory '*'; \
    cd /sgl-workspace/sglang; \
    test "$(git rev-parse HEAD)" = "${SGLANG_BASE}"; \
    git fetch "${SGLANG_REPO}" "${SGLANG_REV}"; \
    test "$(git rev-parse FETCH_HEAD)" = "${SGLANG_REV}"; \
    test "$(git rev-parse "${SGLANG_REV}~1")" = "${SGLANG_BASE}"; \
    files="python/sglang/srt/environ.py python/sglang/srt/models/qwen3_5.py test/registered/unit/models/test_qwen3_5_gdn_online_mxfp4_gate.py"; \
    test "$(git diff --name-only "${SGLANG_BASE}" "${SGLANG_REV}" -- python test | sort | tr '\n' ' ')" = "${files} "; \
    git diff --quiet "${SGLANG_BASE}" -- python/sglang/srt/environ.py python/sglang/srt/models/qwen3_5.py; \
    git diff "${SGLANG_BASE}" "${SGLANG_REV}" -- python test | git apply --index; \
    git diff --quiet "${SGLANG_REV}" -- ${files}; \
    git status --short; \
    grep -q 'and quant_config is not None' python/sglang/srt/models/qwen3_5.py; \
    (cd / && python3 -c "import sglang.srt.models.qwen3_5 as m; assert m.__file__.startswith('/sgl-workspace/sglang/python/'), m.__file__"); \
    test "$(git -C /sgl-workspace/aiter rev-parse HEAD)" = "${AITER_REV}"; \
    mkdir -p /etc/sglang-build; \
    { \
      echo "base_image=${BASE_IMAGE}"; \
      echo "sglang_base=${SGLANG_BASE}"; \
      echo "sglang=${SGLANG_REPO}@${SGLANG_REV}"; \
      echo "sglang_gdn_quant_gate=${FORK_HEAD}"; \
      echo "aiter=${AITER_REV}"; \
    } >> /etc/sglang-build/manifest.txt; \
    cat /etc/sglang-build/manifest.txt; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt
