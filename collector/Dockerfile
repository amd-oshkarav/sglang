# collector_261208_qwen_4_d2e1_n51915: the base collector_261208_qwen_4_n51915 plus item D-2/E-1 of qwen4/Qwen4-35B-A3B-Quark-MXFP4 uplift plan v2: the one-launch MoE sort and MXFP4 quant, and the one-launch Qwen4 router.
# The SGLang tree of the base is a git checkout at SGLANG_BASE and an editable install. The nightly build changed 3
# packaging files in that tree (BASE_DIRTY). The build applies the diff SGLANG_BASE..SGLANG_REV of this branch on that
# tree, as the tested layer build did. The changes are Python only, so nothing is rebuilt.
# Build: docker build --network=host -t amdsiloai/sglang-private:collector_261208_qwen_4_d2e1_n51915 collector/
ARG BASE_IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261207@sha256:9917a41254b59a77e7c5dd98da940f2de1052f42350084c46784a887ab2154a8
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG SGLANG_BASE=ed38c9bb8bee73240f86fadb3f87cc0fd90c024c
ARG AITER_REV=09497204a230a265b419f27965563ed5325c9562
ARG SGLANG_REPO=https://github.com/amd-oshkarav/sglang.git
ARG SGLANG_BRANCH=collector_261208_qwen_4_d2e1_n51915
ARG BASE_DIRTY="python/pyproject.toml python/sglang/kernels/aot/pyproject.toml python/sglang/kernels/aot/pyproject_rocm.toml"
ARG SGLANG_REV=7a14dfcd639cdcaae0ee1b3dea8d3ab9316caa49
LABEL ai.amd.base_image="${BASE_IMAGE}" ai.amd.sglang="${SGLANG_REPO}@${SGLANG_REV}" ai.amd.sglang_base="${SGLANG_BASE}" \
      ai.amd.aiter="${AITER_REV}"

RUN set -eux; \
    git config --global --add safe.directory '*'; \
    cd /sgl-workspace/sglang; \
    test "$(git rev-parse HEAD)" = "${SGLANG_BASE}"; \
    test "$(git status --porcelain --untracked-files=no | awk '{print $2}' | sort | xargs)" = "${BASE_DIRTY}"; \
    test "$(git -C /sgl-workspace/aiter rev-parse HEAD)" = "${AITER_REV}"; \
    python3 -c "import sglang, pathlib; assert pathlib.Path(sglang.__file__).resolve().parents[2] == pathlib.Path('/sgl-workspace/sglang')"; \
    git fetch --no-tags "${SGLANG_REPO}" "${SGLANG_BRANCH}"; \
    git merge-base --is-ancestor "${SGLANG_REV}" FETCH_HEAD; \
    git merge-base --is-ancestor "${SGLANG_BASE}" "${SGLANG_REV}"; \
    git diff --binary "${SGLANG_BASE}" "${SGLANG_REV}" > /tmp/branch.diff; \
    git apply --check /tmp/branch.diff; \
    git apply /tmp/branch.diff; \
    rm /tmp/branch.diff; \
    mkdir -p /etc/sglang-build; echo "sglang=${SGLANG_REPO}@${SGLANG_REV} applied on ${SGLANG_BASE}" >> /etc/sglang-build/manifest.txt; \
    test -f python/sglang/srt/function_call/qwen4_detector.py; \
    grep -q '(257, 9, 2048): QWEN4_MAX_TOKENS' python/sglang/kernels/ops/moe/moe_sort_quant.py; \
    grep -q 'Q4_ROUTER(2, 1)' python/sglang/kernels/ops/moe/smallm_router_gfx950/smallm_router.hip; \
    grep -q '^def _qwen4_router_topk_output(' python/sglang/srt/models/qwen2_moe.py; \
    grep -q '^class Qwen4MoeConfig(' python/sglang/srt/configs/qwen4_exp.py; \
    grep -q 'def init_qsa_truncation_align(self):' python/sglang/srt/managers/scheduler.py; \
    python3 -c "import sglang.srt.configs.qwen4_exp"; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt
