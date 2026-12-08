# collector_261208_qwen_4_p4_n51915: the image collector_261208_qwen_4_n51915 plus the MXFP4 aux instance (256, 2048, 512, 8) and the tuned E 256 / top-8 prefill fMoE rows (tokens 1024 to 16384) of item P-4. The AITER patch is collector/aiter_p4_n51915.patch.
# The SGLang tree of the base is a git checkout at SGLANG_BASE and an editable install. The nightly build changed 3
# packaging files in that tree (BASE_DIRTY). The build applies the diff SGLANG_BASE..SGLANG_REV of this branch on that
# tree, as the tested layer build did. The changes are Python only, so nothing is rebuilt.
# Build: docker build --network=host -t amdsiloai/sglang-private:collector_261208_qwen_4_p4_n51915 collector/
ARG BASE_IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261207@sha256:9917a41254b59a77e7c5dd98da940f2de1052f42350084c46784a887ab2154a8
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG SGLANG_BASE=ed38c9bb8bee73240f86fadb3f87cc0fd90c024c
ARG AITER_REV=09497204a230a265b419f27965563ed5325c9562
ARG SGLANG_REPO=https://github.com/amd-oshkarav/sglang.git
ARG SGLANG_BRANCH=collector_261208_qwen_4_p4_n51915
ARG BASE_DIRTY="python/pyproject.toml python/sglang/kernels/aot/pyproject.toml python/sglang/kernels/aot/pyproject_rocm.toml"
ARG SGLANG_REV=41c29f05bb16cb636ad08e2991dfba2714195d00
LABEL ai.amd.aiter_patch_p4="collector_261208_qwen_4_p4_n51915/collector/aiter_p4_n51915.patch"
COPY aiter_p4_n51915.patch /tmp/aiter_p4_n51915.patch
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
    grep -q '^class Qwen4MoeConfig(' python/sglang/srt/configs/qwen4_exp.py; \
    grep -q 'def init_qsa_truncation_align(self):' python/sglang/srt/managers/scheduler.py; \
    cd /sgl-workspace/aiter; \
    git apply --check /tmp/aiter_p4_n51915.patch; \
    git apply /tmp/aiter_p4_n51915.patch; \
    test -f aiter/configs/model_configs/qwen4_35b_a3b_p4_prefill_e256_tuned_fmoe.csv; \
    grep -qF '        (256, 2048, 512, 8),' aiter/ops/moe_mxfp4_aux.py; \
    grep -qF '    (256, 2048, 512, 8),  # Qwen4-35B-A3B TP=1' csrc/kernels/mxfp4_moe/moe_aux/codegen/gen_instances.py; \
    rm -rf aiter/jit/module_moe_mxfp4_aux.so aiter/jit/build/module_moe_mxfp4_aux; \
    rm /tmp/aiter_p4_n51915.patch; \
    python3 -c "import sglang.srt.configs.qwen4_exp"; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt