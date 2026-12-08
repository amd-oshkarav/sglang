# collector_261208_qwen_4_e257dec_stack2_n: the image collector_261208_qwen_4_stack2_n plus the MXFP4 aux instance (257, 2048, 512, 9) and the tuned E 257 / top-9 decode fMoE rows (tokens 1 to 512). The AITER patch is collector/aiter_e257dec_stack2.patch.
# The SGLang tree of the base is a git checkout at SGLANG_BASE and an editable install. The nightly build changed 3
# packaging files in that tree (BASE_DIRTY). The build applies the diff SGLANG_BASE..SGLANG_REV of this branch on that
# tree, as the tested layer build did. The changes are Python only, so nothing is rebuilt.
# Build: docker build --network=host -t amdsiloai/sglang-private:collector_261208_qwen_4_e257dec_stack2_n collector/
ARG BASE_IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261207@sha256:9917a41254b59a77e7c5dd98da940f2de1052f42350084c46784a887ab2154a8
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG SGLANG_BASE=ed38c9bb8bee73240f86fadb3f87cc0fd90c024c
ARG AITER_REV=09497204a230a265b419f27965563ed5325c9562
ARG SGLANG_REPO=https://github.com/amd-oshkarav/sglang.git
ARG SGLANG_BRANCH=collector_261208_qwen_4_e257dec_stack2_n
ARG BASE_DIRTY="python/pyproject.toml python/sglang/kernels/aot/pyproject.toml python/sglang/kernels/aot/pyproject_rocm.toml"
ARG SGLANG_REV=e6a127b209acec40b1815c3bb5d39bd346359145
LABEL ai.amd.aiter_patch_p4="collector_261208_qwen_4_e257dec_stack2_n/collector/aiter_e257dec_stack2.patch"
COPY aiter_e257dec_stack2.patch /tmp/aiter_e257dec_stack2.patch
ARG AITER_PR9276_HEAD=144b5fc70f842989e111ae014e57ab70dea6df65
LABEL ai.amd.aiter_patch="https://github.com/ROCm/aiter/pull/9276@${AITER_PR9276_HEAD}"
COPY aiter_pr9276.patch /tmp/aiter_pr9276.patch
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
    grep -q '^def _pdl_supported() -> bool:' python/sglang/kernels/ops/attention/fused_qk_rmsnorm_rope_gate.py; \
    grep -q 'qwen4_moe checkpoint loads as Qwen4ExpConfig' python/sglang/srt/layers/quantization/quark/quark.py; \
    grep -q '^def hc_combine_norm(' python/sglang/kernels/ops/elementwise/hc_triton.py; \
    grep -q '^class FlyDSLFusedGDNKernel(FlyDSLGDNKernel):' python/sglang/srt/layers/attention/linear/kernels/gdn_flydsl.py; \
    cd /sgl-workspace/aiter; \
    git apply --check /tmp/aiter_pr9276.patch; \
    git apply /tmp/aiter_pr9276.patch; \
    test -f aiter/configs/model_configs/qwen4_35b_a3b_a4w4_tuned_fmoe.csv; \
    rm -rf aiter/jit/module_moe_mxfp4_aux.so aiter/jit/build/module_moe_mxfp4_aux; \
    rm /tmp/aiter_pr9276.patch; \
    git apply --check /tmp/aiter_e257dec_stack2.patch; \
    git apply /tmp/aiter_e257dec_stack2.patch; \
    test -f aiter/configs/model_configs/qwen4_35b_a3b_e257_decode_tuned_fmoe.csv; \
    grep -qF '        (257, 2048, 512, 9),' aiter/ops/moe_mxfp4_aux.py; \
    grep -qF '    (257, 2048, 512, 9),  # Qwen4-35B-A3B TP=1' csrc/kernels/mxfp4_moe/moe_aux/codegen/gen_instances.py; \
    rm -rf aiter/jit/module_moe_mxfp4_aux.so aiter/jit/build/module_moe_mxfp4_aux; \
    rm /tmp/aiter_e257dec_stack2.patch; \
    python3 -c "import sglang.srt.configs.qwen4_exp"; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt