# collector_261209_qwen_4_stack3moe_n: stack v3 of Qwen4-35B-A3B-Quark-MXFP4 (uplift plan v2, round 2): collector_261208_qwen_4_stack2_n plus D-2 + E-1 v2 (MoE sort and router), K-1 (HC combine-mix, row limit 8) and the P-2 prefill HC site behind SGLANG_ROCM_OPT_QWEN4_HC_PREFILL (off by default). With the P-4 and E257 decode MoE tuning of AITER (collector/aiter_moe_tune.patch).
# The SGLang tree of the base is a git checkout at SGLANG_BASE and an editable install. The nightly build changed 3
# packaging files in that tree (BASE_DIRTY). The build applies the diff SGLANG_BASE..SGLANG_REV of this branch on that
# tree, as the tested layer build did. The changes are Python only, so nothing is rebuilt.
# Build: docker build --network=host -t amdsiloai/sglang-private:collector_261209_qwen_4_stack3moe_n collector/
ARG BASE_IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261207@sha256:9917a41254b59a77e7c5dd98da940f2de1052f42350084c46784a887ab2154a8
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG SGLANG_BASE=ed38c9bb8bee73240f86fadb3f87cc0fd90c024c
ARG AITER_REV=09497204a230a265b419f27965563ed5325c9562
ARG SGLANG_REPO=https://github.com/amd-oshkarav/sglang.git
ARG SGLANG_BRANCH=collector_261209_qwen_4_stack3moe_n
ARG BASE_DIRTY="python/pyproject.toml python/sglang/kernels/aot/pyproject.toml python/sglang/kernels/aot/pyproject_rocm.toml"
ARG SGLANG_REV=8cab4b69ead316dac037c4b2f5f500dc67176630
ARG AITER_PR9276_HEAD=144b5fc70f842989e111ae014e57ab70dea6df65
LABEL ai.amd.aiter_patch="https://github.com/ROCm/aiter/pull/9276@${AITER_PR9276_HEAD}"
COPY aiter_pr9276.patch /tmp/aiter_pr9276.patch
LABEL ai.amd.aiter_patch_moe_tune="collector_261209_qwen_4_stack3moe_n/collector/aiter_moe_tune.patch (P-4 and E257 decode)"
COPY aiter_moe_tune.patch /tmp/aiter_moe_tune.patch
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
    grep -q '^def moe_sort_quant_preferred(' python/sglang/kernels/ops/moe/moe_sort_quant.py; \
    grep -q 'Q4_ROUTER(2, 1)' python/sglang/kernels/ops/moe/smallm_router_gfx950/smallm_router.hip; \
    grep -q '^def _qwen4_router_topk_output(' python/sglang/srt/models/qwen2_moe.py; \
    grep -q '^def hc_combine_mix(' python/sglang/kernels/ops/gemm/hc_fused_flydsl.py; \
    grep -q '^def fold_down_weight(' python/sglang/kernels/ops/elementwise/hc_prefill.py; \
    grep -q 'SGLANG_ROCM_OPT_QWEN4_HC_PREFILL = EnvBool(False)' python/sglang/srt/environ.py; \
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
    git apply --check /tmp/aiter_moe_tune.patch; \
    git apply /tmp/aiter_moe_tune.patch; \
    test -f aiter/configs/model_configs/qwen4_35b_a3b_p4_prefill_e257_tuned_fmoe.csv; \
    test -f aiter/configs/model_configs/qwen4_35b_a3b_e257_decode_tuned_fmoe.csv; \
    grep -qF '        (257, 2048, 512, 9),' aiter/ops/moe_mxfp4_aux.py; \
    grep -qF '    (257, 2048, 512, 9),  # Qwen4-35B-A3B TP=1' csrc/kernels/mxfp4_moe/moe_aux/codegen/gen_instances.py; \
    rm -rf aiter/jit/module_moe_mxfp4_aux.so aiter/jit/build/module_moe_mxfp4_aux; \
    rm /tmp/aiter_moe_tune.patch; \
    python3 -c "import sglang.srt.configs.qwen4_exp"; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt
