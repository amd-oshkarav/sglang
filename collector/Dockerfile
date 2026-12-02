# collector_261202_qwen_3.8_mono_156_k1b: the 20261127 SGLang nightly with sgl-project/sglang#46059 (the Hadamard-32
# rotation of the online MXFP4 GDN projections, on by default) and the sgl-amd-mono plugin at PLUGIN_SHA of
# omirosh/sgl-amd-mono: q38v3/7b-hadamard-k1, the K1 fix (one lane rotates a whole Hadamard-32 block when each lane
# has a block: ca050d2 on eaae5c4) on
# sgl-project/sgl-amd-mono#156 at 9655f39 (the Hadamard-32 builds of K1, K2 and layer_block).
# The SGLang and the AITER are those of collector_261130_qwen_3.8_mono_156. Only PLUGIN_SHA changes.
# The base AITER has the rotation of per_1x32_f4_quant_hip (ROCm/aiter#6734). No AITER change.
# Build: docker build --network=host -t amdsiloai/sglang-private:collector_261202_qwen_3.8_mono_156_k1b collector/
ARG BASE_IMAGE=rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261127@sha256:235b2a4f83ac071b081324bb338dc87210263f997448666ad489141c3594d777
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG SGLANG_BASE=102a17d4df19be4941d9e5ebb73418b00a22e347
ARG SGLANG_REPO=https://github.com/amd-oshkarav/sglang.git
ARG SGLANG_REV=8d612e062afa14ad798652c448fa6fad615a42b5
ARG AITER_REV=581579ab51ca26ddd4a08a6aa6aa983a78aaf276
ARG PLUGIN_REPO=https://github.com/omirosh/sgl-amd-mono.git
ARG PLUGIN_SHA=ca050d28757f44f8e345ae7987fa7f1ff26cf36e
LABEL ai.amd.base_image="${BASE_IMAGE}" ai.amd.sglang="${SGLANG_REPO}@${SGLANG_REV}" ai.amd.aiter="${AITER_REV}" \
      ai.amd.sgl_amd_mono="${PLUGIN_REPO}@${PLUGIN_SHA}" ai.amd.sglang_prs="sgl-project/sglang#46059@122da99f69"

RUN set -eux; \
    git config --global --add safe.directory '*'; \
    test "$(git -C /sgl-workspace/sglang rev-parse HEAD)" = "${SGLANG_BASE}"; \
    test "$(git -C /sgl-workspace/aiter rev-parse HEAD)" = "${AITER_REV}"; \
    cd /sgl-workspace/sglang; \
    git fetch "${SGLANG_REPO}" "${SGLANG_REV}"; \
    git checkout -f "${SGLANG_REV}"; \
    test "$(git rev-parse HEAD)" = "${SGLANG_REV}"; \
    python3 -c "import sglang, os; assert os.path.realpath(sglang.__file__).startswith('/sgl-workspace/sglang/python/'), sglang.__file__"; \
    python3 -c "from sglang.srt.environ import envs; assert envs.SGLANG_ROCM_GDN_ONLINE_MXFP4_HADAMARD.get()"; \
    python3 -c "import inspect; from aiter import per_1x32_f4_quant_hip as q; assert 'hadamard_rotate' in inspect.signature(q).parameters"; \
    cd /sgl-workspace/sgl-amd-mono; \
    git fetch "${PLUGIN_REPO}" "${PLUGIN_SHA}"; \
    git checkout -f "${PLUGIN_SHA}"; \
    test "$(git rev-parse HEAD)" = "${PLUGIN_SHA}"; \
    python3 -m pip install --no-cache-dir --no-deps -e .; \
    python3 -c "import sgl_amd_mono; assert 'Qwen3_5MoeForCausalLM' in {k[0] if isinstance(k, tuple) else k for k in sgl_amd_mono.SPECS}"; \
    python3 -c "from sgl_amd_mono.qwen38_a95b_mxfp4 import spec; assert hasattr(spec, '_rotated')"; \
    grep -q '^def hadamard32_lds' sgl_amd_mono/qwen38_a95b_mxfp4/gfx950/mono/ops.py; \
    grep -qF 's * k // 32 >= THREADS else 8' sgl_amd_mono/qwen38_a95b_mxfp4/gfx950/layer.py; \
    mkdir -p /etc/sglang-build; \
    { \
      echo "base_image=${BASE_IMAGE}"; \
      echo "sglang=${SGLANG_REPO}@${SGLANG_REV} (${SGLANG_BASE} + sgl-project/sglang#46059)"; \
      echo "aiter=${AITER_REV}"; \
      echo "sgl_amd_mono=${PLUGIN_SHA}"; \
    } >> /etc/sglang-build/manifest.txt; \
    cat /etc/sglang-build/manifest.txt; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt
