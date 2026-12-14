# collector_261214_qwen_4_tilelang_v0112: the 20261213 SGLang ROCm nightly with only TileLang changed: /opt/tilelang moves from 7e3bbf3703 (v0.1.14) to
# TileLang v0.1.12 (2d63708c8ad57196051c4636a1167c5453c73a48) and is rebuilt in its existing Ninja tree. SGLang, AITER and all other packages stay as in the base.
# A/B of qwen4/Qwen4-35B-A3B-Quark-MXFP4/nightly_oob_261214/TILELANG_BUMP_VALIDATION.md (amd-silo-ai-tiger-teams-sglang, branch olga).
# Build: docker build --network=host -t amdsiloai/sglang-private:collector_261214_qwen_4_tilelang_v0112 collector/
ARG BASE_IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261213@sha256:d55e4997c9e3ef596ead1cabec657363f840aa33a2ad60cf2bee1dbde5225e18
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG SGLANG_BASE=a01b39a4334fa4056d83922da6143483445165b7
ARG AITER_REV=09497204a230a265b419f27965563ed5325c9562
ARG TILELANG_BASE=7e3bbf3703e769479757eb7ecec2f2626f3cd0a8
ARG TILELANG_REPO=https://github.com/tile-ai/tilelang.git
ARG TILELANG_COMMIT=2d63708c8ad57196051c4636a1167c5453c73a48
LABEL ai.amd.base_image="${BASE_IMAGE}" ai.amd.sglang="${SGLANG_BASE}" ai.amd.aiter="${AITER_REV}" \
      ai.amd.tilelang="${TILELANG_REPO}@${TILELANG_COMMIT}"
COPY tilelang_qsa_compile_check.py /sgl-workspace/tilelang_qsa_compile_check.py

RUN set -eux; \
    git config --global --add safe.directory '*'; \
    test "$(git -C /sgl-workspace/sglang rev-parse HEAD)" = "${SGLANG_BASE}"; \
    test "$(git -C /sgl-workspace/aiter rev-parse HEAD)" = "${AITER_REV}"; \
    cd /opt/tilelang; \
    test "$(git rev-parse HEAD)" = "${TILELANG_BASE}"; \
    git diff pyproject.toml > /tmp/tilelang_pyproject.diff; \
    git checkout -- pyproject.toml; \
    git fetch --no-tags "${TILELANG_REPO}" "${TILELANG_COMMIT}"; \
    git checkout -f "${TILELANG_COMMIT}"; \
    test "$(git rev-parse HEAD)" = "${TILELANG_COMMIT}"; \
    git submodule sync --recursive; \
    git submodule update --init --recursive --depth=1 || git submodule update --init --recursive; \
    git apply /tmp/tilelang_pyproject.diff || echo "pyproject edit of the base does not apply: metadata only, not needed by the editable install"; \
    ninja -C build -j "$(nproc)"; \
    python3 -c "import tilelang; v = tilelang.__version__; print(v); assert '${TILELANG_COMMIT}'[:8] in v, v"; \
    python3 /sgl-workspace/tilelang_qsa_compile_check.py; \
    rm -rf /root/.tilelang; \
    mkdir -p /etc/sglang-build; echo "tilelang=${TILELANG_REPO}@${TILELANG_COMMIT} rebuilt on ${BASE_IMAGE}" >> /etc/sglang-build/manifest.txt; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt
