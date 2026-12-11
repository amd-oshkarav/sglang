# collector_261211_qwen_4_pr57263: the 20261211 SGLang ROCm nightly with sgl-project/sglang#57263 at head 995f6a4147 (Quark MXFP4 shared-expert fusion for Qwen4, with the stacked scheduler.py part of sgl-project/sglang#51915) and TileLang 2d63708c8a. No AITER change.
# TileLang: SGLang main pins 7e3bbf3703, which does not compile the Qwen4 QSA MQA prefill kernel for HIP. The 20261208
# nightly has 2d63708c8a as an editable install in /opt/tilelang, so a copy of that folder replaces it. Its version
# string carries the commit (0.1.12+cuda.git2d63708c), and the build checks it.
# The SGLang tree of the base is a git checkout at SGLANG_BASE and an editable install. The nightly build changed 3
# packaging files in that tree (BASE_DIRTY). The build applies the diff SGLANG_BASE..SGLANG_REV of this branch on that
# tree. The changes are Python only, so nothing is rebuilt.
# Build: docker build --network=host -t amdsiloai/sglang-private:collector_261211_qwen_4_pr57263 collector/
ARG TL_IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261208@sha256:0e09224b661b13d3a678013a420cb1473ed01d222cde39d65c53d402269eb1e0
ARG BASE_IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261211@sha256:e1814a511f7ef425a135479d73e0743b1b43e1c444ccfd51f307d3ebf14fa232
FROM ${TL_IMAGE} AS tl
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG TL_IMAGE
ARG SGLANG_BASE=dc392032c2813fa5141842e34a98eb73f4836165
ARG AITER_REV=09497204a230a265b419f27965563ed5325c9562
ARG TILELANG_REV=2d63708c8ad57196051c4636a1167c5453c73a48
ARG SGLANG_REPO=https://github.com/amd-oshkarav/sglang.git
ARG SGLANG_BRANCH=collector_261211_qwen_4_pr57263
ARG BASE_DIRTY="python/pyproject.toml python/sglang/kernels/aot/pyproject.toml python/sglang/kernels/aot/pyproject_rocm.toml"
ARG SGLANG_REV=d9a90cc9f340192753806fb2561ae27bb36ef4ad
LABEL ai.amd.base_image="${BASE_IMAGE}" ai.amd.sglang="${SGLANG_REPO}@${SGLANG_REV}" ai.amd.sglang_base="${SGLANG_BASE}" \
      ai.amd.aiter="${AITER_REV}" ai.amd.tilelang="${TILELANG_REV} from ${TL_IMAGE}"

RUN rm -rf /opt/tilelang
COPY --from=tl /opt/tilelang /opt/tilelang

RUN set -eux; \
    git config --global --add safe.directory '*'; \
    python3 -c "import os, pathlib, tilelang; p = pathlib.Path(tilelang.__file__).resolve(); v = tilelang.__version__; print('tilelang', p, v); assert p.is_relative_to('/opt/tilelang') and 'git' + os.environ['TILELANG_REV'][:8] in v, (p, v)"; \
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
    grep -q '^    "qwen4_exp",$' python/sglang/srt/layers/quantization/quark/quark.py; \
    grep -q 'def init_qsa_truncation_align(self):' python/sglang/srt/managers/scheduler.py; \
    python3 -c "import sglang.srt.configs.qwen4_exp"; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt
