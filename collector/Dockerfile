# collector_261204_qwen_4_reasoning: the lmsysorg -Qwen4 ROCm MI35x image with the qwen4 reasoning and tool-call parsers
# of sgl-project/sglang#55182 (head b69214f35e, python/sglang/srt/function_call and python/sglang/srt/parser), and the
# qwen4 case of _patch_reasoning_skip_special_tokens in serving_chat.py. Without that case content is empty.
# The SGLang of the base image is a non-public perf-branch build on main 4cbe4cbf43 (0.5.23.dev20261122+g4cbe4cbf43),
# with its own Qwen4 model code. The patches do not change the model code.
# The build checks that the 8 patched files of the base are the 4cbe4cbf43 blobs.
# Build: docker build --network=host -t amdsiloai/sglang-private:collector_261204_qwen_4_reasoning collector/
ARG BASE_IMAGE=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4@sha256:13d190d037b72a0e85e65f80b2b2ae81c0d54419338900186432be0bb85c7642
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG SGLANG_BASE=4cbe4cbf43ebcaa87984066db04c44e2f6a4e2d5
ARG SGLANG_VERSION=0.5.23.dev20261122+g4cbe4cbf43
ARG PR=https://github.com/sgl-project/sglang/pull/55182
ARG PR_HEAD=b69214f35e86050e9e7663fefb0836c2b630b323
LABEL ai.amd.base_image="${BASE_IMAGE}" ai.amd.sglang="${SGLANG_BASE} (perf-branch build)" \
      ai.amd.sglang_pr="${PR}@${PR_HEAD} (parsers, serving_chat skip_special_tokens)"
COPY pr55182_parsers.patch pr55182_skip_special_tokens.patch /tmp/

RUN set -eux; \
    git config --global --add safe.directory '*'; \
    cd /sgl-workspace/sglang; \
    test "$(python3 -c 'import importlib.metadata as m; print(m.version("sglang"))')" = "${SGLANG_VERSION}"; \
    printf '%s  %s\n' \
      8ce5358bfa91a8adbfe8a6e89fefabd3a19783f8 python/sglang/srt/function_call/core_types.py \
      fb55a4016a07b5e456c02ba41afb6aa38c4151ef python/sglang/srt/function_call/function_call_parser.py \
      14b56d9ae430f5dbec684c80b469ab5cfe5d3bc2 python/sglang/srt/function_call/parser_names.py \
      f8958c4759e4faa30640ab09e683a3e7c6c0dd7f python/sglang/srt/parser/reasoning_parser.py \
      6510573a7a8523d859d0ba3d8864e4bb96124018 python/sglang/srt/parser/reasoning_parser_names.py \
      50d7b1a0fb6181978a061756c8c25a1287090b8f python/sglang/srt/parser/template_detection.py \
      70eedbb2d215508bf3b86cc8af2ce846384b40d1 python/sglang/srt/parser/template_manager.py \
      2764fbbf25940582032fe53d584a05032e56c89d python/sglang/srt/entrypoints/openai/serving_chat.py \
    | while read -r blob f; do test "$(git hash-object "$f")" = "$blob"; done; \
    test ! -e python/sglang/srt/function_call/qwen4_detector.py; \
    for p in /tmp/pr55182_parsers.patch /tmp/pr55182_skip_special_tokens.patch; do git apply --check "$p"; git apply "$p"; rm "$p"; done; \
    cd /tmp; \
    python3 -c "from sglang.srt.function_call.function_call_parser import FunctionCallParser as F; \
from sglang.srt.parser.reasoning_parser import ReasoningParser as R; import sglang.srt.function_call.qwen4_detector; \
assert 'qwen4' in F.ToolCallParserEnum; R('qwen4'); \
from sglang.srt.server_args import prepare_server_args; \
a = prepare_server_args(['--model-path', 'x', '--reasoning-parser', 'qwen4', '--tool-call-parser', 'qwen4']); \
assert (a.reasoning_parser, a.tool_call_parser) == ('qwen4', 'qwen4'); \
from types import SimpleNamespace as N; from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat as C; \
r = N(skip_special_tokens=True, reasoning_effort=None); \
C._patch_reasoning_skip_special_tokens(N(reasoning_parser='qwen4', chat_encoding_spec=None), r); \
assert r.skip_special_tokens is False"; \
    mkdir -p /etc/sglang-build; \
    { \
      echo "base_image=${BASE_IMAGE}"; \
      echo "sglang_base=${SGLANG_BASE} (perf-branch build ${SGLANG_VERSION})"; \
      echo "sglang_pr=${PR}@${PR_HEAD} parsers and serving_chat skip_special_tokens"; \
    } >> /etc/sglang-build/manifest.txt; \
    cat /etc/sglang-build/manifest.txt; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt
