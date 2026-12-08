# collector_261208_qwen_4_stack2_n_noap_d3

Uplift plan v2 item D-3 of Qwen4-35B-A3B-Quark-MXFP4 on MI355X (`qwen4/Qwen4-35B-A3B-Quark-MXFP4/d3_attn_prep_261208/` in AMD-AGI/amd-silo-ai-tiger-teams-sglang).

- Start: `collector_261208_qwen_4_stack2_n_noap` at `a28b0f6168`. Its README gives the base image, the versions and the earlier ports.
- Added commits:
  - Port of [sglang#45529](https://github.com/sgl-project/sglang/pull/45529) at head `8881bdcc45` (the commit of `collector_261208_qwen_4_stack2_n`, same patch ID).
  - Patch: `SGLANG_ROCM_FUSED_ATTN_PREP=1` turns on the sglang#45529 path. `SGLANG_ROCM_GDN_FUSED_PROJ_CONV=1` opens the fused GDN decode in-proj + Conv1D path on HIP, with the 0-row guard of [sglang#55318](https://github.com/sgl-project/sglang/pull/55318). Both are off by default.
- With no env, the image runs the code of its start branch.
- Build: `docker build --network=host -t amdsiloai/sglang-private:collector_261208_qwen_4_stack2_n_noap_d3 collector/`.
- Image: `amdsiloai/sglang-private:collector_261208_qwen_4_stack2_n_noap_d3@sha256:80bbe1db15cb96db1aba66e1e2c9b2e206eb2071b838a08f98b0d324534c43ee`, built and tested on `crsuse2-m2m-v3-058` (job 395456), pushed 2026-12-08 22:54 Helsinki. The versions are those of the start branch: the change is Python only. `collector/pip_freeze.txt` is the `pip list` of the image.
