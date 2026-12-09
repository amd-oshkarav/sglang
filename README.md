# collector_261209_qwen_4_stack3moe_n

Stack v3 of Qwen4-35B-A3B-Quark-MXFP4 on MI355X, uplift plan v2 round 2 (`qwen4/Qwen4-35B-A3B-Quark-MXFP4/stack3_261209/` in AMD-AGI/amd-silo-ai-tiger-teams-sglang).

- Start: `collector_261208_qwen_4_stack2_n` at `84da03e6ab`. Its README gives the base image, the versions and the stack v2 ports.
- Added code commits (cherry-picked, same patch IDs as the item branches):
  - D-2 + E-1 v2 (`collector_261208_qwen_4_d2e1v2_stack2_n`): `3912377f19`, `d97c228680`, `d67a26f65e`.
  - K-1 (`collector_261208_qwen_4_stack2_n_k1`): `f42fe612c2`, `e737350ec3`, `979a5db205`, `e19d1b65a2` (row limit 8).
  - P-2 (`collector_261208_qwen_4_p2_hcp_stack2_n`): `e8735754e6`.
- P-2 acts only with `SGLANG_ROCM_OPT_QWEN4_HC_PREFILL=1` (prefill HC sites of 2048 rows or more). With no env, the image is stack v2 + D-2 + E-1 v2 + K-1.
- MoE tuning (`collector/aiter_moe_tune.patch`): the AITER patches of `collector_261208_qwen_4_p4_stack2_n` (P-4, E 257 prefill rows 1024 to 16384) and `collector_261208_qwen_4_e257dec_stack2_n` (E 257 decode rows 1 to 512), merged. Both add the same aux instance (257, 2048, 512, 9).
- Build: `docker build --network=host -t amdsiloai/sglang-private:collector_261209_qwen_4_stack3moe_n collector/`.
- Image: `amdsiloai/sglang-private:collector_261209_qwen_4_stack3moe_n@sha256:3e2bf223263156bdc1974db162fbbd1840e5059b053a9af2140421272d092b06`. Tested on `crsuse2-m2m-v3-058` (Crusoe job 395456): the 12-cell sweep of `stack3_261209` passed, then the push. Versions: `collector/pip_freeze.txt`.
