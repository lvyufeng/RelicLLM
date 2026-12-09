"""Add the W4A16 declarations and pybind bindings to relic-core's cuda_kernel.cpp.

Run on the box that holds the relic-core checkout. Written as a file rather than a heredoc
because the C++ comments contain backticks, which the shell would try to expand.
"""

import sys

path = sys.argv[1]
s = open(path).read()

DECL = """// W4A16 grouped GEMM for SM75. Defined in qwen4_exp_w4a16.cu: it decodes packed NVFP4 weights
// in registers and feeds them to Turing's m16n8k8 mma, so the packed bytes are read once and
// nothing is written. nvfp4_w4a16_repack produces the interleaved layout it reads.
torch::Tensor nvfp4_w4a16_repack(const torch::Tensor& codes);
torch::Tensor nvfp4_w4a16_grouped(const torch::Tensor& a, const torch::Tensor& w_packed,
                                  const torch::Tensor& w_scales);

"""

BIND = """PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "nvfp4_w4a16_repack",
        &nvfp4_w4a16_repack,
        "Repack a row-major NVFP4 slab into the interleaved form the W4A16 decode reads. "
        "codes is [rows, K/2] uint8 with two nibbles per byte along k; the result is "
        "[rows, K/4] int32, one word per four k positions. (CUDA)",
        pybind11::arg("codes"));
    m.def(
        "nvfp4_w4a16_grouped",
        &nvfp4_w4a16_grouped,
        "Grouped W4A16 GEMM: every expert against the same activation rows, in one launch. "
        "a is [M, K] float16, w_packed is [E, N, K/4] int32 from nvfp4_w4a16_repack, "
        "w_scales is [E, N, K/16] uint8 E4M3. Returns [E, M, N] float32. Reads the packed "
        "weights once and writes no intermediate, which is the whole of its advantage over the "
        "unpack-then-cuBLAS path: the mma count is identical. (CUDA)",
        pybind11::arg("a"), pybind11::arg("w_packed"), pybind11::arg("w_scales"));
"""

decl_anchor = "torch::Tensor nvfp4_moe_rows_forward_exact_fast_compact("
bind_anchor = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n"

if "nvfp4_w4a16_repack" in s:
    print("already patched")
    sys.exit(0)

assert decl_anchor in s, "declaration anchor missing"
assert bind_anchor in s, "bind anchor missing"
s = s.replace(decl_anchor, DECL + decl_anchor, 1)
s = s.replace(bind_anchor, BIND, 1)
open(path, "w").write(s)
print("patched", path)
