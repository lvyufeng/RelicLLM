// Does the repack round-trip? Decode the repacked words back to nibbles and compare.
//
// The GEMM probe's numbers were the right magnitude but the wrong values, which is what a k
// permutation looks like from the outside. This isolates the repack: feed it a known nibble
// sequence, decode its output with the same bit manipulation the kernel uses, and check the
// nibbles come back in the order the mma's B fragment expects.
//
// What the mma expects, for one column and one k=8 step: lane `tid` (0..3) supplies the two
// halves k = 2*tid and 2*tid+1 in one 32-bit register. So a word must decode to a half2 per
// lane whose .x is k = 2*tid and .y is k = 2*tid+1, for all four lanes at once.
//
// Build: nvcc -arch=sm_75 -O3 -std=c++17 tests/csrc/probe_repack.cu -o /tmp/probe_repack

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>

#include "../../relicllm/models/qwen4_exp/csrc/w4a16_gemm.cu"

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

// Decode a repacked word to the nibbles the mma will see.
//
// The relocation in `dequant_fe2m1f` is a bit move, so it is invertible by hand: the sign stays
// at bit 15 and the FP4 exponent moves from bits 12-14 to 10-12, with the mantissa bit following
// to 9. A decoded half therefore carries the original nibble as sign<<3 | exp<<1 | mant, read
// out of bits 15, 10-12 and 9.
static void word_to_nibbles(uint32_t q, int out[4]) {
  const uint32_t MASK = 0x70007000u;
  const uint32_t o1 = (q & 0x80008000u) | ((q & MASK) >> 3);
  const uint32_t q2 = (q << 4) & 0xFFFFFFFFu;
  const uint32_t o2 = (q2 & 0x80008000u) | ((q2 & MASK) >> 3);

  auto recover = [](uint16_t h) -> int {
    const int sign = (h >> 15) & 1;
    const int exp = (h >> 10) & 0x7;   // the relocated FP4 exponent field
    const int mant = (h >> 9) & 1;     // the FP4 mantissa bit
    return (sign << 3) | (exp << 1) | mant;
  };

  // frag[1] is the pair the reference writes from `o1`, frag[0] the one from `o2`. Each is a
  // half2 whose .x is the low 16-bit lane and .y the high one.
  out[0] = recover(uint16_t(o2));
  out[1] = recover(uint16_t(o2 >> 16));
  out[2] = recover(uint16_t(o1));
  out[3] = recover(uint16_t(o1 >> 16));
}

int main() {
  const int rows = 4, k = 64, k_groups = k / 8;

  // A nibble sequence with a distinct value at every position, so a permutation is visible.
  std::vector<uint8_t> codes(size_t(rows) * (k / 2));
  auto nibble_at = [&](int r, int kk) -> int { return (r * 7 + kk) % 16; };
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < k / 2; ++b) {
      const int lo = nibble_at(r, 2 * b), hi = nibble_at(r, 2 * b + 1);
      codes[size_t(r) * (k / 2) + b] = uint8_t(lo | (hi << 4));
    }
  }

  uint8_t* d_codes;
  uint32_t* d_packed;
  CHECK(cudaMalloc(&d_codes, codes.size()));
  CHECK(cudaMalloc(&d_packed, size_t(rows) * k_groups * 4));
  CHECK(cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice));
  {
    dim3 grid(rows, (k_groups + 255) / 256);
    relicllm::qwen4::repack_nvfp4<<<grid, 256>>>(d_codes, d_packed, rows, k, k_groups);
    CHECK(cudaDeviceSynchronize());
  }
  std::vector<uint32_t> packed(size_t(rows) * k_groups);
  CHECK(cudaMemcpy(packed.data(), d_packed, packed.size() * 4, cudaMemcpyDeviceToHost));

  printf("=== repack round-trip, row 0 ===\n");
  printf("  k position : ");
  for (int kk = 0; kk < 16; ++kk) printf("%2d ", nibble_at(0, kk));
  printf("\n  as nibbles : ");
  for (int kk = 0; kk < 16; ++kk) printf("%2d ", nibble_at(0, kk));
  printf("\n\n");

  // What each word decodes to, read as the mma will: lane tid's half2 for k = 2*tid, 2*tid+1.
  printf("  word 0 (k=0..7):\n");
  int decoded[8];
  word_to_nibbles(packed[0], decoded);
  printf("    frag[0] halves: %2d %2d\n", decoded[0], decoded[1]);
  printf("    frag[1] halves: %2d %2d\n", decoded[2], decoded[3]);
  printf("    want per lane: tid0=%2d,%2d  tid1=%2d,%2d  tid2=%2d,%2d  tid3=%2d,%2d\n",
         nibble_at(0, 0), nibble_at(0, 1), nibble_at(0, 2), nibble_at(0, 3),
         nibble_at(0, 4), nibble_at(0, 5), nibble_at(0, 6), nibble_at(0, 7));

  // Brute force: find which k positions each half of each frag corresponds to.
  printf("\n  matching decoded halves to source positions:\n");
  for (int f = 0; f < 2; ++f) {
    for (int h = 0; h < 2; ++h) {
      const int v = decoded[f * 2 + h];
      printf("    frag[%d].%s = %2d", f, h ? "y" : "x", v);
      bool found = false;
      for (int kk = 0; kk < k && !found; ++kk) {
        if (nibble_at(0, kk) == v) { printf("  <- k=%d", kk); found = true; }
      }
      if (!found) printf("  <- NOT IN SOURCE");
      printf("\n");
    }
  }
  return 0;
}
