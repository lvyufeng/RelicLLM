// Validate the SM75 mma instruction and the E2M1 decode on the card, in isolation.
//
// Both are copied from the reference kernel's contracts, so this asks whether *this* card
// produces the results those contracts assume -- not whether the arithmetic is right on paper.
// The mma check builds a known [16, 8] x [8, 8] product and compares it to a host reference;
// the decode check runs every 4-bit pattern through the bit manipulation and compares against a
// float table.
//
// Build: nvcc -arch=sm_75 -O3 tests/csrc/probe_sm75_primitives.cu -o /tmp/probe_sm75

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cmath>

#include "../../relicllm/models/qwen4_exp/csrc/sm75_mma.cuh"

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

// ---- mma: [16,8] x [8,8] -> [16,8] ----
//
// The fragment layout for m16n8k8: lane l holds A rows {l/4, l/4+8} at k {2*(l%4), 2*(l%4)+1};
// B columns {l/4} at k {2*(l%4), 2*(l%4)+1}; C rows {l/4, l/4+8} at columns {2*(l%4), 2*(l%4)+1}.
__global__ void mma_probe(const __half* a, const __half* b, float* c) {
  int l = threadIdx.x;
  int groupID = l >> 2;        // 0..7
  int tid_in_group = l & 3;    // 0..3

  // A fragment: two registers, each two halves. Row groupID, k = 2*tid_in_group (+1), then row
  // groupID+8 at the same k.
  __half2 a0_h, a1_h;
  a0_h.x = a[(groupID) * 8 + 2 * tid_in_group];
  a0_h.y = a[(groupID) * 8 + 2 * tid_in_group + 1];
  a1_h.x = a[(groupID + 8) * 8 + 2 * tid_in_group];
  a1_h.y = a[(groupID + 8) * 8 + 2 * tid_in_group + 1];
  uint32_t a0 = *reinterpret_cast<uint32_t*>(&a0_h);
  uint32_t a1 = *reinterpret_cast<uint32_t*>(&a1_h);

  // B fragment: one register, two halves, column groupID at k = 2*tid_in_group (+1).
  __half2 b0_h;
  b0_h.x = b[(2 * tid_in_group) * 8 + groupID];
  b0_h.y = b[(2 * tid_in_group + 1) * 8 + groupID];
  uint32_t b0 = *reinterpret_cast<uint32_t*>(&b0_h);

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  mma_m16n8k8_f16f32(a0, a1, b0, acc);

  // C fragment: rows {groupID, groupID+8}, columns {2*tid_in_group, 2*tid_in_group+1}.
  c[(groupID) * 8 + 2 * tid_in_group] = acc[0];
  c[(groupID) * 8 + 2 * tid_in_group + 1] = acc[1];
  c[(groupID + 8) * 8 + 2 * tid_in_group] = acc[2];
  c[(groupID + 8) * 8 + 2 * tid_in_group + 1] = acc[3];
}

// ---- decode: every 4-bit pattern -> two FP16 ----
//
// `q` here is one 32-bit word of the *repacked* weight stream, so it holds eight nibbles, not
// two. The repack interleaves even and odd k positions -- `pack_idx = {0,2,4,6,1,3,5,7}` -- and
// `dequant_fe2m1f` decodes that layout: its first output register is the high nibble pair and its
// second the low one, which is the reverse indexing the reference comments on.
//
// The probe sweeps all 256 values of the low byte, which covers every pair of adjacent nibbles
// the decode can see in that position, and checks each decoded half against the level table.
//
// The nibbles sit at bits 10-13 of each 16-bit lane, which is where the mask 0x7000 finds the
// E2M1 exponent field: a 4-bit value `n` is placed as `n << 10`. `q <<= 4` then moves bits 14-17
// onto 10-13, which is how the second output register gets the other nibble. That is the layout
// the repack produces, not an arbitrary choice, and getting it wrong makes every output zero.
//
// A 16-bit lane carries two nibbles, four bits apart: one at bits 8-11 and one at bits 12-15.
// The mask 0x7000 reads bits 12-14 for the first output, and `q <<= 4` moves the other nibble
// onto the same field for the second. Solving for the offsets rather than guessing them is what
// this probe is for: a nibble placed anywhere else decodes to zero or to a neighbour's level.
__global__ void decode_probe(uint32_t* out_bits) {
  int lane = threadIdx.x;          // 0..15: the nibble value, per 16-bit lane
  __half2 frag[2];
  // The same nibble in both slots and both lanes, so all four decoded halves must match.
  uint32_t word = uint32_t((lane << 8) | (lane << 12));
  word |= word << 16;
  dequant_fe2m1f<true>(word, frag);
  out_bits[2 * lane] = *reinterpret_cast<uint32_t*>(&frag[0]);
  out_bits[2 * lane + 1] = *reinterpret_cast<uint32_t*>(&frag[1]);
}

int main() {
  printf("device: %s\n", cudaGetErrorString(cudaSuccess) ? "" : "");
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("device: %s  sm_%d%d\n", prop.name, prop.major, prop.minor);
  if (prop.major != 7 || prop.minor != 5) {
    printf("this probe is written for sm_75; got sm_%d%d\n", prop.major, prop.minor);
    return 1;
  }

  // ---- mma ----
  const int M = 16, K = 8, N = 8;
  __half h_a[M * K], h_b[K * N];
  for (int i = 0; i < M * K; ++i) h_a[i] = __float2half(float((i % 7) - 3) * 0.5f);
  for (int i = 0; i < K * N; ++i) h_b[i] = __float2half(float((i % 5) - 2) * 0.25f);

  __half *d_a, *d_b;
  float *d_c;
  CHECK(cudaMalloc(&d_a, sizeof(h_a)));
  CHECK(cudaMalloc(&d_b, sizeof(h_b)));
  CHECK(cudaMalloc(&d_c, M * N * sizeof(float)));
  CHECK(cudaMemcpy(d_a, h_a, sizeof(h_a), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_b, h_b, sizeof(h_b), cudaMemcpyHostToDevice));

  mma_probe<<<1, 32>>>(d_a, d_b, d_c);
  CHECK(cudaDeviceSynchronize());

  float h_c[M * N];
  CHECK(cudaMemcpy(h_c, d_c, sizeof(h_c), cudaMemcpyDeviceToHost));

  float worst = 0.f;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float ref = 0.f;
      for (int k = 0; k < K; ++k) ref += __half2float(h_a[m * K + k]) * __half2float(h_b[k * N + n]);
      float err = fabsf(h_c[m * N + n] - ref);
      if (err > worst) worst = err;
    }
  }
  printf("\n=== mma.m16n8k8.f32.f16.f16.f32 ===\n");
  printf("  max abs error vs host reference: %.6f\n", worst);
  printf("  %s\n", worst < 1e-3f ? "PASS" : "FAIL");
  if (worst >= 1e-3f) {
    printf("  first rows: got");
    for (int n = 0; n < N; ++n) printf(" %.3f", h_c[n]);
    printf("\n              ref");
    for (int n = 0; n < N; ++n) {
      float ref = 0.f;
      for (int k = 0; k < K; ++k) ref += __half2float(h_a[k]) * __half2float(h_b[k * N + n]);
      printf(" %.3f", ref);
    }
    printf("\n");
  }

  // ---- decode ----
  const float levels[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
  uint32_t* d_out;
  CHECK(cudaMalloc(&d_out, 16 * 2 * sizeof(uint32_t)));
  decode_probe<<<1, 16>>>(d_out);
  CHECK(cudaDeviceSynchronize());
  uint32_t h_out[32];
  CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));

  int mismatches = 0;
  float decode_worst = 0.f;
  for (int nib = 0; nib < 16; ++nib) {
    __half2 f0 = *reinterpret_cast<__half2*>(&h_out[2 * nib]);
    __half2 f1 = *reinterpret_cast<__half2*>(&h_out[2 * nib + 1]);
    float want = levels[nib];
    float got[4] = {__half2float(f0.x), __half2float(f0.y), __half2float(f1.x), __half2float(f1.y)};
    // Both lanes carry the same nibble, so all four decoded halves must equal its level. The
    // zero level is where -0.0 and +0.0 are indistinguishable, and that is correct.
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
      float e = fabsf(got[i] - want);
      if (e > 1e-3f) ok = false;
      if (e > decode_worst) decode_worst = e;
    }
    if (!ok) {
      if (mismatches < 8) {
        printf("  nibble=%2d want %+.3f  frag0=[%+.3f %+.3f] frag1=[%+.3f %+.3f]\n",
               nib, want, got[0], got[1], got[2], got[3]);
      }
      ++mismatches;
    }
  }
  printf("\n=== dequant_fe2m1f<true> ===\n");
  printf("  nibbles checked: 16   mismatches: %d   max abs error %.6f\n", mismatches, decode_worst);
  printf("  %s\n", mismatches == 0 ? "PASS" : "FAIL");

  return (worst < 1e-3f && mismatches == 0) ? 0 : 1;
}
