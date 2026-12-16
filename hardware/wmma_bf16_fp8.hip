// Clotho v3.0 — Real-Silicon BF16 & Native RDNA 4 FP8 (E4M3) Matrix Core Validation
// Targets BOTH GPU #0 (Strix Halo gfx1151, RDNA 3.5) and GPU #1 (R9700 gfx1201, RDNA 4).
// Verifies hardware `v_wmma_f32_16x16x16_bf16` (both GPUs) and `v_wmma_f32_16x16x16_fp8_fp8` (R9700)
// against exact FP64 reference AND Clotho's Lean 4 `quantized_wmma_16x16x16_error_bound`!

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>

typedef float float8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16_8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16_16 __attribute__((ext_vector_type(16)));
typedef int i32x2 __attribute__((ext_vector_type(2)));

// BF16 WMMA 16x16x16: C = A * B^T (row-major A[16][16], B[16][16] -> C[16][16])
__global__ void wmma_bf16_16x16x16(const __bf16* A, const __bf16* B, float* C) {
    int lane = threadIdx.x & 31;
    int col = lane & 15;
    int half = lane >> 4;
    float8 c_frag = {0, 0, 0, 0, 0, 0, 0, 0};

#if defined(__gfx1201__)
    // RDNA 4 (gfx1201): 4-VGPR inputs (8 x bf16 per lane, split across halves 0..7 and 8..15)
    bf16_8 a_frag, b_frag;
    for (int k = 0; k < 8; k++) {
        a_frag[k] = A[col * 16 + half * 8 + k];
        b_frag[k] = B[col * 16 + half * 8 + k];
    }
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, c_frag);
    for (int i = 0; i < 8; i++) {
        int row = half * 8 + i;
        C[row * 16 + col] = c_frag[i];
    }
#else
    // RDNA 3.5 (gfx1151): 8-VGPR inputs (16 x bf16 per lane, replicated across lanes 0..15 and 16..31)
    bf16_16 a_frag, b_frag;
    for (int k = 0; k < 16; k++) {
        a_frag[k] = A[col * 16 + k];
        b_frag[k] = B[col * 16 + k];
    }
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, c_frag);
    for (int i = 0; i < 8; i++) {
        int row = i * 2 + half;
        C[row * 16 + col] = c_frag[i];
    }
#endif
}

// Native RDNA 4 (gfx1201) FP8 (E4M3FN) WMMA 16x16x16: 2-VGPR inputs (8 x fp8 packed into 2 x uint32)!
__global__ void wmma_fp8_16x16x16(const uint8_t* A, const uint8_t* B, float* C) {
    int lane = threadIdx.x & 31;
    int col = lane & 15;
    int half = lane >> 4;
#if defined(__gfx1201__)
    uint32_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    for (int k = 0; k < 4; k++) {
        a0 |= ((uint32_t)A[col * 16 + half * 8 + k]) << (8 * k);
        a1 |= ((uint32_t)A[col * 16 + half * 8 + 4 + k]) << (8 * k);
        b0 |= ((uint32_t)B[col * 16 + half * 8 + k]) << (8 * k);
        b1 |= ((uint32_t)B[col * 16 + half * 8 + 4 + k]) << (8 * k);
    }
    i32x2 a_frag = { (int)a0, (int)a1 };
    i32x2 b_frag = { (int)b0, (int)b1 };
    float8 c_frag = {0, 0, 0, 0, 0, 0, 0, 0};
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_frag, b_frag, c_frag);
    for (int i = 0; i < 8; i++) {
        int row = half * 8 + i;
        C[row * 16 + col] = c_frag[i];
    }
#else
    // Fallback sentinel on non-gfx1201 so dual-arch binary compiles cleanly
    for (int i = 0; i < 8; i++) C[lane * 8 + i] = -9999.0f;
#endif
}

// Host-side OCP FP8 E4M3FN encoder/decoder (RDNA 4 gfx1201 standard FP8 format: 1 sign, 4 exp bias=7, 3 mant)
static uint8_t float_to_fp8_e4m3(float x) {
    uint8_t sign = (x < 0.0f) ? 0x80 : 0x00;
    float ax = fabsf(x);
    if (ax < 1.953125e-3f) return sign; // flush tiny to 0
    if (ax >= 448.0f) return sign | 0x7E;
    int e;
    float m = frexpf(ax, &e); // ax = m * 2^e, m in [0.5, 1)
    int exp_unbiased = e - 1;
    float frac = m * 2.0f - 1.0f; // in [0, 1)
    if (exp_unbiased < -6) {
        // subnormal: value = (mant / 8) * 2^-6
        int mant = (int)lrintf(ax * 512.0f);
        if (mant > 7) return sign | 0x08;
        return sign | (uint8_t)mant;
    }
    int mant = (int)lrintf(frac * 8.0f);
    if (mant == 8) { mant = 0; exp_unbiased++; }
    int biased = exp_unbiased + 7;
    if (biased >= 15) return sign | 0x7E;
    return sign | (uint8_t)((biased << 3) | (mant & 7));
}

static float fp8_e4m3_to_float(uint8_t b) {
    float sign = (b & 0x80) ? -1.0f : 1.0f;
    int exp = (b >> 3) & 0xF;
    int mant = b & 0x7;
    if (exp == 0) return sign * ((float)mant / 8.0f) * ldexpf(1.0f, -6);
    if (exp == 15 && mant == 7) return NAN;
    return sign * (1.0f + (float)mant / 8.0f) * ldexpf(1.0f, exp - 7);
}

static __bf16 float_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7FFF + ((u >> 16) & 1); // round to nearest even
    uint16_t b = (uint16_t)(u >> 16);
    __bf16 out;
    memcpy(&out, &b, 2);
    return out;
}

static float bf16_to_float(__bf16 x) {
    uint16_t b;
    memcpy(&b, &x, 2);
    uint32_t u = ((uint32_t)b) << 16;
    float out;
    memcpy(&out, &u, 4);
    return out;
}

static void run_on_device(int dev) {
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, dev);
    hipSetDevice(dev);
    printf("\n=== GPU #%d: %s (%s) ===\n", dev, prop.name, prop.gcnArchName);

    float hA_f32[256], hB_f32[256];
    __bf16 hA_bf[256], hB_bf[256];
    uint8_t hA_fp8[256], hB_fp8[256];

    for (int i = 0; i < 256; i++) {
        // Bounded inputs |a|, |b| <= 1.0 (M = 1.0)
        hA_f32[i] = sinf(0.17f * i + 0.3f) * 0.95f;
        hB_f32[i] = cosf(0.23f * i - 0.5f) * 0.95f;
        hA_bf[i]  = float_to_bf16(hA_f32[i]);
        hB_bf[i]  = float_to_bf16(hB_f32[i]);
        hA_fp8[i] = float_to_fp8_e4m3(hA_f32[i]);
        hB_fp8[i] = float_to_fp8_e4m3(hB_f32[i]);
    }

    // 1. BF16 WMMA on BOTH Strix Halo (gfx1151) & R9700 (gfx1201)
    __bf16 *dA_bf, *dB_bf;
    float *dC, hC[256];
    hipMalloc(&dA_bf, 256 * sizeof(__bf16));
    hipMalloc(&dB_bf, 256 * sizeof(__bf16));
    hipMalloc(&dC, 256 * sizeof(float));
    hipMemcpy(dA_bf, hA_bf, 256 * sizeof(__bf16), hipMemcpyHostToDevice);
    hipMemcpy(dB_bf, hB_bf, 256 * sizeof(__bf16), hipMemcpyHostToDevice);

    hipLaunchKernelGGL(wmma_bf16_16x16x16, dim3(1), dim3(32), 0, 0, dA_bf, dB_bf, dC);
    hipDeviceSynchronize();
    hipMemcpy(hC, dC, 256 * sizeof(float), hipMemcpyDeviceToHost);

    double max_acc_err_bf = 0.0, max_e2e_err_bf = 0.0;
    for (int r = 0; r < 16; r++) {
        for (int c = 0; c < 16; c++) {
            double ref_q = 0.0, ref_real = 0.0;
            for (int k = 0; k < 16; k++) {
                // RDNA WMMA layout: D[r][c] = sum_k A[r][k] * B[c][k] (when lane's `col` loads row `col` of A and col `col` of B)
                ref_q    += (double)bf16_to_float(hA_bf[r * 16 + k]) * (double)bf16_to_float(hB_bf[c * 16 + k]);
                ref_real += (double)hA_f32[r * 16 + k] * (double)hB_f32[c * 16 + k];
            }
            double e_q = fabs((double)hC[r * 16 + c] - ref_q);
            double e_r = fabs((double)hC[r * 16 + c] - ref_real);
            if (e_q > max_acc_err_bf) max_acc_err_bf = e_q;
            if (e_r > max_e2e_err_bf) max_e2e_err_bf = e_r;
        }
    }
    // Lean 4 bounds for M=1.0:
    //   FP32 WMMA acc bound: 16 * 17 / 2^24 = 1.621e-5
    //   BF16 e2e bound (dq = 2^-8 = 1/256): 16 * 2 * (1/256) + 1.621e-5 = 0.125016
    printf("  [BF16 WMMA] acc_err = %.3e (Lean bound <= 1.621e-05) %s\n",
           max_acc_err_bf, max_acc_err_bf <= 1.621e-5 ? "PASS ✓" : "FAIL ✗");
    printf("  [BF16 WMMA] e2e_err = %.3e (Lean bound <= 1.250e-01) %s\n",
           max_e2e_err_bf, max_e2e_err_bf <= 0.12502 ? "PASS ✓" : "FAIL ✗");

    // 2. Native FP8 (E4M3) WMMA on RDNA 4 (gfx1201)
    if (strstr(prop.gcnArchName, "gfx1201") != nullptr) {
        uint8_t *dA_fp8, *dB_fp8;
        hipMalloc(&dA_fp8, 256);
        hipMalloc(&dB_fp8, 256);
        hipMemcpy(dA_fp8, hA_fp8, 256, hipMemcpyHostToDevice);
        hipMemcpy(dB_fp8, hB_fp8, 256, hipMemcpyHostToDevice);

        hipLaunchKernelGGL(wmma_fp8_16x16x16, dim3(1), dim3(32), 0, 0, dA_fp8, dB_fp8, dC);
        hipDeviceSynchronize();
        hipMemcpy(hC, dC, 256 * sizeof(float), hipMemcpyDeviceToHost);

        double max_acc_err_fp8 = 0.0, max_e2e_err_fp8 = 0.0;
        for (int r = 0; r < 16; r++) {
            for (int c = 0; c < 16; c++) {
                double ref_q = 0.0, ref_real = 0.0;
                for (int k = 0; k < 16; k++) {
                    ref_q    += (double)fp8_e4m3_to_float(hA_fp8[r * 16 + k]) * (double)fp8_e4m3_to_float(hB_fp8[c * 16 + k]);
                    ref_real += (double)hA_f32[r * 16 + k] * (double)hB_f32[c * 16 + k];
                }
                double e_q = fabs((double)hC[r * 16 + c] - ref_q);
                double e_r = fabs((double)hC[r * 16 + c] - ref_real);
                if (e_q > max_acc_err_fp8) max_acc_err_fp8 = e_q;
                if (e_r > max_e2e_err_fp8) max_e2e_err_fp8 = e_r;
            }
        }
        // Lean 4 FP8 E4M3 e2e bound (dq = 2^-4 = 1/16): 16 * 2 * (1/16) + 1.621e-5 = 2.000016
        printf("  [FP8  WMMA] acc_err = %.3e (Lean bound <= 1.621e-05) %s\n",
               max_acc_err_fp8, max_acc_err_fp8 <= 1.621e-5 ? "PASS ✓" : "FAIL ✗");
        printf("  [FP8  WMMA] e2e_err = %.3e (Lean bound <= 2.000e+00) %s\n",
               max_e2e_err_fp8, max_e2e_err_fp8 <= 2.00002 ? "PASS ✓" : "FAIL ✗");

        hipFree(dA_fp8);
        hipFree(dB_fp8);
    } else {
        printf("  [FP8  WMMA] skipped on %s (RDNA 4 gfx1201 exclusive; Clotho formally rejects on gfx1151!)\n",
               prop.gcnArchName);
    }

    hipFree(dA_bf);
    hipFree(dB_bf);
    hipFree(dC);
}

int main() {
    int n = 0;
    hipGetDeviceCount(&n);
    for (int d = 0; d < n; d++) run_on_device(d);
    return 0;
}
