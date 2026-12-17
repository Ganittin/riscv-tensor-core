#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <riscv_vector.h>

#define TILE_I 4
#define TILE_K 16

static inline double now_ms() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

void matmul_scalar(const float *A, const float *B, float *C, int N) {
    for (int i = 0; i < N; i++)
        for (int k = 0; k < N; k++)
            for (int j = 0; j < N; j++)
                C[i*N + j] += A[i*N + k] * B[k*N + j];
}

void matmul_rvv(const float *A, const float *B, float *C, int N) {
    for (int i = 0; i < N; i += TILE_I) {
        int ti = (i + TILE_I < N) ? TILE_I : (N - i);
        for (int j = 0; j < N; ) {
            size_t vl = __riscv_vsetvl_e32m2(N - j);
            vfloat32m2_t acc0 = __riscv_vfmv_v_f_f32m2(0.f, vl);
            vfloat32m2_t acc1 = __riscv_vfmv_v_f_f32m2(0.f, vl);
            vfloat32m2_t acc2 = __riscv_vfmv_v_f_f32m2(0.f, vl);
            vfloat32m2_t acc3 = __riscv_vfmv_v_f_f32m2(0.f, vl);
            for (int k = 0; k < N; k++) {
                vfloat32m2_t vb = __riscv_vle32_v_f32m2(B + k*N + j, vl);
                if (ti > 0) acc0 = __riscv_vfmacc_vf_f32m2(acc0, A[(i+0)*N+k], vb, vl);
                if (ti > 1) acc1 = __riscv_vfmacc_vf_f32m2(acc1, A[(i+1)*N+k], vb, vl);
                if (ti > 2) acc2 = __riscv_vfmacc_vf_f32m2(acc2, A[(i+2)*N+k], vb, vl);
                if (ti > 3) acc3 = __riscv_vfmacc_vf_f32m2(acc3, A[(i+3)*N+k], vb, vl);
            }
            if (ti > 0) __riscv_vse32_v_f32m2(C + (i+0)*N + j, acc0, vl);
            if (ti > 1) __riscv_vse32_v_f32m2(C + (i+1)*N + j, acc1, vl);
            if (ti > 2) __riscv_vse32_v_f32m2(C + (i+2)*N + j, acc2, vl);
            if (ti > 3) __riscv_vse32_v_f32m2(C + (i+3)*N + j, acc3, vl);
            j += vl;
        }
    }
}

// ── tiled v2: j outermost, accumulators never spill to memory ────────────────
//
// loop order: j → i → k0 → k_inner
//
//   fix a j-strip (VL columns)
//   fix an i-tile (TILE_I rows)
//   zero 4 vector accumulators   ← once, stay in regs the whole way down
//   sweep all k0 blocks:
//     for k in k0..k0+TILE_K:
//       vle32 B[k][j:j+VL]       ← TILE_K rows of B, VL wide = 32KB @ N=512
//       vfmacc x4
//   vse32 x4 to C                ← one write per (i,j) pair, ever
//
void matmul_rvv_tiled2(const float *A, const float *B, float *C, int N) {
    for (int j = 0; j < N; ) {
        size_t vl = __riscv_vsetvl_e32m2(N - j);   // set VL once per j-strip

        for (int i = 0; i < N; i += TILE_I) {
            int ti = (i + TILE_I < N) ? TILE_I : (N - i);

            // accumulators live here — never written to C until the end
            vfloat32m2_t acc0 = __riscv_vfmv_v_f_f32m2(0.f, vl);
            vfloat32m2_t acc1 = __riscv_vfmv_v_f_f32m2(0.f, vl);
            vfloat32m2_t acc2 = __riscv_vfmv_v_f_f32m2(0.f, vl);
            vfloat32m2_t acc3 = __riscv_vfmv_v_f_f32m2(0.f, vl);

            for (int k0 = 0; k0 < N; k0 += TILE_K) {
                int tk = (k0 + TILE_K < N) ? TILE_K : (N - k0);

                // inner k: B strip [k0..k0+tk][j:j+VL] — fits in L1
                for (int k = k0; k < k0 + tk; k++) {
                    vfloat32m2_t vb = __riscv_vle32_v_f32m2(B + k*N + j, vl);
                    if (ti > 0) acc0 = __riscv_vfmacc_vf_f32m2(acc0, A[(i+0)*N+k], vb, vl);
                    if (ti > 1) acc1 = __riscv_vfmacc_vf_f32m2(acc1, A[(i+1)*N+k], vb, vl);
                    if (ti > 2) acc2 = __riscv_vfmacc_vf_f32m2(acc2, A[(i+2)*N+k], vb, vl);
                    if (ti > 3) acc3 = __riscv_vfmacc_vf_f32m2(acc3, A[(i+3)*N+k], vb, vl);
                }
            }

            // one write per row, ever
            if (ti > 0) __riscv_vse32_v_f32m2(C + (i+0)*N + j, acc0, vl);
            if (ti > 1) __riscv_vse32_v_f32m2(C + (i+1)*N + j, acc1, vl);
            if (ti > 2) __riscv_vse32_v_f32m2(C + (i+2)*N + j, acc2, vl);
            if (ti > 3) __riscv_vse32_v_f32m2(C + (i+3)*N + j, acc3, vl);
        }

        j += vl;
    }
}

int verify(const float *ref, const float *got, int n) {
    for (int i = 0; i < n; i++)
        if (fabsf(ref[i] - got[i]) > 1e-1f) return 0;
    return 1;
}

void bench(int N) {
    size_t sz = (size_t)N * N;
    float *A   = malloc(sz * sizeof(float));
    float *B   = malloc(sz * sizeof(float));
    float *C_s = calloc(sz, sizeof(float));
    float *C_v = calloc(sz, sizeof(float));
    float *C_t = calloc(sz, sizeof(float));

    for (size_t i = 0; i < sz; i++) {
        A[i] = (float)(i % 7) * 0.5f + 0.1f;
        B[i] = (float)(i % 5) * 0.3f + 0.2f;
    }

    double t0;
    t0 = now_ms(); matmul_scalar(A, B, C_s, N);       double ms_s = now_ms() - t0;
    t0 = now_ms(); matmul_rvv(A, B, C_v, N);           double ms_v = now_ms() - t0;
    t0 = now_ms(); matmul_rvv_tiled2(A, B, C_t, N);   double ms_t = now_ms() - t0;

    double ops = 2.0 * N * N * N;
    int ok = verify(C_s, C_v, sz) && verify(C_s, C_t, sz);

    printf("N=%4d | scalar %7.1fms %4.2fGF | RVV %7.1fms %4.2fGF %4.1fx | tiled-v2 %7.1fms %4.2fGF %4.1fx | %s\n",
        N,
        ms_s, ops/(ms_s*1e-3)/1e9,
        ms_v, ops/(ms_v*1e-3)/1e9, ms_s/ms_v,
        ms_t, ops/(ms_t*1e-3)/1e9, ms_s/ms_t,
        ok ? "OK" : "MISMATCH");

    free(A); free(B); free(C_s); free(C_v); free(C_t);
}

int main(void) {
    printf("TILE_K=%d  B strip at N=512: %.1fKB  accumulators never spill\n\n",
           TILE_K, TILE_K*512*4/1024.0);
    bench(16);
    bench(32);
    bench(64);
    bench(128);
    bench(256);
    bench(512);
    return 0;
}
