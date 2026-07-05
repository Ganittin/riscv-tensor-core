#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>
#include <riscv_vector.h>

#define TILE_I 4
#define TILE_K 16

static inline double now_ms() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

// ── Fletcher-32 over a float row (reinterpret as uint16 pairs) ───────────────
// Fast: two running sums, no division, no memcpy
uint32_t fletcher32_row(const float *row, int len) {
    const uint16_t *p = (const uint16_t *)row;
    int n = len * 2;   // float32 → two uint16 each
    uint32_t s0 = 0, s1 = 0;
    for (int i = 0; i < n; i++) {
        s0 = (s0 + p[i]) % 65535;
        s1 = (s1 + s0)   % 65535;
    }
    return (s1 << 16) | s0;
}

// precompute checksums for every row of B
uint32_t *b_checksums_alloc(const float *B, int N) {
    uint32_t *cs = malloc(N * sizeof(uint32_t));
    if (!cs) return NULL;
    for (int k = 0; k < N; k++)
        cs[k] = fletcher32_row(B + k*N, N);
    return cs;
}

// ── checked tiled kernel ──────────────────────────────────────────────────────
// returns  0 on success
//         -1 on checksum mismatch (frees C and returns NULL via out_C)
int matmul_rvv_checked(const float *A, const float *B, float **out_C,
                       const uint32_t *b_cs, int N) {
    float *C = *out_C;

    for (int j = 0; j < N; ) {
        size_t vl = __riscv_vsetvl_e32m2(N - j);

        for (int i = 0; i < N; i += TILE_I) {
            int ti = (i + TILE_I < N) ? TILE_I : (N - i);

            vfloat32m2_t acc0 = __riscv_vfmv_v_f_f32m2(0.f, vl);
            vfloat32m2_t acc1 = __riscv_vfmv_v_f_f32m2(0.f, vl);
            vfloat32m2_t acc2 = __riscv_vfmv_v_f_f32m2(0.f, vl);
            vfloat32m2_t acc3 = __riscv_vfmv_v_f_f32m2(0.f, vl);

            for (int k0 = 0; k0 < N; k0 += TILE_K) {
                int tk = (k0 + TILE_K < N) ? TILE_K : (N - k0);

                // ── validate this B strip before touching it ──────────────
                for (int k = k0; k < k0 + tk; k++) {
                    uint32_t live = fletcher32_row(B + k*N, N);
                    if (live != b_cs[k]) {
                        fprintf(stderr,
                            "CHECKSUM FAIL B[%d]: expected %08x got %08x — "
                            "freeing C and aborting\n", k, b_cs[k], live);
                        free(C);
                        *out_C = NULL;
                        return -1;
                    }
                }

                // ── B strip is clean, accumulate ──────────────────────────
                for (int k = k0; k < k0 + tk; k++) {
                    vfloat32m2_t vb = __riscv_vle32_v_f32m2(B + k*N + j, vl);
                    if (ti > 0) acc0 = __riscv_vfmacc_vf_f32m2(acc0, A[(i+0)*N+k], vb, vl);
                    if (ti > 1) acc1 = __riscv_vfmacc_vf_f32m2(acc1, A[(i+1)*N+k], vb, vl);
                    if (ti > 2) acc2 = __riscv_vfmacc_vf_f32m2(acc2, A[(i+2)*N+k], vb, vl);
                    if (ti > 3) acc3 = __riscv_vfmacc_vf_f32m2(acc3, A[(i+3)*N+k], vb, vl);
                }
            }

            if (ti > 0) __riscv_vse32_v_f32m2(C + (i+0)*N + j, acc0, vl);
            if (ti > 1) __riscv_vse32_v_f32m2(C + (i+1)*N + j, acc1, vl);
            if (ti > 2) __riscv_vse32_v_f32m2(C + (i+2)*N + j, acc2, vl);
            if (ti > 3) __riscv_vse32_v_f32m2(C + (i+3)*N + j, acc3, vl);
        }

        j += vl;
    }
    return 0;
}

// ── demo ──────────────────────────────────────────────────────────────────────
int main(void) {
    int N = 64;
    size_t sz = (size_t)N * N;

    float *A = malloc(sz * sizeof(float));
    float *B = malloc(sz * sizeof(float));
    float *C = calloc(sz, sizeof(float));

    for (size_t i = 0; i < sz; i++) {
        A[i] = (float)(i % 7) * 0.5f + 0.1f;
        B[i] = (float)(i % 5) * 0.3f + 0.2f;
    }

    printf("── pass 1: clean B ──────────────────────────────────\n");
    uint32_t *b_cs = b_checksums_alloc(B, N);
    printf("checksums computed for %d B rows\n", N);
    printf("B[0]  checksum: %08x\n", b_cs[0]);
    printf("B[32] checksum: %08x\n", b_cs[32]);

    int rc = matmul_rvv_checked(A, B, &C, b_cs, N);
    if (rc == 0) printf("matmul OK, C[0][0] = %.4f\n", C[0]);

    // ── inject corruption into B row 7 ───────────────────────────────────────
    printf("\n── pass 2: corrupt B[7][3] ─────────────────────────\n");
    memset(C, 0, sz * sizeof(float));
    B[7*N + 3] = 999.f;   // silent corruption

    rc = matmul_rvv_checked(A, B, &C, b_cs, N);
    if (rc == -1) printf("C ptr after abort: %p (freed)\n", (void*)C);

    free(A);
    free(B);
    free(b_cs);
    if (C) free(C);   // already NULL if abort fired, guard anyway
    return 0;
}
