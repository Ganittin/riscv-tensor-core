#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <riscv_vector.h>

#define TILE_I 4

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

int verify(const float *ref, const float *got, int n) {
    for (int i = 0; i < n; i++)
        if (fabsf(ref[i] - got[i]) > 1e-2f) return 0;
    return 1;
}

void bench(int N) {
    size_t sz = (size_t)N * N;
    float *A = malloc(sz * sizeof(float));
    float *B = malloc(sz * sizeof(float));
    float *C_s = calloc(sz, sizeof(float));
    float *C_v = calloc(sz, sizeof(float));

    for (size_t i = 0; i < sz; i++) {
        A[i] = (float)(i % 7) * 0.5f + 0.1f;
        B[i] = (float)(i % 5) * 0.3f + 0.2f;
    }

    // scalar
    double t0 = now_ms();
    matmul_scalar(A, B, C_s, N);
    double scalar_ms = now_ms() - t0;

    // rvv
    t0 = now_ms();
    matmul_rvv(A, B, C_v, N);
    double rvv_ms = now_ms() - t0;

    double gflops_scalar = 2.0 * N * N * N / (scalar_ms * 1e-3) / 1e9;
    double gflops_rvv    = 2.0 * N * N * N / (rvv_ms    * 1e-3) / 1e9;

    int ok = verify(C_s, C_v, N*N);

    printf("N=%4d | scalar %7.1f ms %5.2f GFLOP/s | RVV %7.1f ms %5.2f GFLOP/s | speedup %4.1fx | %s\n",
           N, scalar_ms, gflops_scalar, rvv_ms, gflops_rvv,
           (double)scalar_ms / rvv_ms, ok ? "OK" : "MISMATCH");

    free(A); free(B); free(C_s); free(C_v);
}

int main(void) {
    printf("%-6s | %-35s | %-35s | %-8s | %s\n",
           "size", "scalar", "RVV tiled (no copy)", "speedup", "check");
    printf("%s\n", "-------+-------------------------------------+-------------------------------------+----------+------");
    bench(16);
    bench(32);
    bench(64);
    bench(128);
    bench(256);
    bench(512);
    return 0;
}
