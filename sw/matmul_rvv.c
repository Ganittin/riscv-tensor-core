// RVV Tiled Matrix Multiply
// Strategy: tile over i (rows of A/C), k (inner dim), vectorize j with RVV
// A[M x K] * B[K x N] = C[M x N], row-major, float32

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <riscv_vector.h>

#define M 8
#define K 8
#define N 16

#define TILE_I 4
#define TILE_K 4

// ── scalar reference ─────────────────────────────────────────────────────────
void matmul_scalar(const float *A, const float *B, float *C, int m, int k, int n) {
    for (int i = 0; i < m; i++)
        for (int p = 0; p < k; p++)
            for (int j = 0; j < n; j++)
                C[i*n + j] += A[i*k + p] * B[p*n + j];
}

// ── RVV tiled kernel ──────────────────────────────────────────────────────────
// Inner kernel: accumulate a (tile_i x VL) slice of C
// A tile: tile_i rows, TILE_K cols  →  A[ti][tk]
// B tile: TILE_K rows, j..j+VL     →  B[tk][j:j+VL]
// C tile: tile_i rows, j..j+VL     →  stays in vector regs across k-loop
void matmul_rvv(const float *A, const float *B, float *C, int m, int k, int n) {
    for (int i = 0; i < m; i += TILE_I) {
        int ti_max = (i + TILE_I < m) ? TILE_I : (m - i);

        for (int j = 0; j < n; ) {
            // set VL for this j-strip
            size_t vl = __riscv_vsetvl_e32m2(n - j);

            // zero accumulators: one vector register per i-tile row
            vfloat32m2_t acc0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            vfloat32m2_t acc1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            vfloat32m2_t acc2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            vfloat32m2_t acc3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

            // k-loop: accumulate across inner dimension
            for (int p = 0; p < k; p++) {
                // load B[p][j:j+vl] — contiguous, one vector load
                const float *b_ptr = B + p*n + j;
                vfloat32m2_t vb = __riscv_vle32_v_f32m2(b_ptr, vl);

                // broadcast A[i+ti][p] scalar, fmacc into each row's acc
                if (ti_max > 0) acc0 = __riscv_vfmacc_vf_f32m2(acc0, A[(i+0)*k + p], vb, vl);
                if (ti_max > 1) acc1 = __riscv_vfmacc_vf_f32m2(acc1, A[(i+1)*k + p], vb, vl);
                if (ti_max > 2) acc2 = __riscv_vfmacc_vf_f32m2(acc2, A[(i+2)*k + p], vb, vl);
                if (ti_max > 3) acc3 = __riscv_vfmacc_vf_f32m2(acc3, A[(i+3)*k + p], vb, vl);
            }

            // store accumulators back to C rows — linear write, stride VL*4
            float *c_ptr = C + i*n + j;
            if (ti_max > 0) __riscv_vse32_v_f32m2(c_ptr + 0*n, acc0, vl);
            if (ti_max > 1) __riscv_vse32_v_f32m2(c_ptr + 1*n, acc1, vl);
            if (ti_max > 2) __riscv_vse32_v_f32m2(c_ptr + 2*n, acc2, vl);
            if (ti_max > 3) __riscv_vse32_v_f32m2(c_ptr + 3*n, acc3, vl);

            j += vl;  // advance j by actual VL (hardware decides)
        }
    }
}

// ── helpers ───────────────────────────────────────────────────────────────────
void fill_matrix(float *mat, int rows, int cols, float start) {
    for (int i = 0; i < rows * cols; i++)
        mat[i] = start + (float)(i % 7) * 0.5f;
}

void print_matrix(const char *name, const float *mat, int rows, int cols) {
    printf("\n%s [%dx%d]:\n", name, rows, cols);
    for (int i = 0; i < rows; i++) {
        printf("  [");
        for (int j = 0; j < cols; j++)
            printf(" %6.1f", mat[i*cols + j]);
        printf(" ]\n");
    }
}

int verify(const float *ref, const float *got, int n) {
    for (int i = 0; i < n; i++)
        if (fabsf(ref[i] - got[i]) > 1e-3f) {
            printf("MISMATCH at [%d]: ref=%.4f got=%.4f\n", i, ref[i], got[i]);
            return 0;
        }
    return 1;
}

// ── main ──────────────────────────────────────────────────────────────────────
int main(void) {
    float A[M*K], B[K*N];
    float C_ref[M*N], C_rvv[M*N];

    fill_matrix(A, M, K, 1.0f);
    fill_matrix(B, K, N, 0.5f);

    memset(C_ref, 0, sizeof(C_ref));
    memset(C_rvv, 0, sizeof(C_rvv));

    matmul_scalar(A, B, C_ref, M, K, N);
    matmul_rvv   (A, B, C_rvv, M, K, N);

    print_matrix("A", A, M, K);
    print_matrix("B", B, K, N);
    print_matrix("C (scalar ref)", C_ref, M, N);
    print_matrix("C (RVV tiled) ", C_rvv, M, N);

    printf("\nVerification: %s\n", verify(C_ref, C_rvv, M*N) ? "PASS ✓" : "FAIL ✗");

    // dump memory layout info
    printf("\n── Memory walk (C, first row) ──\n");
    printf("C base ptr: %p\n", (void*)C_rvv);
    for (int j = 0; j < N; j += 4)
        printf("  C[0][%2d..%2d] @ offset %4d bytes\n", j, j+3, j*4);

    return 0;
}
