/*
 * Batched PIQP with OpenMP: a C interface.
 *
 * Solves B QPs of identical structure
 *
 *     min  0.5 x^T P x + c^T x
 *     s.t. A x = b,  h_l <= G x <= h_u,  x_l <= x <= x_u
 *
 * with PIQP (dense or sparse backend), one persistent solver per OpenMP
 * thread. Each thread repeatedly update()s its solver with the values of one
 * problem and solve()s it, so the batched solve is one parallel loop on shared
 * memory with no allocation in the solver calls.
 *
 * All arrays are C-contiguous with the batch index first, of the scalar type
 * given by PiqpBatchedSettings.dtype (double or float). A pointer
 * that is NULL means the block is absent. Infinite bounds are +-inf (PIQP
 * treats |bound| > 1e30 as infinite). The data pointers are only read during
 * the call; setup() builds the solvers from problem 0 of the batch and solve()
 * may be given other arrays of the same structure.
 *
 * Every function returns 0 on success and a negative value on error; the
 * message of the last error of the calling thread is piqp_batched_last_error().
 */
#ifndef PIQP_BATCHED_H
#define PIQP_BATCHED_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
#define PIQP_BATCHED_API __attribute__((visibility("default")))
#else
#define PIQP_BATCHED_API
#endif

/* PIQP status codes written to ``status`` (same values as piqp::Status). */
enum {
    PIQP_BATCHED_SOLVED = 1,
    PIQP_BATCHED_MAX_ITER_REACHED = -1,
    PIQP_BATCHED_PRIMAL_INFEASIBLE = -2,
    PIQP_BATCHED_DUAL_INFEASIBLE = -3,
    PIQP_BATCHED_NUMERICS = -8,
    PIQP_BATCHED_UNSOLVED = -9,
    PIQP_BATCHED_INVALID_SETTINGS = -10
};

typedef struct PiqpBatchedSettings {
    double eps_abs;
    double eps_rel;
    double eps_duality_gap_abs;
    double eps_duality_gap_rel;
    int max_iter;
    int dtype;            /* 0: double, 1: float (the data and outputs use this type) */
    int dynamic_schedule; /* 0: static contiguous chunks, 1: dynamic loop schedule */
    int dynamic_chunk;    /* chunk size of the dynamic schedule (>= 1) */
} PiqpBatchedSettings;

/* Dense data: row-major matrices P (B,n,n) [symmetric], A (B,p,n), G (B,m,n). */
typedef struct PiqpDenseBatch {
    int B, n, p, m;
    const void *P, *c;
    const void *A, *b;
    const void *G, *h_l, *h_u;
    const void *x_l, *x_u;
} PiqpDenseBatch;

/*
 * Sparse data: P (n x n), A (p x n) and G (m x n) share one CSR sparsity
 * pattern across the batch (indptr (rows+1), indices (nnz)) with per-problem
 * values (B, nnz). Column indices must be sorted within each row. For P the
 * pattern may be the full matrix or its upper triangle (PIQP uses the upper
 * triangle); the upper triangle is cheaper.
 */
typedef struct PiqpSparseBatch {
    int B, n, p, m;
    const int *P_indptr, *P_indices; int P_nnz; const void *P_values;
    const int *A_indptr, *A_indices; int A_nnz; const void *A_values;
    const int *G_indptr, *G_indices; int G_nnz; const void *G_values;
    const void *c, *b, *h_l, *h_u, *x_l, *x_u;
} PiqpSparseBatch;

PIQP_BATCHED_API const char *piqp_batched_last_error(void);
PIQP_BATCHED_API const char *piqp_batched_version(void);
PIQP_BATCHED_API int piqp_batched_max_threads(void);

/*
 * Create a batched solver with num_threads OpenMP threads. If cpus is not NULL
 * it lists num_threads core ids and thread k is pinned to cpus[k].
 * Returns an opaque handle, or NULL on error.
 */
PIQP_BATCHED_API void *piqp_dense_create(const PiqpBatchedSettings *settings, int num_threads, const int *cpus);
PIQP_BATCHED_API int piqp_dense_setup(void *handle, const PiqpDenseBatch *batch);
/* Solve all B problems; writes x (B,n) in the scalar type, status (B), iter (B). */
PIQP_BATCHED_API int piqp_dense_solve(void *handle, const PiqpDenseBatch *batch, void *x, int *status, int *iter);
PIQP_BATCHED_API void piqp_dense_destroy(void *handle);

PIQP_BATCHED_API void *piqp_sparse_create(const PiqpBatchedSettings *settings, int num_threads, const int *cpus);
PIQP_BATCHED_API int piqp_sparse_setup(void *handle, const PiqpSparseBatch *batch);
PIQP_BATCHED_API int piqp_sparse_solve(void *handle, const PiqpSparseBatch *batch, void *x, int *status, int *iter);
PIQP_BATCHED_API void piqp_sparse_destroy(void *handle);

#ifdef __cplusplus
}
#endif

#endif /* PIQP_BATCHED_H */
