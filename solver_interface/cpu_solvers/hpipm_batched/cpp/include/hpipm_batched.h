/*
 * Batched HPIPM with OpenMP: a C interface.
 *
 * Solves B optimal control QPs of identical structure
 *
 *     min  sum_{k<N} 0.5 x_k^T Q_k x_k + 0.5 u_k^T R_k u_k + q_k^T x_k + r_k^T u_k + 0.5 x_N^T Q_N x_N + q_N^T x_N
 *     s.t. x_0 = x0,  x_{k+1} = A_k x_k + B_k u_k + b_k,
 *          lg_k <= C_k x_k + D_k u_k <= ug_k  (k < N),   lbu_k <= u_k <= ubu_k  (k < N),   lbx_k <= x_k[idxbx] <= ubx_k  (k = 1..N, optional)
 *
 * with HPIPM (double precision), one persistent solver (QP, solution, IPM arguments and workspace) per OpenMP thread. Each
 * thread loops over its problems: it writes the data of one problem into its QP, solves it and copies the solution out, so the
 * batched solve is one parallel loop on shared memory without allocation in the solver calls. Every input is box bounded; the
 * initial state is an equality bound of stage 0. The cost cross terms S and the state part C of the general constraints are
 * optional (zero by default).
 *
 * All arrays are C-contiguous (row-major matrices). A field is "shared" (no batch axis, one copy for the whole batch) or
 * "batched" (leading batch axis B), as flagged by the *_batched members. Shapes without the batch axis:
 *   A (N,nx,nx)  B (N,nx,nu)  b (N,nx)  Q (N+1,nx,nx)  R (N,nu,nu)  q (N+1,nx)  r (N,nu)
 *   D (N,ng,nu)  lg (N+1,ng)  ug (N+1,ng)  lbu (N,nu)  ubu (N,nu)
 * (the rows of lg / ug at stage N are not used); x0 is always (B,nx). A NULL pointer of b, q, r, D, lg, ug means zero (lg, ug:
 * absent bound is not supported when ng > 0). The solution is written to x (B, N*(nx+nu)+nx) in the order
 * [x_0; u_0; ...; x_{N-1}; u_{N-1}; x_N].
 *
 * Every function returns 0 on success and a negative value on error; the message of the last error of the calling thread is
 * hpipm_batched_last_error().
 */
#ifndef HPIPM_BATCHED_H
#define HPIPM_BATCHED_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
#define HPIPM_BATCHED_API __attribute__((visibility("default")))
#else
#define HPIPM_BATCHED_API
#endif

/* HPIPM status codes written to ``status``. */
enum {
    HPIPM_BATCHED_SUCCESS = 0,
    HPIPM_BATCHED_MAX_ITER = 1,
    HPIPM_BATCHED_MIN_STEP = 2,
    HPIPM_BATCHED_NAN_SOL = 3,
    HPIPM_BATCHED_INCONS_EQ = 4
};

/* IPM mode (HPIPM's hpipm_mode): 0 speed_abs, 1 speed, 2 balance, 3 robust. */
typedef struct HpipmBatchedSettings {
    double tol_stat, tol_eq, tol_ineq, tol_comp;
    int iter_max;
    int mode;
    int dynamic_schedule; /* 0: static contiguous chunks, 1: dynamic loop schedule */
    int dynamic_chunk;    /* chunk size of the dynamic schedule (>= 1) */
} HpipmBatchedSettings;

typedef struct HpipmBatchedProblem {
    int B, N, nx, nu, ng;
    const double *x0;                                  /* (B, nx) */
    const double *A, *Bm, *b, *Q, *R, *q, *r, *D, *lg, *ug, *lbu, *ubu;
    int A_batched, B_batched, b_batched, Q_batched, R_batched, q_batched, r_batched, D_batched, lg_batched, ug_batched,
        lbu_batched, ubu_batched;
    /* optional state bounds on the states idxbx[0..nbx-1] of the stages 1..N (nbx = 0: none): lbx / ubx (N, nbx), row k - 1 for stage k; appended at the end of the struct so
       that callers built against the older layout keep working */
    const double *lbx, *ubx;
    int lbx_batched, ubx_batched, nbx;
    const int *idxbx;
    /* optional cross terms S (N, nu, nx) (cost 0.5 [x;u]^T [[Q, S^T], [S, R]] [x;u]) and state part C (N+1, ng, nx) of the general
       constraints lg_k <= C_k x_k + D_k u_k <= ug_k (the rows of stage N are not used); NULL: zero (appended for the same reason) */
    const double *S, *C;
    int S_batched, C_batched;
    /* optional masks (shared; NULL: all ones; 0 drops that side of a bound, the value of a dropped bound is irrelevant but must be finite): lbu_mask, ubu_mask (N, nu),
       lg_mask, ug_mask (N+1, ng). With C given, the general constraints also act on stage N (lg / ug rows N used, no D there). */
    const double *lbu_mask, *ubu_mask, *lg_mask, *ug_mask;
} HpipmBatchedProblem;

/* num_threads threads; cpus (num_threads core ids, or NULL) pins thread k to core cpus[k]. Returns NULL on error. */
HPIPM_BATCHED_API void *hpipm_ocp_create(const HpipmBatchedSettings *settings, int num_threads, const int *cpus);
/* Builds the dimensions and the per-thread solvers from the structure of ``problem`` (the values are not read). */
HPIPM_BATCHED_API int hpipm_ocp_setup(void *handle, const HpipmBatchedProblem *problem);
/* Solves the whole batch; x (B, n), status (B,), iter (B,) are written. */
HPIPM_BATCHED_API int hpipm_ocp_solve(void *handle, const HpipmBatchedProblem *problem, double *x, int *status, int *iter);
HPIPM_BATCHED_API void hpipm_ocp_destroy(void *handle);

HPIPM_BATCHED_API const char *hpipm_batched_last_error(void);
HPIPM_BATCHED_API const char *hpipm_batched_version(void);
HPIPM_BATCHED_API int hpipm_batched_max_threads(void);

#ifdef __cplusplus
}
#endif
#endif
