// Batched HPIPM with OpenMP. See include/hpipm_batched.h for the interface.
//
// One persistent HPIPM solver (QP, solution, IPM arguments and workspace, allocated once in setup()) per OpenMP thread.
// The dimensions are shared and read only. solve() is one parallel loop over the problems of the batch: a thread points the
// per-stage data arrays of d_ocp_qp_set_all_rowmaj at the (batched or shared) input blocks of problem i, solves the QP and
// copies the solution out. Only the pointer arrays of the thread are written in the loop; there is no allocation.

#include "hpipm_batched.h"

#include <blasfeo_d_aux.h>
#include <hpipm_d_ocp_qp.h>
#include <hpipm_d_ocp_qp_dim.h>
#include <hpipm_d_ocp_qp_ipm.h>
#include <hpipm_d_ocp_qp_sol.h>

#include <omp.h>
#include <sched.h>
#include <stdlib.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

thread_local std::string g_last_error;
void set_error(const std::string &msg) { g_last_error = msg; }

// Aligned (64 byte) allocation that is freed on destruction; HPIPM requires aligned memory.
struct Block {
    void *ptr = nullptr;
    std::size_t size = 0;
    Block() = default;
    Block(const Block &) = delete;
    Block &operator=(const Block &) = delete;
    ~Block() { std::free(ptr); }
    void *alloc(std::size_t bytes) {
        std::free(ptr);
        bytes = (bytes + 63) / 64 * 64;
        if (posix_memalign(&ptr, 64, std::max<std::size_t>(bytes, 64)) != 0) throw std::bad_alloc();
        size = bytes;
        std::memset(ptr, 0, bytes);
        return ptr;
    }
    void *clear() {
        std::memset(ptr, 0, size);
        return ptr;
    }
};

struct AffinityGuard {
    cpu_set_t saved{};
    bool active = false;
    explicit AffinityGuard(bool enable) {
        if (enable && sched_getaffinity(0, sizeof(saved), &saved) == 0) active = true;
    }
    ~AffinityGuard() {
        if (active) sched_setaffinity(0, sizeof(saved), &saved);
    }
};

void pin_this_thread(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) throw std::runtime_error("sched_setaffinity failed for core " + std::to_string(cpu));
}

// Solver state of one thread.
struct ThreadSolver {
    Block qp_mem, sol_mem, arg_mem, ws_mem;
    d_ocp_qp qp;
    d_ocp_qp_sol sol;
    d_ocp_qp_ipm_arg arg;
    d_ocp_qp_ipm_ws ws;
    // pointer arrays handed to d_ocp_qp_set_all_rowmaj (one entry per stage)
    std::vector<double *> A, Bm, b, Q, S, R, q, r, lbx, ubx, lbu, ubu, C, D, lg, ug;
    std::vector<int *> idxbx, idxbu;
};

struct Handle {
    HpipmBatchedSettings settings{};
    int num_threads = 1;
    std::vector<int> cpus;
    bool setup_done = false;
    int N = 0, nx = 0, nu = 0, ng = 0;
    Block dim_mem;
    d_ocp_qp_dim dim;
    std::vector<int> nx_v, nu_v, nbx_v, nbu_v, ng_v, ns_v;
    std::vector<int> idxbx0, idxbu_all;                // 0..nx-1 and 0..nu-1
    std::vector<int> idxbx_k;                          // bounded states of the stages 1..N (optional)
    int nbx = 0;
    std::vector<double> zero_C, zero_S, zero_vec;      // zero blocks (default C = 0 and cross term S = 0)
    std::vector<ThreadSolver> solvers;
};

void validate(const HpipmBatchedProblem &p) {
    if (p.B <= 0 || p.N <= 0 || p.nx <= 0 || p.nu <= 0 || p.ng < 0) throw std::invalid_argument("invalid problem dimensions");
    if (!p.x0 || !p.A || !p.Bm || !p.Q || !p.R || !p.lbu || !p.ubu) throw std::invalid_argument("x0, A, B, Q, R, lbu and ubu are required");
    if (p.ng > 0 && (!p.D || !p.lg || !p.ug)) throw std::invalid_argument("D, lg and ug are required when ng > 0");
}

}  // namespace

extern "C" {

void *hpipm_ocp_create(const HpipmBatchedSettings *settings, int num_threads, const int *cpus) {
    try {
        if (!settings || num_threads < 1) throw std::invalid_argument("invalid settings or thread count");
        auto *h = new Handle();
        h->settings = *settings;
        h->num_threads = num_threads;
        if (cpus) h->cpus.assign(cpus, cpus + num_threads);
        return h;
    } catch (const std::exception &e) {
        set_error(e.what());
        return nullptr;
    }
}

int hpipm_ocp_setup(void *handle, const HpipmBatchedProblem *problem) {
    try {
        if (!handle || !problem) throw std::invalid_argument("null argument");
        auto *h = static_cast<Handle *>(handle);
        validate(*problem);
        const int N = problem->N, nx = problem->nx, nu = problem->nu, ng = problem->ng;
        h->N = N; h->nx = nx; h->nu = nu; h->ng = ng;
        // dimensions: the initial state is an equality bound of stage 0; optional state bounds on the stages 1..N, all inputs bounded
        h->nx_v.assign(N + 1, nx);
        h->nu_v.assign(N + 1, nu);  h->nu_v[N] = 0;
        h->nbx = problem->nbx;
        if (h->nbx < 0 || h->nbx > nx || (h->nbx > 0 && !problem->idxbx)) throw std::invalid_argument("invalid state bound specification");
        h->nbx_v.assign(N + 1, h->nbx);  h->nbx_v[0] = nx;
        h->nbu_v.assign(N + 1, nu); h->nbu_v[N] = 0;
        h->ng_v.assign(N + 1, ng);  h->ng_v[N] = problem->C ? ng : 0;                  // with a state part C the general constraints also act on stage N
        h->ns_v.assign(N + 1, 0);
        d_ocp_qp_dim_create(N, &h->dim, h->dim_mem.alloc(d_ocp_qp_dim_memsize(N)));
        d_ocp_qp_dim_set_all(h->nx_v.data(), h->nu_v.data(), h->nbx_v.data(), h->nbu_v.data(), h->ng_v.data(), h->ns_v.data(), &h->dim);
        h->idxbx_k.assign(problem->idxbx ? problem->idxbx : nullptr, problem->idxbx ? problem->idxbx + h->nbx : nullptr);
        h->idxbx0.resize(nx); h->idxbu_all.resize(nu);
        for (int i = 0; i < nx; ++i) h->idxbx0[i] = i;
        for (int i = 0; i < nu; ++i) h->idxbu_all[i] = i;
        h->zero_C.assign(static_cast<std::size_t>(std::max(1, ng * nx)), 0.0);
        h->zero_S.assign(static_cast<std::size_t>(std::max(1, nu * nx)), 0.0);
        h->zero_vec.assign(static_cast<std::size_t>(std::max({nx, nu, ng, 1})), 0.0);

        h->solvers = std::vector<ThreadSolver>(static_cast<std::size_t>(h->num_threads));
        for (auto &s : h->solvers) {
            d_ocp_qp_create(&h->dim, &s.qp, s.qp_mem.alloc(d_ocp_qp_memsize(&h->dim)));
            d_ocp_qp_sol_create(&h->dim, &s.sol, s.sol_mem.alloc(d_ocp_qp_sol_memsize(&h->dim)));
            d_ocp_qp_ipm_arg_create(&h->dim, &s.arg, s.arg_mem.alloc(d_ocp_qp_ipm_arg_memsize(&h->dim)));
            d_ocp_qp_ipm_arg_set_default(static_cast<hpipm_mode>(h->settings.mode), &s.arg);
            int iter_max = h->settings.iter_max;
            double tol_stat = h->settings.tol_stat, tol_eq = h->settings.tol_eq, tol_ineq = h->settings.tol_ineq, tol_comp = h->settings.tol_comp;
            d_ocp_qp_ipm_arg_set((char *)"iter_max", &iter_max, &s.arg);
            d_ocp_qp_ipm_arg_set((char *)"tol_stat", &tol_stat, &s.arg);
            d_ocp_qp_ipm_arg_set((char *)"tol_eq", &tol_eq, &s.arg);
            d_ocp_qp_ipm_arg_set((char *)"tol_ineq", &tol_ineq, &s.arg);
            d_ocp_qp_ipm_arg_set((char *)"tol_comp", &tol_comp, &s.arg);
            d_ocp_qp_ipm_ws_create(&h->dim, &s.arg, &s.ws, s.ws_mem.alloc(d_ocp_qp_ipm_ws_memsize(&h->dim, &s.arg)));
            // stage pointer arrays; entries that never change are filled here
            const std::size_t n1 = static_cast<std::size_t>(N + 1);
            for (auto *v : {&s.A, &s.Bm, &s.b, &s.Q, &s.S, &s.R, &s.q, &s.r, &s.lbx, &s.ubx, &s.lbu, &s.ubu, &s.C, &s.D, &s.lg, &s.ug}) v->assign(n1, h->zero_vec.data());
            s.idxbx.assign(n1, h->idxbx_k.empty() ? h->idxbx0.data() : h->idxbx_k.data());
            s.idxbx[0] = h->idxbx0.data();
            s.idxbu.assign(n1, h->idxbu_all.data());
            for (std::size_t k = 0; k < n1; ++k) {
                s.S[k] = h->zero_S.data();
                s.C[k] = h->zero_C.data();
            }
        }
        h->setup_done = true;
        return 0;
    } catch (const std::exception &e) {
        set_error(e.what());
        return -1;
    }
}

int hpipm_ocp_solve(void *handle, const HpipmBatchedProblem *p, double *x, int *status, int *iter) {
    try {
        if (!handle || !p || !x || !status || !iter) throw std::invalid_argument("null argument");
        auto *h = static_cast<Handle *>(handle);
        if (!h->setup_done) throw std::logic_error("call setup() first");
        validate(*p);
        if (p->B <= 0 || p->N != h->N || p->nx != h->nx || p->nu != h->nu || p->ng != h->ng) throw std::invalid_argument("problem dimensions differ from the ones given to setup()");
        const int N = h->N, nx = h->nx, nu = h->nu, ng = h->ng, blk = nx + nu;
        const std::size_t n_sol = static_cast<std::size_t>(N) * blk + nx;

        if (h->settings.dynamic_schedule) omp_set_schedule(omp_sched_dynamic, std::max(1, h->settings.dynamic_chunk));
        else omp_set_schedule(omp_sched_static, 0);
        AffinityGuard guard(!h->cpus.empty());
        std::string error;
#pragma omp parallel num_threads(h->num_threads)
        {
            const int t = omp_get_thread_num();
            try {
                if (!h->cpus.empty()) pin_this_thread(h->cpus[static_cast<std::size_t>(t)]);
                ThreadSolver &s = h->solvers[static_cast<std::size_t>(t)];
                bool reset_after_failure = false;
                // block of problem i of a field with ``per`` doubles per problem and stage ``stride`` doubles per stage
                auto at = [&](const double *base, int batched, std::size_t per_problem, std::size_t per_stage, int i, int k) -> double * {
                    return const_cast<double *>(base + (batched ? static_cast<std::size_t>(i) * per_problem : 0) + static_cast<std::size_t>(k) * per_stage);
                };
#pragma omp for schedule(runtime)
                for (int i = 0; i < p->B; ++i) {
                    for (int k = 0; k <= N; ++k) {
                        s.Q[k] = at(p->Q, p->Q_batched, (std::size_t)(N + 1) * nx * nx, (std::size_t)nx * nx, i, k);
                        s.q[k] = p->q ? at(p->q, p->q_batched, (std::size_t)(N + 1) * nx, nx, i, k) : h->zero_vec.data();
                    }
                    for (int k = 0; k < N; ++k) {
                        s.A[k] = at(p->A, p->A_batched, (std::size_t)N * nx * nx, (std::size_t)nx * nx, i, k);
                        s.Bm[k] = at(p->Bm, p->B_batched, (std::size_t)N * nx * nu, (std::size_t)nx * nu, i, k);
                        s.b[k] = p->b ? at(p->b, p->b_batched, (std::size_t)N * nx, nx, i, k) : h->zero_vec.data();
                        s.R[k] = at(p->R, p->R_batched, (std::size_t)N * nu * nu, (std::size_t)nu * nu, i, k);
                        s.S[k] = p->S ? at(p->S, p->S_batched, (std::size_t)N * nu * nx, (std::size_t)nu * nx, i, k) : h->zero_S.data();
                        s.r[k] = p->r ? at(p->r, p->r_batched, (std::size_t)N * nu, nu, i, k) : h->zero_vec.data();
                        s.lbu[k] = at(p->lbu, p->lbu_batched, (std::size_t)N * nu, nu, i, k);
                        s.ubu[k] = at(p->ubu, p->ubu_batched, (std::size_t)N * nu, nu, i, k);
                        if (ng > 0) {
                            s.D[k] = at(p->D, p->D_batched, (std::size_t)N * ng * nu, (std::size_t)ng * nu, i, k);
                            s.C[k] = p->C ? at(p->C, p->C_batched, (std::size_t)(N + 1) * ng * nx, (std::size_t)ng * nx, i, k) : h->zero_C.data();
                            s.lg[k] = at(p->lg, p->lg_batched, (std::size_t)(N + 1) * ng, ng, i, k);
                            s.ug[k] = at(p->ug, p->ug_batched, (std::size_t)(N + 1) * ng, ng, i, k);
                        }
                    }
                    if (p->C && ng > 0) {
                        for (int k = 0; k <= N; ++k) s.C[k] = at(p->C, p->C_batched, (std::size_t)(N + 1) * ng * nx, (std::size_t)ng * nx, i, k);
                        s.lg[N] = at(p->lg, p->lg_batched, (std::size_t)(N + 1) * ng, ng, i, N);
                        s.ug[N] = at(p->ug, p->ug_batched, (std::size_t)(N + 1) * ng, ng, i, N);
                    }
                    s.lbx[0] = s.ubx[0] = const_cast<double *>(p->x0 + static_cast<std::size_t>(i) * nx);
                    if (h->nbx > 0) {
                        if (!p->lbx || !p->ubx) throw std::invalid_argument("lbx and ubx are required when state bounds are set");
                        for (int k = 1; k <= N; ++k) {
                            s.lbx[k] = at(p->lbx, p->lbx_batched, (std::size_t)N * h->nbx, h->nbx, i, k - 1);
                            s.ubx[k] = at(p->ubx, p->ubx_batched, (std::size_t)N * h->nbx, h->nbx, i, k - 1);
                        }
                    }
                    d_ocp_qp_set_all_rowmaj(s.A.data(), s.Bm.data(), s.b.data(), s.Q.data(), s.S.data(), s.R.data(), s.q.data(), s.r.data(),
                                            s.idxbx.data(), s.lbx.data(), s.ubx.data(), s.idxbu.data(), s.lbu.data(), s.ubu.data(),
                                            s.C.data(), s.D.data(), s.lg.data(), s.ug.data(), nullptr, nullptr, nullptr, nullptr, nullptr,
                                            nullptr, nullptr, nullptr, &s.qp);
                    for (int k = 0; k < N; ++k) {                                              // masks: 0 drops one side of a bound (constant over the batch)
                        if (p->lbu_mask) d_ocp_qp_set_lbu_mask(k, const_cast<double *>(p->lbu_mask) + static_cast<std::size_t>(k) * nu, &s.qp);
                        if (p->ubu_mask) d_ocp_qp_set_ubu_mask(k, const_cast<double *>(p->ubu_mask) + static_cast<std::size_t>(k) * nu, &s.qp);
                    }
                    if (ng > 0) {
                        const int kg = p->C ? N : N - 1;
                        for (int k = 0; k <= kg; ++k) {
                            if (p->lg_mask) d_ocp_qp_set_lg_mask(k, const_cast<double *>(p->lg_mask) + static_cast<std::size_t>(k) * ng, &s.qp);
                            if (p->ug_mask) d_ocp_qp_set_ug_mask(k, const_cast<double *>(p->ug_mask) + static_cast<std::size_t>(k) * ng, &s.qp);
                        }
                    }
                    d_ocp_qp_ipm_solve(&s.qp, &s.sol, &s.arg, &s.ws);
                    d_ocp_qp_ipm_get_status(&s.ws, &status[i]);
                    d_ocp_qp_ipm_get_iter(&s.ws, &iter[i]);
                    if (status[i] != HPIPM_BATCHED_SUCCESS) reset_after_failure = true;
                    double *xi = x + static_cast<std::size_t>(i) * n_sol;
                    for (int k = 0; k < N; ++k) {
                        d_ocp_qp_sol_get_x(k, &s.sol, xi + static_cast<std::size_t>(k) * blk);
                        d_ocp_qp_sol_get_u(k, &s.sol, xi + static_cast<std::size_t>(k) * blk + nx);
                    }
                    d_ocp_qp_sol_get_x(N, &s.sol, xi + static_cast<std::size_t>(N) * blk);
                    if (reset_after_failure) {
                        // a failed solve (e.g. NaN) can leave non-finite values in the solution and workspace that the next cold
                        // start does not overwrite; re-create both in their memory (no allocation) so that the solves stay independent
                        d_ocp_qp_sol_create(&h->dim, &s.sol, s.sol_mem.clear());
                        d_ocp_qp_ipm_ws_create(&h->dim, &s.arg, &s.ws, s.ws_mem.clear());
                        reset_after_failure = false;
                    }
                }
            } catch (const std::exception &e) {
#pragma omp critical(hpipm_batched_error)
                if (error.empty()) error = e.what();
            }
        }
        if (!error.empty()) throw std::runtime_error(error);
        return 0;
    } catch (const std::exception &e) {
        set_error(e.what());
        return -1;
    }
}

void hpipm_ocp_destroy(void *handle) { delete static_cast<Handle *>(handle); }

const char *hpipm_batched_last_error(void) { return g_last_error.c_str(); }
const char *hpipm_batched_version(void) { return "hpipm_batched 0.1"; }
int hpipm_batched_max_threads(void) { return omp_get_max_threads(); }

}  // extern "C"
