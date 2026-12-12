// Batched PIQP with OpenMP. See include/piqp_batched.h for the interface.
//
// One persistent piqp::DenseSolver / piqp::SparseSolver per OpenMP thread. The
// solvers are built once in setup() (on problem 0); every solve() is one
// parallel loop over the problems of the batch in which a thread update()s its
// solver with the values of problem i, solve()s it and writes the solution.
// Eigen is single threaded, and the preallocated per-thread buffers keep the
// loop free of allocations in the data conversion. The scalar type (double or
// float) is a template parameter chosen by PiqpBatchedSettings.dtype.

#include "piqp_batched.h"

#include <piqp/piqp.hpp>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <omp.h>
#include <sched.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <class T> using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
template <class T> using RowMat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
template <class T> using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
template <class T> using SpMat = Eigen::SparseMatrix<T, Eigen::ColMajor, int>;

thread_local std::string g_last_error;

void set_error(const std::string &msg) { g_last_error = msg; }

// Restores the affinity of the calling thread when it goes out of scope. The
// calling (Python) thread is thread 0 of every parallel region, so it must be
// pinned during the region and given back its own mask afterwards.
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
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        throw std::runtime_error("sched_setaffinity failed for core " + std::to_string(cpu));
    }
}

template <class T>
void apply_settings(piqp::Settings<T> &s, const PiqpBatchedSettings &in) {
    s.verbose = false;
    s.eps_abs = static_cast<T>(in.eps_abs);
    s.eps_rel = static_cast<T>(in.eps_rel);
    s.eps_duality_gap_abs = static_cast<T>(in.eps_duality_gap_abs);
    s.eps_duality_gap_rel = static_cast<T>(in.eps_duality_gap_rel);
    s.max_iter = in.max_iter;
}

// State shared by the dense and sparse batched solvers.
struct Common {
    PiqpBatchedSettings settings{};
    int num_threads = 1;
    std::vector<int> cpus;
    bool setup_done = false;
    int n = 0, p = 0, m = 0;

    Common(const PiqpBatchedSettings &s, int threads, const int *core_ids)
        : settings(s), num_threads(threads) {
        if (core_ids) cpus.assign(core_ids, core_ids + threads);
    }

    // Run body(thread, problem) for every problem in a parallel loop.
    template <class Body>
    void parallel_for(int B, Body &&body) const {
        if (settings.dynamic_schedule) {
            omp_set_schedule(omp_sched_dynamic, std::max(1, settings.dynamic_chunk));
        } else {
            omp_set_schedule(omp_sched_static, 0);
        }
        AffinityGuard guard(!cpus.empty());
#pragma omp parallel num_threads(num_threads)
        {
            const int t = omp_get_thread_num();
            if (!cpus.empty()) pin_this_thread(cpus[static_cast<std::size_t>(t)]);
#pragma omp for schedule(runtime)
            for (int i = 0; i < B; ++i) body(t, i);
        }
    }

    // Run body(thread) once on every thread (used to build the solvers).
    template <class Body>
    void on_each_thread(Body &&body) const {
        AffinityGuard guard(!cpus.empty());
#pragma omp parallel num_threads(num_threads)
        {
            body(omp_get_thread_num());
        }
    }

    void check_dims(int B, int n_, int p_, int m_) const {
        if (B <= 0 || n_ <= 0 || p_ < 0 || m_ < 0) throw std::invalid_argument("invalid batch dimensions");
        if (setup_done && (n_ != n || p_ != p || m_ != m)) {
            throw std::invalid_argument("problem dimensions differ from the ones given to setup()");
        }
    }
};

// Collects the first error raised on any thread of a parallel region.
struct ErrorBox {
    std::vector<std::string> per_thread;
    explicit ErrorBox(int threads) : per_thread(static_cast<std::size_t>(threads)) {}
    void record(int t, const std::string &msg) {
        auto &slot = per_thread[static_cast<std::size_t>(t)];
        if (slot.empty()) slot = msg;
    }
    bool any(std::string &out) const {
        for (const auto &s : per_thread) {
            if (!s.empty()) { out = s; return true; }
        }
        return false;
    }
};

void validate(const PiqpDenseBatch &d) {
    if (!d.P || !d.c) throw std::invalid_argument("P and c are required");
    if (d.p > 0 && (!d.A || !d.b)) throw std::invalid_argument("A and b are required when p > 0");
    if (d.m > 0 && (!d.G || (!d.h_l && !d.h_u))) throw std::invalid_argument("G and h_l or h_u are required when m > 0");
}

void validate(const PiqpSparseBatch &d) {
    if (!d.P_indptr || !d.P_indices || !d.P_values || !d.c) throw std::invalid_argument("P and c are required");
    if (d.p > 0 && (!d.A_indptr || !d.A_indices || !d.A_values || !d.b)) throw std::invalid_argument("A and b are required when p > 0");
    if (d.m > 0 && (!d.G_indptr || !d.G_indices || !d.G_values || (!d.h_l && !d.h_u))) throw std::invalid_argument("G and h_l or h_u are required when m > 0");
}

// A CSC matrix built once from a shared CSR pattern; fill() gathers the CSC
// values of one problem from its CSR values.
template <class T>
struct Csc {
    int rows = 0, cols = 0, nnz = 0;
    std::vector<int> outer, inner, perm;
    std::vector<T> val;

    void build(const int *indptr, const int *indices, int r, int c, int nz) {
        rows = r; cols = c; nnz = nz;
        outer.assign(static_cast<std::size_t>(c) + 1, 0);
        inner.resize(static_cast<std::size_t>(nz));
        perm.resize(static_cast<std::size_t>(nz));
        val.assign(static_cast<std::size_t>(nz), T(0));
        for (int k = 0; k < nz; ++k) {
            const int col = indices[k];
            if (col < 0 || col >= c) throw std::invalid_argument("CSR column index out of range");
            outer[static_cast<std::size_t>(col) + 1]++;
        }
        for (int j = 0; j < c; ++j) outer[static_cast<std::size_t>(j) + 1] += outer[static_cast<std::size_t>(j)];
        std::vector<int> next(outer.begin(), outer.end() - 1);
        for (int row = 0; row < r; ++row) {
            for (int k = indptr[row]; k < indptr[row + 1]; ++k) {
                const int dst = next[static_cast<std::size_t>(indices[k])]++;
                inner[static_cast<std::size_t>(dst)] = row;  // rows ascend within a column
                perm[static_cast<std::size_t>(dst)] = k;
            }
        }
    }

    void fill(const T *csr_values) {
        for (int k = 0; k < nnz; ++k) val[static_cast<std::size_t>(k)] = csr_values[perm[static_cast<std::size_t>(k)]];
    }

    Eigen::Map<const SpMat<T>> map() const {
        return Eigen::Map<const SpMat<T>>(rows, cols, nnz, outer.data(), inner.data(), val.data());
    }
};

// ------------------------------------------------------------ interfaces ---

struct DenseIface {
    virtual ~DenseIface() = default;
    virtual int setup(const PiqpDenseBatch &d) = 0;
    virtual int solve(const PiqpDenseBatch &d, void *x, int *status, int *iter) = 0;
};

struct SparseIface {
    virtual ~SparseIface() = default;
    virtual int setup(const PiqpSparseBatch &d) = 0;
    virtual int solve(const PiqpSparseBatch &d, void *x, int *status, int *iter) = 0;
};

// The two backends differ in how a problem is read into the worker buffers and
// handed to PIQP; everything else is shared. CRTP-free: each class provides
// make_worker(d) and with_problem(worker, d, i, fn).
template <class Self, class Data>
int setup_common(Self &self, const Data &d) {
    try {
        validate(d);
        self.check_dims(d.B, d.n, d.p, d.m);
        self.n = d.n; self.p = d.p; self.m = d.m;
        self.workers.clear();
        self.workers.resize(static_cast<std::size_t>(self.num_threads));
        ErrorBox errors(self.num_threads);
        self.on_each_thread([&](int t) {
            try {
                if (!self.cpus.empty()) pin_this_thread(self.cpus[static_cast<std::size_t>(t)]);
                auto w = self.make_worker(d);
                apply_settings(w->solver.settings(), self.settings);
                self.with_problem(*w, d, 0, [&](auto &solver, auto &P, auto &c, auto &A, auto &b, auto &G,
                                                auto &h_l, auto &h_u, auto &x_l, auto &x_u) {
                    solver.setup(*P, *c, A, b, G, h_l, h_u, x_l, x_u);
                });
                self.workers[static_cast<std::size_t>(t)] = std::move(w);
            } catch (const std::exception &e) {
                errors.record(t, e.what());
            }
        });
        std::string msg;
        if (errors.any(msg)) throw std::runtime_error(msg);
        self.setup_done = true;
        return 0;
    } catch (const std::exception &e) {
        set_error(e.what());
        return -1;
    }
}

template <class Self, class Data, class T>
int solve_common(Self &self, const Data &d, T *x, int *status, int *iter) {
    try {
        if (!self.setup_done) throw std::logic_error("setup() has not been called");
        validate(d);
        self.check_dims(d.B, d.n, d.p, d.m);
        if (!x || !status || !iter) throw std::invalid_argument("output arrays are required");
        ErrorBox errors(self.num_threads);
        const std::size_t n = static_cast<std::size_t>(d.n);
        self.parallel_for(d.B, [&](int t, int i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            try {
                auto &w = self.workers[static_cast<std::size_t>(t)];
                if (!w) throw std::logic_error("worker " + std::to_string(t) + " was not set up");
                self.with_problem(*w, d, i, [&](auto &solver, auto &P, auto &c, auto &A, auto &b, auto &G,
                                                auto &h_l, auto &h_u, auto &x_l, auto &x_u) {
                    solver.update(P, c, A, b, G, h_l, h_u, x_l, x_u);
                    const piqp::Status st = solver.solve();
                    const auto &r = solver.result();
                    Eigen::Map<Vec<T>>(x + idx * n, d.n) = r.x;
                    status[i] = static_cast<int>(st);
                    iter[i] = static_cast<int>(r.info.iter);
                });
            } catch (const std::exception &e) {
                errors.record(t, e.what());
                status[i] = PIQP_BATCHED_UNSOLVED;
                iter[i] = 0;
            }
        });
        std::string msg;
        if (errors.any(msg)) throw std::runtime_error(msg);
        return 0;
    } catch (const std::exception &e) {
        set_error(e.what());
        return -1;
    }
}

// ------------------------------------------------------------------ dense --

template <class T>
class DenseBatch : public DenseIface, public Common {
public:
    struct Worker {
        piqp::DenseSolver<T> solver;
        Mat<T> A, G;  // column-major copies of the row-major inputs, sized once
    };
    std::vector<std::unique_ptr<Worker>> workers;

    using Common::Common;

    int setup(const PiqpDenseBatch &d) override { return setup_common(*this, d); }
    int solve(const PiqpDenseBatch &d, void *x, int *status, int *iter) override {
        return solve_common(*this, d, static_cast<T *>(x), status, iter);
    }

    std::unique_ptr<Worker> make_worker(const PiqpDenseBatch &d) const {
        auto w = std::make_unique<Worker>();
        w->A.resize(d.p, d.n);
        w->G.resize(d.m, d.n);
        return w;
    }

    // Fill the worker buffers with problem i and run fn(solver, P, c, A, b, G, h_l, h_u, x_l, x_u).
    template <class Fn>
    void with_problem(Worker &w, const PiqpDenseBatch &d, int i, Fn &&fn) const {
        const std::size_t idx = static_cast<std::size_t>(i);
        const std::size_t n_ = static_cast<std::size_t>(d.n), p_ = static_cast<std::size_t>(d.p),
                          m_ = static_cast<std::size_t>(d.m);
        auto ptr = [](const void *q) { return static_cast<const T *>(q); };
        piqp::optional<piqp::CMatRef<T>> P, A, G;
        piqp::optional<piqp::CVecRef<T>> c, b, h_l, h_u, x_l, x_u;
        // P is symmetric, so reading the row-major buffer as column-major is exact.
        P.emplace(Eigen::Map<const Mat<T>>(ptr(d.P) + idx * n_ * n_, d.n, d.n));
        c.emplace(Eigen::Map<const Vec<T>>(ptr(d.c) + idx * n_, d.n));
        if (d.p > 0) {
            w.A = Eigen::Map<const RowMat<T>>(ptr(d.A) + idx * p_ * n_, d.p, d.n);
            A.emplace(w.A);
            b.emplace(Eigen::Map<const Vec<T>>(ptr(d.b) + idx * p_, d.p));
        }
        if (d.m > 0) {
            w.G = Eigen::Map<const RowMat<T>>(ptr(d.G) + idx * m_ * n_, d.m, d.n);
            G.emplace(w.G);
            if (d.h_l) h_l.emplace(Eigen::Map<const Vec<T>>(ptr(d.h_l) + idx * m_, d.m));
            if (d.h_u) h_u.emplace(Eigen::Map<const Vec<T>>(ptr(d.h_u) + idx * m_, d.m));
        }
        if (d.x_l) x_l.emplace(Eigen::Map<const Vec<T>>(ptr(d.x_l) + idx * n_, d.n));
        if (d.x_u) x_u.emplace(Eigen::Map<const Vec<T>>(ptr(d.x_u) + idx * n_, d.n));
        fn(w.solver, P, c, A, b, G, h_l, h_u, x_l, x_u);
    }
};

// ----------------------------------------------------------------- sparse --

template <class T>
class SparseBatch : public SparseIface, public Common {
public:
    struct Worker {
        piqp::SparseSolver<T, int> solver;
        Csc<T> P, A, G;
    };
    std::vector<std::unique_ptr<Worker>> workers;

    using Common::Common;

    int setup(const PiqpSparseBatch &d) override { return setup_common(*this, d); }
    int solve(const PiqpSparseBatch &d, void *x, int *status, int *iter) override {
        return solve_common(*this, d, static_cast<T *>(x), status, iter);
    }

    std::unique_ptr<Worker> make_worker(const PiqpSparseBatch &d) const {
        auto w = std::make_unique<Worker>();
        w->P.build(d.P_indptr, d.P_indices, d.n, d.n, d.P_nnz);
        if (d.p > 0) w->A.build(d.A_indptr, d.A_indices, d.p, d.n, d.A_nnz);
        if (d.m > 0) w->G.build(d.G_indptr, d.G_indices, d.m, d.n, d.G_nnz);
        return w;
    }

    template <class Fn>
    void with_problem(Worker &w, const PiqpSparseBatch &d, int i, Fn &&fn) const {
        const std::size_t idx = static_cast<std::size_t>(i);
        const std::size_t n_ = static_cast<std::size_t>(d.n), p_ = static_cast<std::size_t>(d.p),
                          m_ = static_cast<std::size_t>(d.m);
        auto ptr = [](const void *q) { return static_cast<const T *>(q); };
        piqp::optional<piqp::CSparseMatRef<T, int>> P, A, G;
        piqp::optional<piqp::CVecRef<T>> c, b, h_l, h_u, x_l, x_u;
        w.P.fill(ptr(d.P_values) + idx * static_cast<std::size_t>(d.P_nnz));
        P.emplace(w.P.map());
        c.emplace(Eigen::Map<const Vec<T>>(ptr(d.c) + idx * n_, d.n));
        if (d.p > 0) {
            w.A.fill(ptr(d.A_values) + idx * static_cast<std::size_t>(d.A_nnz));
            A.emplace(w.A.map());
            b.emplace(Eigen::Map<const Vec<T>>(ptr(d.b) + idx * p_, d.p));
        }
        if (d.m > 0) {
            w.G.fill(ptr(d.G_values) + idx * static_cast<std::size_t>(d.G_nnz));
            G.emplace(w.G.map());
            if (d.h_l) h_l.emplace(Eigen::Map<const Vec<T>>(ptr(d.h_l) + idx * m_, d.m));
            if (d.h_u) h_u.emplace(Eigen::Map<const Vec<T>>(ptr(d.h_u) + idx * m_, d.m));
        }
        if (d.x_l) x_l.emplace(Eigen::Map<const Vec<T>>(ptr(d.x_l) + idx * n_, d.n));
        if (d.x_u) x_u.emplace(Eigen::Map<const Vec<T>>(ptr(d.x_u) + idx * n_, d.n));
        fn(w.solver, P, c, A, b, G, h_l, h_u, x_l, x_u);
    }
};

template <class Iface, class Double, class Float>
Iface *create_impl(const PiqpBatchedSettings *settings, int num_threads, const int *cpus) {
    try {
        if (!settings) throw std::invalid_argument("settings are required");
        if (num_threads < 1) throw std::invalid_argument("num_threads must be >= 1");
        if (settings->dtype != 0 && settings->dtype != 1) throw std::invalid_argument("dtype must be 0 (double) or 1 (float)");
        Eigen::setNbThreads(1);
        if (settings->dtype == 1) return new Float(*settings, num_threads, cpus);
        return new Double(*settings, num_threads, cpus);
    } catch (const std::exception &e) {
        set_error(e.what());
        return nullptr;
    }
}

}  // namespace

// ------------------------------------------------------------------- C API --

extern "C" {

const char *piqp_batched_last_error(void) { return g_last_error.c_str(); }

const char *piqp_batched_version(void) { return "piqp_batched 2 (PIQP via Eigen, OpenMP, double and float)"; }

int piqp_batched_max_threads(void) { return omp_get_max_threads(); }

void *piqp_dense_create(const PiqpBatchedSettings *settings, int num_threads, const int *cpus) {
    return create_impl<DenseIface, DenseBatch<double>, DenseBatch<float>>(settings, num_threads, cpus);
}

int piqp_dense_setup(void *handle, const PiqpDenseBatch *batch) {
    if (!handle || !batch) { set_error("null handle or batch"); return -1; }
    return static_cast<DenseIface *>(handle)->setup(*batch);
}

int piqp_dense_solve(void *handle, const PiqpDenseBatch *batch, void *x, int *status, int *iter) {
    if (!handle || !batch) { set_error("null handle or batch"); return -1; }
    return static_cast<DenseIface *>(handle)->solve(*batch, x, status, iter);
}

void piqp_dense_destroy(void *handle) { delete static_cast<DenseIface *>(handle); }

void *piqp_sparse_create(const PiqpBatchedSettings *settings, int num_threads, const int *cpus) {
    return create_impl<SparseIface, SparseBatch<double>, SparseBatch<float>>(settings, num_threads, cpus);
}

int piqp_sparse_setup(void *handle, const PiqpSparseBatch *batch) {
    if (!handle || !batch) { set_error("null handle or batch"); return -1; }
    return static_cast<SparseIface *>(handle)->setup(*batch);
}

int piqp_sparse_solve(void *handle, const PiqpSparseBatch *batch, void *x, int *status, int *iter) {
    if (!handle || !batch) { set_error("null handle or batch"); return -1; }
    return static_cast<SparseIface *>(handle)->solve(*batch, x, status, iter);
}

void piqp_sparse_destroy(void *handle) { delete static_cast<SparseIface *>(handle); }

}  // extern "C"
