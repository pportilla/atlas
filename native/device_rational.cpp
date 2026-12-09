// Layer L3 of native/DEVICE.md: certified multimodular linear algebra over Q.
#include "device_rational.hpp"

#include "device_matrix.hpp"
#include "device_runtime.hpp"

#include <flint/fmpq_mat.h>
#include <flint/nmod_mat.h>
#include <flint/ulong_extras.h>

#include <algorithm>
#include <chrono>
#include <sstream>
#include <stdexcept>

namespace atlas::rational {
namespace {

// Primes are taken downwards from 2^31, the largest narrow device form.
constexpr int kBatch = 16;
constexpr int kRounds = 256;

class Primes {
    ulong next_ = ulong(1) << 31;
public:
    ulong operator()() {
        do next_ -= next_ == (ulong(1) << 31) ? 1 : 2;
        while (!n_is_prime(next_));
        return next_;
    }
};

struct Residues {
    std::vector<nmod_mat_struct> mats;
    Residues(const fmpz_mat_t A, Primes& primes, int count) : mats(static_cast<size_t>(count)) {
        for (auto& m : mats) {
            nmod_mat_init(&m, fmpz_mat_nrows(A), fmpz_mat_ncols(A), primes());
            fmpz_mat_get_nmod_mat(&m, A);
        }
    }
    ~Residues() {
        for (auto& m : mats) nmod_mat_clear(&m);
    }
    std::vector<nmod_mat_struct*> pointers() {
        std::vector<nmod_mat_struct*> out;
        for (auto& m : mats) out.push_back(&m);
        return out;
    }
};

// d A == A[:, pivots] N, the certificate of the echelon form N / d.
bool certified(const fmpz_mat_t A, const std::vector<slong>& pivots, const fmpz_mat_t N, const fmpz_t d) {
    const slong m = fmpz_mat_nrows(A), n = fmpz_mat_ncols(A), r = static_cast<slong>(pivots.size());
    fmpz_mat_t L, P, scaled;
    fmpz_mat_init(L, m, r);
    fmpz_mat_init(P, m, n);
    fmpz_mat_init(scaled, m, n);
    for (slong i = 0; i < m; ++i)
        for (slong k = 0; k < r; ++k) fmpz_set(fmpz_mat_entry(L, i, k), fmpz_mat_entry(A, i, pivots[k]));
    if (r) fmpz_mat_mul(P, L, N);
    fmpz_mat_scalar_mul_fmpz(scaled, A, d);
    const bool equal = fmpz_mat_equal(P, scaled);
    fmpz_mat_clear(L);
    fmpz_mat_clear(P);
    fmpz_mat_clear(scaled);
    return equal;
}

bool lexicographically_before(const std::vector<slong>& a, const std::vector<slong>& b) {
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end());
}

void report(const char* operation, const fmpz_mat_t A, int64_t primes, int64_t rounds,
            std::chrono::steady_clock::time_point start) {
    std::ostringstream text;
    text << "{\"algorithm\":\"multimodular\",\"rows\":" << fmpz_mat_nrows(A) << ",\"columns\":" << fmpz_mat_ncols(A)
         << ",\"primes\":" << primes << ",\"rounds\":" << rounds << ",\"elapsed_ns\":"
         << std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count()
         << "}";
    device::stage(operation, text.str());
}

}  // namespace

Echelon::Echelon(slong rows, slong cols) {
    fmpz_mat_init(numerators, rows, cols);
    fmpz_init_set_ui(den, 1);
}

Echelon::~Echelon() {
    fmpz_mat_clear(numerators);
    fmpz_clear(den);
}

bool offered(const fmpz_mat_t A) {
    const double m = static_cast<double>(fmpz_mat_nrows(A)), n = static_cast<double>(fmpz_mat_ncols(A));
    // At least one batch of primes, each an echelon form of A.
    return device::runtime() && m > 0 && n > 0 && device::worthwhile(m * n * std::min(m, n) * kBatch, 1 << 22);
}

bool multimodular_echelon(Echelon& out, const fmpz_mat_t A) {
    const slong n = fmpz_mat_ncols(A);
    if (!device::runtime()) return false;
    const auto start = std::chrono::steady_clock::now();
    Primes primes;
    slong best_rank = -1;
    std::vector<slong> best_pivots;
    fmpz_mat_t images;  // CRT images of the first best_rank rows
    fmpz_mat_init(images, 0, n);
    fmpz_t modulus;
    fmpz_init_set_ui(modulus, 1);
    int64_t used = 0;
    bool done = false;
    for (int round = 1; round <= kRounds && !done; ++round) {
        Residues batch(A, primes, kBatch);
        const auto echelons = modular::echelon_batch(batch.pointers());
        used += kBatch;
        for (size_t i = 0; i < echelons.size(); ++i) {
            const auto& e = echelons[i];
            nmod_mat_t top;
            nmod_mat_window_init(top, &batch.mats[i], 0, 0, e.rank, n);
            // Unlucky primes lose rank or move pivots to the right.
            if (e.rank > best_rank || (e.rank == best_rank && lexicographically_before(e.pivots, best_pivots))) {
                best_rank = e.rank;
                best_pivots = e.pivots;
                fmpz_mat_clear(images);
                fmpz_mat_init(images, best_rank, n);
                fmpz_mat_set_nmod_mat_unsigned(images, top);
                fmpz_set_ui(modulus, batch.mats[i].mod.n);
            } else if (e.rank == best_rank && e.pivots == best_pivots) {
                fmpz_mat_CRT_ui(images, images, modulus, top, 0);
                fmpz_mul_ui(modulus, modulus, batch.mats[i].mod.n);
            }
            nmod_mat_window_clear(top);
        }
        fmpq_mat_t E;
        fmpq_mat_init(E, best_rank, n);
        if (fmpq_mat_set_fmpz_mat_mod_fmpz(E, images, modulus)) {
            fmpz_mat_t N;
            fmpz_t d;
            fmpz_mat_init(N, best_rank, n);
            fmpz_init(d);
            fmpq_mat_get_fmpz_mat_matwise(N, d, E);
            if (certified(A, best_pivots, N, d)) {
                fmpz_mat_clear(out.numerators);
                fmpz_mat_init_set(out.numerators, N);
                fmpz_set(out.den, d);
                out.rank = best_rank;
                out.pivots = best_pivots;
                done = true;
                report("rational_echelon", A, used, round, start);
            }
            fmpz_mat_clear(N);
            fmpz_clear(d);
        }
        fmpq_mat_clear(E);
    }
    fmpz_mat_clear(images);
    fmpz_clear(modulus);
    return done;
}

slong rref(fmpz_mat_t R, fmpz_t den, const fmpz_mat_t A) {
    if (offered(A)) {
        Echelon e(0, fmpz_mat_ncols(A));
        if (multimodular_echelon(e, A)) {
            fmpz_mat_zero(R);
            for (slong i = 0; i < e.rank; ++i)
                for (slong j = 0; j < fmpz_mat_ncols(A); ++j)
                    fmpz_set(fmpz_mat_entry(R, i, j), fmpz_mat_entry(e.numerators, i, j));
            fmpz_set(den, e.den);
            return e.rank;
        }
    }
    return fmpz_mat_rref(R, den, A);
}

slong nullspace(fmpz_mat_t kernel, const fmpz_mat_t A) {
    const slong n = A->c;
    if (kernel->r != n || kernel->c != n)
        throw std::invalid_argument("A nullspace needs a square output with the input column count.");
    Echelon reduced(A->r,n);
    const auto rank = rref(reduced.numerators,reduced.den,A);
    fmpz_mat_zero(kernel);
    if (!rank) {
        fmpz_mat_one(kernel);
        return n;
    }
    // Each free coordinate is set to the common denominator in turn.
    // The corresponding pivot coordinates are the negated RREF column.
    std::vector<slong> pivots;
    slong count = 0;
    for (slong j = 0; j < n; ++j) {
        const slong i = pivots.size();
        if (i < rank && !fmpz_is_zero(fmpz_mat_entry(reduced.numerators,i,j))) {
            pivots.push_back(j);
            continue;
        }
        fmpz_set(fmpz_mat_entry(kernel,j,count),reduced.den);
        for (slong k = 0; k < i; ++k)
            fmpz_neg(fmpz_mat_entry(kernel,pivots[k],count),fmpz_mat_entry(reduced.numerators,k,j));
        ++count;
    }
    return count;
}

slong rank(const fmpz_mat_t A) {
    if (offered(A)) {
        Echelon e(0, fmpz_mat_ncols(A));
        if (multimodular_echelon(e, A)) return e.rank;
    }
    return fmpz_mat_rank(A);
}

void det(fmpz_t d, const fmpz_mat_t A) {
    const slong n = fmpz_mat_nrows(A);
    if (n != fmpz_mat_ncols(A)) throw std::invalid_argument("Determinants need square matrices.");
    if (!offered(A)) {
        fmpz_mat_det(d, A);
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    // det(A) is the symmetric residue modulo any M > 2 |det(A)|.
    fmpz_t bound, modulus, value;
    fmpz_init(bound);
    fmpz_init_set_ui(modulus, 1);
    fmpz_init(value);
    fmpz_mat_det_bound(bound, A);
    fmpz_mul_ui(bound, bound, 2);
    Primes primes;
    int64_t used = 0, rounds = 0;
    while (fmpz_cmp(modulus, bound) <= 0) {
        Residues batch(A, primes, kBatch);
        std::vector<const nmod_mat_struct*> views;
        for (auto& matrix : batch.mats) views.push_back(&matrix);
        const auto residues = modular::dets(views);
        ++rounds;
        for (size_t i = 0; i < residues.size() && fmpz_cmp(modulus, bound) <= 0; ++i) {
            const ulong p = batch.mats[i].mod.n;
            if (fmpz_is_one(modulus)) {
                // The symmetric residue modulo the first prime.
                fmpz_set_ui(value, residues[i]);
                if (residues[i] > p / 2) fmpz_sub_ui(value, value, p);
            } else {
                fmpz_CRT_ui(value, value, modulus, residues[i], p, 1);
            }
            fmpz_mul_ui(modulus, modulus, p);
            ++used;
        }
    }
    fmpz_set(d, value);
    report("rational_determinant", A, used, rounds, start);
    fmpz_clear(bound);
    fmpz_clear(modulus);
    fmpz_clear(value);
}

}  // namespace atlas::rational
