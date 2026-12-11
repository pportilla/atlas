// I : u^infinity for a zero-dimensional ideal I of Q[x_1..x_n], from the
// Fitting decomposition of multiplication by u on A = Q[x]/I. The method and
// its certificate are in native/ideal-algorithms.md, "Saturation of
// zero-dimensional ideals". In short:
//
// 1. The reduced grevlex basis G of I gives the standard monomials B of A
//    and, for every prime p that divides no head of G, the multiplication
//    matrices of A modulo p (FGLM's border recursion; no division).
// 2. Modulo p, K = ker M_u^N with N the index at which the ranks of the
//    powers of M_u stop decreasing, and W = im M_u^N. K is the u-torsion
//    (I : u^infinity)/I and W is (I + (u^N))/I. Their echelon forms in the
//    monomial order give the reduced bases of S = I : u^infinity and of
//    T = I + (u^N) modulo p.
// 3. Both bases are lifted to Q by Chinese remaindering and rational
//    reconstruction, checked against a further prime.
// 4. Exact certificate: T' (the lift for T) is a Groebner basis containing I
//    and u^N, so dim R/T' <= dim A_nil; F (the lift for S) is a Groebner
//    basis containing I in which u is a unit (a nonsingular multiplication
//    matrix modulo one prime), so (F) contains S; and
//    dim R/(F) + dim R/T' = dim A. Then (F) = S.
//
// A unit u (M_u nonsingular modulo one prime) gives S = I directly.
#include "finite_saturation.hpp"
#include "quotient_staircase.hpp"

#include <flint/fmpq.h>
#include <flint/nmod.h>
#include <flint/nmod_mat.h>

#include "device_matrix.hpp"
#include <flint/nmod_vec.h>
#include <flint/ulong_extras.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <numeric>
#include <system_error>
#include <thread>
#include <unordered_map>

namespace atlas {
namespace {

using namespace finite_quotient;

// The reduced echelon form of a subspace of A in coordinates of decreasing
// monomials (column c is B[D-1-c]), and its pivot columns.
struct Echelon {
    std::unique_ptr<Matrix> rows;
    long rank = 0;
    std::vector<int> pivots;
};

void pivots_of(Echelon& e) {
    const slong cols = e.rows->a->c;
    e.pivots.clear();
    for (long i = 0; i < e.rank; ++i) {
        slong c = 0;
        while (c < cols && !nmod_mat_entry(e.rows->a, i, c)) ++c;
        e.pivots.push_back(static_cast<int>(c));
    }
}

// ker P.
Echelon kernel_echelon(const nmod_mat_t P) {
    const slong D = P->r;
    Matrix X(D, D, P->mod.n);
    const slong k = modular::nullspace(X.a, P);
    Echelon e;
    e.rows = std::make_unique<Matrix>(k, D, P->mod.n);
    for (slong i = 0; i < k; ++i)
        for (slong c = 0; c < D; ++c) nmod_mat_entry(e.rows->a, i, c) = nmod_mat_entry(X.a, D - 1 - c, i);
    e.rank = modular::rref(e.rows->a);
    pivots_of(e);
    return e;
}

// im P, spanned by the columns of P.
Echelon image_echelon(const nmod_mat_t P) {
    const slong D = P->r;
    Echelon e;
    e.rows = std::make_unique<Matrix>(D, D, P->mod.n);
    for (slong j = 0; j < D; ++j)
        for (slong c = 0; c < D; ++c) nmod_mat_entry(e.rows->a, j, c) = nmod_mat_entry(P, D - 1 - c, j);
    e.rank = modular::rref(e.rows->a);
    pivots_of(e);
    return e;
}

// The reduced basis of I + V for a subspace V of A closed under
// multiplication, given the pivots of its echelon form: the minimal
// generators of the leading ideal, largest first, and for each the standard
// monomials below it, which carry its normal form.
struct Shape {
    std::vector<int> pivots;  // echelon columns
    struct Generator {
        int poly = -1;   // the head of this basis element of I
        int row = -1;    // or the pivot of this echelon row
        Key head{};
        std::vector<int> support;  // indices in B, decreasing
        size_t offset = 0;         // of its values
    };
    std::vector<Generator> generators;
    size_t values = 0;
    long standard = 0;  // dim R/(I + V)

    bool build(const Ring& R, const Staircase& Q, const std::vector<const Poly*>& G, const std::vector<int>& columns) {
        const int D = Q.size();
        pivots = columns;
        generators.clear();
        std::vector<char> lead(D, 0);
        for (int c : columns) lead[D - 1 - c] = 1;
        // V is an ideal of A, so its heads are closed under multiplication in B.
        for (int b = 0; b < D; ++b)
            if (lead[b])
                for (const auto& target : Q.target)
                    if (target[b] >= 0 && !lead[target[b]]) return false;
        auto divided = [&](const Key& m, int except) {
            for (int c : columns) {
                const int b = D - 1 - c;
                if (b != except && R.divides(Q.B[b].data(), m.data())) return true;
            }
            return false;
        };
        for (size_t k = 0; k < G.size(); ++k) {
            const Key head = key_of(R, G[k]->m.data());
            if (!divided(head, -1)) generators.push_back({static_cast<int>(k), -1, head, {}, 0});
        }
        for (size_t i = 0; i < columns.size(); ++i) {
            const int b = D - 1 - columns[i];
            if (!divided(Q.B[b], b)) generators.push_back({-1, static_cast<int>(i), Q.B[b], {}, 0});
        }
        std::sort(generators.begin(), generators.end(), [&](const Generator& a, const Generator& b) {
            return R.compare(a.head.data(), b.head.data()) > 0;
        });
        values = 0;
        for (Generator& g : generators) {
            g.offset = values;
            for (int b = D - 1; b >= 0; --b)
                if (!lead[b] && R.compare(Q.B[b].data(), g.head.data()) < 0) g.support.push_back(b);
            values += g.support.size();
        }
        standard = D - static_cast<long>(columns.size());
        return true;
    }

    // The normal forms modulo I + V of the heads, on their supports.
    void normal_forms(const Image& image, const Staircase& Q, const Echelon& e, ulong* out) const {
        const int D = Q.size();
        const nmod_t mod = image.mod;
        std::vector<ulong> v(D);
        for (const Generator& g : generators) {
            if (g.poly >= 0) {
                const ulong* nf = image.border_form(Q.head_border[g.poly]);
                std::copy(nf, nf + D, v.begin());
            } else {
                std::fill(v.begin(), v.end(), 0);
                v[D - 1 - pivots[g.row]] = 1;
            }
            for (long i = 0; i < e.rank; ++i) {
                const ulong c = v[D - 1 - pivots[i]];
                if (!c) continue;
                const ulong negative = nmod_neg(c, mod);
                const ulong* row = nmod_mat_entry_ptr(e.rows->a, i, 0);
                for (int col = pivots[i]; col < D; ++col)
                    if (row[col]) v[D - 1 - col] = nmod_add(v[D - 1 - col], nmod_mul(negative, row[col], mod), mod);
            }
            ulong* at = out + g.offset;
            for (size_t s = 0; s < g.support.size(); ++s) at[s] = v[g.support[s]];
        }
    }

    // The basis elements head - (normal form), primitive over Z.
    std::vector<Poly> assemble(const Ring& R, const Staircase& Q, const std::vector<fmpq>& values) const {
        std::vector<Poly> out;
        Z common, factor;
        for (const Generator& g : generators) {
            fmpz_one(&common.v);
            for (size_t s = 0; s < g.support.size(); ++s)
                fmpz_lcm(&common.v, &common.v, fmpq_denref(&values[g.offset + s]));
            Poly f;
            f.m.insert(f.m.end(), g.head.data(), g.head.data() + R.stride);
            f.c.emplace_back();
            fmpz_set(&f.c.back().v, &common.v);
            for (size_t s = 0; s < g.support.size(); ++s) {
                const fmpq* q = &values[g.offset + s];
                if (fmpz_is_zero(fmpq_numref(q))) continue;
                fmpz_divexact(&factor.v, &common.v, fmpq_denref(q));
                f.m.insert(f.m.end(), Q.B[g.support[s]].data(), Q.B[g.support[s]].data() + R.stride);
                f.c.emplace_back();
                fmpz_mul(&f.c.back().v, &factor.v, fmpq_numref(q));
                fmpz_neg(&f.c.back().v, &f.c.back().v);
            }
            primitive(f, nullptr);
            out.push_back(std::move(f));
        }
        return out;
    }
};

// Images of a vector of rationals for several primes; Chinese remaindering
// and rational reconstruction, checked against the last prime.
class Lifter {
public:
    void clear() {
        primes_.clear();
        images_.clear();
    }
    size_t count() const { return primes_.size(); }
    void add(ulong p, std::vector<ulong>&& values) {
        primes_.push_back(p);
        images_.push_back(std::move(values));
    }
    // Rational values from every prime but the last, which they must match.
    // Within a segment the values share a denominator, which is tried first.
    // Segments are independent and shared among threads.
    bool reconstruct(const std::vector<size_t>& segments, std::vector<fmpq>& out, unsigned lanes) {
        if (primes_.size() < 2) return false;
        const size_t used = primes_.size() - 1, values = images_[0].size();
        fmpz_comb_t comb;
        fmpz_comb_init(comb, primes_.data(), static_cast<slong>(used));
        Z modulus, half;
        fmpz_one(&modulus.v);
        for (size_t j = 0; j < used; ++j) fmpz_mul_ui(&modulus.v, &modulus.v, primes_[j]);
        fmpz_fdiv_q_2exp(&half.v, &modulus.v, 1);
        const flint_bitcnt_t modulus_bits = fmpz_bits(&modulus.v);
        nmod_t witness;
        nmod_init(&witness, primes_.back());
        for (fmpq& q : out) fmpq_clear(&q);
        out.assign(values, fmpq{});
        for (fmpq& q : out) fmpq_init(&q);
        std::vector<size_t> starts = segments;
        if (starts.empty() || starts[0] != 0) starts.insert(starts.begin(), 0);
        starts.push_back(values);
        std::atomic<bool> ok{true};
        std::atomic<size_t> cursor{0};
        const size_t count = starts.size() - 1;
        auto worker = [&](size_t stop) {
            fmpz_comb_temp_t temp;
            fmpz_comb_temp_init(temp, comb);
            Z lifted, scaled, denominator;
            std::vector<ulong> residues(used);
            for (size_t k; ok.load(std::memory_order_relaxed) && (k = cursor.fetch_add(1)) < stop;) {
                fmpz_one(&denominator.v);
                for (size_t i = starts[k]; i < starts[k + 1]; ++i) {
                    for (size_t j = 0; j < used; ++j) residues[j] = images_[j][i];
                    fmpz_multi_CRT_ui(&lifted.v, residues.data(), comb, temp, 0);
                    // With the denominator d of the earlier values, d*a mod M is small.
                    fmpz_mul(&scaled.v, &lifted.v, &denominator.v);
                    fmpz_mod(&scaled.v, &scaled.v, &modulus.v);
                    if (fmpz_cmp(&scaled.v, &half.v) > 0) fmpz_sub(&scaled.v, &scaled.v, &modulus.v);
                    if (2 * (fmpz_bits(&scaled.v) + fmpz_bits(&denominator.v)) + 2 < modulus_bits) {
                        fmpq_set_fmpz_frac(&out[i], &scaled.v, &denominator.v);
                    } else if (fmpq_reconstruct_fmpz(&out[i], &lifted.v, &modulus.v)) {
                        fmpz_lcm(&denominator.v, &denominator.v, fmpq_denref(&out[i]));
                    } else {
                        ok = false;
                        break;
                    }
                    const ulong den = fmpz_fdiv_ui(fmpq_denref(&out[i]), witness.n);
                    const ulong num = fmpz_fdiv_ui(fmpq_numref(&out[i]), witness.n);
                    if (!den || nmod_mul(images_.back()[i], den, witness) != num) {
                        ok = false;
                        break;
                    }
                }
            }
            fmpz_comb_temp_clear(temp);
        };
        // A premature attempt fails on the first values: try them alone.
        worker(1);
        if (ok && count > 1) {
            cursor = 1;
            std::vector<std::thread> crew;
            const size_t workers = std::min<size_t>(lanes, count - 1);
            try {
                for (size_t t = 1; t < workers; ++t) crew.emplace_back([&] {
                    worker(count);
                    flint_cleanup();
                });
            } catch (const std::system_error&) {
            }
            worker(count);
            for (std::thread& t : crew) t.join();
        }
        fmpz_comb_clear(comb);
        return ok;
    }

private:
    std::vector<ulong> primes_;
    std::vector<std::vector<ulong>> images_;
};

void clear_values(std::vector<fmpq>& values) {
    for (fmpq& q : values) fmpq_clear(&q);
    values.clear();
}

// Lexicographic comparison of pivot lists of equal length: the earlier
// pivots are those over Q (a smaller list cannot come from an unlucky prime).
int compare_pivots(const std::vector<int>& a, const std::vector<int>& b) {
    if (a == b) return 0;
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end()) ? -1 : 1;
}

// The structure found at a reference prime.
struct Structure {
    int index = 0;      // N
    long rank = 0;      // of M_u^N
    std::vector<int> kernel_pivots, image_pivots;
};

// What one prime gives once the structure is known.
struct PrimeResult {
    ulong p = 0;
    bool usable = false, late = false;
    long rank = -1;
    std::vector<int> kernel_pivots, image_pivots;
    std::vector<ulong> kernel_values, image_values;
};

// w = NF(u^N) and the matrix of multiplication by it.
void power_matrix(const Image& image, const Ring& R, const Poly& u, int N, nmod_mat_t P, std::vector<ulong>& w) {
    const slong D = P->r;
    w.assign(D, 0);
    image.normal_form(R, u, w.data());
    if (N > 1) {
        Matrix M(D, D, image.mod.n);
        image.multiplication(w.data(), M.a);
        std::vector<ulong> next(D);
        for (int j = 1; j < N; ++j) {
            nmod_mat_mul_nmod_vec(next.data(), M.a, w.data(), D);
            w.swap(next);
        }
    }
    image.multiplication(w.data(), P);
}

ulong next_prime(ulong p) { return n_nextprime(p, 1); }

double since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::vector<const Poly*> pointers(const std::vector<Element>& G) {
    std::vector<const Poly*> out;
    for (const Element& e : G) out.push_back(&e.p);
    return out;
}

// u is a unit modulo the ideal of the reduced basis `engine`: its
// multiplication matrix is nonsingular modulo a prime dividing no head.
bool unit_modulo(const Engine& engine, const Staircase& Q, const Poly& u, ulong& p) {
    const std::vector<const Poly*> G = pointers(engine.G);
    const slong D = Q.size();
    for (int attempt = 0; attempt < 3; ++attempt) {
        p = next_prime(p);
        Image image(Q, p);
        if (!image.load(G)) continue;
        std::vector<ulong> w(D);
        image.normal_form(engine.R, u, w.data());
        Matrix M(D, D, p);
        image.multiplication(w.data(), M.a);
        if (modular::rank(M.a) == D) return true;
    }
    return false;
}

// The certificate of the method (see the top of this file).
bool certify(const Ring& R, const std::vector<Poly>& generators, const Poly& u, int N, long D,
             const std::vector<Poly>& lifted_s, const std::vector<Poly>& lifted_t, ulong& p,
             std::vector<Poly>& out) {
    Engine t;
    t.R = R;
    if (!t.is_basis(lifted_t) || t.unit) return false;
    Staircase QT;
    if (QT.build(R, pointers(t.G), static_cast<size_t>(D) + 1) != Staircase::FINITE) return false;
    Engine s;
    s.R = R;
    if (!s.is_basis(lifted_s) || s.unit) return false;
    Staircase QS;
    if (QS.build(R, pointers(s.G), static_cast<size_t>(D) + 1) != Staircase::FINITE) return false;
    if (QS.size() + QT.size() != D) return false;
    for (const Poly& f : generators) {
        if (f.empty()) continue;
        check_deadline();
        Poly copy = f;
        if (!t.contains(copy)) return false;
        copy = f;
        if (!s.contains(copy)) return false;
    }
    // u^N lies in T'.
    Poly w = u;
    t.reduce(w, 0, nullptr, nullptr);
    Poly power = w;
    for (int j = 1; j < N && !power.empty(); ++j) {
        power = multiply(R, power, w);
        t.reduce(power, 0, nullptr, nullptr);
        primitive(power, nullptr);
    }
    if (!power.empty()) return false;
    if (!unit_modulo(s, QS, u, p)) return false;
    out.clear();
    for (const Element& e : s.G) out.push_back(e.p);
    return true;
}

}  // namespace

FiniteSaturationReport& finite_saturation_report() {
    thread_local FiniteSaturationReport report;
    return report;
}

std::optional<std::vector<Poly>> finite_saturation(Engine& basis, const std::vector<Poly>& generators, const Poly& u,
                                                   size_t max_dimension) {
    FiniteSaturationReport& report = finite_saturation_report();
    report = FiniteSaturationReport{};
    const auto clock = std::chrono::steady_clock::now();
    struct Timer {
        FiniteSaturationReport& r;
        std::chrono::steady_clock::time_point start;
        ~Timer() { r.seconds = since(start); }
    } timer{report, clock};
    const Ring& R = basis.R;
    if (R.lex || R.eliminate || R.graded || R.coefficient_last || basis.unit || u.empty() || basis.G.empty())
        return std::nullopt;
    const std::vector<const Poly*> G = pointers(basis.G);
    Staircase Q;
    if (Q.build(R, G, max_dimension) != Staircase::FINITE) {
        report.outcome = 1;
        return std::nullopt;
    }
    const long D = Q.size();
    report.dimension = D;
    auto copy_basis = [&] {
        std::vector<Poly> out;
        for (const Poly* g : G) out.push_back(*g);
        return out;
    };

    ulong p = (UWORD(1) << 61) + (UWORD(1) << 59);
    Structure structure;
    Shape kernel_shape, image_shape;
    Lifter kernel_lift, image_lift;
    std::vector<fmpq> kernel_rational, image_rational;
    struct Cleanup {
        std::vector<fmpq>& a;
        std::vector<fmpq>& b;
        ~Cleanup() {
            clear_values(a);
            clear_values(b);
        }
    } cleanup{kernel_rational, image_rational};

    // The structure at a prime: the ranks of the powers of M_u until they
    // stop decreasing, then the echelon forms of the kernel and the image.
    enum Analysis { UNIT, NILPOTENT, FOUND, FAILED };
    auto analyse = [&](ulong prime, const Image& image) {
        std::vector<ulong> w(D), next(D);
        image.normal_form(R, u, w.data());
        Matrix M(D, D, prime), P(D, D, prime);
        image.multiplication(w.data(), M.a);
        long previous = modular::rank(M.a);
        if (previous == D) return UNIT;
        nmod_mat_set(P.a, M.a);
        int N = 1;
        for (;; ++N) {
            if (N > 64) return FAILED;
            check_deadline();
            nmod_mat_mul_nmod_vec(next.data(), M.a, w.data(), D);
            w.swap(next);
            Matrix Q2(D, D, prime);
            image.multiplication(w.data(), Q2.a);
            const long rank = modular::rank(Q2.a);
            if (rank == previous) break;
            previous = rank;
            nmod_mat_swap(P.a, Q2.a);
        }
        structure.index = N;
        if (previous == 0) return NILPOTENT;
        structure.rank = previous;
        const Echelon k = kernel_echelon(P.a), i = image_echelon(P.a);
        if (k.rank != D - previous || i.rank != previous) return FAILED;
        structure.kernel_pivots = k.pivots;
        structure.image_pivots = i.pivots;
        return FOUND;
    };
    auto reshape = [&](bool kernel_side, bool image_side) {
        if (kernel_side) {
            kernel_lift.clear();
            if (!kernel_shape.build(R, Q, G, structure.kernel_pivots)) return false;
        }
        if (image_side) {
            image_lift.clear();
            if (!image_shape.build(R, Q, G, structure.image_pivots)) return false;
        }
        return true;
    };

    // The reference prime.
    auto reference = [&]() -> int {
        for (int attempt = 0; attempt < 8; ++attempt) {
            p = next_prime(p);
            Image image(Q, p);
            if (!image.load(G)) continue;
            ++report.primes;
            const Analysis a = analyse(p, image);
            if (a == UNIT) return UNIT;
            if (a != FOUND) return a;
            return reshape(true, true) ? FOUND : FAILED;
        }
        return FAILED;
    };
    int found = reference();
    if (found == UNIT) {
        report.outcome = 2;
        return copy_basis();
    }
    if (found == NILPOTENT) {
        // u^N reduces to zero modulo the basis of I: then I : u^infinity = R.
        Poly w = u;
        basis.reduce(w, 0, nullptr, nullptr);
        Poly power = w;
        for (int j = 1; j < structure.index && !power.empty(); ++j) {
            check_deadline();
            power = multiply(R, power, w);
            basis.reduce(power, 0, nullptr, nullptr);
            primitive(power, nullptr);
        }
        report.index = structure.index;
        report.kernel = D;
        if (power.empty()) {
            report.outcome = 5;
            Poly one;
            one.c.emplace_back();
            fmpz_one(&one.c.back().v);
            one.m.assign(R.stride, 0);
            return std::vector<Poly>{std::move(one)};
        }
    }
    if (found != FOUND) {
        report.outcome = 4;
        return std::nullopt;
    }
    report.index = structure.index;
    report.kernel = D - structure.rank;

    // Small quotients are not worth a thread each.
    const unsigned lanes = D < 48 ? 1u : std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    size_t kernel_attempt = 4, image_attempt = 3;
    bool image_done = false;
    std::vector<Poly> lifted_s, lifted_t, answer;
    std::vector<size_t> kernel_segments, image_segments;
    auto segments_of = [](const Shape& shape) {
        std::vector<size_t> out;
        for (const Shape::Generator& g : shape.generators) out.push_back(g.offset);
        return out;
    };
    kernel_segments = segments_of(kernel_shape);
    image_segments = segments_of(image_shape);
    int certificates = 0;
    constexpr size_t max_primes = 4096;

    while (report.primes < static_cast<long>(max_primes)) {
        check_deadline();
        std::vector<PrimeResult> batch(lanes);
        for (PrimeResult& r : batch) r.p = p = next_prime(p);
        const Deadline limit = thread_deadline();
        const Structure fixed = structure;
        const bool want_image = !image_done;
        auto work = [&](PrimeResult& r) {
            if (passed(limit)) {
                r.late = true;
                return;
            }
            Image image(Q, r.p);
            if (!image.load(G)) return;
            r.usable = true;
            Matrix P(D, D, r.p);
            std::vector<ulong> w;
            power_matrix(image, R, u, fixed.index, P.a, w);
            const Echelon k = kernel_echelon(P.a);
            r.rank = D - k.rank;
            r.kernel_pivots = k.pivots;
            if (r.rank != fixed.rank || r.kernel_pivots != fixed.kernel_pivots) return;
            r.kernel_values.resize(kernel_shape.values);
            kernel_shape.normal_forms(image, Q, k, r.kernel_values.data());
            if (!want_image) return;
            const Echelon i = image_echelon(P.a);
            if (i.rank != fixed.rank) return;
            r.image_pivots = i.pivots;
            if (r.image_pivots != fixed.image_pivots) return;
            r.image_values.resize(image_shape.values);
            image_shape.normal_forms(image, Q, i, r.image_values.data());
        };
        std::atomic<size_t> cursor{0};
        auto worker = [&] {
            for (size_t k; (k = cursor.fetch_add(1)) < batch.size();) work(batch[k]);
        };
        const auto images_start = std::chrono::steady_clock::now();
        std::vector<std::thread> crew;
        try {
            for (unsigned t = 1; t < lanes; ++t) crew.emplace_back([&] {
                worker();
                flint_cleanup();
            });
        } catch (const std::system_error&) {
        }
        worker();
        for (std::thread& t : crew) t.join();
        report.image_seconds += since(images_start);
        for (const PrimeResult& r : batch)
            if (r.late) expire();

        bool restart = false;
        for (PrimeResult& r : batch) {
            if (!r.usable) continue;
            ++report.primes;
            if (r.rank == D) {
                // u^N, hence u, is a unit modulo I.
                report.outcome = 2;
                return copy_basis();
            }
            if (r.rank < structure.rank) continue;
            const int order = r.rank > structure.rank ? -1 : compare_pivots(r.kernel_pivots, structure.kernel_pivots);
            if (order < 0) {
                // The reference prime was unlucky: start again from this one.
                Image image(Q, r.p);
                if (!image.load(G)) continue;
                ++report.restarts;
                const Analysis a = analyse(r.p, image);
                if (a == UNIT) {
                    report.outcome = 2;
                    return copy_basis();
                }
                if (a != FOUND || !reshape(true, true) || report.restarts > 16) {
                    report.outcome = 4;
                    return std::nullopt;
                }
                kernel_segments = segments_of(kernel_shape);
                image_segments = segments_of(image_shape);
                image_done = false;
                kernel_attempt = 4;
                image_attempt = 3;
                restart = true;
                break;
            }
            if (order > 0) continue;
            kernel_lift.add(r.p, std::move(r.kernel_values));
            if (!image_done && !r.image_values.empty()) image_lift.add(r.p, std::move(r.image_values));
            else if (!image_done && r.image_pivots.size() == structure.image_pivots.size() &&
                     compare_pivots(r.image_pivots, structure.image_pivots) < 0) {
                structure.image_pivots = r.image_pivots;
                if (!reshape(false, true)) {
                    report.outcome = 4;
                    return std::nullopt;
                }
                image_segments = segments_of(image_shape);
                image_attempt = 3;
            }
        }
        if (restart) continue;
        const auto lift_start = std::chrono::steady_clock::now();
        if (!image_done && image_lift.count() >= image_attempt) {
            if (image_lift.reconstruct(image_segments, image_rational, lanes)) {
                lifted_t = image_shape.assemble(R, Q, image_rational);
                image_done = true;
            } else {
                image_attempt = image_lift.count() + image_lift.count() / 4 + 1;
            }
        }
        if (kernel_lift.count() >= kernel_attempt) {
            if (kernel_lift.reconstruct(kernel_segments, kernel_rational, lanes)) {
                lifted_s = kernel_shape.assemble(R, Q, kernel_rational);
                report.lift_seconds += since(lift_start);
                if (image_done) {
                    report.index = structure.index;
                    report.kernel = D - structure.rank;
                    const auto certify_start = std::chrono::steady_clock::now();
                    const bool certified = certify(R, generators, u, structure.index, D, lifted_s, lifted_t, p, answer);
                    report.certify_seconds += since(certify_start);
                    if (certified) {
                        report.outcome = 3;
                        return answer;
                    }
                    if (++certificates >= 2) break;
                    // Perhaps premature: wait for twice as many primes.
                    kernel_attempt = 2 * kernel_lift.count();
                    image_done = false;
                    image_lift.clear();
                    image_attempt = 3;
                    continue;
                }
            } else {
                kernel_attempt = kernel_lift.count() + kernel_lift.count() / 4 + 1;
                report.lift_seconds += since(lift_start);
            }
        } else {
            report.lift_seconds += since(lift_start);
        }
    }
    report.outcome = 4;
    return std::nullopt;
}

}  // namespace atlas

// What the last finite saturation on the calling thread did: the outcome
// (see FiniteSaturationReport); counts receives the dimension of R/I, the
// dimension of the u-torsion, the index N, the primes and the restarts;
// seconds the total, image, lifting and certificate times.
extern "C" int atlas_finite_saturation_last(long* counts, double* seconds) noexcept {
    const atlas::FiniteSaturationReport& r = atlas::finite_saturation_report();
    if (counts) {
        counts[0] = r.dimension;
        counts[1] = r.kernel;
        counts[2] = r.index;
        counts[3] = r.primes;
        counts[4] = r.restarts;
    }
    if (seconds) {
        seconds[0] = r.seconds;
        seconds[1] = r.image_seconds;
        seconds[2] = r.lift_seconds;
        seconds[3] = r.certify_seconds;
    }
    return r.outcome;
}

// Forget the last report on the calling thread.
extern "C" void atlas_finite_saturation_reset() noexcept { atlas::finite_saturation_report() = atlas::FiniteSaturationReport{}; }
