// Standard monomials and modular multiplication in a finite rational quotient.
#pragma once

#include "groebner.hpp"
#include <flint/nmod_mat.h>
#include <flint/nmod_vec.h>
#include <flint/ulong_extras.h>
#include <array>
#include <numeric>
#include <unordered_map>

namespace atlas::finite_quotient {
using Key = std::array<u64, MAX_STRIDE>;
struct KeyHash {
    size_t operator()(const Key& k) const {
        u64 h = 0;
        for (const u64 word : k) h = (h ^ word) * 0x9E3779B97F4A7C15ULL;
        return static_cast<size_t>(h ^ (h >> 29));
    }
};
using Index = std::unordered_map<Key, int, KeyHash>;

inline Key key_of(const Ring& R, const u64* m) {
    Key k{};
    std::copy_n(m, R.stride, k.data());
    return k;
}

inline Key variable_key(const Ring& R, int v) {
    long e[MAX_VARIABLES] = {0};
    e[v] = 1;
    Key k{};
    R.pack(k.data(), e);
    return k;
}

// The standard monomials B of a reduced Groebner basis of a zero-dimensional
// ideal, increasing, with the data of the border recursion: every monomial
// x_v*b (b in B) outside B is the head of a basis element, or x_j times a
// smaller such monomial.
struct Staircase {
    enum Status { FINITE, INFINITE, LARGE, UNREDUCED };
    const Ring* R = nullptr;
    std::vector<Key> B, border;
    Index index, border_index;
    struct Rule {
        int lead = -1;  // border[t] is the head of polys[lead]
        int var = -1, from = -1;  // or x_var * border[from]
    };
    std::vector<Rule> rule;
    // x_v * B[b] is B[target[v][b]] when that is >= 0, else border[-target-1].
    std::vector<std::vector<int>> target;
    // B[b] = x_{pred_var[b]} * B[pred[b]] for b > 0; B[0] = 1.
    std::vector<int> pred, pred_var;
    // The index in B of every tail term of every basis element.
    std::vector<std::vector<int>> tails;
    // The border index of the head of every basis element.
    std::vector<int> head_border;

    int size() const { return static_cast<int>(B.size()); }

    Status build(const Ring& ring, const std::vector<const Poly*>& polys, size_t limit) {
        R = &ring;
        const int n = ring.n;
        std::vector<Key> leads;
        Index lead_of;
        std::vector<bool> bounded(n, false);
        long e[MAX_VARIABLES];
        for (size_t k = 0; k < polys.size(); ++k) {
            const Poly& g = *polys[k];
            if (g.empty()) return UNREDUCED;
            leads.push_back(key_of(ring, g.m.data()));
            if (!lead_of.emplace(leads.back(), static_cast<int>(k)).second) return UNREDUCED;
            ring.unpack(g.m.data(), e);
            int support = 0, last = -1;
            for (int v = 0; v < n; ++v)
                if (e[v]) ++support, last = v;
            if (support == 0) return UNREDUCED;  // the unit ideal
            if (support == 1) bounded[last] = true;
        }
        if (!std::all_of(bounded.begin(), bounded.end(), [](bool b) { return b; })) return INFINITE;
        std::vector<Key> x(n);
        for (int v = 0; v < n; ++v) x[v] = variable_key(ring, v);
        auto reducible = [&](const Key& t) {
            for (const Key& m : leads)
                if (ring.divides(m.data(), t.data())) return true;
            return false;
        };
        B.assign(1, Key{});
        index.clear();
        index.emplace(B[0], 0);
        for (size_t i = 0; i < B.size(); ++i)
            for (int v = 0; v < n; ++v) {
                Key t{};
                ring.multiply(t.data(), B[i].data(), x[v].data());
                if (index.count(t) || reducible(t)) continue;
                if (B.size() >= limit) return LARGE;
                index.emplace(t, static_cast<int>(B.size()));
                B.push_back(t);
            }
        std::sort(B.begin(), B.end(), [&](const Key& a, const Key& b) { return ring.compare(a.data(), b.data()) < 0; });
        index.clear();
        for (size_t i = 0; i < B.size(); ++i) index.emplace(B[i], static_cast<int>(i));
        const int D = size();
        pred.assign(D, -1);
        pred_var.assign(D, -1);
        for (int b = 1; b < D; ++b) {
            ring.unpack(B[b].data(), e);
            int v = 0;
            while (!e[v]) ++v;
            Key t{};
            ring.divide(t.data(), B[b].data(), x[v].data());
            pred[b] = index.at(t);
            pred_var[b] = v;
        }
        std::vector<Key> outside;
        for (int b = 0; b < D; ++b)
            for (int v = 0; v < n; ++v) {
                Key t{};
                ring.multiply(t.data(), B[b].data(), x[v].data());
                if (!index.count(t)) outside.push_back(t);
            }
        std::sort(outside.begin(), outside.end(), [&](const Key& a, const Key& b) { return ring.compare(a.data(), b.data()) < 0; });
        outside.erase(std::unique(outside.begin(), outside.end()), outside.end());
        border = std::move(outside);
        border_index.clear();
        for (size_t i = 0; i < border.size(); ++i) border_index.emplace(border[i], static_cast<int>(i));
        target.assign(n, std::vector<int>(D));
        for (int v = 0; v < n; ++v)
            for (int b = 0; b < D; ++b) {
                Key t{};
                ring.multiply(t.data(), B[b].data(), x[v].data());
                const auto inside = index.find(t);
                target[v][b] = inside != index.end() ? inside->second : -border_index.at(t) - 1;
            }
        rule.assign(border.size(), Rule{});
        for (size_t i = 0; i < border.size(); ++i) {
            const auto head = lead_of.find(border[i]);
            if (head != lead_of.end()) {
                rule[i].lead = head->second;
                continue;
            }
            // Not a minimal generator of the leading ideal, so t/x_j lies in
            // it for some j; that monomial is again on the border.
            ring.unpack(border[i].data(), e);
            for (int j = 0; j < n && rule[i].var < 0; ++j) {
                if (!e[j]) continue;
                Key t{};
                ring.divide(t.data(), border[i].data(), x[j].data());
                if (index.count(t)) continue;
                const auto before = border_index.find(t);
                if (before == border_index.end() || before->second >= static_cast<int>(i)) return UNREDUCED;
                rule[i].var = j;
                rule[i].from = before->second;
            }
            if (rule[i].var < 0) return UNREDUCED;
        }
        tails.assign(polys.size(), {});
        head_border.assign(polys.size(), -1);
        for (size_t k = 0; k < polys.size(); ++k) {
            const Poly& g = *polys[k];
            const auto head = border_index.find(leads[k]);
            if (head == border_index.end()) return UNREDUCED;
            head_border[k] = head->second;
            for (size_t i = 1; i < g.size(); ++i) {
                const auto at = index.find(key_of(ring, g.m.data() + i * ring.stride));
                if (at == index.end()) return UNREDUCED;
                tails[k].push_back(at->second);
            }
        }
        return FINITE;
    }
};

// A modulo p, for a prime p dividing no head: the normal forms of the border
// monomials, hence multiplication by the variables and by any polynomial.
class Image {
public:
    Image(const Staircase& Q, ulong p) : Q_(Q), D_(Q.size()) { nmod_init(&mod, p); }
    nmod_t mod;

    // False when p divides a head.
    bool load(const std::vector<const Poly*>& polys) {
        const size_t count = Q_.border.size();
        nf_.assign(count * D_, 0);
        std::vector<ulong> inverse(polys.size());
        for (size_t k = 0; k < polys.size(); ++k) {
            const ulong head = fmpz_fdiv_ui(&polys[k]->c[0].v, mod.n);
            if (!head) return false;
            inverse[k] = n_invmod(head, mod.n);
        }
        for (size_t t = 0; t < count; ++t) {
            ulong* row = &nf_[t * D_];
            const Staircase::Rule& r = Q_.rule[t];
            if (r.lead >= 0) {
                const Poly& g = *polys[r.lead];
                for (size_t i = 1; i < g.size(); ++i) {
                    const ulong c = fmpz_fdiv_ui(&g.c[i].v, mod.n);
                    row[Q_.tails[r.lead][i - 1]] = nmod_neg(nmod_mul(c, inverse[r.lead], mod), mod);
                }
            } else {
                times(r.var, &nf_[static_cast<size_t>(r.from) * D_], row);
            }
        }
        return true;
    }
    const ulong* border_form(int t) const { return &nf_[static_cast<size_t>(t) * D_]; }

    // out = x_v * x in A, for x and out distinct.
    void times(int v, const ulong* x, ulong* out) const {
        std::fill_n(out, static_cast<unsigned>(D_), ulong(0));
        const std::vector<int>& target = Q_.target[v];
        for (int b = 0; b < D_; ++b) {
            const ulong c = x[b];
            if (!c) continue;
            const int t = target[b];
            if (t >= 0) out[t] = nmod_add(out[t], c, mod);
            else _nmod_vec_scalar_addmul_nmod(out, &nf_[static_cast<size_t>(-t - 1) * D_], D_, c, mod);
        }
    }

    // The normal form of f, by Horner's rule in one variable after another.
    void normal_form(const Ring& R, const Poly& f, ulong* out) const {
        const int n = R.n;
        const size_t count = f.size();
        std::vector<long> E(count * n);
        std::vector<ulong> C(count);
        for (size_t i = 0; i < count; ++i) {
            R.unpack(f.m.data() + i * R.stride, &E[i * n]);
            C[i] = fmpz_fdiv_ui(&f.c[i].v, mod.n);
        }
        std::vector<size_t> order(count);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return std::lexicographical_compare(&E[b * n], &E[b * n] + n, &E[a * n], &E[a * n] + n);
        });
        horner(n, E, C, order, 0, count, 0, out);
    }

    // The matrix of multiplication by w, as columns of the monomials of B.
    void multiplication(const ulong* w, nmod_mat_t M) const {
        std::vector<ulong> columns(static_cast<size_t>(D_) * D_);
        std::copy(w, w + D_, columns.begin());
        for (int b = 1; b < D_; ++b)
            times(Q_.pred_var[b], &columns[static_cast<size_t>(Q_.pred[b]) * D_], &columns[static_cast<size_t>(b) * D_]);
        for (int i = 0; i < D_; ++i)
            for (int j = 0; j < D_; ++j) nmod_mat_entry(M, i, j) = columns[static_cast<size_t>(j) * D_ + i];
    }

private:
    const Staircase& Q_;
    int D_;
    std::vector<ulong> nf_;

    // The normal form of the terms order[lo..hi), which agree in the
    // exponents of the variables before v.
    void horner(int n, const std::vector<long>& E, const std::vector<ulong>& C, const std::vector<size_t>& order,
                size_t lo, size_t hi, int v, ulong* out) const {
        if (v == n) {
            ulong sum = 0;
            for (size_t i = lo; i < hi; ++i) sum = nmod_add(sum, C[order[i]], mod);
            std::fill_n(out, static_cast<unsigned>(D_), ulong(0));
            out[0] = sum;
            return;
        }
        std::vector<ulong> acc(D_, 0), part(D_), scratch(D_);
        long previous = -1;
        for (size_t i = lo; i < hi;) {
            const long d = E[order[i] * n + v];
            size_t j = i;
            while (j < hi && E[order[j] * n + v] == d) ++j;
            for (long s = 0; previous >= 0 && s < previous - d; ++s) {
                times(v, acc.data(), scratch.data());
                acc.swap(scratch);
            }
            horner(n, E, C, order, i, j, v + 1, part.data());
            _nmod_vec_add(acc.data(), acc.data(), part.data(), D_, mod);
            previous = d;
            i = j;
        }
        for (long s = 0; s < previous; ++s) {
            times(v, acc.data(), scratch.data());
            acc.swap(scratch);
        }
        std::copy(acc.begin(), acc.end(), out);
    }
};

struct Matrix {
    nmod_mat_t a;
    Matrix(slong rows, slong cols, ulong p) { nmod_mat_init(a, rows, cols, p); }
    ~Matrix() { nmod_mat_clear(a); }
    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;
};

}  // namespace atlas::finite_quotient
