// Bernstein polynomials of coordinate powers over a polynomial coefficient.
// The fibre derivative quotient splits into cosets of the exponent lattice.
// See resolution-algorithms.md for the presentation of each coset.
#pragma once
#include "power_fibre.hpp"
#include <algorithm>
#include <map>
#include <set>

namespace atlas::power_fibre {
using sparse_json::Z;
using Roots = std::map<Q,Z>;

inline Q shift(const Model& m, const Powers& b) {
    Q value;
    for (size_t i = 0; i < b.size(); ++i) value += Q(b[i]+1)/m.powers[i];
    return value;
}

// A minimal representative has no way to subtract a lattice vector
// of strictly positive coordinate sum in the lattice basis. Iterate
// the monotone bound from above to find the largest feasible sum.
inline bool minimal(const Model& m, const Powers& b) {
    Q height;
    for (size_t i = 0; i < b.size(); ++i) height += Q(b[i])/m.powers[i];
    height /= m.gap;
    Z r = height.get_num()/height.get_den();
    while (r > 0) {
        Z next;
        for (size_t i = 0; i < b.size(); ++i) next += (b[i]+m.mixed[i]*r)/m.powers[i];
        if (next == r) return false;
        r = std::move(next);
    }
    return true;
}

// The first height h at which fewer than h forced increments are
// needed. An extra increment then gives a multiple of a pure power.
inline Z length(const Model& m, const Powers& b) {
    Z h = 1;
    for (;;) {
        Z needed;
        for (size_t i = 0; i < b.size(); ++i)
            needed += (m.mixed[i]*h+m.powers[i]-1-b[i])/m.powers[i];
        if (needed < h) return h;
        h = needed+1;
    }
}

inline bool advance(const Model& m, Powers& b, size_t skip) {
    for (size_t j = 0; j < b.size(); ++j) if (j != skip) {
        if (++b[j] < m.powers[j]-m.mixed[j]) return true;
        b[j] = 0;
    }
    return false;
}

inline void maximum(Roots& out, const Q& root, const Z& order) {
    if (order > 0) {
        auto [it,inserted] = out.try_emplace(root,order);
        if (!inserted && it->second < order) it->second = order;
    }
}

// B_h(T) contains every T+j for 1<=j<=h. Replace these factors
// by the crossings (b_i+1+l*K_i)/lambda_i up to height h. At a
// specified T one congruence per axis counts all its occurrences.
template<class Coefficient>
Z order(const Model& m, Coefficient& coefficient, const Powers& b, const Q& T, unsigned long h) {
    if (T >= 0) return 0;
    Z e = coefficient.order(h,T);
    if (-T <= h) {
        if (T.get_den() == 1) --e;
        for (size_t i = 0; i < b.size(); ++i) {
            Q j = -T*m.mixed[i]-b[i]-1;
            if (j.get_den() == 1 && j >= 0 && mpz_divisible_p(j.get_num_mpz_t(),m.powers[i].get_mpz_t())) ++e;
        }
    }
    return e;
}

template<class Coefficient>
Roots enumerate(const Model& m, Coefficient& coefficient, const Roots* selected, const Z& volume) {
    Roots result;
    Powers b(m.powers.size());
    Z count;
    do {
        if (!minimal(m,b)) continue;
        const Z depth = length(m,b);
        count += depth;
        if (count > volume) throw std::logic_error("Invalid fibre lattice lengths.");
        const unsigned long h = depth.get_ui();
        const Q offset = shift(m,b);
        if (selected) {
            for (const auto& [s,unused] : *selected) {
                Q T = (s+offset)/m.gap;
                maximum(result,s,order(m,coefficient,b,T,h));
            }
        } else {
            const auto& base = coefficient.reduced(h);
            for (const auto& [T,e] : base) maximum(result,m.gap*T-offset,e);
            Roots events;
            for (size_t i = 0; i < b.size(); ++i)
                for (Z r = b[i]+1; r <= m.mixed[i]*h; r += m.powers[i])
                    ++events[-Q(r)/m.mixed[i]];
            for (const auto& [T,e] : events) {
                auto it = base.find(T);
                Z overlap = it == base.end() ? Z(0) : it->second;
                maximum(result,m.gap*T-offset,overlap+e);
            }
        }
    } while (advance(m,b,b.size()));
    if (count != volume) throw std::logic_error("Incomplete fibre lattice decomposition.");
    return result;
}

// For selected roots the equation s=gap*T-offset determines the
// omitted coordinate exactly. Its power can exceed the machine word
// size. Candidate values of T come from the one-step polynomial and
// the arithmetic progressions of the crossings.
template<class Coefficient>
std::optional<Roots> recover_axis(const Model& m, Coefficient& coefficient,
                                  const Roots& selected, const Z& volume) {
    const auto& K = m.powers;
    const size_t pivot = std::max_element(K.begin(),K.end())-K.begin();
    const Q bound = Q(K.size())/m.gap;
    const Z depth = bound.get_num()/bound.get_den()+1;
    const Z boxes = volume/K[pivot];
    Z steps = 0;
    for (const auto& a : m.mixed) steps += a;
    constexpr unsigned long budget = 4000000;
    if (depth*steps*boxes*selected.size() > budget || !coefficient.expandable()) return {};
    const auto& base = coefficient.ordinary();
    if (depth*(steps+base.size())*boxes*selected.size() > budget) return {};
    std::set<Q> candidates;
    for (const auto& [root,e] : base)
        for (Z i=0; i<depth; ++i) candidates.emplace(root-i);
    for (const auto& a : m.mixed)
        for (Z i=1; i<=a*depth; ++i) candidates.emplace(-Q(i)/a);

    Roots result;
    Powers b(K.size());
    do {
        b[pivot] = 0;
        const Q offset = shift(m,b);
        for (const auto& [s,unused] : selected) for (const auto& T : candidates) {
            const Q j = K[pivot]*(m.gap*T-s-offset);
            if (j.get_den() != 1 || j < 0 || j >= K[pivot]-m.mixed[pivot]) continue;
            b[pivot] = j.get_num();
            if (!minimal(m,b)) continue;
            const Z h = length(m,b);
            if (h > depth) throw std::logic_error("Invalid fibre lattice depth.");
            maximum(result,s,order(m,coefficient,b,T,h.get_ui()));
        }
    } while (advance(m,b,pivot));
    return result;
}

template<class Coefficient>
std::optional<Roots> polynomial(const Model& m, Coefficient& coefficient, const Roots* selected) {
    if (selected && selected->empty()) return Roots{};
    Z volume = 1;
    for (const auto& k : m.powers) volume *= k;
    std::optional<Roots> result;
    if (volume <= 1000000 && (selected || coefficient.expandable()))
        result = enumerate(m,coefficient,selected,volume);
    else if (selected) result = recover_axis(m,coefficient,*selected,volume);
    if (result) {
        if (selected) for (const auto& [s,e] : *selected) result->try_emplace(s,0);
        if (!selected || selected->count(-1)) ++(*result)[-1];
    }
    return result;
}
} // namespace atlas::power_fibre
