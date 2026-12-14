// Finite sections of affine charts in lexicographic coordinates.
#pragma once

#include "local_monomial.hpp"
#include "primary_decomposition.hpp"
#include <algorithm>
#include <set>

namespace atlas::finite_section {
using local::Basis;
using local::Powers;
using local::total_degree;

// Read the same equations in a coordinate order chosen for elimination.
inline Basis permute(const Basis& rows,const std::vector<size_t>& order) {
    Basis result;
    for (const auto& f:rows) {
        auto& g=result.emplace_back();
        for (const auto& [e,c]:f) {
            Powers p;
            p.reserve(order.size());
            for (auto j:order) p.push_back(e[j]);
            g.emplace(std::move(p),c);
        }
    }
    return result;
}

// Pure powers in the leading ideal bound the finite quotient. For
// disjoint pure-power heads the standard monomials form a box.
inline mpz_class box_size(const Basis& rows,size_t n) {
    if (rows.size()!=n) return 0;
    std::set<size_t> axes;
    mpz_class length=1;
    for (const auto& f:rows) {
        if (f.empty()) return 0;
        const auto& head=f.rbegin()->first;
        const auto it=std::find_if(head.begin(),head.end(),[](const auto& k){return k!=0;});
        if (it==head.end() || total_degree(head)!=*it || !axes.insert(it-head.begin()).second) return 0;
        length*=*it;
    }
    return length;
}

// In characteristic zero the dimension of the reduced finite algebra
// is the number of geometric points. Zero means the test declined.
inline mpz_class geometric_size(const Basis& lex,size_t width) {
    const auto length=box_size(lex,width);
    if (!length || length>256) return 0;
    return box_size(primary::radical_lex(lex,width),width);
}
}
