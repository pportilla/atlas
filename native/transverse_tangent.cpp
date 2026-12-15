// One point blowup for transverse projective tangent hypersurfaces.
// The branches need not have the same order or even be homogeneous.
#include "local_monomial.hpp"
#include "primary_decomposition.hpp"
#include "rational_sparse_json.hpp"
#include <algorithm>
#include <string>

namespace {
using namespace atlas::sparse_json;
namespace primary = atlas::primary;
namespace local = atlas::local;
using Json::Value;
using primary::Basis;

struct Branch {
    Terms f, tangent;
    Z weight, degree;
    std::string label;
};

Z order(const Terms& f) {
    Z result = local::total_degree(f.begin()->first);
    for (const auto& [e,c] : f) result = std::min(result,local::total_degree(e));
    return result;
}
Terms initial(const Terms& f, const Z& d) {
    Terms out;
    for (const auto& [e,c] : f) if (local::total_degree(e) == d) out.emplace(e,c);
    return out;
}

// Nontransversality is one incidence calculation on P^(n-1) x P^(k-1).
// At a common zero of lambda_i g_i for all i a nontrivial relation
// sum lambda_i dg_i = 0 involves only the incident hypersurfaces.
// For different degrees the multipliers have different weights under
// scaling of x. We can still normalize x_p and then lambda_q to 1.
bool transverse(const std::vector<Branch>& branches, size_t n) {
    const size_t k = branches.size();
    primary::CertificateBudget budget(1200000);
    for (size_t p = 0; p < n; ++p) for (size_t q = 0; q < k; ++q) {
        const size_t width = n+k-2;
        Basis equations(n+k);
        auto term = [&](size_t row, size_t b, Powers a, const Q& c) {
            a.erase(a.begin()+p);
            a.resize(width);
            if (b != q) ++a[n-1+b-(b>q)];
            if ((equations[row][a] += c) == 0) equations[row].erase(a);
        };
        for (size_t b = 0; b < k; ++b) {
            for (const auto& [a,c] : branches[b].tangent) {
                term(n+b,b,a,c);
                for (size_t j = 0; j < n; ++j) if (a[j]) {
                    auto m = a;
                    --m[j];
                    term(j,b,std::move(m),c*a[j]);
                }
            }
        }
        auto gb = primary::reduced(equations,width,false);
        if (gb.size() != 1 || gb[0].size() != 1 || !gb[0].count(Powers(width))) return false;
    }
    return true;
}

// Smooth complete intersection of the chosen tangent hypersurfaces in
// P^(n-1). Integrate (1+H)^n times the product of dH/(1+dH).
Z euler(const std::vector<Branch>& branches, size_t n, size_t mask) {
    std::vector<Z> p(n);
    for (size_t j = 0; j < n; ++j) mpz_bin_uiui(p[j].get_mpz_t(),n,j);
    for (size_t i = 0; i < branches.size(); ++i) if ((mask >> i)&1) {
        const auto& d = branches[i].degree;
        for (size_t j = n-1; j > 0; --j) p[j] = d*p[j-1];
        p[0] = 0;
        for (size_t j = 1; j < n; ++j) p[j] -= d*p[j-1];
    }
    return p.back();
}

Value strata(const std::vector<Branch>& branches, size_t n) {
    const size_t count = size_t(1) << branches.size();
    std::vector<Z> open(count);
    for (size_t i = 0; i < count; ++i) open[i] = euler(branches,n,i);
    for (size_t b = 1; b < count; b <<= 1)
        for (size_t i = 0; i < count; ++i) if (!(i&b)) open[i] -= open[i|b];
    Value result(Json::arrayValue);
    for (size_t i = 0; i < count; ++i) if (open[i]) {
        Value row;
        row["components"].append("E1");
        for (size_t j = 0; j < branches.size(); ++j)
            if ((i>>j)&1) row["components"].append(branches[j].label);
        row["euler_characteristic"] = open[i].get_str();
        result.append(std::move(row));
    }
    return result;
}

// In the p-th standard chart x_p=u_p, x_i=u_i u_p for i != p.
// Division by the given exceptional order is exact term by term.
Terms chart(const Terms& f, size_t p, const Z& d) {
    Terms result;
    for (const auto& [e,c] : f) {
        Powers a = e;
        a[p] = local::total_degree(e)-d;
        if (a[p] < 0) throw std::logic_error("Invalid order at the vertex.");
        result.emplace(std::move(a),c);
    }
    return result;
}

Value resolve(const Value& request) {
    const size_t n = request["width"].asUInt64();
    const auto f = read_terms(request["terms"],n);
    if (n < 3 || n > 8 || f.empty() || f.size() > 4096 || local::max_total_degree(f) > 128)
        return {};
    std::vector<Branch> branches;
    Q scale;
    const auto factors = primary::factors(f,n,&scale);
    Terms support{{Powers(n),1}}, unit{{Powers(n),scale}};
    Z total = 0, reduced = 0;
    for (const auto& [g,w] : factors) {
        if (g.count(Powers(n))) {
            unit = primary::multiply(unit,primary::power(g,w,n));
            continue;
        }
        Z d = order(g);
        branches.push_back({g,initial(g,d),w,d,"S"+std::to_string(branches.size()+1)});
        total += d*w;
        reduced += d;
        support = primary::multiply(support,g);
    }
    if (branches.size() < 2 || branches.size() > 12 || total != order(f)) return {};
    // The existing ordinary, arrangement and identity engines cover
    // reduced ordinary points, linear arrangements and SNC germs.
    if (std::all_of(branches.begin(),branches.end(),[](const auto& b) {
            return local::max_total_degree(b.f) == 1;
        })) return {};
    if (reduced == branches.size() && branches.size() <= n) return {};
    if (!transverse(branches,n)) return {};
    Value result;
    result["order"] = total.get_str();
    result["tangent"] = term_list(initial(f,total));
    result["support"] = term_list(support);
    result["unit"] = term_list(unit);
    result["strata"] = strata(branches,n);
    result["dimension"] = Json::UInt64(n-1);
    result["nu"] = Json::UInt64(n);
    for (const auto& b : branches) {
        Value part;
        part["id"] = b.label;
        part["equation"] = term_list(b.f);
        part["tangent"] = term_list(b.tangent);
        part["multiplicity"] = b.weight.get_str();
        part["order"] = b.degree.get_str();
        result["branches"].append(std::move(part));
    }
    for (size_t p = 0; p < n; ++p) {
        Value cover;
        cover["pivot"] = Json::UInt64(p);
        for (size_t j = 0; j < n; ++j) {
            Powers a(n);
            a[p] = a[j] = 1;
            cover["map"].append(term_list({{a,1}}));
        }
        cover["strict"] = term_list(chart(f,p,total));
        cover["section"] = term_list(chart(initial(f,total),p,total));
        cover["support"] = term_list(chart(support,p,reduced));
        cover["branches"] = Value(Json::arrayValue);
        for (const auto& b : branches) {
            auto g = chart(b.f,p,b.degree);
            if (local::max_total_degree(g) == 0) continue;
            Value row;
            row["id"] = b.label;
            row["equation"] = term_list(g);
            cover["branches"].append(std::move(row));
        }
        result["cover"].append(std::move(cover));
    }
    return result;
}
} // namespace

extern "C" const char* atlas_transverse_tangent(const char* input) noexcept {
    return atlas::sparse_json::invoke(input,resolve);
}
