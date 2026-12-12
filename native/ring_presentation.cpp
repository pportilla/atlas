#include "ring_presentation.hpp"
#include "small_finite_basis.hpp"
#include "affine_ideal_resolution.hpp"
#include "primary_decomposition.hpp"
#include <algorithm>
#include <numeric>
#include "local_monomial.hpp"

namespace atlas::prime {
namespace {
// A marked algebraic coefficient is presented by a final variable a and
// its minimal polynomial. Compare geometric monomials before powers of a.
const Powers &head_of(const Poly &f, bool lex, bool coefficient_axis) {
    if (!coefficient_axis || lex)
        return local::global_head(f,lex);
    return std::max_element(f.begin(),f.end(),[](const auto &left,const auto &right){
        const auto &a = left.first, &b = right.first;
        mpz_class da = std::accumulate(a.begin(),a.end()-1,mpz_class(0));
        mpz_class db = std::accumulate(b.begin(),b.end()-1,mpz_class(0));
        if (da != db) return da < db;
        for (size_t j = a.size()-1; j > 0; --j)
            if (a[j-1] != b[j-1]) return a[j-1] > b[j-1];
        return a.back() < b.back();
    })->first;
}
Poly shifted(const AffineRing &r, const Poly &f, const Powers &from, const Powers &to, const mpq_class &scale) {
    Poly result;
    for (const auto &[e,c] : f) {
        auto powers = e;
        for (size_t j = 0; j < e.size(); ++j)
            powers[j] += to[j] - from[j];
        result.emplace(std::move(powers), r.product(c,scale));
    }
    return result;
}
// Division in a global monomial order, also for extension-field coefficients.
Poly normal_form(const AffineRing &r, Poly f, const Basis &rows, bool lex, bool coefficient_axis=false) {
    Poly remainder;
    while (!f.empty()) {
        auto head = head_of(f,lex,coefficient_axis);
        auto g = std::find_if(rows.begin(), rows.end(), [&](const Poly &row) {
            return !row.empty() && local::monomial_divides(head_of(row,lex,coefficient_axis), head);
        });
        if (g == rows.end()) {
            remainder.insert(f.extract(head));
        } else {
            const auto &h = head_of(*g,lex,coefficient_axis);
            auto multiple = shifted(r,*g,h,head,r.divide(f.at(head),g->at(h)));
            f = r.difference(std::move(f), multiple);
        }
    }
    return remainder;
}
Basis map_kernel(const AffineRing &target, const Names &source_names, const Basis &relations, const Basis &images) {
    if (images.size() != source_names.size())
        throw std::invalid_argument("Supply one generator image per source coordinate.");
    const size_t n = target.names.size();
    auto graph = target;
    graph.names.resize(n + images.size());
    auto embed = [&](const Poly &f) {
        Poly out;
        for (const auto &[e,c] : f) {
            auto powers = e;
            powers.resize(graph.names.size());
            out.emplace(std::move(powers), c);
        }
        return out;
    };
    Basis rows;
    for (const auto &g : relations)
        rows.push_back(embed(g));
    for (size_t j = 0; j < images.size(); ++j)
        rows.push_back(graph.difference(graph.variable(n+j), embed(images[j])));
    Basis result;
    for (const auto &g : graph.basis(rows)) {
        const auto &head = g.rbegin()->first;
        if (std::all_of(head.begin(), head.begin()+n, [](const auto &e) {return e == 0;})) {
            Poly row;
            for (const auto &[e,c] : g)
                row.emplace(Powers(e.begin()+n,e.end()), c);
            result.push_back(std::move(row));
        }
    }
    return result;
}
}

Poly ordered_remainder(const AffineRing &r, Poly f, const Basis &rows, bool lex) {
    return lex ? r.remainder(std::move(f),rows) : normal_form(r,std::move(f),rows,false);
}

Basis ordered_basis(const AffineRing &r, const Basis &rows, bool lex, bool coefficient_axis) {
    if (lex || r.names.size() <= 1)
        return r.basis(rows);
    if (r.field && !coefficient_axis) {
        if (auto basis = small_finite_basis(r, rows, false))
            return std::move(*basis);
        return r.wide_finite_basis(rows, false);
    }
    if (!r.field && !coefficient_axis)
        return primary::reduced(rows, r.names.size(), false);
    Basis basis;
    auto insert = [&](Poly f) {
        f = normal_form(r, std::move(f), basis, false, coefficient_axis);
        if (!f.empty()) {
            const auto a = f.at(head_of(f,false,coefficient_axis));
            for (auto &[e,c] : f)
                c = r.divide(c,a);
            basis.push_back(std::move(f));
        }
    };
    for (const auto &g : rows)
        insert(g);
    for (size_t j = 1; j < basis.size(); ++j)
        for (size_t i = 0; i < j; ++i) {
            const auto &a = head_of(basis[i],false,coefficient_axis), &b = head_of(basis[j],false,coefficient_axis);
            auto lcm = a;
            for (size_t k = 0; k < a.size(); ++k)
                lcm[k] = std::max(a[k],b[k]);
            insert(r.difference(shifted(r,basis[i],a,lcm,1),shifted(r,basis[j],b,lcm,1)));
        }
    return basis;
}

bool standard_generators(const AffineRing &r, const Basis &rows, const Basis &relations, bool lex) {
    auto candidates = ordered_basis(r, relations, lex);
    candidates.insert(candidates.end(), rows.begin(), rows.end());
    // Buchberger's criterion tests the submitted generators directly.
    // Product pairs reduce to zero and never require polynomial division.
    candidates.erase(std::remove_if(candidates.begin(),candidates.end(),
                                    [](const Poly &f){return f.empty();}),candidates.end());
    for (size_t j = 1; j < candidates.size(); ++j)
        for (size_t i = 0; i < j; ++i) {
            const auto &f = candidates[i], &g = candidates[j];
            const auto &a = local::global_head(f,lex), &b = local::global_head(g,lex);
            Powers lcm(a.size());
            bool coprime = true;
            for (size_t k = 0; k < a.size(); ++k) {
                coprime &= a[k] == 0 || b[k] == 0;
                lcm[k] = std::max(a[k],b[k]);
            }
            if (coprime) continue;
            auto pair = r.difference(shifted(r,f,a,lcm,r.divide(1,f.at(a))),
                                     shifted(r,g,b,lcm,r.divide(1,g.at(b))));
            if (!normal_form(r,std::move(pair),candidates,lex).empty()) return false;
        }
    return true;
}

Basis inhomogeneous_parts(const AffineRing &r, const Basis &rows, const JsonValue &grading) {
    Powers weights;
    for (const auto &weight : grading)
        weights.emplace_back(weight.asString(),10);
    if (weights.size() != r.names.size())
        throw std::invalid_argument("Supply one grading weight per variable.");
    Basis components;
    for (const auto &g : rows) {
        std::map<mpz_class,Poly> parts;
        for (const auto &[e,c] : g)
            parts[std::inner_product(e.begin(),e.end(),weights.begin(),mpz_class(0))].emplace(e,c);
        if (parts.size() > 1)
            for (auto &[degree,part] : parts)
                components.push_back(std::move(part));
    }
    return components;
}

JsonValue ring_presentation_operation(const JsonValue &q) {
    auto descriptor = q["coefficient_field"];
    auto p = descriptor["kind"] == "rational" ? nullptr : std::make_unique<Field>(descriptor["characteristic"].asString());
    AffineRing r{p.get(), resolution_variables(q["variables"],true), p ? read_extension(descriptor,*p) : nullptr};
    auto relations = read_basis(r,q["relations"]);
    auto action = q["action"].asString();
    if (action == "kernel") {
        auto names = resolution_variables(q["source_variables"],true);
        auto rows = map_kernel(r,names,relations,read_basis(r,q["images"]));
        return texts(AffineRing{p.get(),names,r.extension},rows);
    }
    auto rows = read_basis(r,q["generators"]);
    bool lex = q["order"] == "lex";
    bool marked = q.get("coefficient_axis",false).asBool();
    if (marked && r.names.empty())
        throw std::invalid_argument("A marked presentation needs a coefficient variable.");
    if (action == "reduce" || action == "contains") {
        rows.insert(rows.end(), relations.begin(), relations.end());
        auto basis = ordered_basis(r, rows, lex, marked);
        auto remainder = normal_form(r, r.read(q["polynomial"].asString()), basis, lex, marked);
        if (action == "contains")
            return remainder.empty();
        return r.text(remainder);
    }
    if (marked && (action == "standard" || action == "standard-local" || action == "standardize")) {
        auto lifted = ordered_basis(r,relations,lex,true);
        lifted.insert(lifted.end(),rows.begin(),rows.end());
        auto target = action == "standard-local" ? read_basis(r,q["contraction"]) : lifted;
        target.insert(target.end(),relations.begin(),relations.end());
        auto basis = ordered_basis(r,target,lex,true);
        if (action == "standardize") return texts(r,basis);
        auto geometric_head = [&](const Poly &f) {
            auto h = head_of(f,lex,true);
            h.pop_back();
            return h;
        };
        // Over K every nonzero leading coefficient is a unit. Omit rows
        // that vanish on imposing the minimal polynomial before testing heads.
        auto modulus = r.read(q["modulus"].asString());
        if (modulus.empty()) throw std::invalid_argument("Missing coefficient modulus.");
        for (const auto &g : basis) {
            auto row = r.remainder(g,{modulus});
            if (row.empty()) continue;
            const auto head = geometric_head(row);
            if (std::none_of(lifted.begin(),lifted.end(),[&](const Poly &f){
                    auto reduced = r.remainder(f,{modulus});
                    return !reduced.empty() && local::monomial_divides(geometric_head(reduced),head);
                })) return false;
        }
        return true;
    }
    if (action == "standard-local") {
        auto lifted = ordered_basis(r,relations,lex);
        rows.insert(rows.end(),lifted.begin(),lifted.end());
        auto contracted = ordered_basis(r,read_basis(r,q["contraction"]),lex);
        for (const auto &g : contracted)
            if (std::none_of(rows.begin(),rows.end(),[&](const Poly &f){
                    return !f.empty() && local::monomial_divides(local::global_head(f,lex),local::global_head(g,lex));
                })) return false;
        return true;
    }
    if (action == "standard")
        return standard_generators(r,rows,relations,lex);
    if (action == "standardize") {
        rows.insert(rows.end(),relations.begin(),relations.end());
        auto basis = ordered_basis(r, rows, lex);
        if (r.field && !relations.empty()) {
            // In a quotient, the reduced preimage rows with heads outside
            // the relation initial ideal already have normal tails.
            auto defining = ordered_basis(r, relations, lex);
            basis.erase(std::remove_if(basis.begin(), basis.end(), [&](const Poly &g) {
                const auto &head = local::global_head(g, lex);
                return std::any_of(defining.begin(), defining.end(), [&](const Poly &relation) {
                    return local::monomial_divides(local::global_head(relation, lex), head);
                });
            }), basis.end());
        }
        return texts(r, basis);
    }
    if (action != "homogeneous")
        throw std::invalid_argument("Unknown ideal predicate.");
    auto components = inhomogeneous_parts(r, rows, q["grading"]);
    if (components.empty())
        return true;
    rows.insert(rows.end(),relations.begin(),relations.end());
    const auto basis = r.basis(rows);
    return std::all_of(components.begin(),components.end(),[&](const Poly &g){return r.remainder(g,basis).empty();});
}
}
