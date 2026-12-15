// Local Bernstein–Sato polynomials and nearby monodromy witnesses.
#include "monodromy_local_b.hpp"
#include "bernstein_factors.hpp"
#include "bernstein_fibre.hpp"
#include "bernstein_lattice.hpp"
#include "monodromy_weyl.hpp"
#include "local_monomial.hpp"
#include "primary_decomposition.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <set>

namespace atlas::monodromy {
namespace {
using namespace sparse_json;
using monodromy_weyl::Annihilator;

// A coordinate monomial times a local unit has the local b-function
// product over all i and 1 <= j <= a_i of (s + j/a_i). A smooth
// equation is the same calculation with one exponent equal to 1.
std::optional<Powers> coordinate_model(const Terms& f, const Row& point) {
    Powers powers = f.begin()->first;
    for (const auto& [e, c] : f)
        for (size_t j = 0; j < e.size(); ++j) powers[j] = std::min(powers[j], e[j]);
    Terms residual;
    for (const auto& [e, c] : f) {
        auto m = e;
        for (size_t j = 0; j < e.size(); ++j) m[j] -= powers[j];
        residual.emplace(std::move(m), c);
    }
    if (bernstein::is_unit(residual, point)) {
        for (size_t j = 0; j < point.size(); ++j)
            if (point[j]) powers[j] = 0;
        return powers;
    }
    if (std::all_of(point.begin(), point.end(), [](const Q& q) { return !q; }))
        for (const auto& [e, c] : f)
            if (local::total_degree(e) == 1) return Powers{1};
    return std::nullopt;
}

Z monomial_multiplicity(const Powers& powers, const Q& alpha) {
    if (alpha < -1 || alpha >= 0) return 0;
    Z result = 0;
    for (const Z& e : powers)
        if (e > 0 && mpz_divisible_p(e.get_mpz_t(), alpha.get_den_mpz_t())) ++result;
    return result;
}

using PlanePowers = std::set<std::pair<Z, Z>>;

// Write f = F + w^a U for each coordinate w, with F independent of w.
// If g^b exactly divides F and g does not divide U|_{w=0}, then on a
// dense open of w=g=0 the two units can be absorbed into w and g.
// The local b-function there divides the one at the origin when g(0)=0.
PlanePowers transverse_plane_powers(const Terms& f, size_t width) {
    PlanePowers models;
    if (width < 2 || width > 8 || f.size() > 256) return models;
    for (size_t w = 0; w < width; ++w) {
        Z a = 0;
        for (const auto& [e, c] : f)
            if (e[w] > 0 && (a == 0 || e[w] < a)) a = e[w];
        if (a < 2) continue;
        Terms slice, leading;
        for (const auto& [e, c] : f) {
            if (e[w] == 0) slice.emplace(e, c);
            if (e[w] == a) {
                Powers base = e;
                base[w] = 0;
                leading.emplace(std::move(base), c);
            }
        }
        if (slice.empty()) continue;
        try {
            primary::CertificateBudget budget(16000);
            for (const auto& [g, b] : primary::factors(slice, width)) {
                if (b >= 2 && !g.count(Powers(width)) && !primary::member_lex(leading, {g}))
                    models.emplace(a, b);
            }
        } catch (const std::runtime_error&) {
            // A declined factorization leaves the Weyl test available.
        }
    }
    return models;
}

bool transverse_plane_root(const PlanePowers& models, const Q& alpha) {
    // The reduced b-roots of u^a+v^b are -(i/a+j/b), 0<i<a, 0<j<b.
    for (const auto& [a, b] : models) {
        const Q scaled = -alpha * b;
        for (Z j = 1; j < b; ++j) {
            const Q i = (scaled - j) * a / b;
            if (i.get_den() == 1 && i > 0 && i < a) return true;
        }
    }
    return false;
}

using Roots = std::map<Q, Z>;

void add_coordinate_roots(Roots& orders, const Powers& powers) {
    for (const Z& e : powers)
        for (Z i = 1; i <= e; ++i) ++orders[-Q(i) / e];
}

Terms nonzero_input(const Terms& terms, size_t width) {
    Terms f;
    for (const auto& [powers, c] : terms) {
        if (powers.size() != width) throw std::invalid_argument("Invalid polynomial dimension.");
        if (c != 0) f.emplace(powers, c);
    }
    if (f.empty()) throw std::invalid_argument("A Bernstein–Sato polynomial requires a nonzero polynomial.");
    return f;
}

Roots scalar_roots(const Annihilator& ann, bool homogeneous, const Row& point) {
    // At a homogeneous input every local equation at 0 holds on a
    // neighbourhood meeting every scaling orbit. Otherwise a global
    // root need not occur at 0, even with its multiplicity reduced.
    Roots result;
    for (const auto& [factor, power] : primary::factors(ann.global_polynomial(), 1)) {
        if (factor.empty() || factor.rbegin()->first != Powers{1})
            throw std::logic_error("Expected rational linear Bernstein factors.");
        auto it = factor.find(Powers{0});
        const Q root = it == factor.end() ? Q(0) : Q(-it->second / factor.rbegin()->second);
        const Z local = homogeneous ? power : ann.local_multiplicity(root, point);
        if (local) result[root] = local;
    }
    return result;
}

// The polynomial and the marked point always travel through the
// same coordinate permutation. In the PBW order, early coordinates
// win reverse-lex ties. Prefer sparse partial derivatives there and
// leave variables with a common factor across many terms until later.
void order_coordinates(bernstein::Germ& germ, std::vector<Terms>* ideal = nullptr) {
    const size_t n = germ.point.size();
    if (n < 2) return;
    std::vector<size_t> count(n), axes(n);
    Powers degree(n);
    for (const auto& [e,c] : germ.f) {
        for (size_t j = 0; j < n; ++j) if (e[j]) {
            ++count[j];
            degree[j] = std::max(degree[j],e[j]);
        }
    }
    std::iota(axes.begin(),axes.end(),0);
    std::stable_sort(axes.begin(),axes.end(),[&](size_t a, size_t b) {
        if (count[a] != count[b]) return count[a] < count[b];
        return degree[a] > degree[b];
    });
    if (std::is_sorted(axes.begin(),axes.end())) return;
    auto reorder = [&](Terms& g) {
        Terms result;
        for (const auto& [e,c] : g) {
            Powers reordered;
            reordered.reserve(n);
            for (size_t i : axes) reordered.push_back(e[i]);
            result.emplace(std::move(reordered),c);
        }
        g.swap(result);
    };
    reorder(germ.f);
    if (ideal) for (auto& g : *ideal) reorder(g);
    Row point;
    for (size_t i : axes) point.push_back(germ.point[i]);
    germ.point.swap(point);
}

// For germs in independent coordinates the local polynomial is the
// product of the local polynomials (Shi–Zuo). Keep each annihilator
// alive for all requested roots, including the nearby eigenvalue test.
struct LocalProduct {
    struct Factor {
        bernstein::Germ germ;
        std::optional<Powers> axes;
        std::unique_ptr<Annihilator> ann;
        std::optional<Roots> cache;
        bool relative = false;

        const Annihilator& annihilator() {
            if (!ann) ann = std::make_unique<Annihilator>(germ.f, germ.point.size());
            return *ann;
        }

        const Roots& power_roots() {
            if (!cache) cache = annihilator().local_power_multiplicities(germ.power, germ.point);
            return *cache;
        }

        void prepare() {
            if (germ.power != 1 || ann || cache) return;
            cache = bernstein::isolated_roots(germ.f,germ.point);
            if (!cache) {
                cache = bernstein::relative_roots(germ.f,germ.point);
                relative = cache.has_value();
            }
        }

        Z order(const Q& root, bool presence_only) {
            if (axes) return monomial_multiplicity(*axes, root);
            if (presence_only && root == -1) return 1;
            prepare();
            // The one-step orders bound the power order from below
            // by their maximum and from above by their sum. Only an
            // overlap needs the shift calculation.
            if (!cache) {
                Z hit = 0;
                Q a = root * germ.power;
                for (unsigned long j = 0; j < germ.power && a < 0; ++j, ++a) {
                    if (a < -Z(germ.point.size())) continue;
                    Z next = a == -1 ? 1 : 0;
                    if (presence_only && next) return 1;
                    if (hit && next) return power_roots().at(root);
                    next += annihilator().local_multiplicity(a, germ.point, presence_only || hit != 0);
                    if (!next) continue;
                    if (presence_only) return 1;
                    if (hit) return power_roots().at(root);
                    hit = next;
                }
                return hit;
            }
            auto it = cache->find(root);
            return it == cache->end() ? Z(0) : it->second;
        }
    };
    std::vector<Factor> parts;
    const char* method = "weyl";

    LocalProduct(const Terms& f, const Row& point) {
        auto groups = bernstein::independent_factors(f, point);
        if (!groups.empty()) method = "tensor";
        if (groups.size() == 1 && groups.front().power > 1) method = "power";
        if (groups.empty()) groups.push_back({f, point});
        for (auto& g : groups) {
            bernstein::pair_squares(g.f, g.point);
            auto axes = coordinate_model(g.f, g.point);
            if (axes) {
                if (groups.size() == 1 && g.power == 1) method = "tensor";
                for (auto& e : *axes) e *= g.power;
            } else order_coordinates(g);
            parts.push_back({std::move(g), std::move(axes), nullptr, std::nullopt});
        }
    }

    Z order(const Q& root, bool presence_only = false) {
        Z power = 0;
        for (auto& part : parts) {
            if (root >= 0 || root < -Z(part.germ.point.size())) continue;
            power += part.order(root, presence_only);
            if (presence_only && power) return 1;
        }
        return power;
    }

    Roots roots() {
        Roots result;
        for (auto& part : parts) {
            if (part.axes) {
                add_coordinate_roots(result, *part.axes);
                continue;
            }
            if (part.germ.power > 1) {
                for (const auto& [root, power] : part.power_roots()) result[root] += power;
                continue;
            }
            part.prepare();
            if (part.cache) {
                for (const auto& [root, power] : *part.cache) result[root] += power;
                continue;
            }
            const auto& f = part.germ.f;
            const auto& point = part.germ.point;
            const auto degree0 = local::total_degree(f.begin()->first);
            const bool homogeneous = std::all_of(point.begin(), point.end(), [](const Q& q) { return !q; })
                && std::all_of(f.begin(), f.end(), [&](const auto& term) {
                    return local::total_degree(term.first) == degree0;
                });
            for (const auto& [root, power] : scalar_roots(part.annihilator(), homogeneous, point))
                result[root] += power;
            ++result[-1];
        }
        return result;
    }
};

// The coefficient is much smaller than the full germ. Cache the
// equations of each shift and reuse the factor annihilators in the
// presence of overlapping integral translates.
struct FibreCoefficient {
    std::optional<Powers> axes;
    std::optional<LocalProduct> product;
    std::optional<Roots> base;
    std::map<unsigned long,Roots> cache;

    FibreCoefficient(const Terms& f, const Row& point) : axes(coordinate_model(f,point)) {
        if (!axes) product.emplace(f,point);
    }

    bool expandable() const {
        Z total;
        if (axes) for (const auto& k : *axes) total += k;
        return total <= 100000;
    }

    const Roots& ordinary() {
        if (!base) {
            if (axes) add_coordinate_roots(base.emplace(),*axes);
            else base = product->roots();
        }
        return *base;
    }

    Roots shifted(unsigned long h) {
        const auto& b = ordinary();
        if (h == 1) return b;
        Roots result;
        bool overlap = false;
        for (const auto& [root,e] : b)
            for (unsigned long j = 0; j < h; ++j)
                if (!result.try_emplace(root-j,e).second) overlap = true;
        if (!overlap) return result;

        // Only a collision needs a lift. A block which was already
        // a power g^m now uses the shift by mh for g.
        result.clear();
        for (auto& part : product->parts) {
            if (part.axes) {
                for (const auto& e : *part.axes)
                    for (Z i=1; i<=h*e; ++i) ++result[-Q(i)/e];
            } else {
                const auto m = part.germ.power;
                if (m > std::numeric_limits<unsigned long>::max()/h)
                    throw std::overflow_error("Bernstein power shift too large.");
                for (const auto& [root,e] :
                     part.annihilator().local_power_multiplicities(m*h,part.germ.point))
                    result[root*h] += e;
            }
        }
        return result;
    }

    const Roots& reduced(unsigned long h) {
        auto [it,fresh] = cache.try_emplace(h);
        auto& table = it->second;
        if (fresh) {
            table = shifted(h);
            for (unsigned long i=1; i<=h; ++i) {
                auto p = table.find(-Q(i));
                if (p == table.end()) throw std::logic_error("A Bernstein shift lacks a universal factor.");
                if (--p->second == 0) table.erase(p);
            }
        }
        return table;
    }

    Z order(unsigned long h, const Q& T) {
        if (axes) {
            if (T >= 0 || T < -Q(h)) return 0;
            Z e;
            for (const auto& k : *axes)
                if (k && mpz_divisible_p(k.get_mpz_t(),T.get_den_mpz_t())) ++e;
            return e;
        }
        const auto& table = reduced(h);
        auto it = table.find(T);
        Z e = it == table.end() ? Z(0) : it->second;
        if (T.get_den() == 1 && T < 0 && T >= -Q(h)) ++e;
        return e;
    }
};

// The coefficient may be based at any zero. Fibre coordinates must
// vanish at the point, which is exactly the critical section.
std::optional<power_fibre::Model> fibre_at(const Terms& f, const Row& point, Row& marked) {
    auto m = power_fibre::split(f,point.size());
    if (!m) return {};
    for (auto i : m->axes) if (point[i]) return {};
    for (auto i : m->base) marked.push_back(point[i]);
    if (bernstein::is_unit(m->coefficient,marked)) return {};
    return m;
}

std::optional<Roots> fibre_orders(const Terms& f, const Row& point, const Roots* selected) {
    Row marked;
    auto model = fibre_at(f,point,marked);
    if (!model) return {};
    FibreCoefficient coefficient(model->coefficient,marked);
    return power_fibre::polynomial(*model,coefficient,selected);
}

// A product in independent coordinate spaces gives a tensor product
// over Q[s] before and after quotienting by the point ideals. Thus
// the scalar ideal of the quotient is the sum of the factor ideals.
// An unused coordinate annihilates the entire quotient.
Roots point_orders(const Terms& f, const Row& point, std::string& method) {
    auto monomial = [](const Powers& powers, size_t width) -> Roots {
        if (powers.size() != width || powers.empty() || !powers[0]) return {};
        for (const Z& e : powers) if (e != powers[0]) return {};
        return {{-Q(1)/powers[0],1}};
    };
    if (auto model = coordinate_model(f,point)) {
        method = "coordinate";
        return monomial(*model,point.size());
    }

    Row marked;
    if (auto model = fibre_at(f,point,marked)) {
        method = "power-fibre";
        if (model->base.size()+model->axes.size() < point.size()) return {};
        // In the zero coset the point ideal removes every nonconstant
        // monomial. When all mixed exponents exceed one, the derivative
        // at a smooth base point also removes the last generator.
        bool omit_smooth = marked.size() == 1 &&
            std::none_of(model->mixed.begin(),model->mixed.end(),[](const Z& a) { return a == 1; });
        Roots result;
        Q offset = power_fibre::shift(*model,Powers(model->axes.size()));
        std::string base_method;
        for (const auto& [root,e] : point_orders(model->coefficient,marked,base_method))
            if (!omit_smooth || root != -1) result[model->gap*root-offset] = e;
        return result;
    }
    LocalProduct product(f,point);
    method = product.method;
    size_t variables = 0;
    for (const auto& factor : product.parts) variables += factor.germ.point.size();
    if (variables < point.size()) return {};

    Roots result;
    bool first = true;
    for (auto& factor : product.parts) {
        const auto& germ = factor.germ;
        Roots orders;
        if (factor.axes) {
            orders = monomial(*factor.axes,germ.point.size());
        } else {
            auto lattice = bernstein::isolated_roots(germ.f,germ.point,true);
            const bool isolated = lattice.has_value();
            if (!lattice) lattice = bernstein::relative_roots(germ.f,germ.point,true);
            if (lattice) {
                if (method == "weyl") method = isolated ? "brieskorn" : "relative";
                for (const auto& [root,power] : *lattice) orders[root/germ.power] = power;
            } else {
                bool symbols = false;
                const auto p = factor.annihilator().point_polynomial(germ.point,&symbols);
                if (symbols && method == "weyl") method = "symbols";
                if (p.rbegin()->first[0] > 0) {
                    for (const auto& [linear,power] : primary::factors(p,1)) {
                        if (linear.empty() || linear.rbegin()->first != Powers{1} || !linear.count(Powers{0}))
                            throw std::logic_error("Expected rational linear point quotient factors.");
                        const Q root = -linear.at(Powers{0}) / linear.rbegin()->second;
                        orders[root/germ.power] = power;
                    }
                }
            }
        }
        if (first) {
            result = std::move(orders);
            first = false;
        } else {
            for (auto it = result.begin(); it != result.end();) {
                auto p = orders.find(it->first);
                if (p == orders.end()) it = result.erase(it);
                else {
                    it->second = std::min(it->second,p->second);
                    ++it;
                }
            }
        }
        if (result.empty()) break;
    }
    return result;
}

// On x^a the Euler fields isolate each term x^b of every generator.
// The scalar for that term has factors s+j/a_i, 1 <= j <= b_i,
// for the positive a_i. Take their gcd, including the row b=a.
class CoordinateQuotient {
    using Keys = std::set<Z,std::greater<Z>>;
    const Powers& axes;
    std::set<Powers> rows;

    Z order(const Z& denominator, const Q& bound) const {
        Z result = axes.size();
        for (const auto& b : rows) {
            Z count = 0;
            for (size_t i = 0; i < axes.size(); ++i)
                if (axes[i] && mpz_divisible_p(axes[i].get_mpz_t(),denominator.get_mpz_t()) &&
                    bound*axes[i] <= b[i]) ++count;
            result = std::min(result,count);
            if (!result) break;
        }
        return result;
    }

    // The active grids have denominators a_i. Closing under gcd gives
    // all intersections, without enumerating their rational points.
    Keys grids() const {
        Keys result;
        for (const auto& a : axes) if (a && !result.count(a)) {
            Keys more{a};
            for (const auto& d : result) {
                Z g;
                mpz_gcd(g.get_mpz_t(),d.get_mpz_t(),a.get_mpz_t());
                more.insert(g);
            }
            result.insert(more.begin(),more.end());
        }
        return result;
    }

    static Z floor_product(const Q& value, const Z& d) {
        return value.get_num()*d/value.get_den();
    }

public:
    CoordinateQuotient(const Powers& powers, const std::vector<Terms>& generators)
        : axes(powers), rows{powers} {
        for (const auto& g : generators)
            for (const auto& [e,c] : g) if (c) {
                Powers b(e);
                for (size_t i = 0; i < axes.size(); ++i) b[i] = std::min(b[i],axes[i]);
                rows.insert(std::move(b));
            }
    }

    Z compute(Roots& orders, Json::Value& out, bool complete) const {
        if (!complete) {
            for (auto& [root,e] : orders)
                if (root < 0 && root >= -1) e = order(root.get_den(),-root);
            return 0;
        }
        const auto denominators = grids();
        std::set<Q> cuts;
        for (const auto& b : rows)
            for (size_t i = 0; i < axes.size(); ++i)
                if (b[i]) cuts.insert(Q(b[i])/axes[i]);

        // On each interval the multiplicity only depends on the set
        // of grids containing the point. Invert the containment sums
        // in descending order and count each signed range exactly.
        struct Range { Z first, last, denominator, power; };
        std::vector<Range> ranges;
        Q left = 0;
        Z degree = 0;
        for (const auto& right : cuts) {
            std::map<Z,Z> weights;
            for (const auto& d : denominators) {
                Z weight = order(d,right);
                for (const auto& [larger,c] : weights)
                    if (mpz_divisible_p(larger.get_mpz_t(),d.get_mpz_t())) weight -= c;
                if (!weight) continue;
                weights.emplace(d,weight);
                Z first = floor_product(left,d)+1, last = floor_product(right,d);
                if (first > last) continue;
                degree += (last-first+1)*weight;
                ranges.push_back({std::move(first),std::move(last),d,std::move(weight)});
            }
            left = right;
        }
        if (degree > 10000) {
            out["ranges"] = Json::arrayValue;
            for (const auto& r : ranges)
                out["ranges"].append(strings(Powers{r.first,r.last,r.denominator,r.power}));
        } else {
            // A nonzero weight requires positive multiplicity on the
            // entire range. Thus each loop is bounded by the degree.
            for (const auto& r : ranges)
                for (Z j = r.first; j <= r.last; ++j)
                    orders[-Q(j)/r.denominator] += r.power;
        }
        return degree;
    }
};

Roots requested_orders(const Json::Value& roots) {
    if (!roots.isNull() && !roots.isArray())
        throw std::invalid_argument("Expected a list of rational root values.");
    Roots orders;
    for (const auto& item : roots) {
        Q x(item.asString(), 10);
        if (!x.get_den()) throw std::invalid_argument("Zero denominator in Bernstein root.");
        x.canonicalize();
        orders.emplace(x, 0);
    }
    return orders;
}

Json::Value encode_orders(Json::Value out, const Roots& orders, const Z& degree) {
    if (out["complete"].asBool()) out["degree"] = degree.get_str();
    out["roots"] = Json::arrayValue;
    out["multiplicities"] = Json::objectValue;
    for (const auto& [root, power] : orders) {
        if (power) out["roots"].append(root.get_str());
        out["multiplicities"][root.get_str()] = power.get_str();
    }
    return out;
}

}  // namespace

Json::Value bernstein_sato(const Terms& terms, size_t width, const Json::Value& roots,
                           const Json::Value& coordinates) {
    const auto point = coordinates.isNull() ? Row(width) : read_row(coordinates);
    if (point.size() != width) throw std::invalid_argument("Invalid Bernstein point dimension.");
    const Terms f = nonzero_input(terms, width);
    const bool complete = roots.isNull();
    auto orders = requested_orders(roots);
    Json::Value out(Json::objectValue);
    out["complete"] = complete;
    out["progressions"] = Json::arrayValue;
    Z degree = 0;
    if (const auto powers = coordinate_model(f, point)) {
        out["method"] = "coordinate";
        if (complete) {
            for (const Z& e : *powers) degree += e;
            if (degree > 10000) {
                // A finite product description keeps the result exact at
                // arbitrarily wide exponents without allocating one row per root.
                for (const Z& e : *powers)
                    if (e > 0) out["progressions"].append(e.get_str());
            } else {
                add_coordinate_roots(orders, *powers);
            }
        } else {
            for (auto& [root, power] : orders) power = monomial_multiplicity(*powers, root);
        }
    } else if (auto fibre = fibre_orders(f,point,complete ? nullptr : &orders)) {
        orders = std::move(*fibre);
        out["method"] = "power-fibre";
        if (complete) for (const auto& [root,e] : orders) degree += e;
    } else {
        LocalProduct product(f, point);
        if (complete) {
            orders = product.roots();
            for (const auto& [root, power] : orders) degree += power;
        } else {
            for (auto& [root, power] : orders) power = product.order(root);
        }
        const bool lattice = std::string(product.method) == "weyl" && product.parts[0].cache.has_value();
        out["method"] = lattice ? (product.parts[0].relative ? "relative" : "brieskorn") : product.method;
    }
    return encode_orders(std::move(out),orders,degree);
}

Json::Value bernstein_quotient(const Terms& terms, size_t width, const Json::Value& generators,
                               const Json::Value& roots, const Json::Value& coordinates) {
    auto point = coordinates.isNull() ? Row(width) : read_row(coordinates);
    if (point.size() != width) throw std::invalid_argument("Invalid Bernstein point dimension.");
    if (!generators.isArray()) throw std::invalid_argument("Expected a list of ideal generators.");
    auto f = nonzero_input(terms,width);
    auto orders = requested_orders(roots);
    const bool complete = roots.isNull();
    Json::Value out(Json::objectValue);
    out["complete"] = complete;
    out["progressions"] = Json::arrayValue;
    out["method"] = "unit";
    std::vector<Terms> ideal;
    for (const auto& g : generators) {
        auto row = read_terms(g,width);
        if (!row.empty() && row != f) ideal.push_back(std::move(row));
    }
    if (ideal.empty()) return bernstein_sato(f,width,roots,coordinates);
    if (bernstein::is_unit(f,point) || std::any_of(ideal.begin(),ideal.end(),
        [&](const Terms& g) { return bernstein::is_unit(g,point); }))
        return encode_orders(std::move(out),orders,0);

    if (const auto powers = coordinate_model(f,point); powers && powers->size() == width) {
        out["method"] = "coordinate";
        const Z degree = CoordinateQuotient(*powers,ideal).compute(orders,out,complete);
        return encode_orders(std::move(out),orders,degree);
    }
    if (bernstein::spans_point_ideal(f,ideal,point)) {
        std::string method;
        const auto all = point_orders(f,point,method);
        out["method"] = method;
        if (complete) orders = all;
        else for (auto& [root,e] : orders) {
            auto pos = all.find(root);
            if (pos != all.end()) e = pos->second;
        }
        Z degree = 0;
        for (const auto& [root,e] : orders) degree += e;
        return encode_orders(std::move(out),orders,degree);
    }

    bernstein::Germ germ{std::move(f),std::move(point)};
    order_coordinates(germ,&ideal);
    Annihilator ann(germ.f,width,ideal);
    out["method"] = "weyl";
    Z degree = 0;
    if (complete) {
        orders = scalar_roots(ann,false,germ.point);
        for (const auto& [root,e] : orders) degree += e;
    } else {
        for (auto& [root,e] : orders) e = ann.local_multiplicity(root,germ.point);
    }
    return encode_orders(std::move(out),orders,degree);
}

Json::Value bernstein_point_quotient(const Terms& terms, size_t width,
                                     const Json::Value& coordinates) {
    const auto point = coordinates.isNull() ? Row(width) : read_row(coordinates);
    if (!width || point.size() != width)
        throw std::invalid_argument("The point quotient requires a positive ambient dimension.");
    std::string method;
    const auto orders = point_orders(nonzero_input(terms,width),point,method);
    Json::Value out(Json::objectValue);
    out["complete"] = true;
    out["method"] = method;
    out["progressions"] = Json::arrayValue;
    Z degree = 0;
    for (const auto& [root,power] : orders) degree += power;
    return encode_orders(std::move(out),orders,degree);
}

Json::Value local_eigenvalues(const sparse_json::Terms& terms, std::size_t width,
                              const Json::Value& values) {
    using namespace sparse_json;
    if (!values.isArray()) throw std::invalid_argument("Expected an array of rational poles.");
    const Terms f = nonzero_input(terms, width);
    const auto model = coordinate_model(f, Row(width));
    const auto transverse = model ? PlanePowers{} : transverse_plane_powers(f, width);
    std::optional<LocalProduct> product;
    std::map<Q, Json::Value> by_residue;
    Json::Value result(Json::objectValue);
    for (const auto& value : values) {
        const std::string key = value.asString();
        Q slope(key, 10);
        if (slope.get_den() == 0) throw std::invalid_argument("Zero denominator in monodromy pole.");
        slope.canonicalize();
        Z remainder;
        mpz_fdiv_r(remainder.get_mpz_t(), slope.get_num_mpz_t(), slope.get_den_mpz_t());
        const Q residue(remainder, slope.get_den());
        auto [found, inserted] = by_residue.try_emplace(residue);
        if (inserted) {
            auto& decision = found->second;
            decision["root"] = Json::nullValue;
            decision["tested_roots"] = Json::arrayValue;
            // Saito, On microlocal b-function, Prop. 0.3 and Thm. 0.4:
            // all local roots lie in [-width,0), including the ordinary -1.
            // Malgrange--Kashiwara identifies their exponentials with the
            // union of Milnor cohomology eigenvalues in the germ.
            Q alpha = residue - 1;
            std::optional<Roots> fibre;
            bool tried_fibre = false;
            for (std::size_t shift = 0; shift < width; ++shift, --alpha) {
                decision["tested_roots"].append(alpha.get_str());
                bool present = model ? monomial_multiplicity(*model, alpha) != 0 : transverse_plane_root(transverse, alpha);
                if (!model && !present && !tried_fibre) {
                    Roots queries;
                    for (size_t j=shift; j<width; ++j) queries.emplace(alpha+shift-j,0);
                    fibre = fibre_orders(f,Row(width),&queries);
                    tried_fibre = true;
                }
                if (fibre) present = fibre->at(alpha) != 0;
                else if (!model && !present) {
                    if (!product) product.emplace(f, Row(width));
                    present = product->order(alpha, true) != 0;
                }
                if (present) {
                    decision["root"] = alpha.get_str();
                    break;
                }
            }
        }
        result[key] = found->second;
    }
    return result;
}

}  // namespace atlas::monodromy
