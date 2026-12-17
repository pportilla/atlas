// Incidence of prime strata of arbitrary affine charts. The chart transports
// service requests to the existing absolute decomposition, Euler and SNC
// kernels. All geometric decisions and the ordered face map are made here.
#include "chart_transition.hpp"
#include "surface_curves.hpp"
#include "curve_intersection.hpp"
#include "component_partition.hpp"
#include "local_io.hpp"
#include "local_monomial.hpp"
#include "groebner.hpp"
#include "membership_certificate.hpp"
#include "primary_decomposition.hpp"
#include "quotient_ring.hpp"
#include "rational_sparse_json.hpp"
#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <tuple>

extern "C" char* atlas_ideal(const char*, size_t) noexcept;
extern "C" void atlas_groebner_release(char*) noexcept;

namespace {
using namespace atlas::local;
namespace primary = atlas::primary;
namespace transition = atlas::transition;
using V = Json::Value;
using Names = std::vector<std::string>;
using Section = std::pair<unsigned, std::string>;
using Piece = std::pair<Section, Basis>;
using Group = std::vector<Piece>;
using Groups = std::vector<Group>;
using Callback = const char *(*)(const char *);
using Ring = atlas::quotient_ring::Ring;

V array() {
    return V(Json::arrayValue);
}
template <class T> V list(const std::vector<T> &items) {
    V out = array();
    for (const auto &item : items)
        out.append(item);
    return out;
}
V rows(const Basis &ideal) {
    V out = array();
    for (const auto &f : ideal)
        out.append(encode_row(f));
    return out;
}
Basis parse(const V &encoded, size_t width) {
    Basis out;
    for (const auto &row : encoded)
        out.push_back(decode_row(row.asString(), width));
    return out;
}
Basis append(Basis a, const Basis &b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
template <class T> std::vector<T> unique(const std::vector<T> &v) {
    std::vector<T> out;
    std::set<T> used;
    for (const auto &x : v)
        if (used.insert(x).second)
            out.push_back(x);
    return out;
}
Polynomial axis(size_t i, size_t width) {
    Powers p(width);
    p.at(i) = 1;
    return {{p, 1}};
}
Polynomial unit(size_t width) {
    return {{Powers(width), 1}};
}
Polynomial mapped(const Polynomial &f, const std::vector<size_t> &axes, size_t width) {
    Polynomial out;
    for (const auto &[p, c] : f) {
        Powers q(width);
        for (size_t j = 0; j < p.size(); ++j)
            q.at(axes.at(j)) += p[j];
        out[q] += c;
        if (out[q] == 0)
            out.erase(q);
    }
    return out;
}
Polynomial difference(Polynomial a, const Polynomial &b) {
    for (const auto &[p, c] : b) {
        a[p] -= c;
        if (a[p] == 0)
            a.erase(p);
    }
    return a;
}
bool zero(const Basis &b) {
    return std::all_of(b.begin(), b.end(), [](const auto &f) { return f.empty(); });
}
using Axes = std::vector<size_t>;
Axes interval(size_t start, size_t count) {
    Axes out(count);
    std::iota(out.begin(), out.end(), start);
    return out;
}
struct Chart {
    unsigned width;
    Basis ambient, owned, projections, repair_map;
    // Names of the base coordinates in the order of `projections`.
    Names names;
    std::vector<Basis> holes;
    std::vector<std::pair<std::string, Basis>> strict, boundary;
    int theta, parent;
    unsigned field_degree;
    // Each prime can be used as a parent face and in many removed-open tests.
    std::map<Basis, Ring> rings;
    std::map<Basis, Basis> grevlex;
    explicit Chart(const V &x)
        : width(x["width"].asUInt()), ambient(parse(x["ambient"], width)), owned(parse(x["owned"], width)),
          projections(parse(x["maps"], width)), repair_map(parse(x["repair"], width)),
          theta(x["theta"].asInt()), parent(x["parent"].asInt()), field_degree(x.get("field_degree", 1).asUInt()) {
        for (const auto &name : x["coordinates"])
            names.push_back(name.asString());
        for (const auto &hole : x["holes"])
            holes.push_back(parse(hole, width));
        for (const auto &f : x["components"])
            (f[2].asBool() ? strict : boundary).emplace_back(f[0].asString(), parse(f[1], width));
    }
    Ring &quotient(const Basis &ideal) {
        return rings.try_emplace(ideal, ideal, width, true).first->second;
    }
    bool contains(const Basis &ideal, const Basis &equations) {
        if (equations.empty())
            return true;
        const auto &basis = quotient(ideal).basis();
        return std::all_of(equations.begin(), equations.end(),
                           [&](const auto &f) { return primary::member_lex(f, basis); });
    }
    const Basis &canonical(const Basis &ideal) {
        auto it = grevlex.find(ideal);
        if (it != grevlex.end())
            return it->second;
        return grevlex.emplace(ideal, primary::reduced(ideal, width, false)).first->second;
    }
    bool retained(const Basis &prime) {
        return std::none_of(holes.begin(), holes.end(),
                            [&](const auto &hole) { return contains(prime, hole); });
    }
};

// One nonzero equation of each exceptional ideal of a chart without ambient
// equations: the pivots by which the closed overlaps are saturated.
std::optional<Basis> exceptional_pivots(const Chart &c) {
    Basis out;
    for (const auto &[id, divisor] : c.boundary) {
        auto pivot = std::find_if(divisor.begin(), divisor.end(), [](const auto &f) { return !f.empty(); });
        if (pivot == divisor.end())
            return std::nullopt;
        out.push_back(*pivot);
    }
    return out;
}
// An ordinary chart whose map is an open immersion off its exceptional
// pivots. Its overlaps with other such charts are graphs of the explicit
// transitions, so these replace the closed overlaps.
bool explicit_chart(const Chart &c) {
    if (!c.width || !c.ambient.empty() || c.theta >= 0 || c.projections.size() != c.width)
        return false;
    const auto pivots = exceptional_pivots(c);
    return pivots && transition::open_immersion(c.projections, c.width, *pivots);
}

// The map of a chart on its own coordinates when, over its coefficient field,
// it is an ordinary chart (explicit_chart). A chart with a parameter theta
// qualifies when it is the base change of an ordinary chart over QQ: theta
// occurs in no projection and in no exceptional pivot, and the ambient ideal
// is the irreducible relation of theta alone. Its coordinate ring is then the
// polynomial ring over QQ(theta) in the other coordinates, and base change
// keeps an open immersion, its inverse and reduced fractions: a gcd over QQ
// is the gcd over any extension field.
std::optional<Basis> rational_projections(const Chart &c) {
    if (c.theta < 0)
        return explicit_chart(c) ? std::optional<Basis>(c.projections) : std::nullopt;
    const size_t t = c.theta;
    auto only_theta = [&](const Polynomial &f) {
        return std::all_of(f.begin(), f.end(), [&](const auto &term) {
            for (size_t k = 0; k < term.first.size(); ++k)
                if (k != t && term.first[k] != 0)
                    return false;
            return true;
        });
    };
    auto free = [&](const Polynomial &f) {
        return std::all_of(f.begin(), f.end(), [&](const auto &term) { return term.first[t] == 0; });
    };
    if (c.width < 2 || c.ambient.size() != 1 || !only_theta(c.ambient.front()) || c.projections.size() + 1 != c.width ||
        !std::all_of(c.projections.begin(), c.projections.end(), free))
        return std::nullopt;
    const auto pivots = exceptional_pivots(c);
    if (!pivots || !std::all_of(pivots->begin(), pivots->end(), free))
        return std::nullopt;
    auto drop = [&](const Polynomial &f) {
        Polynomial out;
        for (const auto &[p, coefficient] : f) {
            Powers q;
            for (size_t k = 0; k < p.size(); ++k)
                if (k != t)
                    q.push_back(p[k]);
            out.emplace(std::move(q), coefficient);
        }
        return out;
    };
    Basis projections, own;
    for (const auto &f : c.projections)
        projections.push_back(drop(f));
    for (const auto &f : *pivots)
        own.push_back(drop(f));
    if (!transition::open_immersion(projections, c.width - 1, own))
        return std::nullopt;
    return projections;
}

// The coordinates of chart b as reduced fractions on chart a, given the
// inverse of the map of b on its own coordinates (rational_projections). Both
// charts name the same base coordinates; chart a may have ambient equations.
// The parameter of b is the common coefficient parameter, that of a.
std::optional<transition::Fractions> explicit_transition(const Chart &a, const Chart &b,
                                                         const transition::Fractions &inverse) {
    if (a.projections.size() != a.names.size() || b.names.size() != a.names.size() || (b.theta >= 0 && a.theta < 0))
        return std::nullopt;
    Basis images;
    for (const auto &name : b.names) {
        auto at = std::find(a.names.begin(), a.names.end(), name);
        if (at == a.names.end())
            return std::nullopt;
        images.push_back(a.projections[at - a.names.begin()]);
    }
    try {
        auto composed = transition::compose(inverse, images, a.width);
        if (composed && b.theta >= 0)
            composed->insert(composed->begin() + b.theta, {axis(a.theta, a.width), unit(a.width)});
        return composed;
    } catch (const atlas::Expired &) {
        throw;
    } catch (const std::exception &) {
        return std::nullopt;
    }
}

// The coordinates of a chart with ambient equations as fractions in the base
// coordinates, when its map to the base is birational. A row d(X) u_k - n(X)
// of the graph ideal I + (X - F(u)), in an order that eliminates the other
// coordinates and then compares the degree in u_k, gives u_k = n/d on the
// chart. When no nonzero relation among the base coordinates alone remains
// (the map is dominant), d is nonzero on the chart, which is irreducible.
// A parameter theta may occur only in its minimal polynomial, as for
// rational_projections: the fractions then lie over QQ, and theta is left
// out of them. nullopt otherwise.
std::optional<transition::Fractions> birational_inverse(const Chart &c) {
    const size_t base = c.projections.size();
    if (c.ambient.empty() || !base || base != c.names.size())
        return std::nullopt;
    const bool parameter = c.theta >= 0;
    auto degree_in = [](const Polynomial &f, size_t k) {
        mpz_class out = 0;
        for (const auto &term : f)
            out = std::max(out, mpz_class(term.first[k]));
        return out;
    };
    auto only_theta = [&](const Polynomial &f) {
        return std::all_of(f.begin(), f.end(), [&](const auto &term) {
            for (size_t k = 0; k < term.first.size(); ++k)
                if (static_cast<int>(k) != c.theta && term.first[k] != 0)
                    return false;
            return true;
        });
    };
    auto free = [&](const Polynomial &f) { return !parameter || degree_in(f, c.theta) == 0; };
    Basis ambient;
    size_t minimal = 0;
    for (const auto &f : c.ambient) {
        if (parameter && !f.empty() && only_theta(f)) {
            ++minimal;
            continue;
        }
        if (!free(f))
            return std::nullopt;
        ambient.push_back(f);
    }
    if ((parameter && minimal != 1) || !std::all_of(c.projections.begin(), c.projections.end(), free))
        return std::nullopt;
    Axes own;
    for (size_t k = 0; k < c.width; ++k)
        if (static_cast<int>(k) != c.theta)
            own.push_back(k);
    const size_t m = own.size(), width = m + base;
    transition::Fractions result;
    for (size_t k = 0; k < m; ++k) {
        // The other coordinates first, then u_k, then the base coordinates.
        Axes into(c.width, 0);
        size_t next = 0;
        for (size_t j = 0; j < m; ++j)
            if (j != k)
                into[own[j]] = next++;
        into[own[k]] = m - 1;
        Basis graph;
        for (const auto &f : ambient)
            graph.push_back(mapped(f, into, width));
        for (size_t i = 0; i < base; ++i)
            graph.push_back(difference(axis(m + i, width), mapped(c.projections[i], into, width)));
        std::optional<std::pair<Polynomial, Polynomial>> best;
        for (const auto &f : primary::eliminate_block(graph, width, m - 1)) {
            const auto degree = degree_in(f, m - 1);
            if (degree == 0)
                return std::nullopt;
            if (degree != 1)
                continue;
            Polynomial n, d;
            for (const auto &[p, coefficient] : f) {
                Powers x(p.begin() + m, p.end());
                if (p[m - 1] == 1)
                    d.emplace(std::move(x), coefficient);
                else
                    n.emplace(std::move(x), -coefficient);
            }
            if (!best || n.size() + d.size() < best->first.size() + best->second.size())
                best.emplace(std::move(n), std::move(d));
        }
        if (!best)
            return std::nullopt;
        result.push_back(std::move(*best));
    }
    return result;
}

template <class Visit> void subsets(const Names &keys, size_t size, Visit visit) {
    Names current;
    auto next = [&](auto &&self, size_t pos) -> void {
        if (current.size() == size) {
            visit(current);
            return;
        }
        for (size_t i = pos; i + (size - current.size()) <= keys.size(); ++i) {
            current.push_back(keys[i]);
            self(self, i + 1);
            current.pop_back();
        }
    };
    next(next, 0);
}
template <class P> const Basis *lookup(const P &values, const std::string &name) {
    for (const auto &[label, ideal] : values)
        if (label == name)
            return &ideal;
    return nullptr;
}
std::string join(const Names &keys, const std::string &delimiter) {
    std::string out;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i)
            out += delimiter;
        out += keys[i];
    }
    return out;
}
struct Incomplete {};
struct Driver {
    Callback callback;
    std::vector<Chart> charts;
    int dimension;
    bool intrinsic, absolute, global_boundary_labels;
    V vertices = array(), cells = array();
    using Pair = std::pair<unsigned, unsigned>;
    std::map<Pair, V> transitions, diagonals;
    std::map<Pair, primary::FractionMap> fraction_maps;
    std::map<Piece, std::vector<std::optional<Polynomial>>> images;
    // Explicit transitions of ordinary charts: the certified inverse of each
    // chart map and, for an ordered pair (i, j), the coordinates of chart j
    // as reduced fractions on chart i.
    std::map<unsigned, std::optional<transition::Fractions>> inverses;
    std::map<Pair, std::optional<transition::Fractions>> explicit_maps;
    // Charts with ambient equations: their birational inverse and, for an
    // ordered pair (i, j) with chart i factorial, the coordinates of chart j
    // as reduced fractions on chart i (composite_map).
    std::map<unsigned, std::optional<transition::Fractions>> birational_inverses;
    std::map<Pair, std::optional<transition::Fractions>> composite_maps;
    // For (from, to, k, s, d): the overlap map of coordinate k of chart `to`
    // alone over chart `from`, from its fraction with denominator d, the
    // closed graph saturated by s (coordinate_at).
    std::map<std::tuple<unsigned, unsigned, size_t, Polynomial, Polynomial>, V> coordinate_maps;
    // For one piece: whether the transition to a chart is regular there.
    using Regular = std::map<unsigned, bool>;
    Driver(const V &q, Callback cb)
        : callback(cb), dimension(q["dimension"].asInt()), intrinsic(q["intrinsic"].asBool()),
          absolute(q["absolute"].asBool()), global_boundary_labels(q["global_boundary_labels"].asBool()) {
        charts.reserve(q["charts"].size());
        for (const auto &x : q["charts"])
            charts.emplace_back(x);
    }
    V call(const char *op, unsigned i, V fields = V(Json::objectValue)) const {
        fields["op"] = op;
        fields["i"] = i;
        Json::StreamWriterBuilder writer;
        writer["indentation"] = "";
        const auto text = Json::writeString(writer, fields);
        const char *response = callback(text.c_str());
        if (!response)
            throw std::runtime_error("Chart computation interrupted.");
        V answer;
        std::string error;
        Json::CharReaderBuilder parser;
        std::istringstream input(response);
        if (!Json::parseFromStream(parser, input, &answer, &error))
            throw std::runtime_error(error);
        return answer;
    }
    bool present(unsigned i, const Basis &ideal) {
        V q;
        q["ideal"] = rows(ideal);
        return call("present", i, q).asBool();
    }
    mpz_class euler(unsigned i, const Basis &ideal) {
        // Most proposed intersections of separate branches in a marked
        // surface chart have empty closed support. A unit ideal already
        // gives their Euler characteristic on every open and every sheet.
        const auto &c = charts[i];
        if (intrinsic && dimension == 2 && c.theta >= 0 && c.width <= 6 &&
            ideal.size() <= 32 && atlas::certificate::enabled()) {
            Basis small;
            for (const auto &f : ideal) {
                if (f.size() <= 16 && std::all_of(f.begin(), f.end(), [](const auto& term) {
                        return total_degree(term.first) <= 8 &&
                               mpz_sizeinbase(term.second.get_num_mpz_t(), 2) <= 128 &&
                               mpz_sizeinbase(term.second.get_den_mpz_t(), 2) <= 128;
                    })) small.push_back(f);
            }
            try {
                atlas::DeadlineScope trial(std::chrono::steady_clock::now() + std::chrono::milliseconds(1));
                primary::CertificateBudget work(4096);
                if (primary::reduced(small, c.width, false) == Basis{unit(c.width)}) return 0;
            } catch (const std::runtime_error &) {
                atlas::check_deadline();
            }
        }
        V q;
        q["ideal"] = rows(ideal);
        return mpz_class(call("euler", i, q).asString());
    }
    V prime_call(unsigned i, const Basis &ideal, int dim, const char *op, bool reduced) {
        V q;
        q["ideal"] = rows(ideal);
        q["dimension"] = dim;
        q["reduced"] = reduced;
        return call(op, i, q);
    }
    V branches(unsigned i, const Basis &ideal, int dim, std::map<Basis, V> &known) {
        auto found = known.find(ideal);
        if (found != known.end())
            return found->second;
        auto &c = charts[i];
        auto refine = [&](const Basis &factors) -> V {
            std::vector<Basis> refinements;
            for (const auto &p : factors)
                refinements.push_back(c.canonical(append(ideal, {p})));
            // Any identical refinement fails strict enlargement, preventing cycles.
            if (std::find(refinements.begin(), refinements.end(), ideal) != refinements.end())
                return {};
            V result = array();
            std::set<Basis> seen;
            for (const auto &refined : unique(refinements)) {
                auto pieces = branches(i, refined, dim, known);
                if (pieces.isNull()) return {};
                for (const auto &prime : pieces)
                    if (seen.insert(parse(prime, c.width)).second)
                        result.append(prime);
            }
            return result;
        };
        // A coordinate factor of a restricted divisor gives an exact union
        // V(I,x) U V(I,h) for x^k*h in I, also on a marked field sheet.
        // Remove the entire power in one step, even for wide exponents.
        for (const auto &f : ideal) if (dim == 1 && f.size() > 1) {
            for (unsigned j = 0; j < c.width; ++j) {
                if (static_cast<int>(j) == c.theta) continue;
                auto power = f.begin()->first[j];
                for (const auto &[e, coeff] : f) power = std::min(power, e[j]);
                if (!power) continue;
                Polynomial h;
                for (const auto &[e, coeff] : f) {
                    Powers p = e;
                    p[j] -= power;
                    h.emplace(std::move(p), coeff);
                }
                auto parts = refine({axis(j, c.width), std::move(h)});
                if (!parts.isNull()) return known.emplace(ideal, std::move(parts)).first->second;
            }
        }
        auto direct = prime_call(i, ideal, dim, "geometric", true);
        if (!direct.isNull() || c.theta >= 0)
            return known.emplace(ideal, std::move(direct)).first->second;
        for (const auto &f : ideal) {
            V q;
            q["equation"] = encode_row(f);
            const auto factors = call("factors", i, q);
            if (factors.empty() || (factors.size() == 1 && mpz_class(factors[0][1].asString()) == 1))
                continue;
            Basis rows;
            for (const auto &p : factors) rows.push_back(decode_row(p[0].asString(), c.width));
            auto parts = refine(rows);
            if (!parts.isNull()) return known.emplace(ideal, std::move(parts)).first->second;
        }
        known.emplace(ideal, V());
        return {};
    }
    V primes(unsigned i, const Basis &ideal, int dim, bool branch) {
        V found;
        if (branch && (charts[i].theta < 0 || dim == 1)) {
            std::map<Basis, V> cache;
            found = branches(i, charts[i].canonical(ideal), dim, cache);
        } else
            found = prime_call(i, ideal, dim, "geometric", branch);
        if (found.isNull() && (!branch || absolute))
            found = prime_call(i, ideal, dim, "absolute", branch);
        if (branch && found.isNull())
            prime_call(i, ideal, dim, "split", true);
        return found;
    }
    const V &transition(unsigned i, unsigned j) {
        const Pair pair{i, j};
        auto it = transitions.find(pair);
        if (it != transitions.end())
            return it->second;
        V q;
        q["j"] = j;
        auto record = call("transition", i, q);
        if (record.isObject() && record.isMember("map")) {
            auto &fractions = fraction_maps[pair];
            for (const auto &entry : record["map"]) {
                auto f = parse(entry, charts[i].width);
                if (f.size() != 2)
                    throw std::invalid_argument("Invalid coordinate fraction.");
                fractions.emplace_back(std::move(f[0]), std::move(f[1]));
            }
            if (fractions.size() != charts[j].width)
                throw std::invalid_argument("Invalid number of coordinate fractions.");
        }
        V holes = record.isObject() ? record["holes"] : record;
        return transitions.emplace(pair, std::move(holes)).first->second;
    }
    bool vanishes(unsigned i, unsigned j, const Basis &source, const Basis &target) {
        if (target.empty())
            return true;
        const auto found = fraction_maps.find({i, j});
        if (found != fraction_maps.end()) {
            auto &ring = charts[i].quotient(source);
            return std::all_of(target.begin(), target.end(), [&](const auto &f) {
                return primary::vanishes_under_map(f, found->second, ring, charts[i].width);
            });
        }
        // Custom transition adapters can provide only a substitution callback.
        // Its remainders are transported back here for the same vanishing test.
        V q;
        q["j"] = j;
        q["source"] = rows(source);
        q["target"] = rows(target);
        return zero(parse(call("transport", i, q), charts[i].width));
    }
    const auto &image_constants(const Piece &piece) {
        auto found = images.find(piece);
        if (found != images.end())
            return found->second;
        auto &chart = charts.at(piece.first.first);
        Axes order = interval(0, chart.width);
        if (chart.theta >= 0) {
            order.erase(order.begin() + chart.theta);
            order.push_back(chart.theta);
        }
        Axes destination(chart.width);
        for (size_t i = 0; i < order.size(); ++i)
            destination[order[i]] = i;
        Basis equations;
        for (const auto &f : piece.second)
            equations.push_back(mapped(f, destination, chart.width));
        auto &ring = chart.quotient(equations);
        std::vector<std::optional<Polynomial>> values;
        for (const auto &f : chart.repair_map) {
            const auto image =
                std::get<Polynomial>(ring.evaluate("reduce", {mapped(f, destination, chart.width)}));
            Polynomial scalar;
            bool constant = true;
            for (const auto &[p, c] : image) {
                auto end = p.end() - int(chart.theta >= 0);
                if (std::any_of(p.begin(), end, [](const auto &e) { return e != 0; })) {
                    constant = false;
                    break;
                }
                scalar.emplace(Powers(end, p.end()), c);
            }
            values.push_back(constant ? std::optional<Polynomial>(std::move(scalar)) : std::nullopt);
        }
        return images.emplace(piece, std::move(values)).first->second;
    }
    const transition::Fractions *inverse(unsigned i) {
        auto it = inverses.find(i);
        if (it == inverses.end()) {
            std::optional<transition::Fractions> value;
            const auto &c = charts[i];
            if (c.parent < 0) {
                const auto projections = rational_projections(c);
                if (projections && c.names.size() == projections->size())
                    value = transition::inverse(*projections, projections->size());
            }
            it = inverses.emplace(i, std::move(value)).first;
        }
        return it->second ? &*it->second : nullptr;
    }
    // G_j(F_i(u)) for birational chart maps F_i, F_j of the same base: it
    // needs the inverse of chart j only, and chart i may have ambient equations.
    const transition::Fractions *explicit_map(unsigned i, unsigned j) {
        const Pair key{i, j};
        auto it = explicit_maps.find(key);
        if (it == explicit_maps.end()) {
            std::optional<transition::Fractions> value;
            const auto *target = inverse(j);
            if (target && charts[i].parent < 0)
                value = explicit_transition(charts[i], charts[j], *target);
            it = explicit_maps.emplace(key, std::move(value)).first;
        }
        return it->second ? &*it->second : nullptr;
    }
    // The coordinates of chart j, which has ambient equations, as reduced
    // fractions on chart i, which has an inverse and so is factorial: the
    // birational inverse of chart j composed with the map of chart i.
    const transition::Fractions *composite_map(unsigned i, unsigned j) {
        const Pair key{i, j};
        auto it = composite_maps.find(key);
        if (it == composite_maps.end()) {
            std::optional<transition::Fractions> value;
            if (inverse(i) && charts[j].parent < 0) {
                auto found = birational_inverses.find(j);
                if (found == birational_inverses.end())
                    found = birational_inverses.emplace(j, birational_inverse(charts[j])).first;
                if (found->second)
                    value = explicit_transition(charts[i], charts[j], *found->second);
            }
            it = composite_maps.emplace(key, std::move(value)).first;
        }
        return it->second ? &*it->second : nullptr;
    }
    // On a factorial chart the reduced denominator generates the ideal of
    // denominators of its coordinate fraction.
    bool regular(unsigned i, const Basis &prime, const transition::Fractions &map) {
        return std::none_of(map.begin(), map.end(), [&](const auto &fraction) {
            const auto &d = fraction.second;
            return !(d.size() == 1 && d.begin()->first == Powers(charts[i].width)) &&
                   charts[i].contains(prime, {d});
        });
    }
    // The decisions of generic_overlap on the explicit transitions, with
    // regularity remembered per piece and target chart.
    std::optional<int> explicit_compare(const Piece &p, const Piece &r, Regular *at_p, Regular *at_r) {
        const unsigned i = p.first.first, j = r.first.first;
        const auto *forward = explicit_map(j, i);
        if (!forward)
            return std::nullopt;
        const auto *backward = explicit_map(i, j);
        if (!backward)
            return std::nullopt;
        auto open = [&](Regular *known, const Piece &piece, unsigned target, const transition::Fractions &map) {
            if (known) {
                auto found = known->find(target);
                if (found != known->end())
                    return found->second;
            }
            const bool value = regular(piece.first.first, piece.second, map);
            if (known)
                known->emplace(target, value);
            return value;
        };
        if (!open(at_r, r, i, *forward) || !open(at_p, p, j, *backward))
            return 0;
        auto &a = charts[i];
        auto &b = charts[j];
        const auto &left = b.quotient(r.second);
        const auto &right = a.quotient(p.second);
        for (const auto &f : p.second)
            if (!primary::vanishes_under_map(f, *forward, left, b.width))
                return -1;
        for (const auto &f : r.second)
            if (!primary::vanishes_under_map(f, *backward, right, a.width))
                return -1;
        for (const auto &hole : b.holes)
            if (b.contains(r.second, hole))
                return 0;
        for (const auto &hole : a.holes)
            if (std::all_of(hole.begin(), hole.end(), [&](const auto &f) {
                    return primary::vanishes_under_map(f, *forward, left, b.width);
                }))
                return 0;
        return 1;
    }
    int compare(const Piece &p, const Piece &r, Regular *at_p = nullptr, Regular *at_r = nullptr) {
        unsigned i = p.first.first, j = r.first.first;
        auto &a = charts[i];
        auto &b = charts[j];
        if (auto decision = explicit_compare(p, r, at_p, at_r))
            return *decision;
        if (a.parent >= 0 && a.parent == b.parent) {
            const auto &left = image_constants(p);
            const auto &right = image_constants(r);
            for (size_t k = 0; k < std::min(left.size(), right.size()); ++k)
                if ((left[k] || right[k]) && left[k] != right[k])
                    return -1;
        }
        const V &forward = transition(j, i);
        if (!forward.isNull()) {
            for (const auto &hole : forward)
                if (b.contains(r.second, parse(hole, b.width)))
                    return 0;
            if (!vanishes(j, i, r.second, p.second))
                return 0;
            const V &backward = transition(i, j);
            if (!backward.isNull()) {
                for (const auto &row : backward) {
                    const auto hole = parse(row, a.width);
                    if (a.contains(p.second, hole) || vanishes(j, i, r.second, hole))
                        return 0;
                }
                return vanishes(i, j, p.second, r.second) ? 1 : 0;
            }
        }
        // The decisions of primary::generic_overlap, with each direction of
        // the transition taken from fractions_at: the coordinates of chart i
        // at the generic point of r, and those of chart j at that of p.
        const Pair key{j, i};
        auto onto_i = fractions_at(j, i, r.second, key, 0);
        if (!onto_i)
            return 0;
        auto onto_j = fractions_at(i, j, p.second, key, 1);
        if (!onto_j)
            return 0;
        // Both maps exist on ambient neighbourhoods of the respective generic
        // points. Mutual ideal containment identifies those points.
        const auto &left = b.quotient(r.second);
        const auto &right = a.quotient(p.second);
        for (const auto &f : p.second)
            if (!primary::vanishes_under_map(f, *onto_i, left, b.width))
                return -1;
        for (const auto &f : r.second)
            if (!primary::vanishes_under_map(f, *onto_j, right, a.width))
                return -1;
        for (const auto &hole : b.holes)
            if (b.contains(r.second, hole))
                return 0;
        for (const auto &hole : a.holes)
            if (std::all_of(hole.begin(), hole.end(), [&](const auto &f) {
                    return primary::vanishes_under_map(f, *onto_i, left, b.width);
                }))
                return 0;
        return 1;
    }
    // A fraction n/d on chart `from` with common coordinate factors removed,
    // for the generic point of `prime`, on a chart whose ambient ideal is one
    // equation f free of theta (with the minimal polynomial of theta), for n
    // and d free of theta. For a coordinate x with n and d in (f, x), the
    // restrictions to x = 0 are multiples a*f|x=0 and b*f|x=0, and
    // n = x*n' + a*f, d = x*d' + b*f give n/d = n'/d' on the chart, a domain.
    // By Krull's intersection theorem x divides d only finitely often; a cap
    // on the steps bounds the work. Division stops once the numerator or the
    // denominator lies outside the prime; nullopt when the chart or the
    // fraction has another form.
    std::optional<std::pair<Polynomial, Polynomial>> cancelled(unsigned from, Polynomial n, Polynomial d,
                                                               const Basis &prime) {
        auto &c = charts[from];
        auto free = [&](const Polynomial &f) {
            return c.theta < 0 ||
                   std::all_of(f.begin(), f.end(), [&](const auto &term) { return term.first[c.theta] == 0; });
        };
        const Polynomial *equation = nullptr;
        for (const auto &f : c.ambient) {
            if (free(f)) {
                if (equation)
                    return std::nullopt;
                equation = &f;
            } else if (std::any_of(f.begin(), f.end(), [&](const auto &term) {
                           for (size_t k = 0; k < term.first.size(); ++k)
                               if (static_cast<int>(k) != c.theta && term.first[k] != 0)
                                   return true;
                           return false;
                       })) {
                return std::nullopt;
            }
        }
        if (!equation || !free(n) || !free(d))
            return std::nullopt;
        auto at_zero = [](const Polynomial &f, size_t x) {
            Polynomial out;
            for (const auto &[p, coefficient] : f)
                if (p[x] == 0)
                    out.emplace(p, coefficient);
            return out;
        };
        auto lowered = [](const Polynomial &f, size_t x) {
            Polynomial out;
            for (const auto &[p, coefficient] : f) {
                if (p[x] == 0)
                    throw std::logic_error("An inexact coordinate quotient.");
                Powers q = p;
                q[x] -= 1;
                out.emplace(std::move(q), coefficient);
            }
            return out;
        };
        // Coordinates in the prime first: they decide regularity. The others
        // only shorten the fraction, and are units at the point.
        std::vector<size_t> parameters, others;
        for (size_t x = 0; x < c.width; ++x)
            if (static_cast<int>(x) != c.theta && !at_zero(*equation, x).empty())
                (c.contains(prime, {axis(x, c.width)}) ? parameters : others).push_back(x);
        parameters.insert(parameters.end(), others.begin(), others.end());
        for (int step = 0; step < 64; ++step) {
            if (!c.contains(prime, {d}) || !c.contains(prime, {n}))
                break;
            bool divided = false;
            for (auto x : parameters) {
                const auto base = at_zero(*equation, x);
                auto a = primary::divides(at_zero(n, x), base, c.width);
                if (!a)
                    continue;
                auto b = primary::divides(at_zero(d, x), base, c.width);
                if (!b)
                    continue;
                n = lowered(difference(n, primary::multiply(*a, *equation)), x);
                d = lowered(difference(d, primary::multiply(*b, *equation)), x);
                divided = true;
                break;
            }
            if (!divided)
                break;
        }
        return std::make_pair(std::move(n), std::move(d));
    }
    // Whether a fraction n/d on chart `from`, a domain, has a pole at the
    // generic point of `prime`, shown by n lying outside the radical of d in
    // the local ring there: then n is not d times a regular function. Factors
    // outside the prime are units there, so with d_P and n_P the products of
    // the factors of d and n in the prime, that is (I + (d_P)) : n_P^infinity
    // lying in the prime. false when it does not.
    bool pole(unsigned from, const Polynomial &n, const Polynomial &d, const Basis &prime) {
        auto &c = charts[from];
        auto inside = [&](const Polynomial &f) {
            Polynomial out = unit(c.width);
            for (const auto &[g, multiplicity] : primary::factors(f, c.width))
                if (!(g.size() == 1 && g.begin()->first == Powers(c.width)) && c.contains(prime, {g}))
                    out = primary::multiply(out, g);
            return out;
        };
        const auto rows = primary::saturate_grevlex(append(c.ambient, {inside(d)}), inside(n), c.width);
        return c.contains(prime, rows);
    }
    // The polynomial s by which the closed graph of a coordinate with
    // denominator d (coordinate_at) is saturated at the generic point of
    // `prime`. Saturating by any s nonzero on the chart keeps only
    // true relations g*t - h (g*n = h*d). If g*n = h*d with g outside the
    // prime, the row e*g*t - e*h remains, with e outside the prime, as soon
    // as e*s^k lies in I + (d): when (I + (d)) : s^infinity is not contained
    // in the prime. The coordinates lying in the prime give such an s far
    // more often than d itself, at a fraction of the cost, since exceptional
    // divisors are coordinate hyperplanes of most charts. Otherwise s = d.
    Polynomial saturator(unsigned from, const Polynomial &d, const Basis &prime) {
        auto &c = charts[from];
        Polynomial s = unit(c.width);
        for (size_t k = 0; k < c.width; ++k) {
            const auto x = axis(k, c.width);
            if (static_cast<int>(k) != c.theta && c.contains(prime, {x}))
                s = primary::multiply(s, x);
        }
        if (s == unit(c.width) || c.contains(c.ambient, {s}))
            return d;
        const auto colon = primary::saturate_grevlex(append(c.ambient, {d}), s, c.width);
        if (std::all_of(colon.begin(), colon.end(), [&](const auto &f) { return c.contains(prime, {f}); }))
            return d;
        return s;
    }
    // Coordinate k of chart `to` at the generic point of `prime` on chart
    // `from`, which has ambient equations I, given a fraction n/d for it. The
    // closed graph (I + (d*t - n)) : s^infty of that coordinate over the
    // chart (saturator) lies in width+1 variables, and its rows of t-degree at
    // most one give every denominator possible at the point
    // (primary::overlap_map), as the closed overlap of the two charts would,
    // in far fewer variables. With s = d it is the kernel of t -> n/d, the
    // same for every fraction of the coordinate.
    std::optional<primary::FractionMap> coordinate_at(unsigned from, unsigned to, size_t k, const Polynomial &n,
                                                      const Polynomial &d, const Basis &prime) {
        const auto s = saturator(from, d, prime);
        const auto key = std::make_tuple(from, to, k, s, d);
        auto found = coordinate_maps.find(key);
        const auto &c = charts[from];
        if (found == coordinate_maps.end()) {
            const auto own = interval(0, c.width);
            const size_t width = c.width + 1;
            Basis graph;
            for (const auto &f : c.ambient)
                graph.push_back(mapped(f, own, width));
            graph.push_back(difference(primary::multiply(mapped(d, own, width), axis(c.width, width)),
                                       mapped(n, own, width)));
            const auto closed = primary::saturate_grevlex(graph, mapped(s, own, width), width);
            found = coordinate_maps.emplace(key, primary::overlap_map(closed, c.width, 1, false)).first;
        }
        return primary::regular_overlap_map(found->second, charts[from].quotient(prime).basis(), c.width, 1);
    }
    // The coordinates of chart `to` as fractions at the generic point of
    // `prime` on chart `from`, or nullopt where the transition is not regular
    // there. The explicit transition, or on a factorial chart the composite
    // with the birational inverse of `to`, is used where it applies. On a
    // chart with an inverse the coordinate ring is factorial and the reduced
    // denominator generates the ideal of denominators, so there its answer is
    // final. On a chart with ambient equations a coordinate whose denominator
    // vanishes at the point is decided by cancellation, a pole, or else its
    // own closed graph. Otherwise this direction of the closed overlap of the
    // two charts gives the whole ideal of denominators. The overlap and each
    // of its directions are prepared once, when first needed: one direction
    // can be far harder to prepare than the other.
    std::optional<primary::FractionMap> fractions_at(unsigned from, unsigned to, const Basis &prime, const Pair &key,
                                                     int direction) {
        if (const auto *map = explicit_map(from, to)) {
            if (regular(from, prime, *map))
                return *map;
            if (inverse(from))
                return std::nullopt;
            // A chart with ambient equations: each coordinate whose reduced
            // denominator vanishes at the point has its whole ideal of
            // denominators from its own closed graph.
            auto result = *map;
            for (size_t k = 0; k < result.size(); ++k) {
                const auto &d = result[k].second;
                if (d.size() == 1 && d.begin()->first == Powers(charts[from].width))
                    continue;
                if (!charts[from].contains(prime, {d}))
                    continue;
                // In the local ring at the prime, a domain, n = d*g would put
                // n in the prime: a numerator outside it over a denominator
                // inside it is a pole.
                if (!charts[from].contains(prime, {result[k].first}))
                    return std::nullopt;
                auto fraction_k = result[k];
                if (auto simpler = cancelled(from, result[k].first, d, prime)) {
                    if (!charts[from].contains(prime, {simpler->second})) {
                        result[k] = std::move(*simpler);
                        continue;
                    }
                    if (!charts[from].contains(prime, {simpler->first}))
                        return std::nullopt;
                    fraction_k = std::move(*simpler);
                }
                if (pole(from, result[k].first, d, prime))
                    return std::nullopt;
                auto fraction = coordinate_at(from, to, k, fraction_k.first, fraction_k.second, prime);
                if (!fraction)
                    return std::nullopt;
                result[k] = std::move(fraction->front());
            }
            return result;
        }
        // On a factorial chart the reduced fractions of the composite map
        // decide regularity at the point, as the closed overlap would.
        if (const auto *map = composite_map(from, to)) {
            if (regular(from, prime, *map))
                return *map;
            return std::nullopt;
        }
        auto found = diagonals.find(key);
        if (found == diagonals.end()) {
            V q;
            q["j"] = key.second;
            auto diagonal = call("overlap", key.first, q);
            diagonal["maps"] = array();
            diagonal["maps"].append(V());
            diagonal["maps"].append(V());
            found = diagonals.emplace(key, std::move(diagonal)).first;
        }
        auto &overlap = found->second;
        const size_t left = charts[key.first].width, right = charts[key.second].width;
        auto &map = overlap["maps"][direction];
        if (map.isNull())
            map = primary::overlap_map(parse(overlap["graph"], left + right), left, right, direction != 0);
        return primary::regular_overlap_map(map, charts[from].quotient(prime).basis(), charts[from].width,
                                            charts[to].width);
    }
    // Keep input/first-representative order even when union roots change.
    std::vector<std::vector<size_t>> group_indices(const std::vector<Piece> &pieces) {
        if (pieces.empty())
            return {};
        std::vector<size_t> classes(pieces.size());
        // A piece outside the domain of a transition is compared with no
        // piece of its target chart through that transition again.
        std::vector<Regular> regular_at(pieces.size());
        atlas::components::partition(
            pieces.size(), [&](size_t k) { return pieces[k].first.first; },
            [&](size_t k) -> const auto & { return pieces[k].first.second; },
            [&](size_t p, size_t r) { return compare(pieces[p], pieces[r], &regular_at[p], &regular_at[r]); },
            classes.data());
        std::vector<std::vector<size_t>> groups;
        std::vector<std::set<Section>> sections;
        std::map<size_t, size_t> order;
        for (size_t k = 0; k < pieces.size(); ++k) {
            auto [it, fresh] = order.emplace(classes[k], groups.size());
            if (fresh) {
                groups.emplace_back();
                sections.emplace_back();
            }
            if (!sections[it->second].insert(pieces[k].first).second)
                throw Incomplete{};
            groups[it->second].push_back(k);
        }
        groups.erase(std::remove_if(groups.begin(), groups.end(),
                                    [&](const auto &group) {
                                        return std::none_of(group.begin(), group.end(), [&](size_t k) {
                                            const auto &[s, f] = pieces[k];
                                            return present(s.first, append(f, charts[s.first].owned));
                                        });
                                    }),
                     groups.end());
        return groups;
    }
    Groups groups(const Group &pieces) {
        Groups visible;
        for (const auto &indices : group_indices(pieces)) {
            Group group;
            for (auto k : indices)
                group.push_back(pieces[k]);
            visible.push_back(std::move(group));
        }
        return visible;
    }
    void vertex(const std::string &name, const Names &ambient = {}) {
        V out;
        out["id"] = name;
        out["dimension"] = dimension - 1;
        if (ambient.size() > 1)
            out["ambient_components"] = list(ambient);
        vertices.append(std::move(out));
    }
    std::string cell(const Names &key, const Names &ids, const Names &faces, const mpz_class &index) {
        const auto name = "C" + join(key, "-") + "." + index.get_str();
        V out;
        out["id"] = name;
        out["dimension"] = Json::UInt(key.size() - 1);
        out["vertices"] = list(ids);
        out["faces"] = list(faces);
        cells.append(std::move(out));
        return name;
    }
    void ambient_complex();
    void intrinsic_complex();
    mpz_class curve_euler(unsigned i, const Basis &locus) {
        // Eliminate redundant pullbacks before Euler projection when this
        // simplifies the equations. Dense Groebner bases can be much more
        // expensive to project than the original sparse equations.
        const auto &reduced = charts[i].canonical(locus);
        auto terms = [](const Basis &ideal) {
            size_t count = 0;
            for (const auto &f : ideal)
                count += f.size();
            return count;
        };
        return euler(i, terms(reduced) < terms(locus) ? reduced : locus);
    }
    void curve_weights(V &vertex, const Group &pieces, unsigned copies = 1);
    V counted_curves(const V &request);
    V complex() {
        if (dimension < 0)
            throw Incomplete{};
        if (intrinsic && dimension >= 2)
            intrinsic_complex();
        else
            ambient_complex();
        V result;
        result["vertices"] = vertices;
        result["cells"] = cells;
        result["status"] = "complete";
        result["convention"] = std::string(intrinsic ? "Exceptional divisor on the smooth strict transform"
                                                     : "Ambient exceptional divisor") +
                               " in the germ over the origin over Qbar.";
        return result;
    }
};

// Build all strata first so a required coefficient extension is discovered
// before forming any (potentially very large) closed overlap.
void Driver::ambient_complex() {
    std::vector<std::map<Names, Group>> strata(dimension + 1);
    std::set<Names> keys;
    for (const auto &c : charts) {
        Names names;
        for (const auto &[name, ideal] : c.boundary)
            names.push_back(name);
        std::sort(names.begin(), names.end());
        for (size_t n = 1; n <= std::min<size_t>(names.size(), dimension); ++n)
            subsets(names, n, [&](const Names &key) { keys.insert(key); });
    }
    std::vector<Names> ordered(keys.begin(), keys.end());
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const auto &a, const auto &b) { return a.size() < b.size(); });
    for (const auto &key : ordered) {
        auto &pieces = strata[key.size()][key];
        for (unsigned i = 0; i < charts.size(); ++i) {
            auto &c = charts[i];
            auto base = c.ambient;
            bool supported = true;
            for (const auto &name : key) {
                const auto *ideal = lookup(c.boundary, name);
                if (!ideal) {
                    supported = false;
                    break;
                }
                base = append(std::move(base), *ideal);
            }
            if (!supported)
                continue;
            auto section = [&](const std::string &label, const Basis &ideal) {
                const auto equations = append(base, ideal);
                if (!c.holes.empty() && !present(i, equations))
                    return;
                const auto found = primes(i, equations, dimension - int(key.size()), false);
                if (found.isNull())
                    throw Incomplete{};
                for (const auto &prime : found) {
                    auto local = append(c.ambient, parse(prime, c.width));
                    if (c.retained(local))
                        pieces.emplace_back(Section{i, label}, std::move(local));
                }
            };
            if (intrinsic)
                for (const auto &[label, ideal] : c.strict)
                    section(label, ideal);
            else
                section("", {});
        }
    }
    using Named = std::vector<std::pair<std::string, Group>>;
    std::map<Names, Named> faces;
    for (const auto &level : strata)
        for (const auto &[key, local] : level) {
            auto visible = groups(local);
            unsigned index = 0;
            for (auto &group : visible) {
                ++index;
                std::string id;
                if (key.size() == 1) {
                    id = key[0] + (visible.size() > 1 ? "." + std::to_string(index) : "");
                    vertex(id);
                } else {
                    const auto &[s, prime] = group.front();
                    auto containing = [&](const Names &smaller) {
                        Names hits;
                        for (const auto &[name, pieces] : faces[smaller])
                            for (const auto &[section, face] : pieces)
                                if (section == s && charts[s.first].contains(prime, face))
                                    hits.push_back(name);
                        if (hits.size() != 1)
                            throw std::runtime_error("A component has no unique containing face.");
                        return hits.front();
                    };
                    Names ids, boundary;
                    for (const auto &name : key)
                        ids.push_back(containing({name}));
                    subsets(key, key.size() - 1,
                            [&](const Names &face) { boundary.push_back(containing(face)); });
                    id = cell(key, ids, boundary, index);
                }
                faces[key].emplace_back(std::move(id), std::move(group));
            }
        }
}

// A proof on the closed region also covers its open subset after deleting
// holes. On any decline, compute the singular ideal and test presence as usual.
bool smooth_on(size_t width, int dimension, const Basis &carrier, const Basis &owned) {
    if (owned.empty() || carrier.size() + dimension != width) return false;
    std::string input = "smooth_on " + std::to_string(width) + " " + std::to_string(dimension)
                      + " " + std::to_string(carrier.size()) + "\n";
    for (const auto &f : carrier) input += encode_row(f) + "\n";
    for (const auto &f : owned) input += encode_row(f) + "\n";
    std::unique_ptr<char, decltype(&atlas_groebner_release)> reply(
        atlas_ideal(input.data(), input.size()), atlas_groebner_release);
    return reply && std::string(reply.get()) == "yes\n";
}

// For a contracted curve E and any nonzero base coordinate h on its
// sheet, div(h) = m E + R has degree zero on E. Hence E^2 = -(R.E)/m.
// Local equations can change between charts. The chosen base coordinate
// and its order must agree, and only the owned points contribute.
void Driver::curve_weights(V &vertex, const Group &pieces, unsigned copies) {
    atlas::surface::unweighted(vertex);
    Group owned;
    mpz_class chi = 0;
    std::map<std::string, mpz_class> costs;
    for (const auto &[s, p] : pieces) {
        auto &c = charts[s.first];
        if (c.projections.empty() || !c.contains(p, c.projections))
            return;
        auto locus = append(p, c.owned);
        if (!present(s.first, locus))
            continue;
        owned.emplace_back(s, p);
        chi += euler(s.first, locus);
        for (size_t j = 0; j < c.names.size(); ++j)
            costs[c.names[j]] += max_total_degree(c.projections[j]) + c.projections[j].size();
    }
    if (owned.empty() || chi % copies != 0)
        return;
    chi /= copies;
    if (chi > 2 || chi % 2 != 0)
        return;
    std::vector<std::pair<mpz_class, std::string>> order;
    for (const auto &[name, cost] : costs)
        order.emplace_back(cost, name);
    std::sort(order.begin(), order.end());
    for (const auto &[cost, name] : order) {
        mpz_class m = 0, total = 0;
        bool valid = true;
        for (const auto &[s, p] : owned) {
            auto &c = charts[s.first];
            const auto it = std::find(c.names.begin(), c.names.end(), name);
            const auto *strict = lookup(c.strict, s.second);
            if (!strict || it == c.names.end() || !c.field_degree) {
                valid = false;
                break;
            }
            auto part =
                atlas::surface::intersect_pullback(c.width, append(c.ambient, *strict), p,
                                                   c.projections[it - c.names.begin()], c.owned, c.holes);
            if (!part || !part->order || (m && m != part->order) || part->length % c.field_degree != 0) {
                valid = false;
                break;
            }
            m = part->order;
            total += part->length / c.field_degree;
        }
        m *= copies;
        if (valid && total > 0 && total % m == 0) {
            atlas::surface::weights(vertex, 1 - chi / 2, -total / m);
            return;
        }
    }
}

// The incidence counts certify disjoint compact curves for each label,
// after reduction where necessary. Compute on the union when the counts
// determine each member, without adjoining a large splitting field.
V Driver::counted_curves(const V &request) {
    std::map<std::string, mpz_class> discrepancies, chi;
    for (const auto &row : request["orders"]) {
        mpz_class a = mpz_class(row[2].asString()) - 1 - mpz_class(row[1].asString());
        if (discrepancies.emplace(row[0].asString(), a).first->second != a)
            return {};
    }
    const bool transverse = request["transverse"].asBool();
    V result = request["vertices"];
    std::map<std::string, V *> vertices;
    for (auto &vertex : result)
        vertices[vertex["id"].asString()] = &vertex;
    std::map<std::string, Names> members;
    std::map<std::string, std::string> parent;
    std::set<std::string> transitive;
    for (const auto &row : request["counts"]) {
        auto label = row[0].asString();
        const mpz_class count(row[1].asString());
        if (count == 1 || row[2] == 1)
            transitive.insert(label);
        for (mpz_class j = 1; j <= count; ++j) {
            auto id = count == 1 ? label : label + "." + j.get_str();
            if (!vertices.count(id) || !parent.emplace(id, label).second)
                return {};
            members[label].push_back(id);
        }
    }
    if (parent.size() != vertices.size())
        return {};
    std::map<std::string, Group> pieces;
    for (unsigned i = 0; i < charts.size(); ++i) {
        auto &c = charts[i];
        for (const auto &[strict, surface] : c.strict)
            for (const auto &[label, boundary] : c.boundary)
                if (members.count(label)) {
                    auto curve = append(append(c.ambient, surface), boundary);
                    auto locus = append(curve, c.owned);
                    if (!present(i, locus))
                        continue;
                    if (!transverse || discrepancies.at(label) == -1) {
                        auto support = c.canonical(curve);
                        if (!transverse)
                            support = primary::radical_lex(support, c.width);
                        pieces[label].push_back({{i, strict}, std::move(support)});
                    } else
                        chi[label] += curve_euler(i, locus);
                }
    }
    std::map<std::string, mpz_class> neighbours;
    for (const auto &edge : request["edges"]) {
        const auto &ends = edge["vertices"];
        if (ends.size() != 2)
            return {};
        for (unsigned j = 0; j < 2; ++j)
            neighbours[ends[j].asString()] += discrepancies.at(parent.at(ends[1 - j].asString()));
    }
    for (const auto &[label, ids] : members) {
        const mpz_class denominator = 1 + discrepancies.at(label);
        if (!transverse || !denominator) {
            // Non-reduced restrictions need their own orders. Adjunction
            // also leaves the square undetermined at discrepancy -1.
            if (!transitive.count(label))
                return {};
            V value;
            curve_weights(value, pieces[label], ids.size());
            if (value["genus"].isNull())
                return {};
            for (const auto &id : ids)
                for (const auto *key : {"genus", "self_intersection"})
                    (*vertices.at(id))[key] = value[key];
            continue;
        }
        // Equal genus follows from conjugacy or from the maximum possible
        // total Euler characteristic, which forces every curve to be rational.
        mpz_class twice = 2 * mpz_class(ids.size()) - chi[label];
        if ((twice != 0 && !transitive.count(label)) || twice % (2 * ids.size()) != 0)
            return {};
        mpz_class genus = twice / (2 * ids.size());
        for (const auto &id : ids) {
            // (K_S+E).E = 2g-2, with K_S = sum (nu-1-N) E.
            mpz_class numerator = 2 * genus - 2 - neighbours[id];
            if (numerator % denominator != 0)
                return {};
            atlas::surface::weights(*vertices.at(id), genus, numerator / denominator);
        }
    }
    return result;
}

void Driver::intrinsic_complex() {
    Group pieces;
    std::map<Piece, std::set<std::string>> labels;
    for (unsigned i = 0; i < charts.size(); ++i) {
        auto &c = charts[i];
        for (const auto &[strict, hypersurface] : c.strict) {
            const auto carrier = append(c.ambient, hypersurface);
            if (!smooth_on(c.width, dimension, carrier, c.owned) &&
                (c.holes.empty() || present(i, append(carrier, c.owned)))) {
                V query;
                query["ideal"] = rows(carrier);
                query["dimension"] = dimension;
                auto singular = call("smooth", i, query);
                if (!singular.isNull() && present(i, append(parse(singular, c.width), c.owned)))
                    throw Incomplete{};
            }
            std::vector<Basis> local;
            std::set<Basis> seen;
            for (const auto &[label, divisor] : c.boundary) {
                const auto equations = append(carrier, divisor);
                if (!c.holes.empty() && !present(i, equations))
                    continue;
                const auto found = primes(i, equations, dimension - 1, true);
                if (found.isNull())
                    throw Incomplete{};
                for (const auto &p : found) {
                    const auto whole = unique(append(c.ambient, parse(p, c.width)));
                    if (!c.retained(whole))
                        continue;
                    const auto &ideal = c.canonical(whole);
                    Piece piece{{i, strict}, ideal};
                    if (labels.emplace(piece, std::set<std::string>{}).second)
                        pieces.push_back(piece);
                    labels[piece].insert(label);
                    if (seen.insert(ideal).second)
                        local.push_back(ideal);
                }
            }
            // Modulo the smooth carrier, replacing a generator by its residue
            // preserves its intersection ideal and conormal span there.
            Ring reducer(carrier, c.width, false);
            V snc;
            snc["carrier"] = rows(carrier);
            snc["branches"] = array();
            snc["dimension"] = dimension;
            for (const auto &ideal : local) {
                Basis residual;
                for (const auto &f : ideal)
                    if (std::find(carrier.begin(), carrier.end(), f) == carrier.end()) {
                        auto r = std::get<Polynomial>(reducer.evaluate("reduce", {f}));
                        if (!r.empty())
                            residual.push_back(std::move(r));
                    }
                snc["branches"].append(rows(unique(residual)));
            }
            if (!call("snc", i, snc).asBool())
                throw Incomplete{};
        }
    }

    std::map<Names, Groups> by_labels;
    std::set<std::string> reserved, used;
    if (global_boundary_labels) {
        // On a reconstructed blowup atlas, each label denotes one closed ambient
        // divisor on every open. Two presentations of the same generic point lie
        // in exactly the same ambient divisors. Overlaps still identify the branches
        // of each restricted divisor, including branches defined over an extension.
        std::map<Names, Group> candidates;
        for (const auto &piece : pieces) {
            const auto &ambient = labels.at(piece);
            candidates[Names(ambient.begin(), ambient.end())].push_back(piece);
        }
        for (const auto &[key, candidates_here] : candidates) {
            auto visible = groups(candidates_here);
            if (!visible.empty()) {
                by_labels.emplace(key, std::move(visible));
                reserved.insert(key.begin(), key.end());
            }
        }
    } else {
        for (auto &group : groups(pieces)) {
            std::set<std::string> ambient;
            for (const auto &piece : group)
                ambient.insert(labels.at(piece).begin(), labels.at(piece).end());
            by_labels[Names(ambient.begin(), ambient.end())].push_back(std::move(group));
            reserved.insert(ambient.begin(), ambient.end());
        }
    }
    using Named = std::vector<std::pair<std::string, Basis>>;
    std::map<std::pair<Section, Names>, Named> faces;
    std::map<Section, Named> local;
    std::vector<Section> section_order;
    for (const auto &[ambient, components] : by_labels)
        for (size_t j = 0; j < components.size(); ++j) {
            auto id = join(ambient, "&");
            if (components.size() > 1)
                id += "." + std::to_string(j + 1);
            while (used.count(id) || (reserved.count(id) && (components.size() != 1 || ambient.size() != 1)))
                id += "_";
            used.insert(id);
            vertex(id, ambient);
            if (dimension == 2)
                curve_weights(vertices[vertices.size() - 1], components[j]);
            for (const auto &[s, p] : components[j]) {
                if (!local.count(s))
                    section_order.push_back(s);
                local[s].emplace_back(id, p);
                faces[{s, {id}}].emplace_back(id, p);
            }
        }
    for (int size = 2; size <= dimension; ++size) {
        std::map<Names, Group> intersections;
        for (const auto &s : section_order) {
            const auto &divisors = local.at(s);
            if (divisors.size() < size_t(size))
                continue;
            Names names;
            for (const auto &[id, p] : divisors)
                names.push_back(id);
            std::sort(names.begin(), names.end());
            subsets(names, size, [&](const Names &key) {
                Basis ideal;
                for (const auto &id : key)
                    ideal = append(std::move(ideal), *lookup(divisors, id));
                intersections[key].emplace_back(s, unique(ideal));
            });
        }
        for (const auto &[key, sections] : intersections) {
            std::vector<Names> subkeys;
            subsets(key, size - 1, [&](const Names &sub) { subkeys.push_back(sub); });
            mpz_class index = 0;
            if (size == dimension) {
                // The incident faces partition every owned zero-dimensional
                // scheme. Euler sums count parallel top cells with fixed faces.
                std::map<Names, mpz_class> totals;
                for (const auto &[s, equations] : sections) {
                    auto owned = append(equations, charts[s.first].owned);
                    const auto expected = euler(s.first, owned);
                    if (expected == 0)
                        continue;
                    mpz_class observed = 0;
                    Names names;
                    auto count = [&](auto &&self, size_t k, Basis extra) -> void {
                        if (k == subkeys.size()) {
                            const auto n =
                                extra.empty() ? expected : euler(s.first, append(owned, unique(extra)));
                            if (n != 0) {
                                totals[names] += n;
                                observed += n;
                            }
                            return;
                        }
                        for (const auto &[id, face] : faces[{s, subkeys[k]}]) {
                            auto added = extra;
                            for (const auto &f : face)
                                if (std::find(equations.begin(), equations.end(), f) == equations.end())
                                    added.push_back(f);
                            names.push_back(id);
                            self(self, k + 1, std::move(added));
                            names.pop_back();
                        }
                    };
                    count(count, 0, {});
                    if (observed != expected)
                        throw Incomplete{};
                }
                for (const auto &[boundary, n] : totals)
                    for (mpz_class k = 0; k < n; ++k)
                        cell(key, key, boundary, ++index);
            } else {
                Group local_primes;
                for (const auto &[s, equations] : sections) {
                    auto &c = charts[s.first];
                    if (!present(s.first, equations))
                        continue;
                    const auto found = primes(s.first, equations, dimension - size, true);
                    if (found.isNull())
                        throw Incomplete{};
                    for (const auto &p : found) {
                        auto ideal = unique(append(c.ambient, parse(p, c.width)));
                        if (c.retained(ideal))
                            local_primes.emplace_back(s, std::move(ideal));
                    }
                }
                for (const auto &group : groups(local_primes)) {
                    Names boundary;
                    for (const auto &sub : subkeys) {
                        std::optional<std::string> incident;
                        for (const auto &[s, prime] : group) {
                            Names hits;
                            for (const auto &[id, face] : faces[{s, sub}])
                                if (charts[s.first].contains(prime, face))
                                    hits.push_back(id);
                            if (hits.size() != 1 || (incident && hits[0] != *incident))
                                throw Incomplete{};
                            incident = hits.front();
                        }
                        boundary.push_back(*incident);
                    }
                    const auto id = cell(key, key, boundary, ++index);
                    for (const auto &[s, prime] : group)
                        faces[{s, key}].emplace_back(id, prime);
                }
            }
        }
    }
}

// Exact character splitting on coordinate flats. If M is primitive, M²=d
// has the two geometrically integral branches M=±sqrt(d) on the marked sheet.
struct Character {
    Basis fixed;
    Polynomial monomial;
    mpq_class ratio;
};
std::optional<Character> character(const Basis &input, size_t width) {
    Character out;
    std::set<Polynomial> fixed;
    std::vector<size_t> indices;
    for (size_t i = 0; i < width; ++i) {
        auto v = axis(i, width);
        if (std::find(input.begin(), input.end(), v) != input.end()) {
            indices.push_back(i);
            fixed.insert(v);
            out.fixed.push_back(std::move(v));
        }
    }
    if (indices.empty() || indices.size() == width)
        return {};
    std::set<Polynomial> other;
    for (const auto &f : input)
        if (!f.empty() && !fixed.count(f))
            other.insert(f);
    if (other.size() != 1)
        return {};
    Polynomial restricted;
    for (const auto &[p, c] : *other.begin())
        if (std::all_of(indices.begin(), indices.end(), [&](size_t k) { return p[k] == 0; }))
            restricted[p] = c;
    if (restricted.size() != 2 || restricted.begin()->first != Powers(width))
        return {};
    const auto &[p, leading] = *restricted.rbegin();
    mpz_class gcd = 0;
    for (const auto &k : p)
        mpz_gcd(gcd.get_mpz_t(), gcd.get_mpz_t(), k.get_mpz_t());
    if (gcd != 2)
        return {};
    auto powers = p;
    for (auto &k : powers)
        k /= 2;
    out.monomial.emplace(std::move(powers), 1);
    out.ratio = -restricted.begin()->second / leading;
    return out;
}
std::optional<mpq_class> rational_root(const mpq_class &q) {
    if (q < 0 || !mpz_perfect_square_p(q.get_num_mpz_t()) || !mpz_perfect_square_p(q.get_den_mpz_t()))
        return {};
    mpz_class a, b;
    mpz_sqrt(a.get_mpz_t(), q.get_num_mpz_t());
    mpz_sqrt(b.get_mpz_t(), q.get_den_mpz_t());
    return mpq_class(a, b);
}
V character_field(const V &request) {
    for (const auto &c : request["charts"])
        if (!c["ambient"].empty() || c["theta"].asInt() >= 0)
            return {};
    for (const auto &item : request["charts"]) {
        Chart c(item);
        for (const auto &[strict, carrier] : c.strict)
            for (const auto &[id, divisor] : c.boundary) {
                const auto s = character(append(carrier, divisor), c.width);
                if (!s || rational_root(s->ratio))
                    continue;
                const auto &d = s->ratio;
                V out;
                out["d"] = d.get_str();
                auto relation = Polynomial{{Powers{2}, 1}, {Powers{0}, -d}};
                out["relation"] = encode_row(relation);
                out["embedding"] = "PolynomialRootIndexed(List(" + mpz_class(-d.get_num()).get_str() +
                                   ", 0, " + d.get_den().get_str() + "), 1)";
                return out;
            }
    }
    return {};
}
V prime_plan(const V &q) {
    const auto width = q["width"].asUInt();
    auto equations = parse(q["ideal"], width);
    const int theta = q["theta"].asInt(), dimension = q["dimension"].asInt();
    V result;
    Axes free;
    for (size_t i = 0; i < width; ++i)
        if (int(i) != theta)
            free.push_back(i);
    if (theta >= 0) {
        const auto relation = decode_row(q["relation"].asString(), width);
        equations.erase(std::remove(equations.begin(), equations.end(), relation), equations.end());
        for (const auto &f : equations)
            for (const auto &[p, c] : f)
                if (p[theta] != 0)
                    return result;
        if (!q["character"].isNull()) {
            const auto s = character(equations, width);
            if (s && int(free.size()) - int(s->fixed.size()) - 1 == dimension) {
                const auto r = rational_root(s->ratio / mpq_class(q["character"].asString()));
                if (r) {
                    result["primes"] = array();
                    for (int sign : {-1, 1}) {
                        auto f = s->monomial;
                        auto p = Powers(width);
                        p[theta] = 1;
                        f[p] += sign * (*r);
                        result["primes"].append(rows(append(s->fixed, {f})));
                    }
                    return result;
                }
            }
        }
    }
    Axes active;
    for (size_t k : free) {
        bool used = false;
        for (const auto &f : equations)
            for (const auto &[p, c] : f)
                if (p[k] != 0) {
                    used = true;
                    break;
                }
        if (used)
            active.push_back(k);
    }
    if (active.empty()) {
        if (!zero(equations))
            result["primes"] = array();
        else if (dimension == int(free.size())) {
            result["primes"] = array();
            result["primes"].append(array());
        }
        return result;
    }
    result["axes"] = array();
    for (size_t i : active)
        result["axes"].append(Json::UInt(i));
    result["dimension"] = dimension - int(free.size() - active.size());
    result["ideal"] = rows(equations);
    return result;
}

V diagonal(const V &request) {
    Chart a(request["a"]), b(request["b"]);
    const size_t width = a.width + b.width;
    const auto left = interval(0, a.width), right = interval(a.width, b.width);
    Basis graph;
    // Saturate by these factors one at a time.
    std::vector<Polynomial> multiplier;
    for (const auto &f : a.ambient)
        graph.push_back(mapped(f, left, width));
    for (const auto &f : b.ambient)
        graph.push_back(mapped(f, right, width));
    if (!request["transition"].isNull()) {
        for (const auto &relation : request["transition"]) {
            auto n = mapped(decode_row(relation[0].asString(), a.width), left, width);
            auto h = mapped(decode_row(relation[1].asString(), b.width), right, width);
            auto d = mapped(decode_row(relation[2].asString(), a.width), left, width);
            graph.push_back(difference(primary::multiply(h, d), n));
            multiplier.push_back(std::move(d));
        }
    } else {
        const bool same = request["descended"].asBool() && a.parent >= 0 && a.parent == b.parent;
        const auto &x = same ? a.repair_map : a.projections;
        const auto &y = same ? b.repair_map : b.projections;
        if (x.size() != y.size())
            throw std::invalid_argument("The chart maps use different base coordinates.");
        for (size_t i = 0; i < x.size(); ++i)
            graph.push_back(difference(mapped(x[i], left, width), mapped(y[i], right, width)));
    }
    if (a.theta >= 0) {
        if (b.theta < 0)
            throw std::invalid_argument("The chart fields do not agree.");
        graph.push_back(difference(axis(left[a.theta], width), axis(right[b.theta], width)));
    }
    V removed = array();
    auto include = [&](Chart &c, const Axes &axes) {
        for (const auto &[id, divisor] : c.boundary) {
            auto pivot = std::find_if(divisor.begin(), divisor.end(),
                                      [&](const auto &f) { return !c.contains(c.ambient, {f}); });
            if (pivot == divisor.end())
                throw std::invalid_argument("The exceptional ideal vanishes on its entire chart.");
            multiplier.push_back(mapped(*pivot, axes, width));
        }
        for (const auto &hole : c.holes) {
            Basis equations;
            for (const auto &f : hole)
                equations.push_back(mapped(f, axes, width));
            removed.append(rows(equations));
        }
    };
    include(a, left);
    include(b, right);
    V out;
    out["graph"] = rows(primary::saturate_lex(graph, multiplier, width));
    out["removed"] = removed;
    return out;
}
bool radical_contains(const Basis &ideal, const Basis &tested, size_t width) {
    const auto basis = primary::reduced(ideal, width, true);
    return std::all_of(tested.begin(), tested.end(), [&](const auto &f) {
        if (primary::member_lex(f, basis))
            return true;
        return primary::saturate_lex(basis, f, width) == Basis{unit(width)};
    });
}
bool faithful(const V &request) {
    auto graph = parse(request["graph"], 2 * request["width"].asUInt());
    const auto n = request["width"].asUInt();
    Basis diagonal;
    for (size_t i = 0; i < n; ++i)
        diagonal.push_back(difference(axis(i, 2 * n), axis(n + i, 2 * n)));
    if (!radical_contains(graph, diagonal, 2 * n))
        return false;
    const auto axes = interval(0, n);
    Axes fold = axes;
    fold.insert(fold.end(), axes.begin(), axes.end());
    for (auto &f : graph)
        f = mapped(f, fold, n);
    return radical_contains(parse(request["ambient"], n), graph, n);
}
V self_plan(const V &request) {
    Chart chart(request["chart"]);
    Basis geometric;
    for (size_t i = 0; i < chart.width; ++i)
        if (int(i) != chart.theta)
            geometric.push_back(axis(i, chart.width));
    const bool link = request["descended"].asBool() && chart.parent >= 0;
    const bool parent = link && chart.repair_map == geometric;
    const auto &images = link && !parent ? chart.repair_map : chart.projections;
    bool complete = std::all_of(geometric.begin(), geometric.end(), [&](const auto &f) {
        return std::find(images.begin(), images.end(), f) != images.end();
    });
    V out;
    out["identity"] = complete;
    out["ordinary_parent"] = parent;
    if (!complete && link)
        out["inverse"] = rows(images);
    // G(F(u)) = u certifies generic injectivity of an ordinary chart map
    // and, with its Jacobian, injectivity off the exceptional pivots. This
    // is what the closure of its self-overlap would show.
    out["birational"] = !complete && !link && explicit_chart(chart);
    return out;
}

// The explicit transitions between two ordinary charts in both directions:
// the coordinates of b on a ("forward") and of a on b ("backward"), each a
// list of [numerator, denominator] rows. Null when either chart map is not an
// open immersion off its exceptional pivots. "fresh" recomputes the inverses.
V explicit_pair(const V &request) {
    Chart a(request["a"]), b(request["b"]);
    if (request["fresh"].asBool())
        transition::forget();
    if (a.parent >= 0 || b.parent >= 0 || !explicit_chart(a) || !explicit_chart(b))
        return {};
    const auto ga = transition::inverse(a.projections, a.width), gb = transition::inverse(b.projections, b.width);
    const auto forward = explicit_transition(a, b, *gb), backward = explicit_transition(b, a, *ga);
    if (!forward || !backward)
        return {};
    auto encode = [](const transition::Fractions &map) {
        V out = array();
        for (const auto &[n, d] : map) {
            V pair = array();
            pair.append(encode_row(n));
            pair.append(encode_row(d));
            out.append(std::move(pair));
        }
        return out;
    };
    V out;
    out["forward"] = encode(*forward);
    out["backward"] = encode(*backward);
    return out;
}

V preflight(const V &q) {
    const int dim = q["dimension"].asInt();
    const bool intrinsic = q["intrinsic"].asBool();
    const int carrier = dim - int(intrinsic);
    V out;
    out["valid"] = true;
    out["carrier"] = carrier;
    out["check"] = array();
    out["restricted"] = intrinsic && dim >= 3;
    unsigned i = 0;
    for (const auto &chart : q["charts"]) {
        if (chart["ambient"].empty() && int(chart["width"].asUInt()) != dim)
            out["valid"] = false;
        if (!out["restricted"].asBool()) {
            if (intrinsic) {
                for (const auto &component : chart["components"])
                    if (component[2].asBool()) {
                        V row = array();
                        row.append(i);
                        row.append(component[1]);
                        out["check"].append(std::move(row));
                    }
            } else {
                V row = array();
                row.append(i);
                row.append(array());
                out["check"].append(std::move(row));
            }
        }
        ++i;
    }
    return out;
}
V exercise(const V &request, Callback callback) {
    Driver runner(request, callback);
    try {
        if (request["operation"] == "counted_curves")
            return runner.counted_curves(request);
        if (request["operation"] == "groups") {
            Group pieces;
            for (const auto &p : request["pieces"]) {
                const auto i = p[0].asUInt();
                pieces.emplace_back(Section{i, p[1].asString()}, parse(p[2], runner.charts.at(i).width));
            }
            V out = array();
            for (const auto &group : runner.group_indices(pieces)) {
                V ids = array();
                for (auto k : group)
                    ids.append(Json::UInt64(k));
                out.append(std::move(ids));
            }
            return out;
        }
        return runner.complex();
    } catch (const Incomplete &) {
        return {};
    }
}
// In this chart presentation the reduced ideal is the graph of polynomials
// in one free coordinate. The same presentation over Qbar proves smoothness
// and geometric irreducibility without splitting into individual primes.
bool affine_line_graph(const Basis &radical, size_t width) {
    if (radical.size() + 1 != width) return false;
    for (size_t free = 0; free < width; ++free) {
        std::set<size_t> solved;
        for (const auto &f : radical) {
            size_t pivot = width;
            bool graph = true;
            for (const auto &[e, c] : f) {
                for (size_t j = 0; j < width; ++j) {
                    if (j == free || e[j] == 0) continue;
                    if (pivot != width || total_degree(e) != 1) graph = false;
                    pivot = j;
                }
            }
            if (!graph || pivot == width || !solved.insert(pivot).second) break;
        }
        if (solved.size() + 1 == width) return true;
    }
    return false;
}

V single_curve(const V &input) {
    const auto &charts = input["charts"];
    if (!atlas::certificate::enabled() || charts.empty() || charts.size() > 4) return {};
    std::string label;
    try {
        atlas::DeadlineScope deadline(std::chrono::steady_clock::now() + std::chrono::milliseconds(10));
        primary::CertificateBudget work(4096);
        for (const auto &raw : charts) {
            const size_t n = raw["width"].asUInt();
            if (n < 3 || n > 4 || raw["components"].size() != 2 || raw["maps"].size() != 3 ||
                raw["theta"].asInt() >= 0 || !raw["holes"].empty()) return {};
            const auto &components = raw["components"];
            const unsigned s = components[0][2].asBool() ? 0 : 1;
            if (!components[s][2].asBool() || components[1-s][2].asBool()) return {};
            const auto &divisor = components[1-s];
            const auto &ambient = raw["ambient"], &maps = raw["maps"], &strict = components[s][1];
            const auto &exceptional = divisor[1];
            if (ambient.size() + maps.size() + strict.size() + exceptional.size() > 12) return {};
            for (const auto *encoded : {&ambient, &maps, &strict, &exceptional})
                for (const auto &row : *encoded)
                    if (row.asString().size() > 1024) return {};
            auto carrier = append(parse(ambient, n), parse(strict, n));
            auto section = append(carrier, parse(exceptional, n));
            auto projections = parse(maps, n);
            auto rows = append(section, projections);
            for (const auto &f : rows) {
                if (f.size() > 16) return {};
                for (const auto &[e, a] : f)
                    if (total_degree(e) > 6 || mpz_sizeinbase(a.get_num_mpz_t(), 2) > 128 ||
                        mpz_sizeinbase(a.get_den_mpz_t(), 2) > 128) return {};
            }
            const Basis empty_fibre{unit(n)};
            if (primary::reduced(append(carrier, projections), n, true) == empty_fibre) continue;
            if (!label.empty() || divisor[0].asString().empty() ||
                primary::reduced(rows, n, true) == empty_fibre) return {};
            // The canonical cover certifies the smooth strict transform.
            // Test the whole reduced divisor here. Using just its fibre or
            // the owned part can hide another branch or a self-intersection.
            if (!affine_line_graph(primary::radical_lex(section, n), n)) return {};
            label = divisor[0].asString();
        }
        if (label.empty() || deadline.expired()) return {};
    } catch (const std::runtime_error &) {
        atlas::check_deadline();
        return {};
    }
    V vertex, result;
    vertex["id"] = label;
    vertex["dimension"] = 1;
    atlas::surface::unweighted(vertex);
    result["vertices"] = array();
    result["vertices"].append(std::move(vertex));
    result["cells"] = array();
    result["status"] = "complete";
    result["convention"] = "Exceptional divisor on the smooth strict transform in the germ over the origin over Qbar.";
    return result;
}
} // namespace

extern "C" const char *atlas_chart_gluing(const char *input, Callback callback) noexcept {
    return atlas::sparse_json::invoke(input, [&](const V &request) { return exercise(request, callback); });
}

extern "C" const char *atlas_chart_geometry(const char *input) noexcept {
    return atlas::sparse_json::invoke(input, [](const V &request) -> V {
        auto op = request["operation"].asString();
        if (op == "preflight")
            return preflight(request);
        if (op == "diagonal")
            return diagonal(request);
        if (op == "self")
            return self_plan(request);
        if (op == "faithful")
            return faithful(request);
        if (op == "transition")
            return explicit_pair(request);
        if (op == "character_field")
            return character_field(request);
        if (op == "prime_plan")
            return prime_plan(request);
        if (op == "single_curve")
            return single_curve(request);
        throw std::invalid_argument("Unknown affine chart geometry operation.");
    });
}

extern "C" int atlas_single_curve_abi() noexcept { return 1; }
