// Embedded resolution of reduced hypersurfaces over F_p by certificate search.
// The algebraic verifier is independent of the order in which the search
// proposes centres or principal opens. See docs/thematic/prime-resolution.md.
#include "prime_witness_enumeration.hpp"
#include "affine_ideal_resolution.hpp"
#include "prime_localization.hpp"
#include "ring_presentation.hpp"
#include "rational_sparse_json.hpp"
#include <algorithm>
#include <chrono>
#include <cctype>
#include <set>

namespace atlas::prime {
JsonValue legacy_cusp(const JsonValue &request);
namespace {
using J = JsonValue;
const char *kind = "prime-rees-snc-v1";
const char *extension_kind = "finite-rees-snc-v1";
J array() { return J(Json::arrayValue); }
void require(bool ok, const char *why) {
    if (!ok)
        throw std::invalid_argument(why);
}
} // namespace
Names resolution_variables(const J &input, bool allow_empty) {
    require(input.isArray() && (allow_empty || !input.empty()), "Supply ordered source coordinates.");
    Names names;
    std::set<std::string> seen;
    for (const auto &item : input) {
        require(item.isString(), "Invalid coordinate name.");
        auto s = item.asString();
        require(s.size() && s.size() <= 24 && std::isalpha(static_cast<unsigned char>(s.front())) &&
                    s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") ==
                        s.npos &&
                    seen.insert(s).second,
                "Invalid or duplicate coordinate name.");
        names.push_back(s);
    }
    return names;
}
namespace {
struct Problem {
    Field field;
    AffineRing ring;
    Poly f;
    Basis singular;
    bool intrinsic;
    Problem(const J &p, const J &names, const J &expression, const J &mode, const J &descriptor)
        : field(p.asString()), ring{field, resolution_variables(names), read_extension(descriptor, field)},
          f(ring.read(expression.asString())), intrinsic(mode == "intrinsic") {
        require(!ring.extension ||
                    std::find(ring.names.begin(), ring.names.end(), ring.extension->name) == ring.names.end(),
                "A coordinate shadows the finite-field generator.");
        require(mode == "embedded" || intrinsic, "Invalid resolution mode.");
        require(!f.empty(), "The zero polynomial does not define a hypersurface.");
        require(!f.count(Powers(ring.names.size())), "The hypersurface must pass through the origin.");
        require(ring.squarefree(f), "Positive-characteristic resolution requires a reduced hypersurface.");
        singular.push_back(f);
        for (size_t j = 0; j < ring.names.size(); ++j) {
            auto d = ring.derivative(f, j);
            if (!d.empty())
                singular.push_back(std::move(d));
        }
    }
    bool supports(const Basis &centre) const {
        if (centre == Basis{ring.one()})
            return true;
        if (centre.empty() ||
            std::any_of(centre.begin(), centre.end(), [](const auto &g) { return g.empty(); }))
            return false;
        if (std::set<Poly>(centre.begin(), centre.end()).size() != centre.size())
            return false;
        return std::all_of(singular.begin(), singular.end(),
                           [&](const Poly &g) { return ring.radical_contains(centre, g); });
    }
};
} // namespace
Basis read_basis(const AffineRing &r, const J &list) {
    require(list.isArray(), "Missing polynomial list.");
    Basis b;
    for (const auto &item : list) {
        require(item.isString(), "Expected a polynomial.");
        b.push_back(r.read(item.asString()));
    }
    return b;
}
namespace {
J encode_patch(const AffineRing &r, const CrossingPatch &p) {
    J q;
    q["open"] = r.text(p.open);
    q["strict"] = r.text(p.strict);
    q["exceptional"] = texts(r, p.exceptional);
    q["orders"] = array();
    for (const auto &m : p.orders)
        q["orders"].append(integer_json(m));
    return q;
}
CrossingPatch decode_patch(const AffineRing &r, const J &q) {
    require(q["open"].isString() && q["strict"].isString() && q["orders"].isArray(),
            "Invalid crossing certificate.");
    CrossingPatch p{
        r.read(q["open"].asString()), r.read(q["strict"].asString()), read_basis(r, q["exceptional"]), {}};
    for (const auto &m : q["orders"])
        p.orders.emplace_back(m.asString(), 10);
    return p;
}
struct Cover {
    ReesChart chart;
    Basis opens;
    J patches = array(), charts = array();
    bool complete = false;
    void consider(const Problem &x, const CrossingPatch &p) {
        if (complete || p.open.empty())
            return;
        auto remaining = chart.relations;
        remaining.insert(remaining.end(), opens.begin(), opens.end());
        if (!opens.empty() && chart.ring.radical_contains(remaining, p.open))
            return;
        auto cert = verify_patch(chart, p, x.ring.names, x.intrinsic);
        if (!cert)
            return;
        patches.append(encode_patch(chart.ring, p));
        charts.append(*cert);
        opens.push_back(p.open);
        remaining.push_back(p.open);
        complete = p.open == chart.ring.one() || chart.ring.empty(remaining);
    }
};
// An elementary coordinate change fixes the origin and has an explicit inverse.
// Both the centre in source coordinates and the shear are saved for replay.
struct Shear {
    size_t target;
    Poly offset;
    Basis images(const AffineRing &r, bool inverse = false) const {
        Basis map;
        for (size_t j = 0; j < r.names.size(); ++j)
            map.push_back(r.variable(j));
        auto correction = inverse ? offset : r.difference({}, offset);
        map[target] = r.difference(map[target], correction);
        return map;
    }
};
mpz_class degree(const Powers &e) {
    mpz_class total = 0;
    for (const auto &v : e)
        total += v;
    return total;
}
std::vector<Shear> tangent_shears(const Problem &x) {
    Poly tangent;
    std::optional<mpz_class> order;
    for (const auto &[e, c] : x.f) {
        auto total = degree(e);
        if (!order || total < *order) {
            order = total;
            tangent.clear();
        }
        if (total == *order)
            tangent[e] = c;
    }
    std::vector<Shear> choices;
    auto factors = x.ring.factors(tangent);
    if (!factors)
        return {};
    for (const auto &[line, m] : *factors) {
        if (line.size() < 2 ||
            !std::all_of(line.begin(), line.end(), [](const auto &t) { return degree(t.first) == 1; }))
            continue;
        // Solve this tangent hyperplane for its last participating variable.
        const auto &[e, c] = *line.begin();
        auto target = static_cast<size_t>(std::find(e.begin(), e.end(), 1) - e.begin());
        auto offset = line;
        offset.erase(e);
        for (auto &[u, a] : offset)
            a = x.ring.subtract(0, x.ring.divide(a, c));
        choices.push_back({target, std::move(offset)});
    }
    return choices;
}
struct Model {
    Basis centre;
    std::vector<Cover> cover;
    mpz_class next_patch = 0;
    std::optional<Shear> shear;
    Model(const Problem &x, const Basis &c, std::optional<Shear> coordinate_change = {})
        : centre(c), shear(coordinate_change) {
        Basis generators = c;
        auto equation = x.f;
        Basis change;
        if (shear) {
            change = shear->images(x.ring);
            equation = x.ring.substitute(x.f, change);
            for (auto &g : generators) {
                g = x.ring.substitute(g, change);
                require(g.size() == 1 && g.begin()->second == 1,
                        "The saved shear must give a monomial centre.");
            }
        }
        for (size_t i = 0; i < c.size(); ++i) {
            auto chart = rees_chart(x.ring, equation, generators, i);
            if (shear) {
                Basis projection;
                for (const auto &g : change)
                    projection.push_back(chart.ring.substitute(g, chart.projection));
                chart.projection = std::move(projection);
            }
            cover.push_back({std::move(chart), {}});
        }
    }
    bool complete() const {
        return std::all_of(cover.begin(), cover.end(), [](const Cover &c) { return c.complete; });
    }
};

// Global labels are immediate for affine toric plane charts of an m-primary
// ideal, and for the ordinary point blowup in every dimension. Otherwise
// retain local equations; a geometric decomposition over F_p-bar is separate.
void incidence(const Problem &x, const Model &m, J &rec) {
    auto &dual = rec["dual_complex"];
    dual["vertices"] = array();
    dual["cells"] = array();
    dual["convention"] = "Geometric exceptional components over the origin.";
    if (m.centre == Basis{x.ring.one()}) {
        dual["status"] = "complete";
        return;
    }
    dual["status"] = "partial";
    dual["reason"] =
        "Local crossing equations are certified. Global geometric component incidence has not been computed.";
    if (x.intrinsic)
        return;
    const auto n = x.ring.names.size();
    Basis origin;
    for (size_t j = 0; j < n; ++j)
        origin.push_back(x.ring.variable(j));
    bool plane =
        n == 2 &&
        std::all_of(m.centre.begin(), m.centre.end(), [](const Poly &g) { return g.size() == 1; }) &&
        std::any_of(m.centre.begin(), m.centre.end(), [](const Poly &g) { return !g.begin()->first[0]; }) &&
        std::any_of(m.centre.begin(), m.centre.end(), [](const Poly &g) { return !g.begin()->first[1]; });
    if (!plane && m.centre != origin)
        return;
    std::map<Powers, J> vertices;
    std::vector<std::vector<Powers>> rows;
    for (const auto &c : m.cover) {
        if (!c.chart.relations.empty() || c.opens != Basis{c.chart.ring.one()})
            return;
        std::vector<Powers> axes;
        for (const auto &local : c.charts[0]["local_exceptional"]) {
            auto g = c.chart.ring.read(local["equation"].asString());
            size_t j = 0;
            while (j < n && c.chart.ring.variable(j) != g)
                ++j;
            if (j == n)
                return;
            Powers ray;
            for (const auto &h : c.chart.projection) {
                if (h.size() != 1)
                    return;
                ray.push_back(h.begin()->first[j]);
            }
            auto &v = vertices[ray];
            if (!v.isNull() && v["total_multiplicity"] != local["total_multiplicity"])
                return;
            v["total_multiplicity"] = local["total_multiplicity"];
            axes.push_back(ray);
        }
        rows.push_back(axes);
    }
    dual.removeMember("reason");
    dual["status"] = "complete";
    for (auto &[ray, v] : vertices) {
        v["id"] = "E" + std::to_string(dual["vertices"].size() + 1);
        dual["vertices"].append(v);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        auto &chart = rec["charts"][static_cast<Json::ArrayIndex>(i)];
        J edge = array();
        for (size_t j = 0; j < rows[i].size(); ++j) {
            auto e = chart["local_exceptional"][static_cast<Json::ArrayIndex>(j)];
            e["id"] = vertices.at(rows[i][j])["id"];
            edge.append(e["id"]);
            chart["exceptional"].append(e);
        }
        if (edge.size() == 2) {
            J cell;
            cell["dimension"] = 1;
            cell["vertices"] = edge;
            cell["faces"] = edge;
            dual["cells"].append(cell);
        }
    }
}
J record(const Problem &x, const Model &m) {
    require(m.complete(), "The principal opens do not cover every standard Rees chart.");
    J rec;
    rec["schema_version"] = 1;
    rec["status"] = "resolved";
    rec["engine"] = x.ring.extension ? "finite-field-rees" : "prime-field-rees";
    rec["mode"] = x.intrinsic ? "intrinsic" : "embedded";
    rec["coefficient_field"]["kind"] = "prime";
    rec["coefficient_field"]["characteristic"] = integer_json(x.field.modulus());
    rec["base_field"] = "GF(" + x.field.modulus().get_str() + ")";
    if (x.ring.extension) {
        rec["coefficient_field"] = x.ring.extension->declaration;
        rec["base_field"] = "GF(" + x.ring.extension->order.get_str() + ")";
    }
    rec["geometric_field"] = "algebraic closure of " + rec["base_field"].asString();
    rec["summary"] = x.intrinsic ? "Regular strict transform over the prime field."
                                 : "Certified embedded resolution over the prime field.";
    if (x.ring.extension)
        rec["summary"] = x.intrinsic ? "Regular strict transform over the finite extension field."
                                     : "Certified embedded resolution over the finite extension field.";
    rec["polynomial"] = x.ring.text(x.f);
    for (const auto &name : x.ring.names) {
        rec["variables"].append(name);
        rec["origin"].append(0);
    }
    rec["certificate"]["kind"] = x.ring.extension ? extension_kind : kind;
    rec["certificate"]["centre"] = texts(x.ring, m.centre);
    if (m.shear) {
        auto &shear = rec["certificate"]["shear"];
        shear["target"] = static_cast<Json::Int64>(m.shear->target);
        if (x.ring.names.size() == 2 && !x.ring.extension)
            shear["coefficient"] = integer_json(m.shear->offset.begin()->second.get_num());
        else
            shear["offset"] = x.ring.text(m.shear->offset);
    }
    rec["steps"] = array();
    if (m.centre != Basis{x.ring.one()}) {
        J step;
        step["operation"] = "ordinary_blowup";
        step["centre"] = rec["certificate"]["centre"];
        rec["steps"].append(step);
    }
    rec["charts"] = array();
    for (size_t i = 0; i < m.cover.size(); ++i) {
        const auto &c = m.cover[i];
        rec["certificate"]["cover"].append(c.patches);
        for (Json::ArrayIndex j = 0; j < c.charts.size(); ++j) {
            auto chart = c.charts[j];
            if (x.intrinsic && chart["ambient_ideal"].size() == 1 && chart["ambient_ideal"][0] == "1")
                continue;
            chart["pivot_index"] = static_cast<Json::Int64>(i);
            chart["id"] =
                "C" + std::to_string(i + 1) + (c.charts.size() > 1 ? "." + std::to_string(j + 1) : "");
            rec["charts"].append(chart);
        }
    }
    incidence(x, m, rec);
    return rec;
}

class Search {
    const Problem &x;
    std::set<Basis> seen;
    std::vector<Model> pending;
    J answer;
    void propose(const Basis &centre, std::optional<Shear> shear = {}) {
        if ((!shear && seen.count(centre)) || !x.supports(centre))
            return;
        if (!shear)
            seen.insert(centre);
        Model model(x, centre, shear);
        for (auto &c : model.cover) {
            if (auto witness = propose_crossings(c.chart))
                c.consider(x, *witness);
            if (!c.complete && !c.chart.relations.empty())
                if (auto witness = propose_crossings(c.chart, true))
                    c.consider(x, *witness);
            if (!c.complete && !smooth_model(c.chart))
                return;
        }
        if (model.complete())
            answer = record(x, model);
        else
            pending.push_back(std::move(model));
    }

  public:
    explicit Search(const Problem &x) : x(x) {}
    J run(double seconds) {
        auto start = std::chrono::steady_clock::now();
        auto expired = [&] {
            return seconds > 0 &&
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() >= seconds;
        };
        // The global smoothness test for the identity needs no factorization.
        Model identity(x, {x.ring.one()});
        identity.cover[0].consider(x, {x.ring.one(), x.f, {}, {}});
        if (identity.complete())
            return record(x, identity);
        Basis origin;
        for (size_t j = 0; j < x.ring.names.size(); ++j)
            origin.push_back(x.ring.variable(j));
        propose(origin);
        if (!answer.isNull() || expired())
            return answer;
        auto fan = plane_newton_centre(x.ring, x.f);
        if (!fan.empty()) {
            propose(fan);
            if (!answer.isNull() || expired())
                return answer;
        }
        for (const auto &shear : tangent_shears(x)) {
            auto transformed = x.ring.substitute(x.f, shear.images(x.ring));
            auto ideal = plane_newton_centre(x.ring, transformed);
            for (auto &g : ideal)
                g = x.ring.substitute(g, shear.images(x.ring, true));
            if (!ideal.empty())
                propose(ideal, shear);
            if (!answer.isNull() || expired())
                return answer;
        }
        propose(x.ring.basis(x.singular));
        if (!answer.isNull() || expired())
            return answer;
        for (mpz_class index = 0; !expired(); ++index) {
            Basis centre;
            for (const auto &g : natural_list(index))
                centre.push_back(polynomial_number(x.ring, g));
            if (centre.size() > 1)
                propose(centre);
            if (!answer.isNull())
                return answer;
            for (auto &model : pending) {
                for (auto &c : model.cover)
                    if (!c.complete)
                        c.consider(x, patch_number(c.chart.ring, model.next_patch));
                if (model.complete())
                    return record(x, model);
                ++model.next_patch;
                if (expired())
                    return {};
            }
        }
        return {};
    }
};
J operation(const J &q) {
    if (q["operation"] == "ring-presentation")
        return ring_presentation_operation(q);
    if (q["operation"] == "localization")
        return localization_operation(q);
    if (q["operation"] == "verify") {
        J request = q;
        request["operation"] = "replay";
        auto incidence = operation(request);
        const auto &record = q["record"];
        J result;
        result["status"] = "verified";
        result["chart_count"] = record["charts"].size();
        result["mode"] = record["mode"];
        result["base_field"] = record["base_field"];
        result["incidence_status"] = incidence["status"];
        result["scope"] = record.get("scope", "germ_at_origin");
        if (record.isMember("prime")) {
            result["prime_basis"] = record["certificate"]["prime_basis"];
            result["dimension"] = record["dimension"];
        }
        return result;
    }
    if (q["operation"] == "resolve") {
        if (q.isMember("generators"))
            return resolve_ideal(q);
        Problem x(q["characteristic"], q["variables"], q["polynomial"], q["mode"], q["coefficient_field"]);
        if (!x.ring.extension && !x.intrinsic && x.field.modulus() == 2 && x.ring.names.size() == 2 &&
            (x.f == Poly{{{3, 0}, 1}, {{0, 2}, 1}} || x.f == Poly{{{2, 0}, 1}, {{0, 3}, 1}}))
            return legacy_cusp(q);
        return Search(x).run(q.get("seconds", 0).asDouble());
    }
    require(q["operation"] == "replay", "Unknown prime-field resolution operation.");
    J saved = q["record"];
    const J cert = saved["certificate"];
    if (cert["kind"] == "affine-ideal-rees-v1" || saved.isMember("generators"))
        return replay_ideal(saved);
    if (cert["kind"] == "monomial-rees-plane-v1")
        return legacy_cusp(q);
    require(cert["kind"] == kind || cert["kind"] == extension_kind,
            "Unknown prime-field resolution certificate.");
    Problem x(saved["coefficient_field"]["characteristic"], saved["variables"], saved["polynomial"],
              saved["mode"], saved["coefficient_field"]);
    const auto centre = read_basis(x.ring, cert["centre"]);
    require(x.supports(centre), "Blowup centre is not supported on the singular locus.");
    std::optional<Shear> change;
    if (cert.isMember("shear")) {
        const auto &shear = cert["shear"];
        require(shear["target"].isUInt() && shear["target"].asUInt() < x.ring.names.size(),
                "Invalid shear target.");
        auto target = shear["target"].asUInt();
        Poly offset;
        if (x.ring.names.size() == 2 && !x.ring.extension) {
            mpz_class coefficient(shear["coefficient"].asString(), 10);
            require(coefficient > 0 && coefficient < x.field.modulus(), "Invalid shear coefficient.");
            offset = x.ring.variable(1 - target);
            offset.begin()->second = coefficient;
        } else {
            offset = x.ring.read(shear["offset"].asString());
            require(!offset.empty() && std::all_of(offset.begin(), offset.end(),
                                                   [&](const auto &term) {
                                                       return term.first[target] == 0 &&
                                                              degree(term.first) == 1;
                                                   }),
                    "Invalid linear shear.");
        }
        change = Shear{target, std::move(offset)};
    }
    Model m(x, centre, change);
    require(cert["cover"].isArray() && cert["cover"].size() == centre.size(),
            "Missing or duplicated Rees pivot.");
    for (Json::ArrayIndex i = 0; i < cert["cover"].size(); ++i) {
        const auto &patches = cert["cover"][i];
        require(patches.isArray(), "Missing crossing patches.");
        for (const auto &q : patches)
            m.cover[i].consider(x, decode_patch(m.cover[i].chart.ring, q));
    }
    auto verified = record(x, m);
    if (!saved.isMember("dual_complex"))
        saved["dual_complex"] = verified["dual_complex"];
    saved.removeMember("execution");
    saved.removeMember("elapsed_ms");
    require(saved == verified, "Saved record differs from its verified blowup and crossing certificate.");
    return verified["dual_complex"];
}
} // namespace
} // namespace atlas::prime
extern "C" const char *atlas_prime_resolution(const char *input) noexcept {
    return atlas::sparse_json::invoke(input, atlas::prime::operation);
}
