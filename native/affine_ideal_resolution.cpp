#include "affine_ideal_resolution.hpp"
#include "prime_crossings.hpp"
#include "prime_witness_enumeration.hpp"
#include "prime_localization.hpp"
#include <chrono>
#include <functional>
#include <set>

namespace atlas::prime {
namespace {
using J = JsonValue;
J array() { return J(Json::arrayValue); }
Basis joined(Basis first, const Basis &other) {
    first.insert(first.end(), other.begin(), other.end());
    return first;
}
// On D(h), selected equations S generate I whenever h belongs to S:I.
// Compute the colon by intersecting S:f for the remaining generators.
// This guards the Jacobian test against extra equations and embedded components.
Basis generation_locus(const AffineRing &r, const Basis &selected, const Basis &ideal) {
    const auto gb = r.basis(selected);
    Basis result{r.one()};
    for (const auto &f : ideal) {
        if (r.remainder(f, gb).empty())
            continue;
        Basis colon;
        for (const auto &multiple : r.intersect(gb, {f})) {
            auto quotient = r.quotient({}, multiple, f);
            if (!quotient)
                throw std::logic_error("Invalid principal-ideal intersection.");
            colon.push_back(*quotient);
        }
        result = result == Basis{r.one()} ? colon : r.intersect(result, colon);
        if (result.empty())
            break;
    }
    return result;
}

// Cover the generically smooth locus by standard smooth presentations.
// Schematic density means that the entire source is the closure of a
// reduced scheme of pure codimension c, including its scheme structure.
bool dense_smooth_locus(const AffineRing &r, const Basis &input, const Basis &gb, size_t c,
                        const Basis &singular, const PrimeLocalization *local, Poly &source_open) {
    auto dense = [&](const Basis &opens) {
        if (r.dense_complement(gb, opens))
            return true;
        if (!local)
            return false;
        // I and the schematic closure agree on D(s) when s lies in I:closure.
        Basis closure{r.one()};
        for (const auto &g : opens)
            closure = r.intersect(closure, r.saturate(gb, g));
        for (const auto &s : generation_locus(r, gb, closure))
            if (local->unit(s)) {
                source_open = s;
                return true;
            }
        return false;
    };
    if ((input.size() == c || gb.size() == c) && (!local || c == ideal_height(r, gb)))
        return dense(singular);
    const auto &rows = input.size() < gb.size() ? input : gb;
    Basis selected, opens;
    std::function<bool(size_t)> visit = [&](size_t start) {
        if (selected.size() == c) {
            auto minors = jacobian_minors(r, selected, c);
            if (minors.empty())
                return false;
            // One standard smooth open suffices if its schematic closure
            // already equals the entire input. Monomial minors are cheap to invert.
            for (const auto &minor : minors)
                if (minor.size() == 1 && r.saturate(selected, minor) == gb)
                    return true;
            const auto coefficients = generation_locus(r, selected, gb);
            for (const auto &h : coefficients)
                for (const auto &minor : minors) {
                    auto open = r.remainder(r.multiply(h, minor), gb);
                    if (open.empty())
                        continue;
                    if (r.saturate(gb, open) == gb)
                        return true;
                    opens.push_back(std::move(open));
                }
            return false;
        }
        for (size_t j = start; j + c - selected.size() <= rows.size(); ++j) {
            selected.push_back(rows[j]);
            if (visit(j + 1))
                return true;
            selected.pop_back();
        }
        return false;
    };
    return visit(0) || dense(opens);
}
struct Variety {
    std::unique_ptr<Field> prime;
    AffineRing ring;
    Basis input, ideal, singular, origin;
    std::unique_ptr<PrimeLocalization> local;
    Basis prime_input;
    Poly source_open;
    size_t codimension, local_height = 0;
    bool embedded;
    std::string source_order, prime_order;
    J local_ideal;
    explicit Variety(const J &request)
        : prime(request["coefficient_field"]["kind"] == "rational" ? nullptr :
                std::make_unique<Field>(request["coefficient_field"]["characteristic"].asString())),
          ring{prime.get(), resolution_variables(request["variables"], true),
               prime ? read_extension(request["coefficient_field"], *prime) : nullptr},
          input(read_basis(ring, request["generators"])), ideal(ring.basis(input)),
          embedded(request["mode"] == "embedded"), source_order(request.get("ideal_order", "grevlex").asString()),
          prime_order(request.get("prime_order", "grevlex").asString()) {
        if (source_order != "lex" && source_order != "grevlex")
            throw std::invalid_argument("Invalid ideal presentation order.");
        if (!embedded && request["mode"] != "intrinsic")
            throw std::invalid_argument("Invalid resolution mode.");
        if (ring.extension &&
            std::find(ring.names.begin(), ring.names.end(), ring.extension->name) != ring.names.end())
            throw std::invalid_argument("A coordinate shadows the finite-field generator.");
        if (ideal == Basis{ring.one()})
            throw std::invalid_argument("The unit ideal defines the empty scheme.");
        source_open = ring.one();
        if (request.isMember("prime")) {
            if (prime_order != "grevlex" && prime_order != "lex")
                throw std::invalid_argument("Invalid prime presentation order.");
            prime_input = read_basis(ring, request["prime"]);
            local = std::make_unique<PrimeLocalization>(ring, prime_input);
            for (const auto &f : ideal)
                if (local->unit(f))
                    throw std::invalid_argument("The specified prime must contain the defining ideal.");
            local_height = ideal_height(ring, local->prime);
        }
        if (request.isMember("local_ideal")) {
            if (!local)
                throw std::invalid_argument("A local ideal requires its localization prime.");
            local_ideal = local->ideal_presentation(input, request["local_ideal"]);
        }
        codimension = ideal_height(ring, ideal);
        for (;;) {
            singular = ring.basis(joined(ideal, jacobian_minors(ring, ideal, codimension)));
            if (dense_smooth_locus(ring, input, ideal, codimension, singular, local.get(), source_open))
                break;
            if (!local || codimension == local_height)
                throw std::invalid_argument(
                    "Ideal resolution requires a reduced, equidimensional scheme on the specified domain.");
            ++codimension;
        }
        for (size_t i = 0; i < ring.names.size(); ++i)
            origin.push_back(ring.variable(i));
    }
    bool supports(const Basis &centre) const {
        if (centre == Basis{ring.one()})
            return true;
        if (local && std::any_of(centre.begin(), centre.end(), [&](const Poly &g) { return local->unit(g); }))
            return false;
        if (centre.size() < 2 ||
            std::any_of(centre.begin(), centre.end(), [](const Poly &g) { return g.empty(); }) ||
            std::set<Poly>(centre.begin(), centre.end()).size() != centre.size() || ring.empty(centre))
            return false;
        return std::all_of(singular.begin(), singular.end(),
                           [&](const Poly &g) { return ring.radical_contains(centre, g); });
    }
};

// A pivot cuts out the full exceptional support on its standard affine.
// Factoring in the polynomial presentation proposes boundary equations; mutual
// radical containment and the Jacobian tests certify them on the actual chart.
std::optional<Basis> exceptional_boundary(const BlowupChart &chart) {
    const auto &r = chart.ring;
    if (chart.pivot == r.one())
        return Basis{};
    Basis boundary;
    auto factors = r.factors(chart.pivot);
    if (!factors)
        return {};
    auto product = r.one();
    for (const auto &[g, e] : *factors) {
        if (r.empty(joined(chart.relations, {g})))
            continue;
        boundary.push_back(g);
        product = r.multiply(product, g);
    }
    if (!r.radical_contains(joined(chart.relations, {chart.pivot}), product) ||
        !r.radical_contains(joined(chart.relations, {product}), chart.pivot))
        return {};
    return boundary;
}
std::optional<J> check_chart(const Variety &v, const Basis &centre, size_t pivot, bool point_blowup) {
    auto chart = blowup_chart(v.ring, centre, pivot);
    const auto &r = chart.ring;
    Basis pulled_back;
    for (const auto &f : v.input)
        pulled_back.push_back(r.remainder(r.substitute(f, chart.projection), chart.relations));
    auto strict = r.saturate(joined(chart.relations, pulled_back), chart.pivot);
    const auto ambient_height = r.names.size() - chart.dimension;
    const auto strict_height = ambient_height + v.codimension;
    Basis boundary;
    std::set<Poly> denominators{v.source_open};
    AvoidLocus avoid;
    if (v.local)
        avoid = [&](const Basis &bad) {
            auto s = v.local->avoiding(r, chart.projection, bad);
            if (!s)
                return false;
            denominators.insert(*s);
            return true;
        };
    if (v.embedded) {
        auto proposal = exceptional_boundary(chart);
        if (!proposal || !transverse(r, chart.relations, *proposal, ambient_height, avoid))
            return {};
        boundary = std::move(*proposal);
    }
    // The strict scheme is the closure of the inverse image off the centre:
    // it inherits reducedness and pure dimension from the certified source.
    if (!transverse(r, strict, boundary, strict_height, avoid))
        return {};
    J row;
    if (v.local) {
        if (!v.embedded)
            avoid(strict); // A pivot may be empty only after base change.
        auto s = v.ring.one();
        for (const auto &factor : denominators)
            if (factor != v.ring.one())
                s = v.ring.multiply(s, factor);
        row["source_open"] = v.ring.text(s);
        if (s != v.ring.one()) {
            // Present the chart on D(s) by adjoining the inverse of its pullback.
            auto image = r.substitute(s, chart.projection);
            auto extended = r.extend("localInv");
            auto inverse_relation =
                extended.difference(extended.multiply(extended.variable(0), lift(image)), extended.one());
            chart.ring = std::move(extended);
            chart.projection = lifted(chart.projection);
            chart.pivot = lift(chart.pivot);
            boundary = lifted(boundary);
            pulled_back = lifted(pulled_back);
            chart.relations = r.basis(joined(lifted(chart.relations), {inverse_relation}));
            strict = r.basis(joined(lifted(strict), {inverse_relation}));
        }
    }
    row["id"] = "C" + std::to_string(pivot + 1);
    row["pivot_index"] = integer_json(mpz_class(pivot));
    row["coordinates"] = array();
    row["map"] = J(Json::objectValue);
    for (const auto &n : r.names)
        row["coordinates"].append(n);
    for (size_t i = 0; i < v.ring.names.size(); ++i)
        row["map"][v.ring.names[i]] = r.text(chart.projection[i]);
    row["pivot_generator"] = r.text(chart.pivot);
    row["ambient_total_transform"] = texts(r, pulled_back);
    row["strict_ideal"] = texts(r, strict);
    Basis relative;
    for (const auto &f : strict) {
        auto g = r.remainder(f, chart.relations);
        if (!g.empty())
            relative.push_back(std::move(g));
    }
    row["strict_transform"] = texts(r, relative);
    row["blowup_relations"] = texts(r, chart.relations);
    row["ambient_ideal"] = texts(r, v.embedded ? chart.relations : strict);
    row["exceptional"] = row["local_exceptional"] = array();
    for (const auto &g : boundary) {
        J e;
        e["equation"] = r.text(g);
        row["local_exceptional"].append(e);
        if (point_blowup) {
            e["id"] = "E1";
            row["exceptional"].append(e);
        }
    }
    return row;
}
std::optional<J> model(const Variety &v, const Basis &centre) {
    if (!v.supports(centre))
        return {};
    bool identity = centre == Basis{v.ring.one()};
    bool point_blowup = !identity && centre == v.origin;
    J rec;
    rec["certificate"]["kind"] = "affine-ideal-rees-v1";
    rec["certificate"]["centre"] = texts(v.ring, centre);
    rec["certificate"]["empty_pivots"] = array();
    if (v.local)
        rec["certificate"]["empty_pivot_opens"] = array();
    rec["charts"] = array();
    for (size_t i = 0; i < centre.size(); ++i) {
        auto chart = check_chart(v, centre, i, point_blowup);
        if (!chart)
            return {};
        if (!v.embedded && (*chart)["strict_ideal"].size() == 1 && (*chart)["strict_ideal"][0] == "1") {
            rec["certificate"]["empty_pivots"].append(integer_json(mpz_class(i)));
            if (v.local)
                rec["certificate"]["empty_pivot_opens"].append((*chart)["source_open"]);
        } else
            rec["charts"].append(*chart);
    }
    rec["steps"] = array();
    if (!identity) {
        J step;
        step["operation"] = "ordinary_blowup";
        step["centre"] = rec["certificate"]["centre"];
        rec["steps"].append(step);
    }
    rec["scope"] = v.local ? "at_prime" : "global_affine";
    if (v.local) {
        rec["prime_order"] = v.prime_order;
        rec["prime"] = texts(v.ring, v.prime_input);
        rec["certificate"]["kind"] = "localized-ideal-rees-v1";
        rec["certificate"]["prime_basis"] = texts(v.ring, v.local->prime);
        rec["certificate"]["source_open"] = v.ring.text(v.source_open);
        if (!v.local_ideal.isNull()) {
            rec["local_ideal"] = v.local_ideal;
            rec["certificate"]["kind"] = "local-fraction-ideal-rees-v1";
        }
    }
    rec["schema_version"] = 1;
    rec["status"] = "resolved";
    rec["engine"] = "affine-ideal-rees";
    rec["mode"] = v.embedded ? "embedded" : "intrinsic";
    rec["summary"] = v.embedded ? "Smooth strict transform transverse to the exceptional boundary."
                                : "Smooth variety with a proper birational map to the affine source.";
    if (v.local)
        rec["summary"] =
            v.embedded
                ? "Smooth strict transform transverse to the exceptional boundary over the specified prime."
                : "Smooth resolution over the specified local ring.";
    rec["variables"] = array();
    for (const auto &n : v.ring.names)
        rec["variables"].append(n);
    rec["generators"] = texts(v.ring, v.input);
    rec["ideal_order"] = v.source_order;
    rec["codimension"] = integer_json(mpz_class(v.codimension));
    rec["dimension"] =
        integer_json(mpz_class((v.local ? v.local_height : v.ring.names.size()) - v.codimension));
    J &field = rec["coefficient_field"];
    if (v.ring.extension)
        field = v.ring.extension->declaration;
    else if (!v.prime)
        field["kind"] = "rational";
    else {
        field["kind"] = "prime";
        field["characteristic"] = integer_json(v.prime->modulus());
    }
    rec["base_field"] =
        !v.prime ? "Q"
                 : "GF(" + (v.ring.extension ? v.ring.extension->order : v.prime->modulus()).get_str() + ")";
    rec["geometric_field"] = "algebraic closure of " + rec["base_field"].asString();
    auto &dual = rec["dual_complex"];
    dual["vertices"] = dual["cells"] = array();
    dual["convention"] = v.embedded ? "Geometric exceptional components of the ambient blowup."
                                    : "Geometric exceptional components on the resolved variety.";
    dual["status"] = "complete";
    if (point_blowup && v.embedded) {
        J vertex;
        vertex["id"] = "E1";
        dual["vertices"].append(vertex);
    } else if (!identity) {
        dual["status"] = "partial";
        dual["reason"] = "The charts are verified. Global exceptional incidence has not been computed.";
    }
    return rec;
}
} // namespace

J resolve_ideal(const J &q) {
    Variety v(q);
    // Try cheap global centres first; then enumerate finite generator lists.
    if (v.singular == Basis{v.ring.one()} ||
        (v.local && std::any_of(v.singular.begin(), v.singular.end(),
                                [&](const Poly &g) { return v.local->unit(g); }))) {
        auto identity = model(v, {v.ring.one()});
        if (!identity)
            throw std::logic_error("The smooth affine source failed its identity chart check.");
        return *identity;
    }
    const auto start = std::chrono::steady_clock::now();
    std::set<Basis> proposals;
    auto try_centre = [&](const Basis &centre) -> std::optional<J> {
        if (!proposals.insert(centre).second)
            return {};
        return model(v, centre);
    };
    if (auto rec = try_centre(v.origin))
        return *rec;
    if (v.local)
        if (auto rec = try_centre(v.local->prime))
            return *rec;
    if (auto rec = try_centre(v.singular))
        return *rec;
    for (const auto &f : v.ideal) {
        auto centre = plane_newton_centre(v.ring, f);
        if (!centre.empty())
            if (auto rec = try_centre(centre))
                return *rec;
    }
    const double seconds = q.get("seconds", 0).asDouble();
    for (mpz_class i = 0;
         seconds <= 0 ||
         std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds;
         ++i) {
        Basis centre;
        for (const auto &code : natural_list(i))
            centre.push_back(polynomial_number(v.ring, code));
        if (centre.size() > 1 && !proposals.count(centre))
            if (auto rec = model(v, centre))
                return *rec;
    }
    return {};
}
J replay_ideal(const J &saved) {
    Variety v(saved);
    auto verified = model(v, read_basis(v.ring, saved["certificate"]["centre"]));
    if (!verified)
        throw std::invalid_argument("The saved blowup fails the global ideal resolution checks.");
    auto input = saved;
    if (!input.isMember("dual_complex"))
        input["dual_complex"] = (*verified)["dual_complex"];
    input.removeMember("elapsed_ms");
    input.removeMember("execution");
    if (input != *verified)
        throw std::invalid_argument("Saved ideal resolution differs from its verified charts or source.");
    return (*verified)["dual_complex"];
}
} // namespace atlas::prime
