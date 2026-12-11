// The F_2 cusp producer proposes four monomial maps. Certification below
// works from their Rees chart rings, independently of the proposal table.
// See docs/thematic/prime-field-cusp.md for the certificate and SNC proof.
#include "prime_field.hpp"
#include "monomial_rees_chart.hpp"
#include "rational_sparse_json.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <set>

namespace atlas::prime {
namespace {
using local::Polynomial;
using local::Powers;
using Names = std::vector<std::string>;
using Map = std::array<Powers, 2>;
using J = Json::Value;
const Names parameters{"s", "t"};
const char* engine = "prime-field-cusp";
const char* kind = "monomial-rees-plane-v1";

J array(std::initializer_list<J> items = {}) {
    J result(Json::arrayValue);
    for (const auto& item : items)
        result.append(item);
    return result;
}
void require(bool ok, const char* message) {
    if (!ok)
        throw std::invalid_argument(message);
}
std::string monomial(const Powers& powers, const Names& names) {
    return local::format_polynomial({{powers, 1}}, names);
}
Powers read_monomial(const Field& field, const J& text, const Names& names) {
    require(text.isString(), "Expected a monomial in the Rees certificate.");
    auto f = parse(field, names, text.asString());
    require(f.size() == 1 && f.begin()->second == 1, "Expected a monic monomial in the Rees certificate.");
    return f.begin()->first;
}
struct Cusp {
    Field field;
    Names names;
    Polynomial equation;
    size_t cubic;
    Cusp(const J& characteristic, const J& variables, const J& polynomial)
        : field(characteristic.asString()) {
        require(field.modulus() == 2, "Embedded cusp resolution requires GF(2).");
        require(variables.isArray() && variables.size() == 2,
                "The prime-field cusp requires two coordinates.");
        for (const auto& v : variables) {
            require(v.isString(), "Invalid coordinate name.");
            auto name = v.asString();
            require(!name.empty() && name.size() <= 24 &&
                        std::isalpha(static_cast<unsigned char>(name.front())) &&
                        name.find_first_not_of(
                            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") == name.npos,
                    "Invalid coordinate name.");
            names.push_back(name);
        }
        require(names[0] != names[1] && polynomial.isString(),
                "Supply an equation in two distinct coordinates.");
        equation = parse(field, names, polynomial.asString());
        cubic = equation.count({3, 0}) ? 0 : 1;
        Polynomial cusp =
            cubic == 0 ? Polynomial{{{3, 0}, 1}, {{0, 2}, 1}} : Polynomial{{{0, 3}, 1}, {{2, 0}, 1}};
        require(equation == cusp,
                "The implemented prime-field resolution is the embedded cusp y^2-x^3 over GF(2).");
    }
};

struct Chart {
    J record;
    std::array<Powers, 2> rays;
    Powers orders;
    int branch_axis = -1;
};

Chart inspect(const Cusp& cusp, const std::vector<Powers>& centre, size_t pivot, const J& projection) {
    rees::PlaneChart model;
    auto& map = model.images;
    for (size_t j = 0; j < 2; ++j)
        map[j] = read_monomial(cusp.field, projection[cusp.names[j]], parameters);
    model.verify(centre, pivot);
    Polynomial total;
    for (const auto& [e, c] : cusp.equation)
        total.emplace(model.pullback(e), c);
    require(total.size() == 2, "Chart map collapses the support of the cusp.");
    Chart result;
    result.orders = total.begin()->first;
    for (const auto& [e, c] : total)
        for (size_t j = 0; j < 2; ++j)
            result.orders[j] = std::min(result.orders[j], e[j]);
    Polynomial strict;
    for (const auto& [e, c] : total)
        strict[{e[0] - result.orders[0], e[1] - result.orders[1]}] = c;
    require(strict.count({0, 0}), "The strict transform passes through a toric corner.");
    const auto& exponent = strict.rbegin()->first; // strict = 1 + s^a t^b
    for (size_t j = 0; j < 2; ++j) {
        if (map[0][j] == 0 || map[1][j] == 0)
            continue;
        result.rays[j] = {map[cusp.cubic][j], map[1 - cusp.cubic][j]};
        if (exponent[j] == 0) {
            require(exponent[1 - j] == 1,
                    "The strict transform is not certified transverse to the exceptional axis.");
            result.branch_axis = static_cast<int>(j);
        }
    }
    J& chart = result.record;
    chart["id"] = "C" + std::to_string(pivot + 1);
    chart["pivot_index"] = static_cast<int>(pivot);
    chart["coordinates"] = array({"s", "t"});
    for (size_t j = 0; j < 2; ++j)
        chart["map"][cusp.names[j]] = monomial(map[j], parameters);
    chart["ambient_total_transform"] = local::format_polynomial(total, parameters);
    chart["strict_transform"] = local::format_polynomial(strict, parameters);
    chart["exceptional"] = array();
    return result;
}

J certify(const Cusp& cusp, const J& generators, const J& charts) {
    require(generators.isArray() && generators.size() == 4 && charts.isArray() && charts.size() == 4,
            "The certificate needs four generators and all four standard blowup charts.");
    std::vector<Powers> centre;
    bool pure_x = false, pure_y = false;
    for (const auto& text : generators) {
        auto e = read_monomial(cusp.field, text, cusp.names);
        require(e[0] != 0 || e[1] != 0, "The centre contains a unit.");
        pure_x |= e[1] == 0;
        pure_y |= e[0] == 0;
        centre.push_back(e);
    }
    require(std::set<Powers>(centre.begin(), centre.end()).size() == centre.size(),
            "Repeated generator in chart cover.");
    require(pure_x && pure_y, "The centre must be supported precisely at the origin.");
    std::vector<Chart> inspected;
    std::map<Powers, mpz_class> multiplicities;
    for (Json::ArrayIndex i = 0; i < charts.size(); ++i) {
        require(charts[i]["pivot_index"].isUInt() && charts[i]["pivot_index"].asUInt() == i,
                "Missing, duplicated or misplaced Rees chart pivot.");
        auto chart = inspect(cusp, centre, i, charts[i]["map"]);
        for (size_t j = 0; j < 2; ++j)
            if (!chart.rays[j].empty()) {
                auto [it, inserted] = multiplicities.emplace(chart.rays[j], chart.orders[j]);
                require(inserted || it->second == chart.orders[j],
                        "Exceptional orders disagree on the overlap.");
            }
        inspected.push_back(std::move(chart));
    }
    J record, dual, step, branch;
    record["engine"] = engine;
    record["certificate"]["kind"] = kind;
    record["coefficient_field"]["kind"] = "prime";
    record["coefficient_field"]["characteristic"] = 2;
    record["variables"] = array({cusp.names[0], cusp.names[1]});
    record["polynomial"] = local::format_polynomial(cusp.equation, cusp.names);
    record["origin"] = array({0, 0});
    record["schema_version"] = 1;
    record["base_field"] = "GF(2)";
    record["geometric_field"] = "GF(2)";
    record["mode"] = "embedded";
    record["status"] = "resolved";
    record["summary"] = "Embedded resolution of the plane cusp over GF(2) by one ideal blowup.";
    step["operation"] = "ordinary_blowup";
    for (const auto& e : centre)
        step["centre"].append(monomial(e, cusp.names));
    record["steps"] = array({step});
    dual["status"] = "complete";
    dual["convention"] = "Geometric exceptional curves over the origin, all defined over GF(2).";
    dual["cells"] = array();
    std::map<Powers, J> vertices;
    for (const auto& [ray, order] : multiplicities) {
        J vertex;
        vertex["id"] = "E" + std::to_string(vertices.size() + 1);
        vertex["total_multiplicity"] =
            order.fits_sint_p() ? J(static_cast<int>(order.get_si())) : J(order.get_str());
        vertices.emplace(ray, vertex);
        dual["vertices"].append(vertex);
    }
    for (auto& chart : inspected) {
        J axes = array();
        for (size_t j = 0; j < 2; ++j)
            if (!chart.rays[j].empty()) {
                J local = vertices.at(chart.rays[j]);
                axes.append(local["id"]);
                local["equation"] = parameters[j];
                chart.record["exceptional"].append(local);
                if (static_cast<int>(j) == chart.branch_axis) {
                    if (!branch.isNull())
                        require(branch["ambient_components"][0] == local["id"],
                                "The branch attachments disagree on the overlap.");
                    else {
                        branch["id"] = "B1";
                        branch["chart"] = chart.record["id"];
                        branch["ambient_components"] = array({local["id"]});
                        branch["point"] = j == 0 ? array({0, 1}) : array({1, 0});
                    }
                }
            }
        if (axes.size() == 2) {
            J edge;
            edge["vertices"] = axes;
            edge["faces"] = axes;
            edge["dimension"] = 1;
            dual["cells"].append(edge);
        }
        record["charts"].append(chart.record);
    }
    require(!branch.isNull(), "Missing strict-transform attachment.");
    record["branches"] = array({branch});
    record["dual_complex"] = dual;
    return record;
}

J construct(const Cusp& cusp) {
    J generators = array(), charts = array();
    const Names xy{cusp.names[cusp.cubic], cusp.names[1 - cusp.cubic]};
    for (const Powers& e : std::vector<Powers>{{0, 4}, {1, 3}, {4, 1}, {6, 0}})
        generators.append(monomial(e, xy));
    for (const Map& map : std::vector<Map>{{Powers{1, 1}, {0, 1}},
                                           {Powers{1, 2}, {1, 3}},
                                           {Powers{1, 2}, {2, 3}},
                                           {Powers{1, 0}, {2, 1}}}) {
        J chart;
        chart["pivot_index"] = charts.size();
        for (size_t j = 0; j < 2; ++j)
            chart["map"][xy[j]] = monomial(map[j], parameters);
        charts.append(chart);
    }
    return certify(cusp, generators, charts);
}

J operation(const J& q) {
    if (q["operation"] == "resolve")
        return construct(Cusp(q["characteristic"], q["variables"], q["polynomial"]));
    require(q["operation"] == "replay", "Unknown positive-characteristic resolution operation.");
    J saved = q["record"];
    Cusp cusp(saved["coefficient_field"]["characteristic"], saved["variables"], saved["polynomial"]);
    const J verified = certify(cusp, saved["steps"][0]["centre"], saved["charts"]);
    if (!saved.isMember("dual_complex"))
        saved["dual_complex"] = verified["dual_complex"];
    saved.removeMember("elapsed_ms");
    saved.removeMember("execution");
    require(saved == verified, "Saved resolution differs from its verified Rees charts or their incidence.");
    return verified["dual_complex"];
}
} // namespace
Json::Value legacy_cusp(const Json::Value& request) { return operation(request); }
} // namespace atlas::prime

extern "C" const char* atlas_prime_cusp(const char* input) noexcept {
    return atlas::sparse_json::invoke(input, atlas::prime::operation);
}
