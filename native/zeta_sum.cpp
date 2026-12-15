// Local zeta functions of separated sums. Work over QQ throughout.
// A pole coefficient c/(s+a)^k is stored as the exponential polynomial
// c exp(-a t) t^(k-1)/(k-1)! under the inverse Laplace transform.
#include "zeta_sum.hpp"
#include "zeta_power_fibre.hpp"
#include <algorithm>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>

namespace atlas::monodromy {
namespace {
using namespace sparse_json;
using Labels = std::vector<std::string>;
using Pole = std::pair<Q, size_t>;
using Series = std::map<Pole, Q>;
using Profile = std::map<Z, Series>;
using Character = std::map<Z, Z>;

Q fraction(const Z& numerator, const Z& denominator) {
    if (denominator == 0) throw std::invalid_argument("Zero denominator in zeta data.");
    Q a(numerator, denominator);
    a.canonicalize();
    return a;
}
Z integer(const Json::Value& v) { return Z(v.asString(), 10); }
Z positive(const Json::Value& v) {
    Z a = integer(v);
    if (a <= 0) throw std::invalid_argument("Expected a positive value in zeta data.");
    return a;
}
struct Factor { Z n, nu; };
struct Stratum { Labels labels; Z chi; };
struct Table {
    std::map<std::string, Factor> data;
    std::vector<Stratum> strata;
};

Table read_table(const Json::Value& rows) {
    Table table;
    for (const auto& entry : rows["data"]) {
        auto label = entry["component"].asString();
        Factor factor{positive(entry["n"]), positive(entry["nu"])};
        if (label.empty() || !table.data.emplace(label, factor).second)
            throw std::invalid_argument("Duplicate or empty zeta component.");
    }
    for (const auto& entry : rows["strata"]) {
        Stratum stratum{{}, integer(entry[1])};
        std::set<std::string> seen;
        for (const auto& name : entry[0]) {
            auto label = name.asString();
            if (!table.data.count(label) || !seen.insert(label).second)
                throw std::invalid_argument("Unknown or repeated component of a stratum.");
            stratum.labels.push_back(label);
        }
        if (stratum.labels.empty()) throw std::invalid_argument("Expected a nonempty stratum.");
        table.strata.push_back(std::move(stratum));
    }
    return table;
}
Json::Value label_list(const Labels& labels) {
    Json::Value result(Json::arrayValue);
    for (const auto& name : labels) result.append(name);
    return result;
}
void write_table(Json::Value& result, const Table& table, bool auxiliary) {
    result["data"] = result["strata"] = Json::arrayValue;
    for (const auto& [name, factor] : table.data) {
        Json::Value row;
        row["component"] = name;
        row["n"] = factor.n.get_str();
        row["nu"] = factor.nu.get_str();
        if (auxiliary) row["auxiliary"] = true;
        result["data"].append(std::move(row));
    }
    for (const auto& stratum : table.strata) {
        Json::Value row;
        row.append(label_list(stratum.labels));
        row.append(stratum.chi.get_str());
        result["strata"].append(std::move(row));
    }
}

// Poles at -a in one Euler summand. All matching denominators are
// removed first. Triangular division by each regular linear factor
// then gives every negative coefficient through the simple pole.
struct Expansion {
    Labels matched;
    std::vector<Q> coefficients;  // index k is the coefficient of (s+a)^(-k)
};
Expansion expand(const Table& table, const Stratum& row, const Q& a) {
    Expansion out;
    Z scale = 1;
    for (const auto& name : row.labels) {
        const auto& d = table.data.at(name);
        if (a * d.n == d.nu) {
            out.matched.push_back(name);
            scale *= d.n;
        }
    }
    const size_t k = out.matched.size();
    out.coefficients.resize(k + 1);
    if (k == 0) return out;
    auto& c = out.coefficients;
    c[k] = fraction(row.chi, scale);
    for (const auto& name : row.labels) {
        const auto& d = table.data.at(name);
        const Q constant = d.nu - a * d.n;
        if (constant == 0) continue;
        c[k] /= constant;
        for (size_t j = k; j > 1; --j)
            c[j-1] = (c[j-1] - d.n * c[j]) / constant;
    }
    return out;
}

Z common_order(const Table& table, const Stratum& row) {
    Z g = 0;
    for (const auto& name : row.labels) g = gcd(g, table.data.at(name).n);
    return g;
}

template<class Map, class Key, class Scalar>
void add(Map& terms, const Key& key, const Scalar& value) {
    auto& coefficient = terms[key];
    coefficient += value;
    if (coefficient == 0) terms.erase(key);
}

// A_d is the inverse Laplace transform of the sum over strata with
// gcd exactly d. The tail S(t) is the integral of sum A_d from t to
// infinity. W_d = [d=1] S - A_d is multiplicative for separated sums
// with the product [d][e] = gcd(d,e)^2 [lcm(d,e)].
Profile profile(const Table& table) {
    Profile out;
    Series tail;
    for (const auto& row : table.strata) {
        if (row.chi == 0) continue;
        const Z d = common_order(table, row);
        std::set<Q> slopes;
        for (const auto& label : row.labels) {
            const auto& factor = table.data.at(label);
            slopes.insert(fraction(factor.nu, factor.n));
        }
        for (const auto& a : slopes) {
            const auto c = expand(table, row, a).coefficients;
            Q integral = 0;
            for (size_t k = c.size()-1; k > 0; --k) {
                integral = (integral + c[k]) / a;
                add(tail, Pole{a, k}, integral);
                add(out[d], Pole{a, k}, -c[k]);
            }
        }
    }
    Q mass = 0;
    for (const auto& [pole, c] : tail) {
        if (pole.second == 1) mass += c;
        add(out[1], pole, c);
    }
    if (mass != 1) throw std::invalid_argument("A summand fails the identity Z(0) = 1.");
    return out;
}

Profile join(const Profile& left, const Profile& right) {
    Profile result;
    for (const auto& [d, a] : left) for (const auto& [e, b] : right) {
        const Z g = gcd(d, e);
        auto& product = result[lcm(d, e)];
        for (const auto& [p, u] : a) for (const auto& [q, v] : b) {
            const size_t k = p.second + q.second - 1;
            Z choose;
            mpz_bin_uiui(choose.get_mpz_t(), k - 1, p.second - 1);
            add(product, Pole{p.first + q.first, k}, u * v * g * g * choose);
        }
    }
    return result;
}

// Convert the profile to integer signed terms for the usual rational
// reduction. At twist one, Z = 1/(s+1) - W + W/(s+1), W = sum W_d.
// At larger twists retain -W_d at the multiples of the requested order.
Table integration_table(const Profile& input, const Z& twist) {
    Series total;
    for (const auto& [d, series] : input) if (d % twist == 0)
        for (const auto& [pole, c] : series) add(total, pole, c);
    Table output;
    if (twist == 1) {
        output.data["H"] = {1, 1};
        output.strata.push_back({{"H"}, 1});
    }
    size_t index = 0;
    for (const auto& [pole, c] : total) {
        const auto& [a, k] = pole;
        Labels labels;
        // Put the coefficient denominator on the first factor. The
        // remaining k factors together contribute denom(a)^k.
        Z scale = c.get_den();
        Z numerator = c.get_num();
        for (size_t j = 0; j < k; ++j) {
            labels.push_back("A" + std::to_string(++index));
            output.data[labels.back()] = {scale * a.get_den(), scale * a.get_num()};
            numerator *= a.get_den();
            scale = 1;
        }
        output.strata.push_back({labels, -numerator});
        if (twist == 1) {
            labels.push_back("H");
            output.strata.push_back({labels, numerator});
        }
    }
    return output;
}

// Coefficients of 1 minus the alternating Milnor character in the
// basis of regular cyclic representations. Tensor product now has
// one gcd factor, as opposed to the two in the Laplace profile.
Character character(const Table& input) {
    Character result{{1, 1}};
    for (const auto& row : input.strata) if (row.labels.size() == 1)
        add(result, input.data.at(row.labels.front()).n, -row.chi);
    return result;
}
Character read_character(const Json::Value& factors) {
    Character result{{1, 1}};
    for (const auto& pair : factors) add(result, positive(pair[0]), integer(pair[1]));
    return result;
}
Character tensor(const Character& a, const Character& b) {
    Character result;
    for (const auto& [d, u] : a) for (const auto& [e, v] : b)
        add(result, Z(lcm(d, e)), u * v * gcd(d, e));
    return result;
}
Json::Value factor_list(Character c, bool euler) {
    add(c, Z(1), Z(-1));
    Json::Value rows(Json::arrayValue);
    for (const auto& [d, v] : c) {
        Json::Value pair;
        pair.append(d.get_str());
        pair.append(Z(euler ? Z(-v) : v).get_str());
        rows.append(std::move(pair));
    }
    return rows;
}

// Keep one certificate for every distinct tensor product of local
// characters. Index -1 denotes the origin of the corresponding block.
using Choices = std::map<Character, std::vector<int>>;
Choices join_choices(const Choices& earlier, const Character& origin, const Json::Value& nearby) {
    std::vector<Character> options{origin};
    for (const auto& item : nearby) options.push_back(read_character(item));
    Choices next;
    for (const auto& [c, path] : earlier) for (size_t j = 0; j < options.size(); ++j) {
        auto [it, fresh] = next.emplace(tensor(c, options[j]), path);
        if (fresh) it->second.push_back(static_cast<int>(j)-1);
    }
    return next;
}

struct Block {
    std::vector<size_t> axes;
    Terms terms;
};

// The indices occurring together in a term must lie in the same
// summand. Connected components give the finest coordinate splitting.
std::vector<Block> blocks(const Terms& f, size_t width) {
    std::vector<size_t> parent(width);
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<bool> used(width);
    auto root = [&](size_t i) {
        while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; }
        return i;
    };
    for (const auto& [e, c] : f) {
        size_t first = width;
        for (size_t i = 0; i < width; ++i) if (e[i] != 0) {
            used[i] = true;
            if (first == width) first = i;
            else parent[root(i)] = root(first);
        }
        if (first == width) throw std::invalid_argument("A separated germ must vanish at the origin.");
    }
    std::map<size_t, size_t> by_root;
    std::vector<Block> out;
    for (size_t i = 0; i < width; ++i) if (used[i]) {
        auto [position, fresh] = by_root.emplace(root(i), out.size());
        if (fresh) out.emplace_back();
        out[position->second].axes.push_back(i);
    }
    if (out.size() < 2) return {};
    for (const auto& [e, c] : f) {
        size_t i = 0;
        while (i < width && e[i] == 0) ++i;
        auto& block = out[by_root.at(root(i))];
        Powers powers;
        for (auto j : block.axes) powers.push_back(e[j]);
        block.terms.emplace(std::move(powers), c);
    }
    return out;
}

Json::Value axes_list(const Block& block) {
    Json::Value axes(Json::arrayValue);
    for (auto i : block.axes) axes.append(Json::UInt64(i));
    return axes;
}
Table monomial_table(const Block& block) {
    Table table;
    Labels names;
    for (const auto& n : block.terms.begin()->first) {
        names.push_back("S" + std::to_string(names.size()+1));
        table.data[names.back()] = {n, 1};
    }
    table.strata.push_back({names, 1});
    return table;
}

Json::Value split_description(const std::vector<Block>& parts) {
    Json::Value result(Json::arrayValue);
    for (const auto& block : parts) {
        Json::Value item;
        item["axes"] = axes_list(block);
        item["terms"] = term_list(block.terms);
        item["monomial"] = block.terms.size() == 1;
        if (item["monomial"].asBool()) write_table(item, monomial_table(block), false);
        result.append(std::move(item));
    }
    return result;
}

Table checked_table(const Block& part, const Json::Value& input) {
    const auto& axes = input["axes"];
    if (!axes.isArray() || axes.size() != part.axes.size() ||
        read_terms(input["terms"], part.axes.size()) != part.terms)
        throw std::invalid_argument("A coordinate block differs from its polynomial.");
    for (Json::ArrayIndex j = 0; j < axes.size(); ++j)
        if (!axes[j].isUInt64() || axes[j].asUInt64() != part.axes[j])
            throw std::invalid_argument("A coordinate block has different coordinates.");
    return part.terms.size() == 1 ? monomial_table(part) : read_table(input);
}

Json::Value power_operation(const Json::Value& request, const Terms& f, size_t width) {
    auto model = power_fibre::split(f,width);
    bool describe = request["operation"] == "zeta_power_base";
    if (!model || model->axes.size() > 12) {
        if (describe) return {};
        throw std::invalid_argument("No matching coordinate power fibre.");
    }
    Block base{model->base,model->coefficient};
    if (describe) return split_description({base})[Json::ArrayIndex(0)];

    const auto& input = request["base"];
    auto table = checked_table(base,input);
    integration::PowerIntegral integral(*model,positive(request["twist"]));
    Character source;
    for (const auto& stratum : table.strata) {
        integration::Factors factors;
        for (const auto& label : stratum.labels) {
            const auto& factor = table.data.at(label);
            factors.emplace_back(factor.n,factor.nu);
        }
        if (factors.size() == 1) add(source,factors.front().first,stratum.chi);
        integral.add(factors,stratum.chi);
    }
    auto result = integral.output(source);
    if (request["nearby"].asBool()) {
        result["unit"] = integral.unit_character();
        result["nearby"] = Json::arrayValue;
        for (const auto& factors : input["nearby_factors"]) {
            Character at;
            for (const auto& row : factors) add(at,positive(row[0]),-integer(row[1]));
            Json::Value values(Json::arrayValue);
            for (const auto& [d,value] : integral.transport(at)) if (value) {
                Json::Value row;
                row.append(d.get_str());
                row.append(Z(-value).get_str());
                values.append(std::move(row));
            }
            result["nearby"].append(std::move(values));
        }
    }
    return result;
}

Json::Value combine(const std::vector<Block>& parts, const Json::Value& request) {
    const auto& inputs = request["summands"];
    if (parts.size() < 2 || !inputs.isArray() || parts.size() != inputs.size())
        throw std::invalid_argument("Expected the complete list of coordinate summands.");
    std::optional<Profile> product;
    Character origin{{1, 1}};
    Choices choices{{origin, {}}};
    for (Json::ArrayIndex i = 0; i < inputs.size(); ++i) {
        const auto& part = parts[i];
        const auto& input = inputs[i];
        Table table = checked_table(part,input);
        auto factors = character(table);
        choices = join_choices(choices, factors, input["nearby_factors"]);
        origin = tensor(origin, factors);
        auto piece = profile(table);
        if (!product) product = std::move(piece);
        else product = join(*product, piece);
    }
    // A check independent of reduction of the ordinary zeta function.
    // The value d W_d(0) must be the coefficient of the regular
    // representation of order d in the product character.
    Character check;
    for (const auto& [d, series] : *product) {
        Q value = 0;
        for (const auto& [pole, c] : series) if (pole.second == 1) value += d * c;
        if (value.get_den() != 1) throw std::logic_error("Nonintegral Milnor character.");
        if (value != 0) check.emplace(d, value.get_num());
    }
    if (check != origin) throw std::logic_error("The Milnor character disagrees with the zeta integral.");
    Json::Value result;
    result["monodromy"] = factor_list(origin, true);
    result["nearby"] = Json::arrayValue;
    for (const auto& [c, path] : choices) if (c != origin) {
        Json::Value row;
        row["factors"] = factor_list(c, false);
        row["indices"] = Json::arrayValue;
        for (auto index : path) row["indices"].append(index);
        result["nearby"].append(std::move(row));
    }
    write_table(result, integration_table(*product, positive(request.get("twist", "1"))), true);
    return result;
}

void accumulate(std::vector<Q>& total, const std::vector<Q>& series) {
    if (total.size() < series.size()) total.resize(series.size());
    for (size_t j = 1; j < series.size(); ++j) total[j] += series[j];
}
void write_coefficients(Json::Value& object, const std::vector<Q>& v) {
    size_t order = v.empty() ? 0 : v.size()-1;
    while (order && v[order] == 0) --order;
    object["order"] = Json::UInt64(order);
    object["leading_coefficient"] = order ? v[order].get_str() : "0";
    object["coefficients"] = Json::arrayValue;
    for (size_t j = 1; j < v.size(); ++j) object["coefficients"].append(v[j].get_str());
}
Json::Value principal_part(const Json::Value& request) {
    const Table table = read_table(request);
    const Z twist = positive(request.get("twist", "1"));
    Q at(request["at"].asString(), 10);
    if (at.get_den() == 0) throw std::invalid_argument("Expected a finite rational centre.");
    at.canonicalize();
    struct Group {
        std::vector<Q> coefficients;
        Json::Value rows{Json::arrayValue};
    };
    std::map<Labels, Group> grouped;
    std::vector<Q> total;
    for (const auto& row : table.strata) {
        if (row.chi == 0 || common_order(table, row) % twist != 0) continue;
        auto expansion = expand(table, row, -at);
        if (expansion.matched.empty()) continue;
        std::sort(expansion.matched.begin(), expansion.matched.end());
        auto& group = grouped[expansion.matched];
        accumulate(group.coefficients, expansion.coefficients);
        accumulate(total, expansion.coefficients);
        Json::Value item;
        item["components"] = label_list(row.labels);
        item["euler_characteristic"] = row.chi.get_str();
        write_coefficients(item, expansion.coefficients);
        group.rows.append(std::move(item));
    }
    Json::Value result;
    result["at"] = at.get_str();
    result["maximum_order"] = Json::UInt64(total.empty() ? 0 : total.size()-1);
    result["groups"] = Json::arrayValue;
    write_coefficients(result, total);
    for (auto& [labels, group] : grouped) {
        Json::Value item;
        item["components"] = label_list(labels);
        item["strata"] = std::move(group.rows);
        write_coefficients(item, group.coefficients);
        result["groups"].append(std::move(item));
    }
    return result;
}
}  // namespace

Json::Value zeta_operation(const Json::Value& request) {
    const auto op = request["operation"].asString();
    if (op == "zeta_principal_part") return principal_part(request);
    const size_t width = request["width"].asUInt64();
    const auto f = sparse_json::read_terms(request["terms"], width);
    if (op == "zeta_power_base" || op == "zeta_power_fibre") return power_operation(request,f,width);
    const auto parts = blocks(f,width);
    if (op == "zeta_summands") return split_description(parts);
    if (op == "zeta_sum") return combine(parts, request);
    throw std::invalid_argument("Unknown zeta operation.");
}
}  // namespace atlas::monodromy
