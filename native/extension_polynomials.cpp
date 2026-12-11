// Transport for live K-polynomials. Rows crossing the ABI use one column
// per geometric generator followed by the coefficient generator.
#include "ring_presentation.hpp"
#include "prime_ideals.hpp"
namespace atlas::prime {
namespace {
mpz_class multiplicity(const AffineRing &r, const Poly &f, const Poly &g) {
    if (f.empty())
        throw std::invalid_argument("The zero polynomial has no finite factor multiplicity.");
    if (g.empty() || (g.size() == 1 && g.begin()->first == Powers(r.names.size())))
        throw std::invalid_argument("Multiplicity requires a nonconstant polynomial factor.");
    if (g.size() == 1) {
        std::optional<mpz_class> bound;
        for (const auto &[e, c] : f)
            for (size_t i = 0; i < e.size(); ++i)
                if (g.begin()->first[i]) {
                    mpz_class v = e[i] / g.begin()->first[i];
                    if (!bound || v < *bound)
                        bound = v;
                }
        return *bound;
    }
    auto value = f;
    mpz_class m = 0, step = 1;
    Basis powers;
    auto power = g;
    while (auto q = r.quotient({}, value, power)) {
        value = *q;
        m += step;
        powers.push_back(power);
        power = r.multiply(power, power);
        step *= 2;
    }
    for (auto it = powers.rbegin(); it != powers.rend(); ++it) {
        step /= 2;
        if (auto q = r.quotient({}, value, *it)) {
            value = *q;
            m += step;
        }
    }
    return m;
}
} // namespace
Json::Value extension_polynomial(const AffineRing &r, const Json::Value &q) {
    const auto &k = *r.extension;
    const auto width = r.names.size() + 1;
    auto decode = [&](const Json::Value &row, size_t columns) {
        return k.fold(local::decode_row(row.asString(), columns));
    };
    auto encode = [&](const Poly &f) { return local::encode_row(k.expand(f)); };
    const auto op = q["operation"].asString();
    if (op == "chart_basis") {
        Json::Value rows(Json::arrayValue);
        Basis generators;
        for (const auto &relation : q["relations"])
            generators.push_back(r.read(relation.asString()));
        for (const auto &g : ordered_basis(r,generators,q["order"] != "grevlex"))
            rows.append(encode(g));
        return rows;
    }
    Poly f;
    if (op == "parse")
        f = r.read(q["source"].asString());
    else if (op == "substitute") {
        Basis images;
        for (const auto &g : q["images"])
            images.push_back(r.read(g.asString()));
        f = r.substitute(decode(q["row"], images.size() + 1), images);
    } else {
        f = decode(q["row"], width);
        if (op == "multiplicity")
            return multiplicity(r, f, decode(q["factor"], width)).get_str();
        if (op != "chart_remainder" && op != "reduce")
            throw std::invalid_argument("Unknown finite-field operation.");
    }
    Basis basis;
    for (const auto &row : q["basis"])
        basis.push_back(decode(row, width));
    return encode(ordered_remainder(r,std::move(f),basis,q["order"] != "grevlex"));
}
} // namespace atlas::prime
