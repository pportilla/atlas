#include "finite_extension.hpp"
#include "sparse_flint.hpp"
#include "flint_polynomial.hpp"
#include <flint/fmpz_mod.h>
#include <flint/fmpz_mod_poly.h>
#include <flint/fmpz_mod_poly_factor.h>
#include <cctype>

namespace atlas::prime {
Json::Value integer_json(const mpz_class &a) {
    // Strings preserve integers wider than portable JSON readers can decode.
    return a.fits_sint_p() ? Json::Value(static_cast<Json::Int>(a.get_si())) : Json::Value(a.get_str());
}
namespace {
mpz_class integer(const Json::Value &j) {
    if (!j.isIntegral() && !j.isString())
        throw std::invalid_argument("Expected an integer in the finite-field presentation.");
    return mpz_class(j.asString(), 10);
}
bool prime_integer(const mpz_class &n) {
    Z z;
    fmpz_set_mpz(&z.v, n.get_mpz_t());
    return fmpz_is_prime(&z.v);
}
struct ModPolynomial {
    fmpz_mod_ctx_t ctx;
    fmpz_mod_poly_t poly;
    explicit ModPolynomial(const mpz_class &p) {
        Z z;
        fmpz_set_mpz(&z.v, p.get_mpz_t());
        fmpz_mod_ctx_init(ctx, &z.v);
        fmpz_mod_poly_init(poly, ctx);
    }
    ~ModPolynomial() {
        fmpz_mod_poly_clear(poly, ctx);
        fmpz_mod_ctx_clear(ctx);
    }
};
mpz_class residue(mpz_class x, const mpz_class &p) {
    mpz_mod(x.get_mpz_t(), x.get_mpz_t(), p.get_mpz_t());
    return x;
}
} // namespace
Json::Value finite_field_declaration(const Json::Value &size, const std::string &name, const Json::Value &m) {
    auto q = integer(size);
    mpz_class p = q;
    unsigned long degree = 1;
    if (q < 2)
        throw std::invalid_argument("A finite field requires a prime-power order.");
    if (!prime_integer(q)) {
        const auto bits = mpz_sizeinbase(q.get_mpz_t(), 2);
        if (!mpz_perfect_power_p(q.get_mpz_t()))
            throw std::invalid_argument("A finite field requires a prime-power order.");
        for (degree = 2; degree < bits; ++degree)
            if (mpz_root(p.get_mpz_t(), q.get_mpz_t(), degree) && prime_integer(p))
                break;
        if (degree == bits)
            throw std::invalid_argument("A finite field requires a prime-power order.");
    }
    Json::Value d;
    d["characteristic"] = integer_json(p);
    if (degree == 1) {
        if (!m.isNull() || name != "a")
            throw std::invalid_argument("A generator or modulus requires an extension field.");
        d["kind"] = "prime";
        return d;
    }
    if (name.empty() || name.size() > 24 || !std::isalpha(static_cast<unsigned char>(name[0])) ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") !=
            name.npos)
        throw std::invalid_argument("Invalid finite-field generator name.");
    ModPolynomial f(p);
    Z z;
    if (m.isNull()) {
        flint_rand_t state;
        flint_rand_init(state);
        flint_rand_set_seed(state, 42, 17);
        fmpz_mod_poly_randtest_monic_irreducible(f.poly, state, degree + 1, f.ctx);
        flint_rand_clear(state);
    } else {
        if (!m.isArray() || m.size() != degree + 1 || integer(m[m.size() - 1]) != 1)
            throw std::invalid_argument(
                "Supply a monic defining polynomial of the extension degree, constant first.");
        for (Json::ArrayIndex i = 0; i < m.size(); ++i) {
            auto c = integer(m[i]);
            fmpz_set_mpz(&z.v, c.get_mpz_t());
            fmpz_mod_poly_set_coeff_fmpz(f.poly, i, &z.v, f.ctx);
        }
        if (!fmpz_mod_poly_is_irreducible(f.poly, f.ctx))
            throw std::invalid_argument("The defining polynomial must be irreducible over the prime field.");
    }
    d["kind"] = "finite_extension";
    d["order"] = integer_json(q);
    d["degree"] = integer_json(mpz_class(degree));
    d["generator"] = name;
    for (unsigned long i = 0; i <= degree; ++i) {
        mpz_class c;
        fmpz_mod_poly_get_coeff_fmpz(&z.v, f.poly, i, f.ctx);
        fmpz_get_mpz(c.get_mpz_t(), &z.v);
        d["modulus"].append(integer_json(c));
    }
    return d;
}
Extension::Extension(const Json::Value &d)
    : p(integer(d["characteristic"])), order(integer(d["order"])), name(d["generator"].asString()),
      declaration(d) {
    for (const auto &c : d["modulus"])
        modulus.push_back(integer(c));
}
std::shared_ptr<const Extension> read_extension(const Json::Value &d, const Field &prime) {
    if (d.isNull() || d["kind"] == "prime")
        return nullptr;
    if (d["kind"] != "finite_extension" || !d["modulus"].isArray() || !d["generator"].isString())
        throw std::invalid_argument("Invalid finite-field presentation.");
    // Native operations on a live field repeatedly use exactly this presentation.
    static thread_local std::shared_ptr<const Extension> cached;
    if (!cached || cached->declaration != d) {
        auto actual = finite_field_declaration(d["order"], d["generator"].asString(), d["modulus"]);
        if (actual != d)
            throw std::invalid_argument("Inconsistent finite-field presentation.");
        cached = std::make_shared<Extension>(actual);
    }
    if (cached->p != prime.modulus())
        throw std::invalid_argument("Inconsistent finite-field characteristic.");
    return cached;
}
mpz_class Extension::add(const mpz_class &a, const mpz_class &b, bool subtract) const {
    if (!b)
        return a;
    if (!a && !subtract)
        return b;
    if (p == 2)
        return a ^ b;
    mpz_class x = a, y = b, out = 0, place = 1;
    while (x || y) {
        mpz_class c = x % p;
        c += subtract ? -(y % p) : mpz_class(y % p);
        out += place * residue(c, p);
        place *= p;
        x /= p;
        y /= p;
    }
    return out;
}
mpz_class Extension::multiply(const mpz_class &a, const mpz_class &b) const {
    if (!a || !b)
        return 0;
    if (a == 1)
        return b;
    if (b == 1)
        return a;
    size_t n = modulus.size() - 1;
    std::vector<mpz_class> product(2 * n - 1);
    mpz_class x = a;
    for (size_t i = 0; x; ++i, x /= p) {
        mpz_class y = b, digit = x % p;
        for (size_t j = 0; y; ++j, y /= p)
            product[i + j] += digit * (y % p);
    }
    for (size_t i = product.size(); i-- > n;) {
        const auto leading = residue(product[i], p);
        for (size_t j = 0; j < n; ++j)
            product[i - n + j] -= leading * modulus[j];
    }
    mpz_class out = 0;
    for (size_t i = n; i-- > 0;)
        out = out * p + residue(product[i], p);
    return out;
}
mpz_class Extension::power(mpz_class a, mpz_class n) const {
    if (!a)
        return n == 0 ? 1 : 0;
    if (n == 0 || a == 1)
        return 1;
    if (n == 1)
        return a;
    n %= order - 1;
    mpz_class out = 1;
    while (n) {
        if (mpz_odd_p(n.get_mpz_t()))
            out = multiply(out, a);
        n >>= 1;
        if (n)
            a = multiply(a, a);
    }
    return out;
}
mpz_class Extension::inverse(const mpz_class &x) const {
    if (!x)
        throw std::invalid_argument("Division requires a nonzero constant in the coefficient field.");
    return power(x, order - 2);
}
local::Polynomial Extension::expand(const local::Polynomial &f) const {
    local::Polynomial lifted;
    for (const auto &[e, c] : f) {
        auto key = e;
        key.push_back(0);
        for (mpz_class x = c.get_num(); x; x /= p, ++key.back())
            if (x % p != 0)
                lifted[key] = mpz_class(x % p);
    }
    return lifted;
}
void Extension::normalize(fmpq_mpoly_t f, size_t width, bool invert) const {
    local::SparseFlintRing rows(width);
    auto packed = fold(rows.read(f));
    if (invert) {
        if (packed.size() != 1 || packed.begin()->first != local::Powers(width - 1))
            throw std::invalid_argument("Division requires a nonzero constant in the coefficient field.");
        packed.begin()->second = inverse(packed.begin()->second.get_num());
    }
    rows.write(f, expand(packed));
}
local::Polynomial Extension::fold(const local::Polynomial &f) const {
    local::Polynomial out;
    for (const auto &[e, c] : f) {
        mpz_class coefficient = c.get_num();
        if (c.get_den() != 1) {
            mpz_class inverse;
            if (!mpz_invert(inverse.get_mpz_t(), mpq_denref(c.get_mpq_t()), p.get_mpz_t()))
                throw std::invalid_argument("Division by zero in the coefficient field.");
            coefficient *= inverse;
        }
        coefficient = residue(coefficient, p);
        mpz_class scalar;
        if (e.back() < modulus.size() - 1) {
            mpz_pow_ui(scalar.get_mpz_t(), p.get_mpz_t(), e.back().get_ui());
            scalar *= coefficient;
        } else {
            scalar = multiply(coefficient, power(p, e.back()));
        }
        local::Powers term(e.begin(), e.end() - 1);
        auto &target = out[term];
        target = add(target.get_num(), scalar);
        if (!target)
            out.erase(term);
    }
    return out;
}
} // namespace atlas::prime
