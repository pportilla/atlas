#include "ring_presentation.hpp"
#include "prime_ideals.hpp"
#include "rational_sparse_json.hpp"
#include <flint/fmpz_mod_mpoly.h>
#include "flint_polynomial.hpp"

namespace atlas::prime {
Field::Field(const std::string &decimal) : modulus_(decimal, 10) {
    fmpz_init(p_);
    fmpz_set_mpz(p_, modulus_.get_mpz_t());
    if (modulus_ < 2 || !fmpz_is_prime(p_)) {
        fmpz_clear(p_);
        throw std::invalid_argument("A prime field requires a prime characteristic.");
    }
}

mpz_class Field::residue(const mpq_class &coefficient) const {
    mpz_class value = coefficient.get_num();
    if (coefficient.get_den() != 1) {
        mpz_class inverse;
        if (!mpz_invert(inverse.get_mpz_t(), mpq_denref(coefficient.get_mpq_t()), modulus_.get_mpz_t()))
            throw std::invalid_argument("Division by zero in the prime field.");
        value *= inverse;
    }
    mpz_mod(value.get_mpz_t(), value.get_mpz_t(), modulus_.get_mpz_t());
    return value;
}

void Field::reduce(local::Polynomial &polynomial) const {
    for (auto it = polynomial.begin(); it != polynomial.end();) {
        it->second = residue(it->second);
        if (!it->second)
            it = polynomial.erase(it);
        else
            ++it;
    }
}
// Keep the parser's packed exponent vectors in place. A rational FLINT
// polynomial has a single content times an integer polynomial, so only
// the content needs a denominator inversion, even for a long sum.
void Field::reduce(fmpq_mpoly_t f, const fmpq_mpoly_ctx_t ctx) const {
    if (fmpq_mpoly_is_zero(f, ctx))
        return;
    fmpz_t scale;
    fmpz_init(scale);
    if (!fmpz_invmod(scale, fmpq_denref(f->content), p_)) {
        fmpz_clear(scale);
        throw std::invalid_argument("Division by zero in the prime field.");
    }
    fmpz_mul(scale, scale, fmpq_numref(f->content));
    fmpz_mod(scale, scale, p_);
    const bool unit_scale = fmpz_is_one(scale);
    for (slong i = 0; i < fmpq_mpoly_length(f, ctx); ++i) {
        fmpz *coefficient = fmpq_mpoly_zpoly_term_coeff_ref(f, i, ctx);
        if (!unit_scale)
            fmpz_mul(coefficient, coefficient, scale);
        fmpz_mod(coefficient, coefficient, p_);
    }
    fmpz_clear(scale);
    fmpq_one(f->content);
    fmpq_mpoly_combine_like_terms(f, ctx);
}

// In base p, raising to the place value is a Frobenius substitution:
// coefficients stay fixed and the exponent vectors are scaled. A sparse
// p^k power never has to pass through a dense binomial expansion over QQ.
void Field::power(fmpq_mpoly_t polynomial, const fmpz_t exponent, const fmpq_mpoly_ctx_t ctx,
                  const Extension *extension) const {
    auto normalize = [&](fmpq_mpoly_t f) {
        if (extension)
            extension->normalize(f, fmpq_mpoly_ctx_nvars(ctx));
        else
            reduce(f, ctx);
    };
    mpz_class remaining;
    fmpz_get_mpz(remaining.get_mpz_t(), exponent);
    PolyValue product(ctx), factor(ctx);
    fmpq_mpoly_one(product.p, ctx);
    while (remaining > 0) {
        mpz_class digit;
        mpz_fdiv_qr(remaining.get_mpz_t(), digit.get_mpz_t(), remaining.get_mpz_t(), modulus_.get_mpz_t());
        if (digit > 0) {
            fmpq_mpoly_set(factor.p, polynomial, ctx);
            while (digit > 0) {
                if (mpz_odd_p(digit.get_mpz_t())) {
                    fmpq_mpoly_mul(product.p, product.p, factor.p, ctx);
                    normalize(product.p);
                }
                digit >>= 1;
                if (digit > 0) {
                    fmpq_mpoly_mul(factor.p, factor.p, factor.p, ctx);
                    normalize(factor.p);
                }
            }
        }
        if (remaining > 0) {
            // Skip zero digits so a large pure Frobenius power inflates once.
            mpz_class scale;
            const auto zeros = mpz_remove(remaining.get_mpz_t(), remaining.get_mpz_t(), modulus_.get_mpz_t());
            mpz_pow_ui(scale.get_mpz_t(), modulus_.get_mpz_t(), zeros + 1);
            const size_t width = fmpq_mpoly_ctx_nvars(ctx);
            std::vector<fmpz> shift(width), stride(width);
            for (auto &step : stride)
                fmpz_set_mpz(&step, scale.get_mpz_t());
            fmpz_mpoly_inflate(factor.p->zpoly, polynomial->zpoly, shift.data(), stride.data(), ctx->zctx);
            fmpq_set(factor.p->content, polynomial->content);
            for (auto &step : stride)
                fmpz_clear(&step);
            fmpq_mpoly_swap(factor.p, polynomial, ctx);
            if (extension)
                normalize(polynomial);
        }
    }
    fmpq_mpoly_swap(product.p, polynomial, ctx);
}

// FLINT's polynomial division operates directly over F_p. Monomial divisors
// are common chart parameters and their orders can exceed a machine word.
mpz_class multiplicity(const Field &field, const std::vector<std::string> &names, const local::Polynomial &f,
                       const local::Polynomial &divisor) {
    if (f.empty())
        throw std::invalid_argument("The zero polynomial has no finite factor multiplicity.");
    if (divisor.empty() || (divisor.size() == 1 && divisor.begin()->first == local::Powers(names.size())))
        throw std::invalid_argument("Multiplicity requires a nonconstant polynomial factor.");
    if (divisor.size() == 1) {
        const auto &powers = divisor.begin()->first;
        std::optional<mpz_class> order;
        for (const auto &term : f) {
            for (size_t j = 0; j < powers.size(); ++j)
                if (powers[j] != 0) {
                    mpz_class bound = term.first[j] / powers[j];
                    if (!order || bound < *order)
                        order = std::move(bound);
                }
        }
        return *order;
    }
    const auto source = local::format_polynomial(f, names);
    const auto factor = local::format_polynomial(divisor, names);
    std::vector<const char *> symbols;
    for (const auto &name : names)
        symbols.push_back(name.c_str());
    fmpz_t p;
    fmpz_init(p);
    fmpz_set_mpz(p, field.modulus().get_mpz_t());
    fmpz_mod_mpoly_ctx_t ctx;
    fmpz_mod_mpoly_ctx_init(ctx, names.size(), ORD_LEX, p);
    fmpz_clear(p);
    fmpz_mod_mpoly_t value, by, quotient;
    fmpz_mod_mpoly_init(value, ctx);
    fmpz_mod_mpoly_init(by, ctx);
    fmpz_mod_mpoly_init(quotient, ctx);
    const bool valid = !fmpz_mod_mpoly_set_str_pretty(value, source.c_str(), symbols.data(), ctx) &&
                       !fmpz_mod_mpoly_set_str_pretty(by, factor.c_str(), symbols.data(), ctx);
    mpz_class order = 0;
    while (valid && fmpz_mod_mpoly_divides(quotient, value, by, ctx)) {
        ++order;
        fmpz_mod_mpoly_swap(value, quotient, ctx);
    }
    fmpz_mod_mpoly_clear(quotient, ctx);
    fmpz_mod_mpoly_clear(by, ctx);
    fmpz_mod_mpoly_clear(value, ctx);
    fmpz_mod_mpoly_ctx_clear(ctx);
    if (!valid)
        throw std::logic_error("Cannot read canonical prime-field polynomials.");
    return order;
}

Json::Value extension_polynomial(const AffineRing &, const Json::Value &);
} // namespace atlas::prime

extern "C" const char *atlas_prime_field(const char *input) noexcept {
    return atlas::sparse_json::invoke(input, [](const Json::Value &q) -> Json::Value {
        if (q["operation"] == "declare")
            return atlas::prime::finite_field_declaration(q["order"], q["generator"].asString(),
                                                          q["modulus"]);
        atlas::prime::Field field(q["characteristic"].asString());
        if (q["operation"] == "field")
            return field.modulus().get_str();
        std::vector<std::string> names;
        for (const auto &name : q["variables"])
            names.push_back(name.asString());
        if (auto extension = atlas::prime::read_extension(q["coefficient_field"], field))
            return atlas::prime::extension_polynomial({field, names, extension}, q);
        auto chart_reduce = [&](atlas::local::Polynomial f) {
            if (q.isMember("basis")) {
                atlas::prime::AffineRing ring{field, names};
                atlas::prime::Basis basis;
                for (const auto &row : q["basis"])
                    basis.push_back(atlas::local::decode_row(row.asString(), names.size()));
                f = atlas::prime::ordered_remainder(ring,std::move(f),basis,q["order"] != "grevlex");
            }
            return atlas::local::encode_row(f);
        };
        if (q["operation"] == "parse")
            return chart_reduce(atlas::prime::parse(field, names, q["source"].asString()));
        if (q["operation"] == "chart_basis") {
            Json::Value rows(Json::arrayValue);
            atlas::prime::AffineRing ring{field, names};
            atlas::prime::Basis generators;
            for (const auto &relation : q["relations"])
                generators.push_back(ring.read(relation.asString()));
            for (const auto &g : atlas::prime::ordered_basis(ring,generators,q["order"] != "grevlex"))
                rows.append(atlas::local::encode_row(g));
            return rows;
        }
        if (q["operation"] == "multiplicity") {
            auto f = atlas::local::decode_row(q["row"].asString(), names.size());
            auto g = atlas::local::decode_row(q["factor"].asString(), names.size());
            field.reduce(f);
            field.reduce(g);
            return atlas::prime::multiplicity(field, names, f, g).get_str();
        }
        if (q["operation"] == "substitute") {
            const auto &images = q["images"];
            if (!images.isArray())
                throw std::invalid_argument("Expected ordered generator images.");
            auto source = atlas::local::decode_row(q["row"].asString(), images.size());
            auto expressions = std::vector<std::string>{};
            for (const auto &image : images)
                expressions.push_back("(" + image.asString() + ")");
            const auto substituted = atlas::local::format_polynomial(source, expressions);
            return chart_reduce(atlas::prime::parse(field, names, substituted));
        }
        if (q["operation"] == "chart_remainder") {
            auto f = atlas::local::decode_row(q["row"].asString(), names.size());
            field.reduce(f);
            return chart_reduce(std::move(f));
        }
        if (q["operation"] == "reduce") {
            auto polynomial = atlas::local::decode_row(q["row"].asString(), names.size());
            field.reduce(polynomial);
            return atlas::local::encode_row(polynomial);
        }
        throw std::invalid_argument("Unknown prime-field operation.");
    });
}
