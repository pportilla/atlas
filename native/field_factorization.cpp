// Trager factorization of K[x], where K=QQ[theta]/(m). Polynomials are
// stored in QQ[x,theta] lex order, normalized modulo the marked relation.
#include "branch_order.hpp"
#include "local_io.hpp"
#include "polynomial_factors.hpp"
#include "primary_decomposition.hpp"
#include "sparse_composition.hpp"
#include <numeric>
#include <sstream>

namespace atlas {
namespace {
using local::Basis;
using local::Polynomial;
using local::Powers;
using Factors = std::vector<std::pair<Polynomial, mpz_class>>;

mpz_class degree(const Polynomial& f) {
    mpz_class out = -1;
    for (const auto& [e,c] : f) {
        mpz_class total = std::accumulate(e.begin(), e.end()-1, mpz_class(0));
        if (total > out) out = total;
    }
    return out;
}

bool rational_coefficients(const Polynomial& f) {
    return std::all_of(f.begin(), f.end(), [](const auto& term) { return term.first.back() == 0; });
}

struct FieldRing {
    size_t width; // ordinary coordinates followed by theta
    local::SparseLexRing ring;
    Polynomial modulus;
    PolyValue relation;
    Polynomial one;
    bool eliminate;

    FieldRing(size_t n, Polynomial m, bool force_elimination = false)
        : width(n), ring(n), modulus(std::move(m)), relation(ring.ctx), one{{Powers(n),1}},
          eliminate(force_elimination) {
        if (modulus.empty() || degree(modulus) != 0 || modulus.rbegin()->first.back() < 1)
            throw std::invalid_argument("Expected a univariate coefficient-field relation.");
        ring.write(relation.p,modulus);
    }

    Polynomial monic(const Polynomial& f) {
        if (f.empty()) return {};
        if (rational_coefficients(f)) {
            const auto& leading = f.rbegin()->second;
            if (leading == 1) return f;
            auto normalized = f;
            for (auto& [e,c] : normalized) c /= leading;
            return normalized;
        }
        // The reduced QQ basis of (m,f) contains the unique monic K-polynomial
        // and m. A nonzero constant of K gives the unit ideal instead.
        auto g = primary::reduced({modulus,f},width,true);
        return g.front() == modulus ? Polynomial{} : g.front();
    }

    std::pair<Polynomial, Polynomial> division(const Polynomial& f, const Polynomial& g) {
        // g is monic over K. Its head is theta-free, so (g,m) is a lex
        // basis with coprime heads. Reduce the quotient modulo m as well.
        PolyValue numerator(ring.ctx), divisor(ring.ctx), quotient(ring.ctx), discarded(ring.ctx), rem(ring.ctx);
        ring.write(numerator.p,f);
        ring.write(divisor.p,g);
        fmpq_mpoly_struct* divisors[] = {divisor.p,relation.p};
        fmpq_mpoly_struct* quotients[] = {quotient.p,discarded.p};
        fmpq_mpoly_divrem_ideal(quotients,rem.p,numerator.p,divisors,2,ring.ctx);
        auto remainder = ring.read(rem.p);
        fmpq_mpoly_divrem(discarded.p,rem.p,quotient.p,relation.p,ring.ctx);
        return {ring.read(rem.p), std::move(remainder)};
    }

    Polynomial quotient(const Polynomial& f, const Polynomial& g) {
        auto [q,r] = division(f,g);
        if (!r.empty()) throw std::logic_error("Inexact coefficient-field polynomial division.");
        return q;
    }

    Polynomial gcd(const Polynomial& f, const Polynomial& g) {
        if (g.empty() || f == g) return f;
        if (f.empty()) return g;
        if (f == one || g == one) return one;
        if (division(f,g).second.empty()) return g;
        if (division(g,f).second.empty()) return f;
        if (width == 2) return primary::reduced({f,g,modulus},width,true).front();
        // (f) intersect (g) in K[x] is principal with generator lcm(f,g).
        // Eliminate t from (t*f, (1-t)*g, m); the surviving nonconstant
        // x-polynomial is this monic lcm. Then f/(lcm/g) is the gcd.
        Basis rows(3);
        for (size_t j = 0; j < 3; ++j) {
            for (const auto& [e,c] : *(j == 0 ? &f : j == 1 ? &g : &modulus)) {
                Powers p(e);
                p.insert(p.begin(), j == 2 ? 0 : 1);
                rows[j].emplace(p,c);
                if (j == 1) { p[0] = 0; rows[j].emplace(std::move(p),-c); }
            }
        }
        for (const auto& row : primary::reduced(rows,width+1,true)) {
            if (row.rbegin()->first.front() != 0) continue;
            Polynomial projected;
            for (const auto& [e,c] : row) projected.emplace(Powers(e.begin()+1,e.end()),c);
            if (degree(projected) > 0) return quotient(f,quotient(projected,g));
        }
        throw std::logic_error("Missing coefficient-field least common multiple.");
    }

    Polynomial translate(const Polynomial& f, const mpz_class& a, bool reverse,
                         std::optional<size_t> axis = std::nullopt) {
        if (!a) return f;
        PolyValue original(ring.ctx), shifted(ring.ctx), term(ring.ctx), q(ring.ctx), rem(ring.ctx);
        ring.write(original.p,f);
        std::vector<PolyValue> coordinates;
        std::vector<fmpq_mpoly_struct*> images;
        Z scale;
        mpz_class power = 1;
        for (size_t i = 0; i < width; ++i) {
            auto& image = coordinates.emplace_back(ring.ctx);
            fmpq_mpoly_gen(image.p,i,ring.ctx);
            if (i+1 == width || (axis && i != *axis)) continue;
            power *= a;
            fmpz_set_mpz(&scale.v, power.get_mpz_t());
            if (reverse) fmpz_neg(&scale.v,&scale.v);
            fmpq_mpoly_gen(term.p,width-1,ring.ctx);
            fmpq_mpoly_scalar_mul_fmpz(term.p,term.p,&scale.v,ring.ctx);
            fmpq_mpoly_add(image.p,image.p,term.p,ring.ctx);
        }
        for (auto& image : coordinates) images.push_back(image.p);
        if (eliminate || !fmpq_mpoly_compose_fmpq_mpoly(shifted.p,original.p,images.data(),ring.ctx,ring.ctx)) {
            local::sparse_composition(shifted.p,original.p,images,ring.ctx,ring.ctx);
        }
        fmpq_mpoly_divrem(q.p,rem.p,shifted.p,relation.p,ring.ctx);
        return ring.read(rem.p);
    }

    Polynomial norm(const Polynomial& f) {
        if (!eliminate) {
            PolyValue shifted(ring.ctx), result(ring.ctx);
            ring.write(shifted.p,f);
            if (fmpq_mpoly_resultant(result.p,relation.p,shifted.p,width-1,ring.ctx))
                return ring.read(result.p);
        }
        // Eliminate theta in lex order theta > s > X. The contraction of
        // (m, s-f) is generated by the monic minimal polynomial P(s) of f
        // over Q(X). Its coefficients lie in Q[X] by integrality. Each
        // conjugate occurs [K:Q]/deg(P) times in the characteristic polynomial.
        auto lift = [](const Polynomial& g) {
            Polynomial row;
            for (const auto& [e,c] : g) {
                Powers p{e.back(),0};
                p.insert(p.end(),e.begin(),e.end()-1);
                row.emplace(std::move(p),c);
            }
            return row;
        };
        auto graph = lift(f);
        Powers s(width+1);
        s[1] = 1;
        graph.emplace(s,-1);
        for (const auto& row : primary::reduced({lift(modulus),graph},width+1,true)) {
            const auto& head = row.rbegin()->first;
            if (head[0]) continue;
            const auto& d = modulus.rbegin()->first.back();
            if (!head[1] || d % head[1] != 0) break;
            Polynomial constant;
            for (const auto& [e,c] : row) if (!e[1]) {
                Powers p(e.begin()+2,e.end());
                p.push_back(0);
                constant.emplace(std::move(p),c);
            }
            // The rational unit (-1)^d is immaterial for factorization.
            return primary::power(std::move(constant),d/head[1],width);
        }
        throw std::logic_error("Missing monic equation in number-field norm elimination.");
    }

    // Primitive quadratics (x_i P)^2+c or P^2+c x_i^2 with P independent
    // of x_i, c nonzero in Q. Over K(other variables) they split exactly
    // when W^2+c splits over K. Gauss's lemma applies since one of the two
    // coefficients in x_i is a unit.
    std::optional<Factors> quadratic_composition(const Polynomial& f) {
        if (width <= 2 || f.size() < 2 || !rational_coefficients(f))
            return std::nullopt;
        for (size_t axis = 0; axis+1 < width; ++axis) {
            const bool constant = f.count(Powers(width)) && std::all_of(f.begin(),f.end(),[&](const auto& term) {
                return term.first == Powers(width) || term.first[axis] == 2;
            });
            Powers separated(width);
            if (!constant) {
                separated[axis] = 2;
                if (!f.count(separated) || !std::all_of(f.begin(),f.end(),[&](const auto& term) {
                    return term.first == separated || term.first[axis] == 0;
                })) continue;
            }
            auto square = f;
            const auto scalar = square.at(separated);
            square.erase(separated);
            const auto leading = square.rbegin()->second;
            for (auto& [e,c] : square) c /= leading;
            PolyValue value(ring.ctx), root(ring.ctx);
            ring.write(value.p,square);
            if (!fmpq_mpoly_sqrt(root.p,value.p,ring.ctx)) continue;
            Polynomial small_modulus;
            for (const auto& [e,a] : modulus) small_modulus[{0,e.back()}] = a;
            auto roots = FieldRing(2,std::move(small_modulus),eliminate).factor({{{2,0},1},{{0,0},scalar/leading}},0);
            if (roots.size() == 1) return Factors{{f,1}};
            Factors out;
            separated[axis] /= 2;
            for (const auto& [linear,m] : roots) {
                auto branch = ring.read(root.p);
                for (const auto& [e,a] : linear) if (e[0] == 0) {
                    separated.back() = e.back();
                    branch[separated] += a;
                }
                out.emplace_back(monic(branch),m);
            }
            return out;
        }
        return std::nullopt;
    }

    Factors factor(Polynomial f, std::optional<size_t> section_axis = std::nullopt) {
        Factors factors;
        if (f.empty() || degree(f) == 0) return factors;
        // Remove coordinate factors before translation, including enormous
        // multiplicities on sparse monomials.
        auto minima = f.begin()->first;
        minima.back() = 0;
        for (const auto& [e,c] : f)
            for (size_t j = 0; j+1 < width; ++j) minima[j] = std::min(minima[j],e[j]);
        for (size_t j = 0; j+1 < width; ++j) if (minima[j]) {
            Powers p(width);
            p[j] = 1;
            factors.emplace_back(Polynomial{{p,1}},minima[j]);
        }
        if (!factors.empty()) {
            Polynomial stripped;
            for (const auto& [e,c] : f) {
                Powers p(e);
                for (size_t j = 0; j+1 < width; ++j) p[j] -= minima[j];
                stripped.emplace(std::move(p),c);
            }
            f = std::move(stripped);
        }
        f = monic(f);
        if (f.empty() || f == one) return factors;
        if (degree(f) == 1) { factors.emplace_back(std::move(f),1); return factors; }
        if (auto split = quadratic_composition(f)) {
            factors.insert(factors.end(),split->begin(),split->end());
            return factors;
        }
        if (!section_axis && rational_coefficients(f)) {
            // The absolute factors of a QQ-irreducible polynomial in characteristic
            // zero are distinct Galois conjugates. Each has positive degree in
            // every coordinate on which the input depends. Translate only the
            // coordinate of least positive degree in the square-free norm.
            for (const auto& [part, power] : primary::factors(f,width)) {
                Powers degrees(width);
                for (const auto& [e,c] : part)
                    for (size_t i = 0; i+1 < width; ++i) degrees[i] = std::max(degrees[i],e[i]);
                size_t axis = 0;
                for (size_t i = 1; i+1 < width; ++i)
                    if (degrees[i] && (!degrees[axis] || degrees[i] < degrees[axis])) axis = i;
                if (degrees[axis] == 1) {
                    factors.emplace_back(monic(part),power);
                } else {
                    for (auto& [prime,m] : factor(part,axis))
                        factors.emplace_back(std::move(prime), power*m);
                }
            }
            return factors;
        }

        PolyValue original(ring.ctx), derivative(ring.ctx);
        ring.write(original.p,f);
        Polynomial common = section_axis ? one : f;
        for (size_t i = 0; i+1 < width && common != one; ++i) {
            fmpq_mpoly_derivative(derivative.p,original.p,i,ring.ctx);
            if (!fmpq_mpoly_is_zero(derivative.p,ring.ctx))
                common = gcd(common,monic(ring.read(derivative.p)));
        }
        const auto squarefree = common == one ? std::move(f) : quotient(f,common);
        // At shift zero a rational polynomial has norm f^[K:QQ].
        const bool repeated_norm = modulus.rbegin()->first.back() > 1 && rational_coefficients(squarefree);
        for (mpz_class a = repeated_norm ? 1 : 0;; ++a) {
            auto rational = primary::factors(norm(translate(squarefree,a,false,section_axis)),width);
            // Norm = product of all conjugate translates. For squarefree F
            // it is squarefree precisely when the conjugates are pairwise coprime.
            if (std::any_of(rational.begin(),rational.end(),[](const auto& p){ return p.second != 1; })) continue;
            if (section_axis && rational.size() == 1) {
                factors.emplace_back(squarefree,1);
                return factors;
            }
            for (const auto& [image,m] : rational) {
                auto prime = gcd(squarefree,monic(translate(image,a,true,section_axis)));
                if (prime == one || prime.empty()) throw std::logic_error("A norm factor has no marked-field branch.");
                if (section_axis) {
                    factors.emplace_back(std::move(prime),1);
                    continue;
                }
                PolyValue divisor(ring.ctx);
                ring.write(divisor.p,prime);
                const auto exponent = factor_multiplicity(original.p,divisor.p,width-1,
                                                           {divisor.p,relation.p},ring.ctx);
                factors.emplace_back(std::move(prime),mpz_class(exponent,10));
            }
            return factors;
        }
    }
};

// Rank the descending power-basis coefficient lists. Their ranks preserve
// the coefficient comparison used by the archived recursive polynomial order.
std::vector<size_t> field_order(const Factors& factors, size_t width) {
    using Coefficients = std::vector<mpq_class>;
    std::vector<std::map<Powers,Coefficients>> grouped(factors.size());
    std::map<Coefficients,size_t> ranks;
    for (size_t i = 0; i < factors.size(); ++i) {
        for (const auto& [e,c] : factors[i].first) {
            auto& coefficients = grouped[i][Powers(e.begin(),e.end()-1)];
            const size_t k = e.back().get_ui();
            coefficients.resize(k+1);
            coefficients[k] = c;
        }
        for (auto& [p,coefficients] : grouped[i]) {
            std::reverse(coefficients.begin(),coefficients.end());
            ranks.emplace(coefficients,0);
        }
    }
    size_t next = 0;
    for (auto& [c,k] : ranks) k = ++next;
    Factors ranked;
    for (size_t i = 0; i < factors.size(); ++i) {
        Polynomial p;
        for (const auto& [e,c] : grouped[i]) p.emplace(e,ranks.at(c));
        ranked.emplace_back(std::move(p),factors[i].second);
    }
    return archived_branch_order(ranked,width-1);
}
} // namespace

std::vector<std::pair<local::Polynomial, mpz_class>> marked_factors(
        const local::Polynomial& f, const local::Polynomial& modulus, size_t width) {
    return FieldRing(width,modulus).factor(f);
}

std::vector<std::pair<local::Polynomial, mpz_class>> marked_section_factors(
        const local::Polynomial& f, const local::Polynomial& modulus, size_t width, size_t axis) {
    return FieldRing(width,modulus).factor(f,axis);
}

local::Polynomial marked_gcd(const local::Basis& rows, const local::Polynomial& modulus, size_t width) {
    FieldRing ring(width,modulus);
    Polynomial common;
    for (const auto& f : rows) {
        if (f.empty()) continue;
        common=ring.gcd(common,ring.monic(f));
        if (common==ring.one) break;
    }
    return common;
}

local::Basis marked_cofactors(const local::Polynomial& a,const local::Polynomial& b,
                              const local::Polynomial& modulus,size_t width) {
    FieldRing ring(width,modulus);
    auto common=ring.gcd(ring.monic(a),ring.monic(b));
    return common==ring.one ? local::Basis{a,b} : local::Basis{ring.quotient(a,common),ring.quotient(b,common)};
}

std::string field_factorization(std::istream& input) {
    std::string size, equation, minimal;
    if (!std::getline(input,size) || !std::getline(input,minimal) || !std::getline(input,equation))
        throw std::invalid_argument("Expected a number-field ring, modulus and polynomial.");
    std::istringstream header(size);
    size_t width;
    std::string method;
    if (!(header >> width) || (header >> method && method != "eliminate"))
        throw std::invalid_argument("Invalid number-field factorization header.");
    if (width < 2) throw std::invalid_argument("Expected a marked polynomial ring.");
    // The private wire can exercise the fallback even on a small example.
    FieldRing ring(width,local::decode_row(minimal,width),method=="eliminate");
    auto factors = ring.factor(local::decode_row(equation,width));
    std::ostringstream lines;
    for (size_t i : field_order(factors,width))
        lines << factors[i].second << '\n' << local::encode_row(factors[i].first) << '\n';
    return lines.str();
}
}

extern "C" int atlas_field_factorization_abi() noexcept { return 1; }
