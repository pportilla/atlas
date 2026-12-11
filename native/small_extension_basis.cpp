#include "small_extension_basis.hpp"
#include "small_extension_field.hpp"
#include "device_matrix.hpp"
#include "packed_exponents.hpp"
#include <algorithm>
#include <bitset>
#include <queue>
#include <tuple>

namespace atlas::prime {
namespace {
using namespace packed_exponents;
using Scalar = SmallExtensionField::Scalar;
using Term = std::pair<Word, Scalar>;
using Row = std::vector<Term>; // descending lex, monic after insertion
using Pending = std::vector<Term>; // ascending lex, with the next term at the back
struct ExponentOverflow {};
struct WorkLimit {};

// Buchberger for small sparse ideals. The pending row contains just the terms
// of one division. Relatively prime heads need no S-polynomial.
class SparseBasis {
    const SmallExtensionField &k;
    std::vector<Row> rows;
    size_t work = 0;
    static constexpr size_t row_limit = 128;
    using Pair = std::tuple<unsigned, Word, size_t, size_t>;
    std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> pairs;
    std::vector<std::bitset<row_limit>> certified;

    void install_pairs(size_t j) {
        certified.emplace_back();
        Word b = rows[j].front().first;
        for (size_t i = 0; i < j; ++i) {
            Word a = rows[i].front().first;
            // Each byte of select is all ones if the corresponding a >= b.
            Word ge = ((a | guard) - b) & guard;
            Word select = ge | (ge - (ge >> 7));
            Word lcm = (a & select) | (b & ~select);
            if (a + b == lcm) {
                certified[i].set(j);
                certified[j].set(i);
                continue;
            }
            unsigned degree = 0;
            for (Word e = lcm; e; e >>= 8)
                degree += e & 127;
            pairs.emplace(degree, lcm, i, j);
        }
    }

    bool chain(size_t i, size_t j, Word lcm) const {
        auto common = certified[i] & certified[j];
        if (common.any())
            for (size_t v = 0; v < rows.size(); ++v)
                if (common[v] && divides(rows[v].front().first, lcm))
                    return true;
        return false;
    }

    void add_tail(Pending &terms, const Row &row, Word shift, Scalar factor) {
        work += row.size();
        if (work > 100000)
            throw WorkLimit{};
        for (size_t i = 1; i < row.size(); ++i) {
            auto [power, c] = row[i];
            power += shift;
            if (power & guard)
                throw ExponentOverflow{};
            auto pos = std::lower_bound(terms.begin(), terms.end(), power,
                                        [](const Term &entry, Word m) { return entry.first < m; });
            Scalar scaled = k.mul(factor, c);
            if (pos == terms.end() || pos->first != power) {
                terms.emplace(pos, power, scaled);
            } else {
                pos->second = k.add(pos->second, scaled);
                if (!pos->second)
                    terms.erase(pos);
            }
        }
    }

    Row reduce(Pending terms) {
        Row remainder;
        while (!terms.empty()) {
            auto [power, c] = terms.back();
            terms.pop_back();
            auto it = std::find_if(rows.begin(), rows.end(), [&](const Row &r) {
                return divides(r.front().first, power);
            });
            if (it == rows.end())
                remainder.emplace_back(power, c);
            else
                add_tail(terms, *it, power - it->front().first, k.negative(c));
        }
        return remainder;
    }

    // Return true as soon as the unit occurs.
    bool insert(Pending terms) {
        auto row = reduce(std::move(terms));
        if (row.empty())
            return false;
        if (!row.front().first)
            return true;
        auto scale = k.inverse(row.front().second);
        if (scale != 1)
            for (auto &term : row)
                term.second = k.mul(term.second, scale);
        rows.push_back(std::move(row));
        if (rows.size() > row_limit)
            throw WorkLimit{};
        install_pairs(rows.size() - 1);
        return false;
    }

public:
    explicit SparseBasis(const SmallExtensionField &field) : k(field) {}

    Basis compute(const AffineRing &ring, const Basis &fs) {
        for (const auto &f : fs) {
            Pending terms;
            terms.reserve(f.size());
            for (const auto &[e, c] : f) {
                Word m = pack(e);
                if (m == invalid)
                    throw ExponentOverflow{};
                terms.emplace_back(m, mpz_get_ui(mpq_numref(c.get_mpq_t())));
            }
            if (insert(std::move(terms)))
                return {ring.one()};
        }
        while (!pairs.empty()) {
            auto [degree, lcm, i, j] = pairs.top();
            pairs.pop();
            if (!chain(i, j, lcm)) {
                Pending s;
                add_tail(s, rows[i], lcm - rows[i].front().first, 1);
                add_tail(s, rows[j], lcm - rows[j].front().first, k.negative(1));
                if (insert(std::move(s)))
                    return {ring.one()};
            }
            // Either the chain proves a standard representation, or division
            // just produced one (including its newly inserted remainder).
            certified[i].set(j);
            certified[j].set(i);
        }
        Basis out;
        for (const auto &row : rows) {
            Word head = row.front().first;
            // Each insertion had a new head. A later one can divide an earlier one.
            if (std::any_of(rows.begin(), rows.end(), [&](const Row &r) {
                    return &r != &row && divides(r.front().first, head);
                }))
                continue;
            auto normal = reduce(Pending(row.rbegin(), std::prev(row.rend())));
            normal.insert(normal.begin(), row.front());
            Poly polynomial;
            for (auto [m, c] : normal) {
                Powers powers(ring.names.size());
                for (size_t v = powers.size(); v-- > 0; m >>= 8)
                    powers[v] = static_cast<unsigned long>(m & 127);
                polynomial.emplace_hint(polynomial.begin(), std::move(powers), c);
            }
            out.push_back(std::move(polynomial));
        }
        std::sort(out.begin(), out.end());
        return out;
    }
};

struct PrimeMatrix {
    nmod_mat_t entries;
    PrimeMatrix(size_t rows, size_t columns, unsigned long p) { nmod_mat_init(entries, rows, columns, p); }
    ~PrimeMatrix() { nmod_mat_clear(entries); }
    PrimeMatrix(const PrimeMatrix &) = delete;
};

// Over K an affine-linear reduced lex basis is the RREF of [variables | 1],
// or (1) if the last column pivots. Restrict its row space to F_p by including
// f, a*f, ..., a^(d-1)*f for every equation. Each K pivot then contributes a
// full d-column identity block. Its first row decodes to the monic K row.
std::optional<Basis> linear_basis(const AffineRing &ring, const Basis &fs, const SmallExtensionField &k) {
    const size_t width = ring.names.size();
    const size_t d = k.field->modulus.size() - 1;
    const unsigned long p = k.field->p.get_ui();
    struct Entry { size_t row, column; Scalar code; };
    std::vector<Entry> entries;
    for (size_t i = 0; i < fs.size(); ++i)
        for (const auto &[e, c] : fs[i]) {
            size_t column = width;
            for (size_t v = 0; v < width; ++v)
                if (e[v] != 0) {
                    if (e[v] != 1 || column != width)
                        return std::nullopt;
                    column = v;
                }
            entries.push_back({i, column, static_cast<Scalar>(mpz_get_ui(mpq_numref(c.get_mpq_t())))});
        }
    PrimeMatrix matrix(fs.size() * d, (width + 1) * d, p);
    for (auto [i, column, code] : entries) {
        unsigned long power = 1;
        for (size_t j = 0; j < d; ++j, power *= p) {
            unsigned long value = k.mul(power, code);
            for (size_t digit = 0; digit < d; ++digit, value /= p)
                nmod_mat_entry(matrix.entries, i * d + j, column * d + digit) = value % p;
        }
    }
    const slong rank = modular::rref(matrix.entries);
    Basis out;
    for (slong i = 0; i < rank; i += d) {
        Poly row;
        for (size_t j = 0; j <= width; ++j) {
            unsigned long code = 0;
            for (size_t digit = d; digit-- > 0;)
                code = code * p + nmod_mat_entry(matrix.entries, i, j * d + digit);
            if (code) {
                if (j == width && row.empty())
                    return Basis{ring.one()};
                Powers e(width);
                if (j < width)
                    e[j] = 1;
                row.emplace_hint(row.begin(), std::move(e), code);
            }
        }
        out.push_back(std::move(row));
    }
    std::sort(out.begin(), out.end());
    return out;
}
} // namespace

std::optional<Basis> small_extension_basis(const AffineRing &ring, const Basis &fs) {
    const size_t width = ring.names.size();
    const bool linear_candidate = width >= 8 && fs.size() >= 6 && width <= 256 && fs.size() <= 256;
    const bool sparse_candidate = width <= 8 && fs.size() <= 128;
    if (ring.extension->order > SmallExtensionField::capacity || (!sparse_candidate && !linear_candidate))
        return std::nullopt;
    // Cache only arithmetic in the validated field. Replays always recompute the basis.
    thread_local std::optional<SmallExtensionField> table;
    if (!table || table->field != ring.extension)
        table.emplace(ring.extension);
    if (linear_candidate) {
        if (auto result = linear_basis(ring, fs, *table))
            return result;
    }
    if (!sparse_candidate)
        return std::nullopt;
    size_t input_terms = 0;
    for (const auto &f : fs) {
        if (f.size() > 4096 - input_terms)
            return std::nullopt;
        input_terms += f.size();
    }
    try {
        return SparseBasis(*table).compute(ring, fs);
    } catch (const ExponentOverflow &) {
        return ring.wide_finite_basis(fs);
    } catch (const WorkLimit &) {
        return std::nullopt;
    }
}
} // namespace atlas::prime
