#include "small_finite_basis.hpp"
#include "small_finite_field.hpp"
#include "small_field_matrix.hpp"
#include "finite_f4.hpp"
#include "finite_fglm.hpp"
#include "groebner.hpp"
#include <algorithm>
#include <array>
#include <queue>
#include <tuple>

namespace atlas::prime {
namespace {
using namespace packed_exponents;
using Scalar = SmallFiniteField::Scalar;
using finite_f4::Term;
using finite_f4::Row; // descending powers, monic after insertion
using Pending = std::vector<Term>; // ascending powers, with the next term at the back
using finite_f4::ExponentOverflow;
using finite_f4::WorkLimit;

// Buchberger for small sparse ideals. The pending row contains just the terms
// of one division. Relatively prime heads need no S-polynomial.
enum class Strategy { scalar, direct, probe, graded };

class SparseBasis {
    const SmallFiniteField &k;
    std::vector<Row> rows;
    size_t work = 0;
    const bool batching, prune_joins, probe, lex_output;
    const size_t starting_columns = finite_f4::stats.columns;
    finite_f4::Order order;
    static constexpr size_t row_limit = 2048;
    using Pair = std::tuple<unsigned, Word, size_t, size_t>;
    std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> pairs;
    std::vector<std::array<Word, row_limit / 64>> certified;

    void certify(size_t i, size_t j) {
        certified[i][j / 64] |= Word(1) << (j % 64);
        certified[j][i / 64] |= Word(1) << (i % 64);
    }
    bool has_pair(size_t i, size_t j) const {
        return certified[i][j / 64] & (Word(1) << (j % 64));
    }

    void install_pairs(size_t j) {
        certified.emplace_back();
        Word b = rows[j].front().first;
        std::vector<std::pair<Word, size_t>> joins;
        for (size_t i = 0; i < j; ++i) {
            Word a = rows[i].front().first;
            Word ge = ((a | guard) - b) & guard;
            Word select = ge | (ge - (ge >> 7));
            Word lcm = (a & select) | (b & ~select);
            if (a + b == lcm) {
                certify(i, j);
            }
            if (prune_joins)
                joins.emplace_back(lcm, i);
            else if (!has_pair(i, j))
                pairs.emplace(finite_f4::Order::degree(lcm), lcm, i, j);
        }
        // Gebauer–Möller installation. A smaller join factors this pair
        // through an old pair. For equal joins retain one representative,
        // preferring a product pair, which already has a standard representation.
        for (auto [lcm, i] : joins) {
            if (has_pair(i, j))
                continue;
            if (std::any_of(joins.begin(), joins.end(), [&](const auto &other) {
                    const auto [m, v] = other;
                    return m == lcm ? (has_pair(v, j) || v < i) : divides(m, lcm);
                }))
                continue;
            pairs.emplace(finite_f4::Order::degree(lcm), lcm, i, j);
        }
    }

    bool chain(size_t i, size_t j, Word lcm) const {
        for (size_t block = 0; block * 64 < rows.size(); ++block) {
            Word common = certified[i][block] & certified[j][block];
            while (common) {
                size_t v = block * 64 + __builtin_ctzll(common);
                if (divides(rows[v].front().first, lcm))
                    return true;
                common &= common - 1;
            }
        }
        return false;
    }

    void add_tail(Pending &terms, const Row &row, Word shift, Scalar factor) {
        if ((work & 4095) + row.size() >= 4096)
            check_deadline();
        work += row.size();
        if (work > (probe ? 40000u : batching ? 8000000u : 100000u))
            throw WorkLimit{};
        for (size_t i = 1; i < row.size(); ++i) {
            auto [power, c] = row[i];
            power += shift;
            if (power & guard)
                throw ExponentOverflow{};
            auto pos = std::lower_bound(terms.begin(), terms.end(), power,
                                        [&](const Term &entry, Word m) { return order.less(entry.first, m); });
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
            size_t i = finite_f4::find_reducer(rows, power, prune_joins);
            if (i == rows.size())
                remainder.emplace_back(power, c);
            else
                add_tail(terms, rows[i], power - rows[i].front().first, k.negative(c));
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

    Pending s_polynomial(const Pair &pair) {
        const auto &[degree, lcm, i, j] = pair;
        Pending s;
        add_tail(s, rows[i], lcm - rows[i].front().first, 1);
        add_tail(s, rows[j], lcm - rows[j].front().first, k.negative(1));
        return s;
    }

    bool complete() {
        while (!pairs.empty()) {
            check_deadline();
            if (probe && finite_f4::stats.columns - starting_columns > 4096)
                throw WorkLimit{};
            if (!batching) {
                auto pair = pairs.top();
                pairs.pop();
                auto [d, lcm, i, j] = pair;
                if (!chain(i, j, lcm) && insert(s_polynomial(pair)))
                    return true;
                certify(i, j);
                continue;
            }
            const unsigned degree = std::get<0>(pairs.top());
            std::vector<Pair> selected;
            do {
                auto pair = pairs.top();
                pairs.pop();
                auto [d, lcm, i, j] = pair;
                if (chain(i, j, lcm)) {
                    certify(i, j);
                } else {
                    selected.push_back(pair);
                }
            } while (!pairs.empty() && std::get<0>(pairs.top()) == degree && selected.size() < (probe ? 12u : 32u));

            bool handled = false;
            if (selected.size() >= 3) {
                std::vector<Row> targets;
                for (const auto &pair : selected)
                    targets.push_back(s_polynomial(pair));
                if (auto independent = finite_f4::reduce(k, rows, targets, order, prune_joins, probe)) {
                    for (auto it = independent->rbegin(); it != independent->rend(); ++it)
                        if (insert(Pending(it->rbegin(), it->rend())))
                            return true;
                    handled = true;
                }
            }
            for (const auto &[d, lcm, i, j] : selected) {
                if (!handled && !chain(i, j, lcm) && insert(s_polynomial({d, lcm, i, j})))
                    return true;
                // The matrix spans every selected S-remainder. Its ordered
                // pivots express each one using heads strictly below that LCM.
                certify(i, j);
            }
        }
        return false;
    }

public:
    SparseBasis(const SmallFiniteField &field, Strategy strategy, bool lex_output)
        : k(field), batching(strategy != Strategy::scalar),
          prune_joins(strategy == Strategy::graded || strategy == Strategy::probe),
          probe(strategy == Strategy::probe), lex_output(lex_output), order{!lex_output || strategy == Strategy::graded} {}

    std::optional<Basis> compute(const AffineRing &ring, const Basis &fs) {
        for (const auto &f : fs) {
            Pending terms;
            terms.reserve(f.size());
            for (const auto &[e, c] : f) {
                Word m = pack(e);
                if (m == invalid)
                    throw ExponentOverflow{};
                terms.emplace_back(m, mpz_get_ui(mpq_numref(c.get_mpq_t())));
            }
            if (order.graded)
                std::sort(terms.begin(), terms.end(), [&](const Term &a, const Term &b) {
                    return order.less(a.first, b.first);
                });
            if (insert(std::move(terms)))
                return Basis{ring.one()};
        }
        if (complete())
            return Basis{ring.one()};
        std::vector<Row> minimal;
        for (const auto &row : rows) {
            Word head = row.front().first;
            // Each insertion had a new head. A later one can divide an earlier one.
            if (std::any_of(rows.begin(), rows.end(), [&](const Row &r) {
                    return &r != &row && divides(r.front().first, head);
                }))
                continue;
            auto normal = reduce(Pending(row.rbegin(), std::prev(row.rend())));
            normal.insert(normal.begin(), row.front());
            minimal.push_back(std::move(normal));
        }
        if (order.graded && lex_output) {
            auto lex = finite_f4::change_to_lex(k, ring.names.size(), minimal);
            if (lex)
                ++finite_f4::stats.order_changes;
            return lex;
        }
        Basis out;
        for (const Row &row : minimal) {
            Poly polynomial;
            for (auto [m, c] : row) {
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

std::optional<Basis> linear_basis(const AffineRing &ring, const Basis &fs, const SmallFiniteField &k) {
    const size_t width = ring.names.size();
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
    SmallFieldMatrix matrix(k, fs.size(), width + 1);
    for (auto [i, column, code] : entries)
        matrix.set(i, column, code);
    const size_t rank = matrix.rref();
    Basis out;
    for (size_t i = 0; i < rank; ++i) {
        Poly row;
        for (size_t j = 0; j <= width; ++j) {
            unsigned code = matrix.get(i, j);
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

std::optional<Basis> small_finite_basis(const AffineRing &ring, const Basis &fs, bool lex) {
    const size_t width = ring.names.size();
    const bool linear_candidate = width >= 8 && fs.size() >= 6 && width <= 256 && fs.size() <= 256;
    const bool sparse_candidate = width <= 8 && fs.size() <= 128;
    const auto &q = ring.extension ? ring.extension->order : ring.field->modulus();
    if (q > SmallFiniteField::capacity || (!sparse_candidate && !linear_candidate))
        return std::nullopt;
    // Cache only arithmetic in the validated field. Replays always recompute the basis.
    thread_local std::optional<SmallFiniteField> table;
    if (ring.extension) {
        if (!table || table->field != ring.extension)
            table.emplace(ring.extension);
    } else if (!table || table->field || table->characteristic != q) {
        table.emplace(q.get_ui());
    }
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
        const bool batch_pairs = width >= 4 && fs.size() >= 3 &&
                                 (width >= 5 || fs.size() >= 5 || input_terms >= 32);
        auto compute = [&](Strategy strategy) {
            const size_t before = finite_f4::stats.batches;
            auto basis = SparseBasis(*table, strategy, lex).compute(ring, fs);
            if (basis && finite_f4::stats.batches != before)
                ++finite_f4::stats.completed_bases;
            return basis;
        };
        if (!lex)
            return compute(batch_pairs ? Strategy::graded : Strategy::scalar);
        if (width >= 5 && fs.size() >= width) {
            bool higher_degree = false;
            for (const auto &f : fs)
                for (const auto &[e, c] : f) {
                    const Word m = pack(e);
                    if (m == invalid)
                        return ring.wide_finite_basis(fs);
                    higher_degree |= finite_f4::Order::degree(m) > 2;
                }
            // Higher degree inputs can have a short direct lex completion.
            // Cap the probe so it cannot consume a graded solve's work budget.
            auto attempt = [&](Strategy strategy) -> std::optional<Basis> {
                try {
                    return compute(strategy);
                } catch (const finite_f4::PackedLimit &) {
                    return std::nullopt;
                }
            };
            if (higher_degree) {
                if (width == 5 && input_terms <= 32)
                    if (auto basis = attempt(Strategy::scalar))
                        return basis;
                if (auto basis = attempt(Strategy::probe))
                    return basis;
            }
            if (auto basis = attempt(Strategy::graded))
                return basis;
            // Positive dimension, a large quotient, or exhausted packed work.
        }
        return compute(batch_pairs ? Strategy::direct : Strategy::scalar);
    } catch (const ExponentOverflow &) {
        return ring.wide_finite_basis(fs, lex);
    } catch (const WorkLimit &) {
        return std::nullopt;
    }
}
} // namespace atlas::prime
