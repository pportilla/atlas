#include "finite_fglm.hpp"
#include "groebner.hpp"
#include "small_field_matrix.hpp"
#include <array>
#include <numeric>
#include <unordered_map>

namespace atlas::prime::finite_f4 {
namespace {
using Vector = std::vector<Scalar>;
// Lex powers can be as large as the quotient dimension even when every
// graded reducer fits in guarded exponent bytes.
using LexPower = std::array<std::uint16_t, 8>;
using LexRow = std::vector<std::pair<LexPower, Scalar>>;
using Column = std::pair<LexPower, Vector>;

bool covered(const LexPower &m, const std::vector<LexRow> &basis) {
    return std::any_of(basis.begin(), basis.end(), [&](const LexRow &r) {
        const auto &head = r.front().first;
        for (size_t j = 0; j < m.size(); ++j)
            if (head[j] > m[j])
                return false;
        return true;
    });
}

class Quotient {
    const SmallFiniteField &k;
    const std::vector<Row> &graded;
    std::unordered_map<Word, Vector> normal;
    std::vector<Word> standard;
public:
    Quotient(const SmallFiniteField &field, const std::vector<Row> &basis) : k(field), graded(basis) {}

    bool build(const std::vector<Word> &variables) {
        // With a pure-power head for every variable the staircase is finite.
        for (Word x : variables) {
            if (std::none_of(graded.begin(), graded.end(), [x](const Row &r) {
                    return (r.front().first & ~(127 * x)) == 0;
                }))
                return false;
        }
        standard = {0};
        normal.emplace(0, Vector{});
        for (size_t i = 0; i < standard.size(); ++i)
            for (Word x : variables) {
                Word m = standard[i] + x;
                if (m & packed_exponents::guard)
                    throw ExponentOverflow{};
                if (normal.count(m) || std::any_of(graded.begin(), graded.end(), [m](const Row &r) {
                        return packed_exponents::divides(r.front().first, m);
                    }))
                    continue;
                if (standard.size() == 1024 || (standard.size() + 1) * k.degree > 2048)
                    return false;
                normal.emplace(m, Vector{});
                standard.push_back(m);
            }
        const size_t dimension = standard.size();
        for (size_t i = 0; i < dimension; ++i) {
            Vector &v = normal.at(standard[i]);
            v.resize(dimension);
            v[i] = 1;
        }
        return true;
    }

    size_t dimension() const { return standard.size(); }

    // Division of border monomials only. Every recursion descends in grevlex.
    const Vector &coordinates(Word m) {
        if (auto it = normal.find(m); it != normal.end())
            return it->second;
        check_deadline();
        if (normal.size() * dimension() >= 16 * 1024 * 1024)
            throw WorkLimit{};
        auto it = std::find_if(graded.begin(), graded.end(), [m](const Row &r) {
            return packed_exponents::divides(r.front().first, m);
        });
        if (it == graded.end())
            throw std::logic_error("Missing standard quotient monomial");
        Word shift = m - it->front().first;
        Vector v(dimension());
        for (size_t i = 1; i < it->size(); ++i) {
            auto [power, c] = (*it)[i];
            if ((power + shift) & packed_exponents::guard)
                throw ExponentOverflow{};
            const auto &tail = coordinates(power + shift);
            Scalar factor = k.negative(c);
            for (size_t j = 0; j < dimension(); ++j)
                if (tail[j])
                    v[j] = k.add(v[j], k.mul(factor, tail[j]));
        }
        return normal.emplace(m, std::move(v)).first->second;
    }

    Vector multiply(const Vector &col, Word variable) {
        Vector v(dimension());
        for (size_t j = 0; j < dimension(); ++j) {
            if (!col[j])
                continue;
            Word border = standard[j] + variable;
            if (border & packed_exponents::guard)
                throw ExponentOverflow{};
            const auto &w = coordinates(border);
            for (size_t i = 0; i < dimension(); ++i)
                if (w[i])
                    v[i] = k.add(v[i], k.mul(col[j], w[i]));
        }
        return v;
    }
};

// RREF of quotient vectors as columns. A dependent column is the displayed
// combination of earlier pivot columns. Those pivots form the lex staircase.
void relations(const SmallFiniteField &k, const std::vector<Column> &known,
               const std::vector<Column> &candidates, std::vector<Column> &fresh, std::vector<LexRow> &lex) {
    const size_t dimension = known.front().second.size(), n = known.size() + candidates.size();
    auto column = [&](size_t j) -> const Column & {
        return j < known.size() ? known[j] : candidates[j - known.size()];
    };
    // Pivot columns in disjoint coordinate subspaces are independent. Split
    // the bipartite support graph before dense RREF (including zero columns).
    std::vector<size_t> parent(dimension + n);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](size_t i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (size_t j = 0; j < n; ++j)
        for (size_t r = 0; r < dimension; ++r)
            if (column(j).second[r])
                parent[root(dimension + j)] = root(r);

    struct Block { std::vector<size_t> rows, cols; };
    std::vector<Block> blocks(dimension + n);
    for (size_t r = 0; r < dimension; ++r)
        blocks[root(r)].rows.push_back(r);
    for (size_t j = 0; j < n; ++j)
        blocks[root(dimension + j)].cols.push_back(j);
    std::vector<LexRow> dependencies(candidates.size());
    for (const auto &block : blocks) {
        if (block.cols.empty() || block.cols.back() < known.size())
            continue;
        if (block.rows.empty()) {
            size_t j = block.cols.front();
            dependencies[j - known.size()] = {{column(j).first, 1}};
            continue;
        }
        bool prime_entries = true;
        for (size_t j : block.cols)
            for (size_t r : block.rows)
                if (column(j).second[r] >= k.characteristic)
                    prime_entries = false;
        SmallFieldMatrix matrix(k, block.rows.size(), block.cols.size(), prime_entries);
        for (size_t i = 0; i < block.rows.size(); ++i)
            for (size_t b = 0; b < block.cols.size(); ++b)
                if (Scalar c = column(block.cols[b]).second[block.rows[i]])
                    matrix.set(i, b, c);
        size_t rank = matrix.rref();
        std::vector<LexPower> pivots;
        for (size_t b = 0; b < block.cols.size(); ++b) {
            size_t j = block.cols[b];
            if (j < known.size() || (pivots.size() < rank && matrix.get(pivots.size(), b))) {
                pivots.push_back(column(j).first);
            } else {
                LexRow &row = dependencies[j - known.size()];
                row.emplace_back(column(j).first, 1);
                for (size_t i = pivots.size(); i-- > 0;)
                    if (Scalar c = matrix.get(i, b))
                        row.emplace_back(pivots[i], k.negative(c));
            }
        }
    }
    for (size_t j = 0; j < candidates.size(); ++j) {
        if (dependencies[j].empty()) {
            fresh.push_back(candidates[j]);
        } else if (!covered(candidates[j].first, lex)) {
            lex.push_back(std::move(dependencies[j]));
        }
    }
}
}

std::optional<Basis> change_to_lex(const SmallFiniteField &k, size_t width,
                                   const std::vector<Row> &graded) {
    std::vector<Word> variables;
    for (size_t v = 0; v < width; ++v)
        variables.push_back(Word(1) << (8 * v)); // least lex variable first
    Quotient quotient(k, graded);
    if (!quotient.build(variables))
        return std::nullopt;
    std::vector<Column> known{{LexPower{}, quotient.coordinates(0)}};
    std::vector<LexRow> lex;
    for (size_t v = width; v-- > 0;) {
        Word x = variables[width - 1 - v];
        const bool univariate = v == width - 1;
        size_t window = 1;
        auto layer = known;
        while (!layer.empty()) {
            check_deadline();
            std::vector<Column> candidates;
            for (const auto &[power, coords] : layer) {
                LexPower m = power;
                ++m[v];
                if (!covered(m, lex))
                    candidates.emplace_back(m, quotient.multiply(coords, x));
            }
            if (candidates.empty())
                break;
            // Powers of the last variable are consecutive in lex order. Test
            // several at once. After the first dependence their span is stable
            // under multiplication by x, so every later power is dependent.
            if (univariate) {
                size_t limit = std::min(window, quotient.dimension() + 1 - known.size());
                while (candidates.size() < limit) {
                    const auto &[power, coords] = candidates.back();
                    LexPower m = power;
                    ++m[v];
                    candidates.emplace_back(m, quotient.multiply(coords, x));
                }
                window = std::min<size_t>(32, 2 * window);
            }
            layer.clear();
            relations(k, known, candidates, layer, lex);
            known.insert(known.end(), layer.begin(), layer.end());
            if (univariate) {
                if (layer.size() < candidates.size())
                    break;
                layer.erase(layer.begin(), std::prev(layer.end()));
            }
        }
    }
    if (known.size() != quotient.dimension())
        throw std::logic_error("Lex and graded quotient dimensions differ");
    Basis out;
    for (const auto &r : lex) {
        Poly poly;
        for (const auto &[m, c] : r)
            poly.emplace_hint(poly.begin(), Powers(m.begin(), m.begin() + width), c);
        out.push_back(std::move(poly));
    }
    std::sort(out.begin(), out.end());
    return out;
}
}
