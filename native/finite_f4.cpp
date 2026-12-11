#include "finite_f4.hpp"
#include "small_field_matrix.hpp"
#include "groebner.hpp"
#include <numeric>
#include <unordered_map>

namespace atlas::prime::finite_f4 {
thread_local Stats stats;
namespace {
struct Column {
    Word power;
    size_t reducer, first, end;
};
struct Entry { size_t column; Scalar scalar; };

// Each reducible monomial gets one shifted monic pivot. Following its tail
// closes the shared column set under reduction, even for inhomogeneous lex.
class Symbolic {
    std::unordered_map<Word, size_t> ids;
    size_t intern(Word power) {
        auto [it, fresh] = ids.try_emplace(power, columns.size());
        if (fresh)
            columns.push_back({power, 0, 0, 0});
        return it->second;
    }
public:
    std::vector<Column> columns;
    std::vector<Entry> tails;
    std::vector<size_t> order;
    size_t index(Word power) const { return ids.at(power); }
    bool build(const std::vector<Row> &basis, const std::vector<Row> &targets, Order monomials, bool shortest_pivot, bool probe) {
        constexpr size_t max_columns = 16384, max_entries = 262144;
        for (const auto &row : targets) {
            for (const auto &[power, c] : row)
                intern(power);
            if (columns.size() > max_columns)
                return false;
        }
        for (size_t j = 0; j < columns.size(); ++j) {
            if (probe && columns.size() > 512)
                throw WorkLimit{};
            if (columns.size() > max_columns)
                return false;
            Word m = columns[j].power;
            if (j % 256 == 0)
                check_deadline();
            size_t i = find_reducer(basis, m, shortest_pivot);
            size_t first = tails.size();
            if (i < basis.size()) {
                const auto &pivot = basis[i];
                if (tails.size() + pivot.size() - 1 > max_entries)
                    return false;
                Word shift = m - pivot.front().first;
                for (size_t t = 1; t < pivot.size(); ++t) {
                    Word power = pivot[t].first + shift;
                    if (power & packed_exponents::guard)
                        return false;
                    tails.push_back({intern(power), pivot[t].second});
                }
            }
            columns[j] = {m, i, first, tails.size()};
        }
        order.resize(columns.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
            return monomials.less(columns[j].power, columns[i].power);
        });
        return true;
    }
};
// Each bit is one target row. In GF(4), a^2 = a + 1 in the power basis,
// so multiplying a column by a or a+1 costs one XOR of the two bit planes.
void binary_columns(const Symbolic &matrix, size_t reducers, const std::vector<Row> &targets,
                    std::vector<Scalar> &residues) {
    struct Planes { std::uint32_t lo = 0, hi = 0; };
    size_t n = targets.size();
    std::vector<Planes> columns(matrix.columns.size());
    for (size_t i = 0; i < n; ++i)
        for (auto [m, c] : targets[i]) {
            auto &dst = columns[matrix.index(m)];
            dst.lo |= std::uint32_t(c & 1) << i;
            dst.hi |= std::uint32_t(c >> 1) << i;
        }
    for (size_t j : matrix.order) {
        auto [lo, hi] = columns[j];
        const auto &col = matrix.columns[j];
        if (col.reducer == reducers) {
            for (auto live = lo | hi; live; live &= live - 1) {
                unsigned i = __builtin_ctz(live);
                residues[j * n + i] = ((lo >> i) & 1) | (((hi >> i) & 1) << 1);
            }
        } else if (lo | hi) {
            const Planes multiples[] = {{}, {lo, hi}, {hi, lo ^ hi}, {lo ^ hi, lo}};
            for (size_t t = col.first; t < col.end; ++t) {
                auto [dst, c] = matrix.tails[t];
                columns[dst].lo ^= multiples[c].lo;
                columns[dst].hi ^= multiples[c].hi;
            }
        }
    }
}

void scalar_columns(const SmallFiniteField &k, const Symbolic &matrix, const std::vector<Row> &targets,
                    std::vector<Scalar> &data) {
    size_t n = targets.size();
    for (size_t i = 0; i < n; ++i)
        for (auto [m, c] : targets[i])
            data[matrix.index(m) * n + i] = c;
    for (size_t j : matrix.order) {
        const auto &col = matrix.columns[j];
        const Scalar *v = data.data() + j * n;
        for (size_t t = col.first; t < col.end; ++t) {
            auto [dst, c] = matrix.tails[t];
            Scalar factor = k.negative(c);
            for (size_t i = 0; i < n; ++i)
                data[dst * n + i] = k.add(data[dst * n + i], k.mul(factor, v[i]));
        }
    }
}

}

std::optional<std::vector<Row>> reduce(const SmallFiniteField &k, const std::vector<Row> &basis,
                                       const std::vector<Row> &targets, Order monomials, bool shortest_pivot, bool probe) {
    Symbolic matrix;
    if (!matrix.build(basis, targets, monomials, shortest_pivot, probe))
        return std::nullopt;
    ++stats.batches;
    stats.pairs += targets.size();
    stats.columns += matrix.columns.size();
    size_t n = targets.size();
    std::vector<Scalar> data(matrix.columns.size() * n);
    if (k.characteristic == 2 && k.degree <= 2 && n <= 32)
        binary_columns(matrix, basis.size(), targets, data);
    else
        scalar_columns(k, matrix, targets, data);
    std::vector<size_t> free;
    std::vector<bool> live(n);
    for (size_t j : matrix.order) {
        if (matrix.columns[j].reducer != basis.size())
            continue;
        const Scalar *v = data.data() + j * n;
        if (std::any_of(v, v + n, [](Scalar c) { return c != 0; })) {
            free.push_back(j);
            for (size_t i = 0; i < n; ++i)
                live[i] = live[i] || v[i];
        }
    }
    std::vector<size_t> rows;
    for (size_t i = 0; i < n; ++i)
        if (live[i])
            rows.push_back(i);
    std::vector<Row> out;
    if (rows.empty())
        return out;
    if (rows.size() == 1) {
        out.emplace_back();
        for (size_t j : free)
            if (Scalar c = data[j * n + rows[0]])
                out.back().emplace_back(matrix.columns[j].power, c);
        return out;
    }
    if (rows.size() * free.size() * k.degree * k.degree > 2 * 1024 * 1024)
        return std::nullopt;
    SmallFieldMatrix residual(k, rows.size(), free.size());
    for (size_t i = 0; i < rows.size(); ++i)
        for (size_t j = 0; j < free.size(); ++j)
            if (auto c = data[free[j] * n + rows[i]])
                residual.set(i, j, c);
    ++stats.residual_matrices;
    out.resize(residual.rref());
    for (size_t i = 0; i < out.size(); ++i)
        for (size_t j = 0; j < free.size(); ++j)
            if (auto c = residual.get(i, j))
                out[i].emplace_back(matrix.columns[free[j]].power, c);
    return out;
}
}
