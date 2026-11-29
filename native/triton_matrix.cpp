// Triton IR for dense linear algebra modulo word-size primes.
//
// These kernels form layer L2 of native/DEVICE.md; device_matrix.cpp runs
// them and keeps the host algorithms they mirror. Every matrix of a batch
// has its own prime, read from an i64 array. Narrow kernels store canonical
// residues in 32 bits for p < 2^31; wide kernels store 64-bit residues for
// odd p < 2^62 and compute in Montgomery form (ttir::Field). One compiled
// kernel serves every prime of its width.
#include "triton_builder.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace atlas {
namespace {

using ttir::Builder;
using ttir::Field;
using ttir::Value;

bool power_of_two(int value, int limit) { return value >= 1 && value <= limit && !(value & (value - 1)); }

void check_tile(int row_block, int col_block, int limit, const char* what) {
    if (!power_of_two(row_block, limit) || !power_of_two(col_block, limit) || row_block * col_block > 8192)
        throw std::invalid_argument(what);
}

// One program reduces one matrix of the batch to reduced row echelon form,
// in place, with the conventions of FLINT's nmod_mat_rref: pivot entries
// are one and every other entry of a pivot column is zero. In each column
// the pivot is the first remaining row with a nonzero entry.
//
// Pivots are searched in the first `pivot_cols` columns only, so an
// augmented matrix [A | B] is reduced by the row operations that put A in
// echelon form. For each pivot the program records its column and the
// original index of the row that supplied it; rowids lists the original
// row of every output row. The determinant of the leading square block is
// the signed product of the pivots before normalization, zero when the
// rank is short.
std::string echelon(int row_block, int col_block, bool wide) {
    check_tile(row_block, col_block, 256, "Unsupported modular echelon tile.");
    const auto storage = ttir::pointer(wide ? "i64" : "i32");
    Builder k;
    auto matrix = k.argument("matrix", storage);
    auto primes = k.argument("primes", ttir::pointer("i64"));
    auto ranks = k.argument("ranks", ttir::pointer("i32"));
    auto pivots = k.argument("pivots", ttir::pointer("i32"));
    auto rowids = k.argument("rowids", ttir::pointer("i32"));
    auto dets = k.argument("dets", ttir::pointer("i64"));
    auto rows = k.argument("rows", "i32");
    auto cols = k.argument("cols", "i32");
    auto pivot_cols = k.argument("pivot_cols", "i32");

    const auto zero = k.constant(0), one = k.constant(1);
    const auto R = k.constant(row_block), C = k.constant(col_block);
    const auto item = k.program_id(0);
    Field field(k, k.load(k.offset(primes, item)), wide);
    const auto size = k.mul(k.wide(rows), k.wide(cols));
    const auto base = k.offset(matrix, k.mul(k.wide(item), size));
    const auto ids = k.offset(rowids, k.mul(k.wide(item), k.wide(rows)));
    const auto lane_rows = k.range(row_block), lane_cols = k.range(col_block);
    auto at = [&](const Value& row, const Value& col) { return k.offset(base, k.add(k.mul(row, cols), col)); };

    // Apply f to every entry, tile by tile (conversions of the wide form).
    auto each_entry = [&](auto f) {
        k.loop(zero, rows, R, {}, [&](const Value& r0, const std::vector<Value>&) {
            auto r = k.add(lane_rows, r0);
            auto row_offsets = k.rows(k.mul(r, cols), col_block);
            auto row_mask = k.rows(k.compare("slt", r, rows), col_block);
            k.loop(zero, cols, C, {}, [&](const Value& c0, const std::vector<Value>&) {
                auto c = k.add(lane_cols, c0);
                auto mask = k.logical_and(row_mask, k.cols(k.compare("slt", c, cols), row_block));
                auto address = k.offset(base, k.add(row_offsets, k.cols(c, row_block)));
                k.store(address, field.store(f(field.widen(k.load(address, mask)))), mask);
                return std::vector<Value>{};
            });
            return std::vector<Value>{};
        });
        k.barrier();
    };

    // Row identities start as the original row order.
    k.loop(zero, rows, R, {}, [&](const Value& r0, const std::vector<Value>&) {
        auto r = k.add(lane_rows, r0);
        k.store(k.offset(ids, r), r, k.compare("slt", r, rows));
        return std::vector<Value>{};
    });
    if (wide) each_entry([&](const Value& x) { return field.enter(x); });
    k.barrier();

    auto state = k.loop(zero, pivot_cols, one, {zero, field.one()}, [&](const Value& col, const std::vector<Value>& s) {
        const auto& rank = s[0];
        const auto& det = s[1];
        // The first row at or below `rank` with a nonzero entry in this column.
        auto best = k.loop(zero, rows, R, {rows}, [&](const Value& r0, const std::vector<Value>& found) {
            auto r = k.add(lane_rows, r0);
            auto live = k.logical_and(k.compare("sge", r, rank), k.compare("slt", r, rows));
            auto v = field.widen(k.load(at(r, col), live));
            auto candidate = k.reduce(k.select(k.compare("ne", v, k.dense(0, "i64", {row_block})), r, rows), "minsi");
            return std::vector<Value>{k.min(found[0], candidate)};
        })[0];
        return k.branch(k.compare("slt", best, rows), {rank, det}, [&]() {
            auto pivot = field.widen(k.load(at(best, col)));
            auto swapped = k.compare("ne", best, rank);
            auto product = field.multiply(det, pivot);
            auto signed_det = k.select(swapped, field.negate(product), product);
            auto inverse = field.invert(pivot);
            k.barrier();
            // Exchange the rows and scale the new pivot row. Columns left of
            // `col` vanish in both rows. Threads may hold replicated
            // elements, so every tile is read completely before any write.
            k.loop(col, cols, C, {}, [&](const Value& c0, const std::vector<Value>&) {
                auto c = k.add(lane_cols, c0);
                auto live = k.compare("slt", c, cols);
                auto top = k.load(at(rank, c), live);
                auto chosen = field.widen(k.load(at(best, c), live));
                k.barrier();
                k.store(at(best, c), top, k.logical_and(live, k.splat(swapped, {col_block})));
                k.store(at(rank, c), field.store(field.multiply(chosen, inverse)), live);
                k.barrier();
                return std::vector<Value>{};
            });
            k.branch(swapped, {}, [&]() {
                auto a = k.load(k.offset(ids, rank));
                auto c = k.load(k.offset(ids, best));
                k.barrier();
                k.store(k.offset(ids, rank), c);
                k.store(k.offset(ids, best), a);
                return std::vector<Value>{};
            });
            k.barrier();
            // Clear the column in every other row: row_r -= A[r, col] * pivot_row.
            k.loop(zero, rows, R, {}, [&](const Value& r0, const std::vector<Value>&) {
                auto r = k.add(lane_rows, r0);
                auto live_rows = k.logical_and(k.compare("slt", r, rows), k.compare("ne", r, rank));
                auto factor = field.widen(k.load(at(r, col), live_rows));
                auto factors = k.rows(factor, col_block);
                auto row_mask = k.rows(live_rows, col_block);
                auto row_offsets = k.rows(k.mul(r, cols), col_block);
                // Another warp clears A[r, col] in its first column tile.
                k.barrier();
                k.loop(col, cols, C, {}, [&](const Value& c0, const std::vector<Value>&) {
                    auto c = k.add(lane_cols, c0);
                    auto live_cols = k.compare("slt", c, cols);
                    auto pivot_row = field.widen(k.load(at(rank, c), live_cols));
                    auto mask = k.logical_and(row_mask, k.cols(live_cols, row_block));
                    auto address = k.offset(base, k.add(row_offsets, k.cols(c, row_block)));
                    auto entry = field.widen(k.load(address, mask));
                    auto update = field.subtract(entry, field.multiply(factors, k.cols(pivot_row, row_block)));
                    k.store(address, field.store(update), mask);
                    return std::vector<Value>{};
                });
                return std::vector<Value>{};
            });
            k.barrier();
            k.store(k.offset(pivots, k.add(k.mul(item, pivot_cols), rank)), col);
            return std::vector<Value>{k.add(rank, one), signed_det};
        }, [&]() { return std::vector<Value>{rank, det}; });
    });
    if (wide) each_entry([&](const Value& x) { return field.leave(x); });
    k.store(k.offset(ranks, item), state[0]);
    auto full = k.compare("eq", state[0], k.min(rows, pivot_cols));
    auto square = k.compare("eq", rows, pivot_cols);
    k.store(k.offset(dets, item), k.select(k.logical_and(full, square), field.leave(state[1]), k.constant(0, "i64")));
    return k.module("modmat_echelon");
}

// C = A B, C + A B or C - A B (mode 0, 1, 2) modulo the prime of each batch
// item. Programs form a grid of (row tiles, column tiles, batch items).
// Leading dimensions and batch strides select submatrices, so the blocked
// echelon form updates its matrix in place. Narrow sums add reduced
// products below 2^31 in 64-bit lanes (k < 2^32); wide sums add Montgomery
// products x y R^{-1} modulo p and multiply by R^2 once at the end. A zero
// batch stride shares one factor across the batch.
std::string product(int row_block, int col_block, bool wide) {
    check_tile(row_block, col_block, 128, "Unsupported modular product tile.");
    Builder b;
    const auto storage = ttir::pointer(wide ? "i64" : "i32");
    auto left = b.argument("left", storage);
    auto right = b.argument("right", storage);
    auto out = b.argument("out", storage);
    auto primes = b.argument("primes", ttir::pointer("i64"));
    auto m = b.argument("m", "i32");
    auto n = b.argument("n", "i32");
    auto k = b.argument("k", "i32");
    auto lda = b.argument("lda", "i32");
    auto ldb = b.argument("ldb", "i32");
    auto ldc = b.argument("ldc", "i32");
    auto left_batch = b.argument("left_batch", "i64");
    auto right_batch = b.argument("right_batch", "i64");
    auto out_batch = b.argument("out_batch", "i64");
    auto mode = b.argument("mode", "i32");

    const auto zero = b.constant(0), one = b.constant(1);
    const auto item = b.program_id(2);
    Field field(b, b.load(b.offset(primes, item)), wide);
    const auto i = b.add(b.range(row_block), b.mul(b.program_id(0), b.constant(row_block)));
    const auto j = b.add(b.range(col_block), b.mul(b.program_id(1), b.constant(col_block)));
    const auto live_i = b.compare("slt", i, m), live_j = b.compare("slt", j, n);
    const auto a = b.offset(left, b.mul(b.wide(item), left_batch));
    const auto r = b.offset(right, b.mul(b.wide(item), right_batch));
    const auto o = b.offset(out, b.mul(b.wide(item), out_batch));
    const auto row_k = b.mul(i, lda);
    auto sum = b.loop(zero, k, one, {b.dense(0, "i64", {row_block, col_block})},
                      [&](const Value& t, const std::vector<Value>& acc) {
        auto x = field.widen(b.load(b.offset(a, b.add(row_k, t)), live_i));
        auto y = field.widen(b.load(b.offset(r, b.add(b.mul(t, ldb), j)), live_j));
        auto term = field.multiply(b.rows(x, col_block), b.cols(y, row_block));
        return std::vector<Value>{wide ? field.add(acc[0], term) : b.add(acc[0], term)};
    })[0];
    auto value = wide ? field.multiply(sum, field.r2) : field.reduce(sum);
    auto mask = b.logical_and(b.rows(live_i, col_block), b.cols(live_j, row_block));
    auto address = b.offset(o, b.add(b.rows(b.mul(i, ldc), col_block), b.cols(j, row_block)));
    auto accumulate = b.splat(b.compare("ne", mode, zero), {row_block, col_block});
    auto previous = field.widen(b.load(address, b.logical_and(mask, accumulate)));
    auto added = field.add(previous, value), subtracted = field.subtract(previous, value);
    auto result = b.select(b.compare("eq", mode, b.constant(2)), subtracted, added);
    b.store(address, field.store(result), mask);
    return b.module("modmat_product");
}

// out[i, j] = src[rowmap[i], colmap[j]], or zero where either index is
// negative. Then out[i, delta[i]] += sign (a residue of +1 or -1) where
// delta[i] >= 0. This builds the panels, the augmented block [M | I] and the
// update factor A[:, pc] - I_S of the blocked echelon form.
std::string gather(int row_block, int col_block, bool wide) {
    check_tile(row_block, col_block, 128, "Unsupported modular gather tile.");
    Builder b;
    const auto storage = ttir::pointer(wide ? "i64" : "i32");
    auto src = b.argument("src", storage);
    auto out = b.argument("out", storage);
    auto rowmap = b.argument("rowmap", ttir::pointer("i32"));
    auto colmap = b.argument("colmap", ttir::pointer("i32"));
    auto delta = b.argument("delta", ttir::pointer("i32"));
    auto primes = b.argument("primes", ttir::pointer("i64"));
    auto m = b.argument("m", "i32");
    auto n = b.argument("n", "i32");
    auto ld_src = b.argument("ld_src", "i32");
    auto ld_out = b.argument("ld_out", "i32");
    auto sign = b.argument("sign", "i32");

    const auto zero = b.constant(0);
    const auto p = b.load(primes);
    const auto i = b.add(b.range(row_block), b.mul(b.program_id(0), b.constant(row_block)));
    const auto j = b.add(b.range(col_block), b.mul(b.program_id(1), b.constant(col_block)));
    const auto live_i = b.compare("slt", i, m), live_j = b.compare("slt", j, n);
    const auto source_rows = b.load(b.offset(rowmap, i), live_i, -1);
    const auto source_cols = b.load(b.offset(colmap, j), live_j, -1);
    const auto marks = b.load(b.offset(delta, i), live_i, -1);
    const auto mask = b.logical_and(b.rows(live_i, col_block), b.cols(live_j, row_block));
    const auto present = b.logical_and(b.rows(b.compare("sge", source_rows, zero), col_block),
                                       b.cols(b.compare("sge", source_cols, zero), row_block));
    // Offsets in 64 bits: a source row times its stride can exceed 2^31.
    const auto index = b.add(b.rows(b.mul(b.wide(source_rows), b.wide(ld_src)), col_block),
                             b.cols(b.wide(source_cols), row_block));
    auto value = b.load(b.offset(src, index), b.logical_and(mask, present));
    const auto marked = b.compare("eq", b.rows(marks, col_block), b.cols(j, row_block));
    // +1 or -1 as a canonical residue.
    const auto unit = b.select(b.compare("sgt", sign, zero), b.constant(1, "i64"), b.sub(p, b.constant(1, "i64")));
    auto shifted = b.add(b.wide(value), unit);
    shifted = b.select(b.compare("sge", shifted, p), b.sub(shifted, p), shifted);
    value = b.select(marked, wide ? shifted : b.narrow(shifted), value);
    const auto target = b.add(b.rows(b.mul(b.wide(i), b.wide(ld_out)), col_block), b.cols(b.wide(j), row_block));
    b.store(b.offset(out, target), value, mask);
    return b.module("modmat_gather");
}

}  // namespace

// Parameters: row block, column block, and 1 for the wide form.
std::string triton_matrix_ir(const std::string& name, const std::vector<int>& parameters) {
    if (parameters.size() == 3 && (parameters[2] == 0 || parameters[2] == 1)) {
        const bool wide = parameters[2] == 1;
        if (name == "modmat_echelon") return echelon(parameters[0], parameters[1], wide);
        if (name == "modmat_product") return product(parameters[0], parameters[1], wide);
        if (name == "modmat_gather") return gather(parameters[0], parameters[1], wide);
    }
    throw std::invalid_argument("Unknown modular matrix kernel.");
}

}  // namespace atlas
