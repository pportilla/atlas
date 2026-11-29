// Layer L2 of native/DEVICE.md: dense linear algebra over prime fields.
//
// Device kernels (triton_matrix.cpp):
//   modmat_echelon  one program per matrix of a batch: Gauss-Jordan with
//                   the first nonzero row of each column as its pivot;
//   modmat_product  tiled C = A B, C + A B or C - A B;
//   modmat_gather   row and column selection with a signed unit correction.
// A single large matrix uses a blocked echelon form. For a panel of K
// columns, the program above finds pivot columns pc and pivot rows S among
// the rows not used yet. With M = A[S, pc] and P = M^{-1} A[S, :], the
// single product A <- A - (A[:, pc] - I_S) P clears the panel's pivot
// columns in every other row and replaces the rows S by P. Rows remain in
// place on the device, and the host orders them at the end.
#include "device_matrix.hpp"

#include "device_runtime.hpp"
#include "rational_sparse_json.hpp"

#include <flint/nmod.h>
#include <flint/nmod_vec.h>
#include <flint/ulong_extras.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <numeric>
#include <sstream>
#include <tuple>

namespace atlas::modular {
namespace {

using Clock = std::chrono::steady_clock;

// Narrow kernels hold residues in 32-bit lanes for p < 2^31; wide kernels
// use 64-bit lanes in Montgomery form for odd p < 2^62. Fermat inversion
// needs a prime.
bool device_prime(ulong p) {
    return p >= 2 && p < (ulong(1) << 62) && (p < (ulong(1) << 31) || (p & 1)) && n_is_prime(p);
}

bool narrow_prime(ulong p) { return p < (ulong(1) << 31); }

// The residue width of a group: 4 or 8 bytes, or 0 when the device cannot
// hold all of its primes in one kernel form.
int residue_bytes(const std::vector<ulong>& primes) {
    bool narrow = true;
    for (ulong p : primes) {
        if (!device_prime(p)) return 0;
        narrow = narrow && narrow_prime(p);
    }
    return narrow ? 4 : 8;
}

int64_t elapsed_ns(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

int block(slong extent, int largest, int smallest = 16) {
    int size = smallest;
    while (size < extent && size < largest) size *= 2;
    return size;
}

std::array<int64_t, 3> grid(int64_t x, int64_t y = 1, int64_t z = 1) { return {x, y, z}; }

int64_t tiles(int64_t extent, int64_t size) { return (extent + size - 1) / size; }

// Residues in device order: row-major words of `bytes` bytes.
class Packed {
    int bytes_;
    std::vector<uint32_t> narrow_;
    std::vector<uint64_t> wide_;
public:
    Packed(int bytes, size_t count) : bytes_(bytes) {
        if (bytes == 4) narrow_.resize(count);
        else wide_.resize(count);
    }
    void* data() { return bytes_ == 4 ? static_cast<void*>(narrow_.data()) : static_cast<void*>(wide_.data()); }
    int64_t size() const { return static_cast<int64_t>(bytes_ == 4 ? narrow_.size() * 4 : wide_.size() * 8); }
    void pack(const nmod_mat_t matrix, int64_t at) {
        const slong rows = nmod_mat_nrows(matrix), cols = nmod_mat_ncols(matrix);
        for (slong i = 0; i < rows; ++i) {
            const ulong* row = nmod_mat_entry_ptr(matrix, i, 0);
            if (bytes_ == 4) for (slong j = 0; j < cols; ++j) narrow_[at + i * cols + j] = static_cast<uint32_t>(row[j]);
            else std::copy(row, row + cols, wide_.begin() + at + i * cols);
        }
    }
    ulong get(int64_t at) const { return bytes_ == 4 ? narrow_[at] : wide_[at]; }
    void unpack(nmod_mat_t matrix, int64_t at) const {
        const slong rows = nmod_mat_nrows(matrix), cols = nmod_mat_ncols(matrix);
        for (slong i = 0; i < rows; ++i) {
            ulong* row = nmod_mat_entry_ptr(matrix, i, 0);
            if (bytes_ == 4) for (slong j = 0; j < cols; ++j) row[j] = narrow_[at + i * cols + j];
            else std::copy(wide_.begin() + at + i * cols, wide_.begin() + at + (i + 1) * cols, row);
        }
    }
};

int permutation_sign(const std::vector<slong>& image) {
    std::vector<char> seen(image.size(), 0);
    int sign = 1;
    for (size_t start = 0; start < image.size(); ++start) {
        if (seen[start]) continue;
        size_t length = 0;
        for (size_t at = start; !seen[at]; at = static_cast<size_t>(image[at])) {
            seen[at] = 1;
            ++length;
        }
        if (length % 2 == 0) sign = -sign;
    }
    return sign;
}

std::string details(std::initializer_list<std::pair<const char*, int64_t>> fields, const char* algorithm) {
    std::ostringstream text;
    text << "{\"algorithm\":\"" << algorithm << "\"";
    for (const auto& [key, value] : fields) text << ",\"" << key << "\":" << value;
    text << "}";
    return text.str();
}

// ---------------------------------------------------------------- host

// FLINT's LU gives the rank, independent rows and the determinant, and its
// reduced row echelon form is the unique one, as on the device.
Echelon host_flint(nmod_mat_t matrix) {
    Echelon result;
    const slong rows = nmod_mat_nrows(matrix), cols = nmod_mat_ncols(matrix);
    nmod_mat_t lu;
    nmod_mat_init_set(lu, matrix);
    std::vector<slong> permutation(static_cast<size_t>(rows));
    const slong rank = rows && cols ? nmod_mat_lu(permutation.data(), lu, 0) : 0;
    if (rows == cols) {
        if (rank == rows) {
            ulong det = 1;
            for (slong i = 0; i < rows; ++i) det = nmod_mul(det, nmod_mat_entry(lu, i, i), matrix->mod);
            result.det = permutation_sign(permutation) < 0 ? nmod_neg(det, matrix->mod) : det;
        }
        if (!rows) result.det = 1 % matrix->mod.n;
    }
    nmod_mat_clear(lu);
    result.rank = nmod_mat_rref(matrix);
    result.rows = rows && cols ? permutation : std::vector<slong>(static_cast<size_t>(rows));
    if (!(rows && cols)) std::iota(result.rows.begin(), result.rows.end(), 0);
    for (slong i = 0, j = 0; i < result.rank; ++i) {
        while (!nmod_mat_entry(matrix, i, j)) ++j;
        result.pivots.push_back(j);
    }
    return result;
}

// ---------------------------------------------------------------- device

// Kernel form of a group: residue width in bytes, and the wide flag.
struct Form {
    int bytes;
    int32_t wide() const { return bytes == 8; }
};

device::Buffer prime_buffer(const std::vector<ulong>& primes) {
    std::vector<int64_t> values(primes.begin(), primes.end());
    device::Buffer buffer(8 * static_cast<int64_t>(values.size()));
    buffer.upload(values);
    return buffer;
}

void launch_echelon(Form form, const device::Buffer& matrix, const device::Buffer& primes, const device::Buffer& ranks,
                    const device::Buffer& pivots, const device::Buffer& rowids, const device::Buffer& dets,
                    int64_t count, slong rows, slong cols, slong pivot_cols, int warps = 4) {
    const int col_block = block(cols, 64);
    const int row_block = std::min(block(rows, 128), 8192 / col_block);
    using device::Argument;
    device::launch("modmat_echelon", {row_block, col_block, form.wide()}, grid(count),
                   {Argument::buffer(matrix), Argument::buffer(primes), Argument::buffer(ranks),
                    Argument::buffer(pivots), Argument::buffer(rowids), Argument::buffer(dets),
                    Argument::i32(rows), Argument::i32(cols), Argument::i32(pivot_cols)}, warps);
}

void launch_product(Form form, const device::Buffer& left, int64_t left_offset, const device::Buffer& right,
                    const device::Buffer& out, const device::Buffer& primes, int64_t count, slong m, slong n,
                    slong k, slong lda, slong ldb, slong ldc, int64_t left_batch, int64_t right_batch,
                    int64_t out_batch, int mode) {
    const int row_block = 32, col_block = 64;
    using device::Argument;
    device::launch("modmat_product", {row_block, col_block, form.wide()},
                   grid(tiles(m, row_block), tiles(n, col_block), count),
                   {Argument::buffer(left, left_offset * form.bytes), Argument::buffer(right), Argument::buffer(out),
                    Argument::buffer(primes), Argument::i32(m), Argument::i32(n), Argument::i32(k),
                    Argument::i32(lda), Argument::i32(ldb), Argument::i32(ldc), Argument::i64(left_batch),
                    Argument::i64(right_batch), Argument::i64(out_batch), Argument::i32(mode)});
}

struct Gather {
    Form form;
    device::Buffer rowmap, colmap, delta;
    std::vector<int32_t> rows, cols, marks;
    Gather(Form f, slong max_rows, slong max_cols)
        : form(f), rowmap(4 * std::max<slong>(max_rows, 1)), colmap(4 * std::max<slong>(max_cols, 1)),
          delta(4 * std::max<slong>(max_rows, 1)) {}

    void run(const device::Buffer& src, const device::Buffer& out, const device::Buffer& prime, slong ld_src,
             slong ld_out, int sign) {
        rowmap.upload(rows);
        colmap.upload(cols);
        delta.upload(marks);
        const slong m = static_cast<slong>(rows.size()), n = static_cast<slong>(cols.size());
        using device::Argument;
        device::launch("modmat_gather", {32, 64, form.wide()}, grid(tiles(m, 32), tiles(n, 64)),
                       {Argument::buffer(src), Argument::buffer(out), Argument::buffer(rowmap),
                        Argument::buffer(colmap), Argument::buffer(delta), Argument::buffer(prime),
                        Argument::i32(m), Argument::i32(n), Argument::i32(ld_src), Argument::i32(ld_out),
                        Argument::i32(sign)});
    }
};

// Matrices of one shape and form, one program each.
void device_batch(Form form, const std::vector<nmod_mat_struct*>& group, slong pivot_cols, std::vector<Echelon*>& out) {
    const auto start = Clock::now();
    const int64_t count = static_cast<int64_t>(group.size());
    const slong rows = nmod_mat_nrows(group[0]), cols = nmod_mat_ncols(group[0]);
    const int64_t size = static_cast<int64_t>(rows) * cols;
    Packed entries(form.bytes, static_cast<size_t>(count * size));
    std::vector<ulong> primes;
    for (int64_t i = 0; i < count; ++i) {
        entries.pack(group[i], i * size);
        primes.push_back(group[i]->mod.n);
    }
    const slong pivot_slots = std::max<slong>(pivot_cols, 1), row_slots = std::max<slong>(rows, 1);
    device::Buffer matrix(entries.size()), ranks(4 * count), pivots(4 * count * pivot_slots),
        rowids(4 * count * row_slots), determinants(8 * count);
    const auto prime = prime_buffer(primes);
    matrix.upload(entries.data(), entries.size());
    launch_echelon(form, matrix, prime, ranks, pivots, rowids, determinants, count, rows, cols, pivot_cols);
    std::vector<int32_t> rank(count), pivot(static_cast<size_t>(count * pivot_slots)),
        ids(static_cast<size_t>(count * row_slots));
    std::vector<uint64_t> det(count);
    matrix.download(entries.data(), entries.size());
    ranks.download(rank);
    pivots.download(pivot);
    rowids.download(ids);
    determinants.download(det);
    for (int64_t i = 0; i < count; ++i) {
        entries.unpack(group[i], i * size);
        auto& e = *out[i];
        e.rank = rank[i];
        e.pivots.assign(pivot.begin() + i * pivot_cols, pivot.begin() + i * pivot_cols + rank[i]);
        e.rows.assign(ids.begin() + i * rows, ids.begin() + (i + 1) * rows);
        e.det = rows == pivot_cols ? det[i] : 0;
    }
    device::stage("modular_echelon", details({{"matrices", count}, {"rows", rows}, {"columns", cols},
                                              {"pivot_columns", pivot_cols}, {"residue_bits", 8 * form.bytes},
                                              {"elapsed_ns", elapsed_ns(start)}}, "batched"));
}

// One large matrix by panels of K columns and in-place products.
void device_blocked(Form form, nmod_mat_t A, slong pivot_cols, Echelon& result) {
    const auto start = Clock::now();
    const slong rows = nmod_mat_nrows(A), cols = nmod_mat_ncols(A);
    const int64_t w = form.bytes;
    constexpr slong K = 64;
    Packed entries(form.bytes, static_cast<size_t>(rows * cols));
    entries.pack(A, 0);
    const auto prime = prime_buffer({A->mod.n});
    device::Buffer matrix(entries.size()), panel(w * rows * K), augmented(w * K * 2 * K), selected(w * K * cols),
        normalized(w * K * cols), factor(w * rows * K), ranks(4), pivots(4 * 2 * K),
        rowids(4 * std::max(rows, 2 * K)), determinants(8);
    matrix.upload(entries.data(), entries.size());
    Gather gather(form, rows, std::max(cols, 2 * K));
    std::vector<char> used(static_cast<size_t>(rows), 0);
    std::vector<slong> order, columns;
    ulong det = 1;
    int64_t panels = 0;
    for (slong c0 = 0; c0 < pivot_cols && static_cast<slong>(order.size()) < rows; c0 += K) {
        const slong width = std::min(K, pivot_cols - c0);
        ++panels;
        // Pivots of the panel among the rows not used yet.
        gather.rows.resize(rows);
        gather.marks.assign(rows, -1);
        for (slong r = 0; r < rows; ++r) gather.rows[r] = used[r] ? -1 : static_cast<int32_t>(r);
        gather.cols.resize(width);
        std::iota(gather.cols.begin(), gather.cols.end(), static_cast<int32_t>(c0));
        gather.run(matrix, panel, prime, cols, width, 1);
        launch_echelon(form, panel, prime, ranks, pivots, rowids, determinants, 1, rows, width, width, 8);
        int32_t k = 0;
        ranks.download(&k, 4);
        if (!k) continue;
        std::vector<int32_t> pc(k), S(k);
        pivots.download(pc);
        rowids.download(S);
        for (auto& c : pc) c += static_cast<int32_t>(c0);
        // T = M^{-1} from the echelon form of [M | I], M = A[S, pc].
        gather.rows = S;
        gather.cols.assign(pc.begin(), pc.end());
        gather.cols.resize(2 * k, -1);
        gather.marks.resize(k);
        for (int32_t i = 0; i < k; ++i) gather.marks[i] = k + i;
        gather.run(matrix, augmented, prime, cols, 2 * k, 1);
        launch_echelon(form, augmented, prime, ranks, pivots, rowids, determinants, 1, k, 2 * k, k);
        int32_t full = 0;
        uint64_t minor = 0;
        ranks.download(&full, 4);
        determinants.download(&minor, 8);
        if (full != k) throw device::Unavailable("A blocked echelon panel lost its pivots.");
        // det(M) carries the sign of the block's own row exchanges; the rows
        // S are named in pivot order and their permutation is applied below.
        det = nmod_mul(det, minor, A->mod);
        // P = T A[S, :].
        gather.rows = S;
        gather.cols.resize(cols);
        std::iota(gather.cols.begin(), gather.cols.end(), 0);
        gather.marks.assign(k, -1);
        gather.run(matrix, selected, prime, cols, cols, 1);
        launch_product(form, augmented, k, selected, normalized, prime, 1, k, cols, k, 2 * k, cols, cols, 0, 0, 0, 0);
        // A <- A - (A[:, pc] - I_S) P.
        gather.rows.resize(rows);
        std::iota(gather.rows.begin(), gather.rows.end(), 0);
        gather.cols = pc;
        gather.marks.assign(rows, -1);
        for (int32_t i = 0; i < k; ++i) gather.marks[S[i]] = i;
        gather.run(matrix, factor, prime, cols, k, -1);
        launch_product(form, factor, 0, normalized, matrix, prime, 1, rows, cols, k, k, cols, cols, 0, 0, 0, 2);
        for (int32_t i = 0; i < k; ++i) {
            used[S[i]] = 1;
            order.push_back(S[i]);
            columns.push_back(pc[i]);
        }
    }
    matrix.download(entries.data(), entries.size());
    // Pivot rows first, in pivot order, then the other rows in their order.
    result.rank = static_cast<slong>(order.size());
    result.pivots = columns;
    result.rows = order;
    for (slong r = 0; r < rows; ++r)
        if (!used[r]) result.rows.push_back(r);
    for (slong i = 0; i < rows; ++i) {
        ulong* row = nmod_mat_entry_ptr(A, i, 0);
        for (slong j = 0; j < cols; ++j) row[j] = entries.get(result.rows[i] * cols + j);
    }
    result.det = 0;
    if (rows == pivot_cols && result.rank == rows)
        result.det = permutation_sign(result.rows) < 0 ? nmod_neg(det, A->mod) : det;
    device::stage("modular_echelon", details({{"matrices", 1}, {"rows", rows}, {"columns", cols},
                                              {"pivot_columns", pivot_cols}, {"panels", panels},
                                              {"residue_bits", 8 * form.bytes}, {"elapsed_ns", elapsed_ns(start)}},
                                             "blocked"));
}

double echelon_work(slong rows, slong cols, slong pivot_cols) {
    return static_cast<double>(rows) * cols * std::max<slong>(1, std::min(rows, pivot_cols));
}

// A lone matrix only pays for the blocked device form from about 384^3
// products on the profiled device; batches pay from about 2^20. One to
// three small matrices would each occupy a single device program, slower
// than the host at every size, so only parity runs send them.
constexpr double kBatchMinimum = 1 << 20, kBlockedMinimum = 5.0e7, kSmallGroupMinimum = 1.0e15;

bool device_shape(slong rows, slong cols) {
    return rows > 0 && cols > 0 && static_cast<int64_t>(rows) * cols < (int64_t(1) << 31);
}

bool device_echelon(const std::vector<nmod_mat_struct*>& group, slong pivot_cols, std::vector<Echelon*>& out) {
    if (!device::runtime() || group.empty()) return false;
    const slong rows = nmod_mat_nrows(group[0]), cols = nmod_mat_ncols(group[0]);
    if (!device_shape(rows, cols)) return false;
    std::vector<ulong> primes;
    for (auto* matrix : group) primes.push_back(matrix->mod.n);
    const Form form{residue_bytes(primes)};
    if (!form.bytes) return false;
    const double work = echelon_work(rows, cols, pivot_cols);
    try {
        if (group.size() < 4 && std::min(rows, pivot_cols) >= 128) {
            if (!device::worthwhile(work, kBlockedMinimum)) return false;
            // Each matrix is restored from its copy if a later one fails.
            std::vector<Echelon> results(group.size());
            std::vector<nmod_mat_struct> copies(group.size());
            for (size_t i = 0; i < group.size(); ++i) nmod_mat_init_set(&copies[i], group[i]);
            try {
                for (size_t i = 0; i < group.size(); ++i) device_blocked(form, &copies[i], pivot_cols, results[i]);
            } catch (...) {
                for (auto& copy : copies) nmod_mat_clear(&copy);
                throw;
            }
            for (size_t i = 0; i < group.size(); ++i) {
                nmod_mat_swap(group[i], &copies[i]);
                nmod_mat_clear(&copies[i]);
                *out[i] = std::move(results[i]);
            }
            return true;
        }
        const double minimum = group.size() < 4 ? kSmallGroupMinimum : kBatchMinimum;
        if (!device::worthwhile(work * static_cast<double>(group.size()), minimum)) return false;
        device_batch(form, group, pivot_cols, out);
        return true;
    } catch (const device::Unavailable&) {
        return false;
    }
}

bool device_product(const std::vector<nmod_mat_struct*>& products, const std::vector<const nmod_mat_struct*>& lefts,
                    const std::vector<const nmod_mat_struct*>& rights) {
    if (!device::runtime() || products.empty()) return false;
    const slong m = nmod_mat_nrows(lefts[0]), k = nmod_mat_ncols(lefts[0]), n = nmod_mat_ncols(rights[0]);
    if (!device_shape(m, std::max(k, n)) || !device_shape(k, n) || !k) return false;
    const bool shared = rights.size() == 1 && products.size() > 1;
    std::vector<ulong> primes;
    for (size_t i = 0; i < products.size(); ++i) {
        if (rights[shared ? 0 : i]->mod.n != lefts[i]->mod.n) return false;
        primes.push_back(lefts[i]->mod.n);
    }
    const Form form{residue_bytes(primes)};
    if (!form.bytes || (shared && primes.size() > 1 &&
                        std::any_of(primes.begin(), primes.end(), [&](ulong p) { return p != primes[0]; })))
        return false;
    const int64_t count = static_cast<int64_t>(products.size());
    if (!device::worthwhile(static_cast<double>(m) * n * k * count, kBatchMinimum)) return false;
    try {
        const auto start = Clock::now();
        Packed a(form.bytes, static_cast<size_t>(count * m * k)), b(form.bytes, static_cast<size_t>((shared ? 1 : count) * k * n)),
            c(form.bytes, static_cast<size_t>(count * m * n));
        for (int64_t i = 0; i < count; ++i) {
            a.pack(lefts[i], i * m * k);
            if (!shared || !i) b.pack(rights[i], i * k * n);
        }
        device::Buffer left(a.size()), right(b.size()), out(c.size());
        const auto prime = prime_buffer(primes);
        left.upload(a.data(), a.size());
        right.upload(b.data(), b.size());
        launch_product(form, left, 0, right, out, prime, count, m, n, k, k, n, n, m * k, shared ? 0 : k * n, m * n, 0);
        out.download(c.data(), c.size());
        for (int64_t i = 0; i < count; ++i) c.unpack(products[i], i * m * n);
        device::stage("modular_product", details({{"matrices", count}, {"rows", m}, {"columns", n}, {"inner", k},
                                                  {"residue_bits", 8 * form.bytes}, {"elapsed_ns", elapsed_ns(start)}},
                                                 "tiled"));
        return true;
    } catch (const device::Unavailable&) {
        return false;
    }
}

}  // namespace

Echelon echelon_host(nmod_mat_t A, slong pivot_cols) {
    const slong rows = nmod_mat_nrows(A), cols = nmod_mat_ncols(A);
    if (pivot_cols < 0 || pivot_cols > cols) pivot_cols = cols;
    Echelon result;
    result.rows.resize(static_cast<size_t>(rows));
    std::iota(result.rows.begin(), result.rows.end(), 0);
    ulong det = 1 % A->mod.n;
    for (slong col = 0; col < pivot_cols && result.rank < rows; ++col) {
        slong best = result.rank;
        while (best < rows && !nmod_mat_entry(A, best, col)) ++best;
        if (best == rows) continue;
        const slong top = result.rank;
        const ulong pivot = nmod_mat_entry(A, best, col);
        det = nmod_mul(det, pivot, A->mod);
        if (best != top) {
            det = nmod_neg(det, A->mod);
            nmod_mat_swap_rows(A, nullptr, best, top);
            std::swap(result.rows[best], result.rows[top]);
        }
        ulong* row = nmod_mat_entry_ptr(A, top, 0);
        _nmod_vec_scalar_mul_nmod(row + col, row + col, cols - col, n_invmod(pivot, A->mod.n), A->mod);
        for (slong r = 0; r < rows; ++r) {
            if (r == top) continue;
            ulong* other = nmod_mat_entry_ptr(A, r, 0);
            if (const ulong f = other[col])
                _nmod_vec_scalar_addmul_nmod(other + col, row + col, cols - col, nmod_neg(f, A->mod), A->mod);
        }
        result.pivots.push_back(col);
        ++result.rank;
    }
    result.det = rows == pivot_cols && result.rank == rows ? det : 0;
    if (!rows && !pivot_cols) result.det = 1 % A->mod.n;
    return result;
}

std::vector<Echelon> echelon_batch(const std::vector<nmod_mat_struct*>& matrices, slong pivot_cols) {
    std::vector<Echelon> results(matrices.size());
    std::map<std::tuple<slong, slong, slong>, std::vector<size_t>> shapes;
    for (size_t i = 0; i < matrices.size(); ++i) {
        const slong cols = nmod_mat_ncols(matrices[i]);
        const slong pivots = pivot_cols < 0 || pivot_cols > cols ? cols : pivot_cols;
        shapes[{nmod_mat_nrows(matrices[i]), cols, pivots}].push_back(i);
    }
    for (const auto& [shape, members] : shapes) {
        const slong cols = std::get<1>(shape), pivots = std::get<2>(shape);
        std::vector<nmod_mat_struct*> group;
        std::vector<Echelon*> out;
        for (size_t i : members) {
            group.push_back(matrices[i]);
            out.push_back(&results[i]);
        }
        if (device_echelon(group, pivots, out)) continue;
        for (size_t i : members)
            results[i] = pivots == cols ? host_flint(matrices[i]) : echelon_host(matrices[i], pivots);
    }
    return results;
}

Echelon echelon(nmod_mat_t matrix, slong pivot_cols) { return std::move(echelon_batch({matrix}, pivot_cols)[0]); }

bool offered(const nmod_mat_t matrix) {
    return device::runtime() && device_prime(matrix->mod.n) &&
           device::worthwhile(echelon_work(nmod_mat_nrows(matrix), nmod_mat_ncols(matrix), nmod_mat_ncols(matrix)),
                              kBatchMinimum);
}

slong rref(nmod_mat_t matrix) {
    if (offered(matrix)) {
        std::vector<Echelon> result(1);
        std::vector<Echelon*> out{&result[0]};
        if (device_echelon({matrix}, nmod_mat_ncols(matrix), out)) return result[0].rank;
    }
    return nmod_mat_rref(matrix);
}

slong rank(const nmod_mat_t matrix) {
    if (offered(matrix)) {
        nmod_mat_t copy;
        nmod_mat_init_set(copy, matrix);
        std::vector<Echelon> result(1);
        std::vector<Echelon*> out{&result[0]};
        const bool done = device_echelon({copy}, nmod_mat_ncols(copy), out);
        nmod_mat_clear(copy);
        if (done) return result[0].rank;
    }
    return nmod_mat_rank(matrix);
}

ulong det(const nmod_mat_t matrix) {
    if (nmod_mat_nrows(matrix) != nmod_mat_ncols(matrix)) throw std::invalid_argument("Determinants need square matrices.");
    if (offered(matrix)) {
        nmod_mat_t copy;
        nmod_mat_init_set(copy, matrix);
        std::vector<Echelon> result(1);
        std::vector<Echelon*> out{&result[0]};
        const bool done = device_echelon({copy}, nmod_mat_ncols(copy), out);
        nmod_mat_clear(copy);
        if (done) return result[0].det;
    }
    return nmod_mat_det(matrix);
}

slong nullspace(nmod_mat_t X, const nmod_mat_t A) {
    if (!offered(A)) return nmod_mat_nullspace(X, A);
    const slong cols = nmod_mat_ncols(A);
    nmod_mat_t reduced;
    nmod_mat_init_set(reduced, A);
    std::vector<Echelon> result(1);
    std::vector<Echelon*> out{&result[0]};
    if (!device_echelon({reduced}, cols, out)) {
        nmod_mat_clear(reduced);
        return nmod_mat_nullspace(X, A);
    }
    // FLINT's basis: one column per nonpivot column c, with 1 in row c and
    // -R[i, c] in the row of the i-th pivot column.
    const slong rank = result[0].rank, nullity = cols - rank;
    std::vector<char> pivot(static_cast<size_t>(cols), 0);
    for (slong c : result[0].pivots) pivot[c] = 1;
    nmod_mat_zero(X);
    for (slong c = 0, i = 0; c < cols; ++c) {
        if (pivot[c]) continue;
        for (slong j = 0; j < rank; ++j)
            nmod_mat_entry(X, result[0].pivots[j], i) = nmod_neg(nmod_mat_entry(reduced, j, c), A->mod);
        nmod_mat_entry(X, c, i) = 1;
        ++i;
    }
    nmod_mat_clear(reduced);
    return nullity;
}

void mul(nmod_mat_t product, const nmod_mat_t left, const nmod_mat_t right) {
    if (device::runtime() && nmod_mat_ncols(left) == nmod_mat_nrows(right)) {
        nmod_mat_t out;
        nmod_mat_init(out, nmod_mat_nrows(left), nmod_mat_ncols(right), left->mod.n);
        if (device_product({out}, {left}, {right})) {
            nmod_mat_swap(product, out);
            nmod_mat_clear(out);
            return;
        }
        nmod_mat_clear(out);
    }
    nmod_mat_mul(product, left, right);
}

std::vector<slong> ranks(const std::vector<const nmod_mat_struct*>& matrices) {
    if (!device::runtime()) {
        std::vector<slong> result;
        for (const auto* matrix : matrices) result.push_back(nmod_mat_rank(matrix));
        return result;
    }
    std::vector<nmod_mat_struct> copies(matrices.size());
    std::vector<nmod_mat_struct*> pointers;
    for (size_t i = 0; i < matrices.size(); ++i) {
        nmod_mat_init_set(&copies[i], matrices[i]);
        pointers.push_back(&copies[i]);
    }
    std::vector<slong> result;
    for (const auto& e : echelon_batch(pointers)) result.push_back(e.rank);
    for (auto& copy : copies) nmod_mat_clear(&copy);
    return result;
}

std::vector<ulong> dets(const std::vector<const nmod_mat_struct*>& matrices) {
    if (!device::runtime()) {
        std::vector<ulong> result;
        for (const auto* matrix : matrices) {
            if (nmod_mat_nrows(matrix) != nmod_mat_ncols(matrix)) throw std::invalid_argument("Determinants need square matrices.");
            result.push_back(nmod_mat_det(matrix));
        }
        return result;
    }
    std::vector<nmod_mat_struct> copies(matrices.size());
    std::vector<nmod_mat_struct*> pointers;
    for (size_t i = 0; i < matrices.size(); ++i) {
        if (nmod_mat_nrows(matrices[i]) != nmod_mat_ncols(matrices[i]))
            throw std::invalid_argument("Determinants need square matrices.");
        nmod_mat_init_set(&copies[i], matrices[i]);
        pointers.push_back(&copies[i]);
    }
    std::vector<ulong> result;
    for (const auto& e : echelon_batch(pointers)) result.push_back(e.det);
    for (auto& copy : copies) nmod_mat_clear(&copy);
    return result;
}

void mul_batch(const std::vector<nmod_mat_struct*>& products, const std::vector<const nmod_mat_struct*>& lefts,
               const std::vector<const nmod_mat_struct*>& rights) {
    if (lefts.size() != products.size() || (rights.size() != products.size() && rights.size() != 1))
        throw std::invalid_argument("Each product needs a left factor and a right factor.");
    bool uniform = !products.empty();
    for (size_t i = 0; uniform && i < products.size(); ++i) {
        const auto* right = rights[rights.size() == 1 ? 0 : i];
        uniform = nmod_mat_nrows(lefts[i]) == nmod_mat_nrows(lefts[0]) && nmod_mat_ncols(lefts[i]) == nmod_mat_ncols(lefts[0]) &&
                  nmod_mat_nrows(right) == nmod_mat_ncols(lefts[i]) && nmod_mat_ncols(right) == nmod_mat_ncols(rights[0]);
    }
    if (uniform) {
        std::vector<nmod_mat_struct> outs(products.size());
        std::vector<nmod_mat_struct*> pointers;
        for (size_t i = 0; i < products.size(); ++i) {
            nmod_mat_init(&outs[i], nmod_mat_nrows(lefts[i]), nmod_mat_ncols(rights[0]), lefts[i]->mod.n);
            pointers.push_back(&outs[i]);
        }
        const bool done = device_product(pointers, lefts, rights);
        for (size_t i = 0; i < products.size(); ++i) {
            if (done) nmod_mat_swap(products[i], &outs[i]);
            nmod_mat_clear(&outs[i]);
        }
        if (done) return;
    }
    for (size_t i = 0; i < products.size(); ++i) nmod_mat_mul(products[i], lefts[i], rights[rights.size() == 1 ? 0 : i]);
}

}  // namespace atlas::modular

// ---------------------------------------------------------------- requests
//
// Exercise the layer on explicit matrices: {"operation": "echelon" |
// "echelon-host" | "rank" | "det" | "nullspace" | "product", "matrices":
// [{"prime": p, "rows": [[...]]}], "pivot_columns": c, "right": [...]}.
// Tests and benchmarks compare the device and host results with it.
namespace {

using namespace atlas;

nmod_mat_struct read_matrix(const Json::Value& item) {
    const ulong p = std::stoull(item["prime"].asString());
    if (p < 2 || !n_is_prime(p)) throw std::invalid_argument("Matrices need a prime modulus.");
    const auto& rows = item["rows"];
    const slong m = static_cast<slong>(rows.size());
    const slong n = item.isMember("columns") ? item["columns"].asInt64() : (m ? static_cast<slong>(rows[0].size()) : 0);
    nmod_mat_struct matrix;
    nmod_mat_init(&matrix, m, n, p);
    for (slong i = 0; i < m; ++i) {
        if (static_cast<slong>(rows[static_cast<Json::ArrayIndex>(i)].size()) != n)
            throw std::invalid_argument("Matrix rows need equal lengths.");
        for (slong j = 0; j < n; ++j) {
            const auto& v = rows[static_cast<Json::ArrayIndex>(i)][static_cast<Json::ArrayIndex>(j)];
            const long long value = v.isString() ? std::stoll(v.asString()) : v.asInt64();
            nmod_mat_entry(&matrix, i, j) = static_cast<ulong>(((value % static_cast<long long>(p)) + static_cast<long long>(p)) % static_cast<long long>(p));
        }
    }
    return matrix;
}

Json::Value write_matrix(const nmod_mat_t matrix) {
    Json::Value rows(Json::arrayValue);
    for (slong i = 0; i < nmod_mat_nrows(matrix); ++i) {
        Json::Value row(Json::arrayValue);
        for (slong j = 0; j < nmod_mat_ncols(matrix); ++j) row.append(Json::UInt64(nmod_mat_entry(matrix, i, j)));
        rows.append(row);
    }
    return rows;
}

Json::Value checksum(const nmod_mat_t matrix) {
    uint64_t hash = 1469598103934665603ull;
    for (slong i = 0; i < nmod_mat_nrows(matrix); ++i)
        for (slong j = 0; j < nmod_mat_ncols(matrix); ++j) hash = (hash ^ nmod_mat_entry(matrix, i, j)) * 1099511628211ull;
    return Json::UInt64(hash);
}

Json::Value integers(const std::vector<slong>& values) {
    Json::Value out(Json::arrayValue);
    for (slong v : values) out.append(Json::Int64(v));
    return out;
}

// {"prime": p, "random": [rows, cols, seed]} generates a matrix natively, so
// benchmarks can time large shapes without transferring their entries.
nmod_mat_struct random_matrix(const Json::Value& item) {
    const ulong p = std::stoull(item["prime"].asString());
    if (p < 2 || !n_is_prime(p)) throw std::invalid_argument("Matrices need a prime modulus.");
    const auto& shape = item["random"];
    nmod_mat_struct matrix;
    nmod_mat_init(&matrix, shape[0].asInt64(), shape[1].asInt64(), p);
    uint64_t state = shape[2].asUInt64() * 0x9E3779B97F4A7C15ull + 1;
    for (slong i = 0; i < nmod_mat_nrows(&matrix); ++i)
        for (slong j = 0; j < nmod_mat_ncols(&matrix); ++j) {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            nmod_mat_entry(&matrix, i, j) = state % p;
        }
    return matrix;
}

Json::Value calculate(const Json::Value& request) {
    const std::string operation = request["operation"].asString();
    const bool summary = request.get("summary", false).asBool();
    std::vector<nmod_mat_struct> matrices;
    for (const auto& item : request["matrices"])
        matrices.push_back(item.isMember("random") ? random_matrix(item) : read_matrix(item));
    std::vector<nmod_mat_struct> rights;
    for (const auto& item : request["right"])
        rights.push_back(item.isMember("random") ? random_matrix(item) : read_matrix(item));
    Json::Value results(Json::arrayValue);
    try {
        if (operation == "echelon" || operation == "echelon-host") {
            const slong pivot_cols = request.isMember("pivot_columns") ? request["pivot_columns"].asInt64() : -1;
            std::vector<nmod_mat_struct*> pointers;
            for (auto& m : matrices) pointers.push_back(&m);
            std::vector<modular::Echelon> echelons;
            if (operation == "echelon") echelons = modular::echelon_batch(pointers, pivot_cols);
            else for (auto* m : pointers) echelons.push_back(modular::echelon_host(m, pivot_cols));
            for (size_t i = 0; i < matrices.size(); ++i) {
                Json::Value e;
                e["rank"] = Json::Int64(echelons[i].rank);
                e["pivots"] = integers(echelons[i].pivots);
                e["rows"] = integers(echelons[i].rows);
                e["det"] = Json::UInt64(echelons[i].det);
                e[summary ? "checksum" : "matrix"] = summary ? checksum(&matrices[i]) : write_matrix(&matrices[i]);
                results.append(e);
            }
        } else if (operation == "rank" || operation == "det") {
            std::vector<const nmod_mat_struct*> pointers;
            for (auto& m : matrices) pointers.push_back(&m);
            if (operation == "rank") for (slong r : modular::ranks(pointers)) results.append(Json::Int64(r));
            else for (ulong d : modular::dets(pointers)) results.append(Json::UInt64(d));
        } else if (operation == "nullspace") {
            for (auto& m : matrices) {
                nmod_mat_t kernel;
                nmod_mat_init(kernel, nmod_mat_ncols(&m), nmod_mat_ncols(&m), m.mod.n);
                const slong nullity = modular::nullspace(kernel, &m);
                nmod_mat_t basis;
                nmod_mat_window_init(basis, kernel, 0, 0, nmod_mat_ncols(&m), nullity);
                results.append(write_matrix(basis));
                nmod_mat_window_clear(basis);
                nmod_mat_clear(kernel);
            }
        } else if (operation == "product") {
            std::vector<nmod_mat_struct> products(matrices.size());
            std::vector<nmod_mat_struct*> outs;
            std::vector<const nmod_mat_struct*> lefts, right_factors;
            for (size_t i = 0; i < matrices.size(); ++i) {
                const auto& r = rights[rights.size() == 1 ? 0 : i];
                nmod_mat_init(&products[i], nmod_mat_nrows(&matrices[i]), nmod_mat_ncols(&r), matrices[i].mod.n);
                outs.push_back(&products[i]);
                lefts.push_back(&matrices[i]);
            }
            for (auto& r : rights) right_factors.push_back(&r);
            if (outs.size() == 1) modular::mul(outs[0], lefts[0], right_factors[0]);
            else modular::mul_batch(outs, lefts, right_factors);
            for (auto& product : products) {
                results.append(summary ? checksum(&product) : write_matrix(&product));
                nmod_mat_clear(&product);
            }
        } else {
            throw std::invalid_argument("Unknown modular matrix operation.");
        }
    } catch (...) {
        for (auto& m : matrices) nmod_mat_clear(&m);
        for (auto& m : rights) nmod_mat_clear(&m);
        throw;
    }
    for (auto& m : matrices) nmod_mat_clear(&m);
    for (auto& m : rights) nmod_mat_clear(&m);
    return results;
}

}  // namespace

extern "C" const char* atlas_device_matrix(const char* request) noexcept {
    return atlas::sparse_json::invoke(request, calculate);
}
