#include "device_rational.hpp"
#include "ae_weighted_quotient.hpp"
#include "device_matrix.hpp"
#include "small_prime_rank.hpp"

#include <flint/fmpz.h>
#include <algorithm>
#include <cstdlib>
#include <vector>

namespace atlas::local {
namespace {

struct Matrix {
    fmpz_mat_t value;
    Matrix(int rows, int cols) { fmpz_mat_init(value,rows,cols); }
    ~Matrix() { fmpz_mat_clear(value); }
    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;
};

// Bound the bit size of minors used in fraction-free elimination. A minor
// selects at most r columns. Hadamard bounds its determinant by the product
// of their Euclidean norms, including when a few columns have large entries.
bool bounded_minors(const fmpz_mat_t matrix) {
    constexpr slong limit = 40000;
    const slong r = std::min(matrix->r,matrix->c);
    if (!r) return true;
    const slong overhead = (FLINT_BIT_COUNT(static_cast<ulong>(r)-1)+1)/2;
    const auto largest = std::abs(fmpz_mat_max_bits(matrix));
    if (largest+overhead <= limit/r) return true;
    std::vector<ulong> heights(matrix->c);
    for (slong i = 0; i < matrix->r; ++i)
        for (slong j = 0; j < matrix->c; ++j)
            heights[j] = std::max(heights[j],fmpz_bits(fmpz_mat_entry(matrix,i,j)));
    std::sort(heights.rbegin(),heights.rend());
    if (overhead > limit/r) return false;
    ulong available = limit-r*overhead;
    for (slong j = 0; j < r; ++j) {
        if (heights[j] > available) return false;
        available -= heights[j];
    }
    return true;
}

// A free variable often contributes just one inherited dual column. Charge
// and multiply only the nonzero entries of its change-of-basis matrix.
void compose_dual(fmpz_mat_t result, const fmpz_mat_t previous,
                  const fmpz_mat_t kernel, int fresh, size_t& updates) {
    for (slong j = 0; j < previous->c; ++j) for (slong k = 0; k < result->c; ++k) {
        const auto* factor = fmpz_mat_entry(kernel,fresh+j,k);
        if (fmpz_is_zero(factor)) continue;
        const auto length = static_cast<size_t>(previous->r);
        if (length > updates) throw WeightedRankLimit{};
        updates -= length;
        for (slong i = 0; i < previous->r; ++i)
            fmpz_addmul(fmpz_mat_entry(result,i,k),fmpz_mat_entry(previous,i,j),factor);
    }
}

// Scaling a dual vector by a nonzero rational leaves its span unchanged.
void remove_column_content(fmpz_mat_t matrix, slong columns) {
    fmpz_t content;
    fmpz_init(content);
    for (slong j = 0; j < columns; ++j) {
        fmpz_zero(content);
        for (slong i = 0; i < matrix->r && !fmpz_is_one(content); ++i)
            fmpz_gcd(content,content,fmpz_mat_entry(matrix,i,j));
        if (!fmpz_is_one(content))
            for (slong i = 0; i < matrix->r; ++i)
                fmpz_divexact(fmpz_mat_entry(matrix,i,j),fmpz_mat_entry(matrix,i,j),content);
    }
    fmpz_clear(content);
}
}

WeightedQuotient::WeightedQuotient(size_t& cells_left, size_t& updates_left, ulong modulus)
    : cells_left_(cells_left), updates_left_(updates_left), modulus_(modulus) {
    fmpz_mat_init(dual_,0,0);
    fmpz_mat_init(relations_,0,0);
}

WeightedQuotient::~WeightedQuotient() {
    fmpz_mat_clear(dual_);
    fmpz_mat_clear(relations_);
}

void WeightedQuotient::reserve(int rows, int cols) {
    const size_t cells = static_cast<size_t>(rows)*cols;
    if (cells > 180000 || cells > cells_left_) throw WeightedRankLimit{};
    cells_left_ -= cells;
}

void WeightedQuotient::begin(int rows, int columns) {
    fresh_ = columns-dual_->r;
    const int width = fresh_+dual_->c;
    reserve(rows,width);
    Matrix next(rows,width);
    fmpz_mat_swap(next.value,relations_);
}

void WeightedQuotient::add(int row, int column, const mpz_class& value) {
    fmpz_t coefficient;
    const size_t updates = column < dual_->r ? dual_->c : 1;
    if (updates > updates_left_) throw WeightedRankLimit{};
    updates_left_ -= updates;
    fmpz_init_set_readonly(coefficient,value.get_mpz_t());
    if (column < dual_->r) {
        for (slong k = 0; k < dual_->c; ++k)
            fmpz_addmul(fmpz_mat_entry(relations_,row,fresh_+k),coefficient,
                        fmpz_mat_entry(dual_,column,k));
    } else {
        auto entry = fmpz_mat_entry(relations_,row,column-dual_->r);
        fmpz_add(entry,entry,coefficient);
    }
    fmpz_clear_readonly(coefficient);
}

ulong WeightedQuotient::residue(int column, int vector) const {
    return fmpz_get_ui(fmpz_mat_entry(dual_,column,vector));
}

// The same embedding over a prime field. Keep the whole modular dual
// until the next boundary, including at a rank-deficient specialization.
int WeightedQuotient::finish_modular() {
    const int width = relations_->c, columns = dual_->r+fresh_;
    reserve(width,width);
    nmod_mat_t mod, kernel;
    nmod_mat_init(mod,relations_->r,width,modulus_);
    nmod_mat_init(kernel,width,width,modulus_);
    fmpz_mat_get_nmod_mat(mod,relations_);
    const int nullity = width ? modular::nullspace(kernel,mod) : 0;
    nmod_mat_clear(mod);
    try {
        reserve(columns,nullity);
    } catch (const WeightedRankLimit&) {
        nmod_mat_clear(kernel);
        throw;
    }
    Matrix next(columns,nullity);
    if (nullity) {
        nmod_mat_t previous, inherited, product;
        nmod_mat_init(previous,dual_->r,dual_->c,modulus_);
        fmpz_mat_get_nmod_mat(previous,dual_);
        nmod_mat_window_init(inherited,kernel,fresh_,0,width,nullity);
        nmod_mat_init(product,dual_->r,nullity,modulus_);
        if (dual_->c && dual_->r) modular::mul(product,previous,inherited);
        for (int i = 0; i < columns; ++i) for (int j = 0; j < nullity; ++j) {
            const auto v = i < dual_->r ? nmod_mat_entry(product,i,j) : nmod_mat_entry(kernel,i-dual_->r,j);
            fmpz_set_ui(fmpz_mat_entry(next.value,i,j),v);
        }
        nmod_mat_clear(product);
        nmod_mat_window_clear(inherited);
        nmod_mat_clear(previous);
    }
    nmod_mat_clear(kernel);
    fmpz_mat_swap(next.value,dual_);
    return nullity;
}

int WeightedQuotient::finish() {
    if (modulus_) return finish_modular();
    const int rows = relations_->r, width = relations_->c;
    const int columns = dual_->r+fresh_;
    if (width && rows >= width) {
        // Full rank modulo one prime proves that the rational dual is zero.
        constexpr ulong prime = 65521;
        nmod_mat_t mod;
        nmod_mat_init(mod,rows,width,prime);
        fmpz_mat_get_nmod_mat(mod,relations_);
        const bool full = (modular::offered(mod) ? modular::rank(mod) : modular_rank_in_place<prime>(mod)) == width;
        nmod_mat_clear(mod);
        if (full) {
            Matrix next(columns,0);
            fmpz_mat_swap(next.value,dual_);
            return 0;
        }
    }
    reserve(width,width);
    if (!bounded_minors(relations_)) throw WeightedRankLimit{};
    Matrix kernel(width,width);
    const int nullity = width ? rational::nullspace(kernel.value,relations_) : 0;
    reserve(columns,nullity);
    Matrix next(columns,nullity);
    if (nullity) {
        // Cancel the common RREF denominator before composing the dual.
        // Otherwise it inflates every inherited row product.
        remove_column_content(kernel.value,nullity);
        // In coordinates on the old ambient space and fresh columns, the
        // null vectors are (old_dual * inherited_part, fresh_part).
        compose_dual(next.value,dual_,kernel.value,fresh_,updates_left_);
        for (int i = 0; i < fresh_; ++i) for (int k = 0; k < nullity; ++k)
            fmpz_set(fmpz_mat_entry(next.value,dual_->r+i,k),fmpz_mat_entry(kernel.value,i,k));
        remove_column_content(next.value,nullity);
        if (std::abs(fmpz_mat_max_bits(next.value)) > 4096) throw WeightedRankLimit{};
    }
    fmpz_mat_swap(next.value,dual_);
    return nullity;
}

}
