#include "jet_module.hpp"
#include <iostream>
#include <random>

using namespace atlas::local;
using namespace atlas::local::jet_module;

// An independent spanning list of every surviving multiple in the jet.
// In particular this does not use a critical-pair criterion, a computed
// normal form, or the leading columns of the module being checked.
template<class F>
bool check(Index n, Index p, Index cutoff, std::mt19937& rng) {
    Monomials mons(n,cutoff,p);
    const Index width = p*mons.degree.size();
    std::vector<Row<F>> generators(2+rng()%5);
    for (auto& row : generators) {
        for (Index i = 0; i < 9; ++i) {
            // Concentrate the initial terms in slot zero to create overlaps.
            const Index col = i < 2 ? p*(1+rng()%n) : p+rng()%(width-p);
            F c;
            assign(c,mpq_class(static_cast<int>(rng()%11)-5));
            if (!is_zero(c)) row.push_back({col,c});
        }
        row = collect(std::move(row));
    }
    Budget work;
    Echelon<F> module(width,work), exhaustive(width,work);
    module.standard_basis(generators,mons,p);
    for (const auto& g : generators) {
        for (Index m = 0; m < mons.degree.size(); ++m) {
            Row<F> multiple;
            for (const auto& [col,c] : g)
                if (mons.degree[col/p]+mons.degree[m] <= cutoff)
                    multiple.push_back({mons.product(col/p,m)*p+col%p,c});
            exhaustive.insert(std::move(multiple));
        }
    }
    for (Index col = 0; col < width; ++col) {
        if (exhaustive.occupied(col) != module.occupied(col)) return false;
        if (exhaustive.occupied(col) && !module.remainder(exhaustive.row(col)).empty()) return false;
    }
    return true;
}

int main() {
    std::mt19937 rng(193);
    nmod_init(&screen_modulus,7);
    for (Index n = 1; n <= 4; ++n) for (Index p = 1; p <= 3; ++p) {
        for (int i = 0; i < 12; ++i) {
            const Index degree = n <= 2 ? 6 : 3;
            if (!check<Rational>(n,p,degree,rng) || !check<Residue>(n,p,degree,rng)) {
                std::cerr << "Module and exhaustive jets differ at n=" << n << ", p=" << p << '\n';
                return 1;
            }
        }
    }
    std::cout << "288 truncated module bases agree with exhaustive multiples.\n";
}
