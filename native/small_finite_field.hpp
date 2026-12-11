// Byte arithmetic in the power basis of a validated K = F_p[a]/m of order
// at most 256. The scalar indices are Atlas's existing base-p coefficient
// codes. Tables belong to a specific modulus, including nonprimitive ones.
#pragma once
#include "finite_extension.hpp"
#include <algorithm>
#include <cstdint>

namespace atlas::prime {
class SmallFiniteField {
public:
    using Scalar = std::uint8_t;
    static constexpr unsigned capacity = 256;
    const std::shared_ptr<const Extension> field;
    const unsigned characteristic, degree;

    explicit SmallFiniteField(unsigned p)
        : characteristic(p), degree(1), order(p), binary(p == 2) {
        if (p < 2 || p > capacity)
            throw std::invalid_argument("Invalid byte-sized prime field.");
        inverses.resize(order);
        sums.resize(order * order);
        products.resize(order * order);
        negatives.resize(order);
        for (unsigned i = 0; i < order; ++i) {
            negatives[i] = (p - i) % p;
            for (unsigned j = 0; j < order; ++j) {
                sums[i * order + j] = (i + j) % p;
                products[i * order + j] = (i * j) % p;
                if (products[i * order + j] == 1)
                    inverses[i] = j;
            }
        }
        if (binary) {
            logs = {0, 0};
            powers = {1, 1};
        }
    }

    explicit SmallFiniteField(std::shared_ptr<const Extension> k)
        : field(std::move(k)), characteristic(field->p.get_ui()), degree(field->modulus.size() - 1),
          order(field->order.get_ui()), binary(characteristic == 2) {
        if (order > capacity || field->order != order)
            throw std::invalid_argument("A byte coefficient requires a field of order at most 256.");
        inverses.resize(order);
        if (binary) {
            init_binary();
            return;
        }
        negatives.resize(order);
        sums.resize(order * order);
        products.resize(order * order);
        const unsigned p = field->p.get_ui();
        // Lower base-p digits add independently. Multiplication by a uses m.
        std::vector<Scalar> times_a(order);
        for (unsigned i = 0; i < order; ++i) {
            times_a[i] = field->multiply(i, p).get_ui();
            for (unsigned j = 0; j < order; ++j) {
                unsigned value = (i % p + j % p) % p + p * add(i / p, j / p);
                sums[i * order + j] = value;
                if (value == 0)
                    negatives[i] = j;
            }
        }
        // j = a * (j div p) + (j mod p) in the power basis. Build each
        // scalar multiple once, using smaller entries from this same row.
        for (unsigned i = 0; i < order; ++i)
            for (unsigned j = 1; j < order; ++j) {
                Scalar value = j < p ? add(mul(i, j - 1), i)
                                     : add(times_a[mul(i, j / p)], mul(i, j % p));
                products[i * order + j] = value;
                if (value == 1)
                    inverses[i] = j;
            }
    }
    Scalar add(Scalar a, Scalar b) const { return binary ? a ^ b : sums[a * order + b]; }
    Scalar mul(Scalar a, Scalar b) const {
        if (binary)
            return a && b ? powers[logs[a] + logs[b]] : 0;
        return products[a * order + b];
    }
    Scalar negative(Scalar a) const { return binary ? a : negatives[a]; }
    Scalar inverse(Scalar nonzero) const { return inverses[nonzero]; }

private:
    unsigned order;
    bool binary;
    std::vector<Scalar> sums, products, negatives, inverses, logs, powers;

    void init_binary() {
        // Find a primitive element in the supplied presentation. The declared
        // root a need not generate the multiplicative group. A doubled power
        // table removes the exponent modulus from the hot product operation.
        unsigned modulus = 0;
        for (size_t j = 0; j < field->modulus.size(); ++j)
            modulus |= field->modulus[j].get_ui() << j;
        auto raw_product = [&](unsigned x, unsigned y) {
            unsigned out = 0;
            while (y) {
                if (y & 1)
                    out ^= x;
                y >>= 1;
                x <<= 1;
                if (x & order)
                    x ^= modulus;
            }
            return out;
        };
        logs.resize(order);
        powers.resize(2 * (order - 1));
        for (unsigned g = 2; g < order; ++g) {
            unsigned length = 0, x = 1;
            do {
                powers[length] = x;
                logs[x] = length++;
                x = raw_product(x, g);
            } while (x != 1);
            if (length == order - 1) {
                std::copy_n(powers.begin(), length, powers.begin() + length);
                for (unsigned i = 1; i < order; ++i)
                    inverses[i] = powers[length - logs[i]];
                return;
            }
        }
        throw std::logic_error("The validated extension has no primitive element.");
    }
};
} // namespace atlas::prime
