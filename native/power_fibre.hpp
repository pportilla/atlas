// Coordinate powers coupled through a monomial times a polynomial
// on the complementary axes. The base polynomial vanishes at zero.
#pragma once
#include "rational_sparse_json.hpp"
#include <optional>

namespace atlas::power_fibre {
using sparse_json::Powers;
using sparse_json::Q;
using sparse_json::Terms;

struct Model {
    std::vector<size_t> axes, base;
    Powers powers, mixed;
    Terms coefficient;
    Q gap = 1;
};

// With at least two active fibre variables all pure powers are
// unambiguous. Drop unused coordinates from the base calculation.
inline std::optional<Model> split(const Terms& f, size_t width) {
    if (width < 3 || f.size() < 3) return {};
    Powers pure(width);
    std::vector<bool> used(width);
    for (const auto& [e,c] : f) {
        size_t count = 0, at = 0;
        for (size_t j = 0; j < width; ++j) if (e[j]) {
            ++count;
            used[j] = true;
            at = j;
        }
        if (!count) return {};
        if (count == 1) {
            if (pure[at] || e[at] < 2) return {};
            pure[at] = e[at];
        }
    }
    Model m;
    for (size_t j = 0; j < width; ++j) if (used[j]) {
        if (pure[j]) {
            m.axes.push_back(j);
            m.powers.push_back(pure[j]);
        } else m.base.push_back(j);
    }
    if (m.axes.size() < 2 || m.base.empty()) return {};
    for (const auto& [e,c] : f) {
        Powers x, y;
        for (auto j : m.base) x.push_back(e[j]);
        for (auto j : m.axes) y.push_back(e[j]);
        if (x == Powers(x.size())) {
            size_t count = 0;
            for (const auto& v : y) if (v) ++count;
            if (count != 1) return {};
            continue;
        }
        if (m.mixed.empty()) m.mixed = y;
        if (m.mixed != y) return {};
        m.coefficient.emplace(std::move(x), c);
    }
    if (m.coefficient.empty()) return {};
    for (size_t i = 0; i < m.powers.size(); ++i) {
        if (!m.mixed[i]) return {};
        m.gap -= Q(m.mixed[i])/m.powers[i];
    }
    if (m.gap <= 0) return {};
    return m;
}
} // namespace atlas::power_fibre
