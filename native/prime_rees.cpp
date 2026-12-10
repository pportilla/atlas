#include "prime_rees.hpp"
#include "monomial_rees_chart.hpp"
#include <algorithm>
#include <set>

namespace atlas::prime {
JsonValue texts(const AffineRing &r, const Basis &fs) {
    JsonValue out(Json::arrayValue);
    for (const auto &f : fs)
        out.append(r.text(f));
    return out;
}
namespace {
Basis coordinates(const AffineRing &r) {
    Basis a;
    for (size_t j = 0; j < r.names.size(); ++j)
        a.push_back(r.variable(j));
    return a;
}
std::vector<size_t> active_axes(const Basis &terms, size_t width) {
    std::set<size_t> selected;
    for (const auto &f : terms)
        for (const auto &[e, c] : f)
            for (size_t j = 0; j < width; ++j)
                if (e[j] != 0)
                    selected.insert(j);
    return {selected.begin(), selected.end()};
}
Poly restrict_plane(const Poly &f, const std::vector<size_t> &axes) {
    Poly result;
    for (const auto &[e, c] : f)
        result.emplace(Powers{e[axes[0]], e[axes[1]]}, c);
    return result;
}
Poly extend_plane(const Poly &f, const std::vector<size_t> &axes, size_t width) {
    Poly result;
    for (const auto &[e, c] : f) {
        Powers term(width);
        term[axes[0]] = e[0];
        term[axes[1]] = e[1];
        result.emplace(std::move(term), c);
    }
    return result;
}
std::optional<Basis> plane_projection(const Basis &centre, size_t i);
std::optional<Basis> plane_product_projection(const AffineRing &r, const Basis &centre, size_t i) {
    auto axes = active_axes(centre, r.names.size());
    if (axes.size() != 2)
        return {};
    Basis restricted;
    for (const auto &g : centre)
        restricted.push_back(restrict_plane(g, axes));
    auto map = plane_projection(restricted, i);
    if (!map)
        return {};
    auto images = coordinates(r);
    for (size_t j = 0; j < 2; ++j)
        images[axes[j]] = extend_plane((*map)[j], axes, r.names.size());
    return images;
}
using Ray = std::pair<mpz_class, mpz_class>;
mpz_class cross(const Ray &u, const Ray &v) { return u.first * v.second - u.second * v.first; }
Ray primitive(mpz_class a, mpz_class b) {
    mpz_class d;
    mpz_gcd(d.get_mpz_t(), a.get_mpz_t(), b.get_mpz_t());
    return {a / d, b / d};
}
struct BySlope {
    bool operator()(const Ray &a, const Ray &b) const { return cross(a, b) > 0; }
};
std::optional<Basis> plane_projection(const Basis &centre, size_t i) {
    std::vector<Powers> exps;
    for (const auto &g : centre) {
        if (g.size() != 1 || g.begin()->second != 1)
            return {};
        exps.push_back(g.begin()->first);
    }
    if (exps.front()[0] != 0 || exps.back()[1] != 0)
        return {};
    std::vector<Ray> rays{{1, 0}};
    for (size_t k = 1; k < exps.size(); ++k) {
        mpz_class a = exps[k - 1][1] - exps[k][1], b = exps[k][0] - exps[k - 1][0];
        if (a <= 0 || b <= 0)
            return {};
        rays.push_back(primitive(a, b));
    }
    rays.emplace_back(0, 1);
    rees::PlaneChart model{
        {Powers{rays[i].first, rays[i + 1].first}, Powers{rays[i].second, rays[i + 1].second}}};
    try {
        model.verify(exps, i);
    } catch (const std::invalid_argument &) {
        return {};
    }
    return Basis{Poly{{model.images[0], 1}}, Poly{{model.images[1], 1}}};
}
} // namespace
Basis plane_newton_centre(const AffineRing &r, const Poly &f) {
    if (r.names.size() != 2) {
        auto axes = active_axes({f}, r.names.size());
        if (axes.size() != 2)
            return {};
        AffineRing plane{r.field, {r.names[axes[0]], r.names[axes[1]]}, r.extension};
        auto centre = plane_newton_centre(plane, restrict_plane(f, axes));
        for (auto &g : centre)
            g = extend_plane(g, axes, r.names.size());
        return centre;
    }
    std::set<Ray, BySlope> rays{{1, 0}, {0, 1}};
    // In a lower Newton edge the minimum of the weight is attained twice.
    for (auto a = f.begin(); a != f.end(); ++a)
        for (auto b = std::next(a); b != f.end(); ++b) {
            mpz_class x = a->first[1] - b->first[1], y = b->first[0] - a->first[0];
            if (x <= 0 || y <= 0)
                continue;
            auto w = primitive(x, y);
            mpz_class h = w.first * a->first[0] + w.second * a->first[1];
            if (std::any_of(f.begin(), f.end(),
                            [&](const auto &t) { return w.first * t.first[0] + w.second * t.first[1] < h; }))
                continue;
            // A very long continued fraction is left to general certificate search.
            // This bound applies only to the initial proposal.
            auto it = rays.lower_bound(w);
            if (*it == w)
                continue;
            Ray right = *it, left = *std::prev(it);
            for (;;) {
                if (rays.size() > 512)
                    return {};
                Ray mid{left.first + right.first, left.second + right.second};
                rays.insert(mid);
                if (mid == w)
                    break;
                if (cross(mid, w) > 0)
                    left = mid;
                else
                    right = mid;
            }
        }
    if (rays.size() == 2)
        return {};
    Powers point{0, 0};
    for (auto it = std::next(rays.begin()); std::next(it) != rays.end(); ++it)
        point[1] += it->first;
    Basis ideal{Poly{{point, 1}}};
    for (auto it = std::next(rays.begin()); std::next(it) != rays.end(); ++it) {
        point[0] += it->second;
        point[1] -= it->first;
        ideal.push_back({{point, 1}});
    }
    return ideal;
}

BlowupChart blowup_chart(const AffineRing &src, const Basis &centre, size_t i) {
    const auto n = src.names.size();
    AffineRing r = src;
    Basis images = coordinates(r), relations;
    if (centre.size() > 1) {
        std::vector<size_t> axes;
        for (const auto &g : centre) {
            auto pos = std::find(images.begin(), images.end(), g);
            if (pos == images.end())
                break;
            axes.push_back(pos - images.begin());
        }
        if (axes.size() == centre.size()) {
            const auto v = images[axes[i]];
            for (auto j : axes)
                if (j != axes[i])
                    images[j] = r.multiply(images[j], v);
        } else if (auto plane = plane_product_projection(r, centre, i)) {
            if (n == 2) {
                r.names = {"s", "t"};
                for (auto &name : r.names)
                    if (r.extension && name == r.extension->name)
                        name += "_";
            }
            images = *plane;
        } else {
            // Eliminate the inverse of the pivot. Unsaturated graph equations
            // can have spurious vertical components.
            for (size_t j = 0; j < centre.size(); ++j)
                if (j != i) {
                    std::string name = "ratio" + std::to_string(j);
                    while ((r.extension && r.extension->name == name) ||
                           std::find(r.names.begin(), r.names.end(), name) != r.names.end())
                        name += "_";
                    r.names.push_back(name);
                }
            images = coordinates(r);
            images.resize(n);
            const auto pivot = r.substitute(centre[i], images);
            size_t k = n;
            for (size_t j = 0; j < centre.size(); ++j)
                if (j != i)
                    relations.push_back(
                        r.difference(r.multiply(r.variable(k++), pivot), r.substitute(centre[j], images)));
            relations = r.saturate(relations, pivot);
            for (auto &image : images)
                image = r.remainder(image, relations);
        }
    }
    const auto pivot = r.remainder(r.substitute(centre[i], images), relations);
    return {std::move(r), std::move(relations), std::move(images), pivot, n};
}
ReesChart rees_chart(const AffineRing &src, const Poly &equation, const Basis &centre, size_t i) {
    auto chart = blowup_chart(src, centre, i);
    auto total = chart.ring.remainder(chart.ring.substitute(equation, chart.projection), chart.relations);
    return {std::move(chart), std::move(total)};
}

} // namespace atlas::prime
