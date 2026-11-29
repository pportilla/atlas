// The wonderful model of De Concini and Procesi for a reduced essential
// central arrangement of rational hyperplanes in four to eight variables
// (operation "wonderful" of atlas_plane_arrangement).
//
// The flats are the spans of subsets of the normal vectors. Their lattice and
// a building set G give the centres: the origin, then the strict transforms
// of the flats of G in order of decreasing rank. Embedded resolutions use the
// irreducible flats with the origin; intrinsic resolutions use every flat of
// rank at least two, so that the strict transforms of the hyperplanes become
// disjoint. A chart is a nested set S of blown-up flats with a basis adapted
// to S: for each A in S a pivot b_A in A and free vectors that complete the
// sum of its children in S. Its coordinates are u_A and w_f, and
//   b_A(x) = prod_{B in S, B >= A} u_B,   f(x) = w_f prod_{B in S, B >= A} u_B.
// Each blowup gives one child chart for each pivot of an ordered basis of the
// blown-up flat, owning the points of its exceptional divisor where the
// earlier basis vectors vanish; the parent keeps its other points. The chart
// equations, the general position of the strict transforms on every owned
// part and the Jacobian orders are checked on the charts that are returned.
// The dual complex is the nested set complex, and the Euler characteristics
// of the strata over the origin are products of Moebius sums over intervals
// of the lattice. See native/resolution-algorithms.md, "Central hyperplane
// arrangements".
#include "chart_expr.hpp"
#include "hyperplane_arrangement.hpp"
#include "local_io.hpp"
#include "local_monomial.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
using namespace atlas::chart;
using Vec = std::vector<Q>;
using Mask = uint32_t;

// Beyond these sizes the record itself becomes impractical. The caller then
// hands the germ to the general methods. A request may lower the chart limit
// or raise it up to the hard limit, for measurements.
constexpr size_t MAX_CHARTS = 4096, HARD_CHARTS = 65536;
constexpr size_t MAX_NESTED = 200000;

struct Capped {};

V array() { return V(Json::arrayValue); }
int bits(Mask m) { return __builtin_popcount(m); }
bool inside(Mask a, Mask b) { return (a & b) == a; }

bool zero(const Vec& v) {
    return std::all_of(v.begin(), v.end(), [](const Q& x) { return x == 0; });
}

// An exact row echelon basis of a subspace of Q^k.
struct Span {
    std::vector<Vec> rows;
    std::vector<size_t> pivots;
    size_t rank() const { return rows.size(); }
    Vec reduce(Vec v) const {
        for (size_t i = 0; i < rows.size(); ++i) {
            const Q c = v[pivots[i]];
            if (c == 0) continue;
            for (size_t j = 0; j < v.size(); ++j) v[j] -= c * rows[i][j];
        }
        return v;
    }
    bool contains(const Vec& v) const { return zero(reduce(v)); }
    bool add(const Vec& v) {
        Vec r = reduce(v);
        const auto it = std::find_if(r.begin(), r.end(), [](const Q& x) { return x != 0; });
        if (it == r.end()) return false;
        const Q p = *it;
        for (auto& x : r) x /= p;
        pivots.push_back(static_cast<size_t>(it - r.begin()));
        rows.push_back(std::move(r));
        return true;
    }
};

std::vector<Vec> inverse(std::vector<Vec> a) {
    const size_t n = a.size();
    std::vector<Vec> b(n, Vec(n));
    for (size_t i = 0; i < n; ++i) b[i][i] = 1;
    for (size_t c = 0; c < n; ++c) {
        size_t p = c;
        while (p < n && a[p][c] == 0) ++p;
        if (p == n) throw std::logic_error("The adapted basis of an arrangement chart is singular.");
        std::swap(a[p], a[c]);
        std::swap(b[p], b[c]);
        const Q pivot = a[c][c];
        for (size_t j = 0; j < n; ++j) {
            a[c][j] /= pivot;
            b[c][j] /= pivot;
        }
        for (size_t i = 0; i < n; ++i) {
            if (i == c || a[i][c] == 0) continue;
            const Q f = a[i][c];
            for (size_t j = 0; j < n; ++j) {
                a[i][j] -= f * a[c][j];
                b[i][j] -= f * b[c][j];
            }
        }
    }
    return b;
}

// Coefficients of v in the independent vectors `basis`, which span it.
Vec coordinates_in(const std::vector<Vec>& basis, const Vec& v) {
    const size_t n = v.size(), k = basis.size();
    std::vector<Vec> rows(n, Vec(k + 1));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < k; ++j) rows[i][j] = basis[j][i];
        rows[i][k] = v[i];
    }
    size_t r = 0;
    std::vector<size_t> pivot_row(k, n);
    for (size_t c = 0; c < k; ++c) {
        size_t p = r;
        while (p < n && rows[p][c] == 0) ++p;
        if (p == n) throw std::logic_error("Dependent basis of an arrangement flat.");
        std::swap(rows[p], rows[r]);
        const Q pivot = rows[r][c];
        for (auto& x : rows[r]) x /= pivot;
        for (size_t i = 0; i < n; ++i) {
            if (i == r || rows[i][c] == 0) continue;
            const Q f = rows[i][c];
            for (size_t j = 0; j <= k; ++j) rows[i][j] -= f * rows[r][j];
        }
        pivot_row[c] = r++;
    }
    for (size_t i = r; i < n; ++i)
        if (rows[i][k] != 0) throw std::logic_error("A normal vector lies outside its flat.");
    Vec out(k);
    for (size_t c = 0; c < k; ++c) out[c] = rows[pivot_row[c]][k];
    return out;
}

struct Flat {
    Mask mask = 0;
    int rank = 0;
    std::vector<int> basis;  // normal indices, chosen greedily in their order
    bool irreducible = false;
};

// One block of a chart: a blown-up flat with the pivot of its cell, the
// basis vectors that vanish on the cell and the span on which the point of
// its exceptional fibre vanishes (those vectors and the children in S).
struct Block {
    int flat = 0;
    Vec pivot;
    std::vector<Vec> zeros;
    Span kernel;
    int cell = 0;
};

struct Node {
    std::vector<Block> blocks;                   // blocks[0] is the origin
    std::vector<std::pair<int, size_t>> removed;  // (flat, block) of every locus met
};

using Form = Vec;  // an affine form on the free coordinates of one block, constant last

struct Arrangement {
    size_t n = 0;
    std::vector<std::string> names;
    std::vector<Vec> normals;
    Q unit;
    bool intrinsic = false;
    size_t chart_limit = MAX_CHARTS;
    std::vector<Flat> flats;  // flats[0] is the empty flat
    std::unordered_map<Mask, int> index;
    std::unordered_map<Mask, Mask> closures;
    std::vector<int> order;  // the blown-up flats, the origin first
    std::vector<int> position;
    std::vector<bool> building;
    int top = -1;
    std::vector<Node> nodes;
    std::map<std::pair<int, int>, long long> blocks_chi;
    std::map<int, std::map<int, long long>> moebius;

    Mask closure(Mask m) {
        const auto found = closures.find(m);
        if (found != closures.end()) return found->second;
        Span s;
        for (size_t j = 0; j < normals.size(); ++j)
            if (m >> j & 1) s.add(normals[j]);
        Mask c = 0;
        for (size_t j = 0; j < normals.size(); ++j)
            if (s.contains(normals[j])) c |= Mask(1) << j;
        closures.emplace(m, c);
        return c;
    }
    int flat_of(Mask m) { return index.at(closure(m)); }

    std::string label(int f) const { return "E" + std::to_string(position[f] + 1); }
    static std::string sheet(size_t j) { return "S" + std::to_string(j + 1); }

    void lattice() {
        const size_t m = normals.size();
        flats.push_back({});
        index[0] = 0;
        std::vector<int> level;
        for (size_t j = 0; j < m; ++j) {
            const Mask c = closure(Mask(1) << j);
            if (c != (Mask(1) << j)) throw std::logic_error("Proportional hyperplane factors.");
            index[c] = static_cast<int>(flats.size());
            level.push_back(static_cast<int>(flats.size()));
            flats.push_back({c, 1, {}, true});
        }
        while (!level.empty()) {
            std::vector<int> next;
            for (int f : level)
                for (size_t j = 0; j < m; ++j) {
                    if (flats[f].mask >> j & 1) continue;
                    const Mask c = closure(flats[f].mask | Mask(1) << j);
                    if (index.count(c)) continue;
                    index[c] = static_cast<int>(flats.size());
                    next.push_back(static_cast<int>(flats.size()));
                    flats.push_back({c, flats[f].rank + 1, {}, false});
                }
            level = std::move(next);
        }
        for (auto& f : flats) {
            Span s;
            for (size_t j = 0; j < m; ++j)
                if (f.mask >> j & 1 && s.add(normals[j])) f.basis.push_back(static_cast<int>(j));
            if (f.rank != static_cast<int>(f.basis.size())) throw std::logic_error("Inconsistent flat rank.");
            if (f.rank >= 2) f.irreducible = connected(f);
        }
        const Mask all = (m == 32) ? ~Mask(0) : ((Mask(1) << m) - 1);
        top = index.at(closure(all));
    }

    // A flat is irreducible when its fundamental circuits connect its normals.
    bool connected(const Flat& f) {
        std::vector<int> parent(normals.size());
        for (size_t j = 0; j < parent.size(); ++j) parent[j] = static_cast<int>(j);
        std::function<int(int)> find = [&](int j) { return parent[j] == j ? j : parent[j] = find(parent[j]); };
        std::vector<Vec> basis;
        for (int j : f.basis) basis.push_back(normals[j]);
        for (size_t j = 0; j < normals.size(); ++j) {
            if (!(f.mask >> j & 1) || std::count(f.basis.begin(), f.basis.end(), static_cast<int>(j))) continue;
            const Vec c = coordinates_in(basis, normals[j]);
            for (size_t k = 0; k < c.size(); ++k)
                if (c[k] != 0) parent[find(f.basis[k])] = find(static_cast<int>(j));
        }
        std::set<int> roots;
        for (size_t j = 0; j < normals.size(); ++j)
            if (f.mask >> j & 1) roots.insert(find(static_cast<int>(j)));
        return roots.size() == 1;
    }

    void building_set() {
        building.assign(flats.size(), false);
        for (size_t f = 1; f < flats.size(); ++f)
            building[f] = flats[f].rank == 1 || (intrinsic ? flats[f].rank >= 2 : flats[f].irreducible);
        building[top] = true;
        for (size_t f = 1; f < flats.size(); ++f)
            if (building[f] && flats[f].rank >= 2) order.push_back(static_cast<int>(f));
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (flats[a].rank != flats[b].rank) return flats[a].rank > flats[b].rank;
            return flats[a].mask < flats[b].mask;
        });
        position.assign(flats.size(), -1);
        for (size_t k = 0; k < order.size(); ++k) position[order[k]] = static_cast<int>(k);
    }

    // ------------------------------------------------------------ charts

    int smallest(const Node& node, Mask m) const {
        int best = -1;
        for (size_t b = 0; b < node.blocks.size(); ++b)
            if (inside(m, flats[node.blocks[b].flat].mask) &&
                (best < 0 || flats[node.blocks[b].flat].rank < flats[node.blocks[best].flat].rank))
                best = static_cast<int>(b);
        return best;
    }

    // Every locus of an unblown flat that meets the cell of the node is
    // removed from it. The later ones are blown up in the node itself.
    void grow(Node node, size_t start) {
        const size_t slot = nodes.size();
        nodes.emplace_back();
        for (size_t k = 1; k < order.size(); ++k) {
            const int g = order[k];
            if (std::any_of(node.blocks.begin(), node.blocks.end(), [&](const Block& b) { return b.flat == g; }))
                continue;
            const int a = smallest(node, flats[g].mask);
            Span w = node.blocks[a].kernel;
            for (int j : flats[g].basis) w.add(normals[j]);
            if (w.contains(node.blocks[a].pivot)) continue;
            const bool covered = std::any_of(node.removed.begin(), node.removed.end(), [&](const auto& item) {
                return item.second == static_cast<size_t>(a) &&
                       std::all_of(flats[item.first].basis.begin(), flats[item.first].basis.end(),
                                   [&](int j) { return w.contains(normals[j]); });
            });
            if (covered) continue;
            node.removed.emplace_back(g, a);
            if (k < start) continue;
            const auto& basis = flats[g].basis;
            if (nodes.size() + basis.size() > chart_limit) throw Capped{};
            for (size_t i = 0; i < basis.size(); ++i) {
                Node child{node.blocks, {}};
                for (int j : basis) child.blocks[a].kernel.add(normals[j]);
                Block block;
                block.flat = g;
                block.pivot = normals[basis[i]];
                block.cell = static_cast<int>(i);
                for (size_t z = 0; z < i; ++z) {
                    block.zeros.push_back(normals[basis[z]]);
                    block.kernel.add(normals[basis[z]]);
                }
                child.blocks.push_back(std::move(block));
                grow(std::move(child), k + 1);
            }
        }
        nodes[slot] = std::move(node);
    }

    // The strict transforms are in general position at the owned points of
    // one block: whenever some of them vanish at a point of the region off
    // the removed loci, their linear parts (the parts of their differentials
    // off the exceptional coordinates) are independent. Intrinsic charts
    // also need pairwise disjoint sheets there. A dependent set and every
    // larger one meet the region only inside a removed locus.
    void check_block(const std::vector<Form>& region, const std::vector<Form>& strict,
                     const std::vector<std::vector<Form>>& removed) const {
        auto linear = [](const Form& f) { return Vec(f.begin(), f.end() - 1); };
        Span lin, aug;  // the linear parts and affine forms of the region and the sheets so far
        for (const auto& f : region) {
            if (lin.contains(linear(f)) && !aug.contains(f))
                throw std::logic_error("An arrangement chart has an empty region.");
            lin.add(linear(f));
            aug.add(f);
        }
        auto excluded = [&](const Span& at) {
            return std::any_of(removed.begin(), removed.end(), [&](const std::vector<Form>& ideal) {
                return std::all_of(ideal.begin(), ideal.end(), [&](const Form& g) { return at.contains(g); });
            });
        };
        std::function<void(const Span&, const Span&, const Span&, size_t, size_t)> visit =
            [&](const Span& own, const Span& l, const Span& a, size_t from, size_t depth) {
                for (size_t i = from; i < strict.size(); ++i) {
                    const Vec part = linear(strict[i]);
                    // The common zeros with the region are empty when the
                    // form is a nonzero constant there.
                    if (l.contains(part) && !a.contains(strict[i])) continue;
                    Span a2 = a;
                    a2.add(strict[i]);
                    if (own.contains(part) || (intrinsic && depth >= 1)) {
                        if (!excluded(a2))
                            throw std::logic_error(intrinsic && !own.contains(part)
                                                       ? "Two sheets meet on an intrinsic arrangement chart."
                                                       : "Strict transforms fail normal crossings on an arrangement chart.");
                        if (own.contains(part)) continue;
                    }
                    Span own2 = own, l2 = l;
                    own2.add(part);
                    l2.add(part);
                    visit(own2, l2, a2, i + 1, depth + 1);
                }
            };
        visit(Span{}, lin, aug, 0, 0);
    }

    // The chart of a node as a record of the shared atlas and its display.
    std::pair<V, V> chart(const Node& node, size_t number) {
        const size_t B = node.blocks.size();
        std::vector<Mask> mask(B);
        std::vector<int> rank(B);
        for (size_t b = 0; b < B; ++b) {
            mask[b] = flats[node.blocks[b].flat].mask;
            rank[b] = flats[node.blocks[b].flat].rank;
        }
        auto contains = [&](size_t outer, size_t inner) { return inside(mask[inner], mask[outer]); };
        std::vector<int> parent(B, -1);
        for (size_t b = 0; b < B; ++b)
            for (size_t c = 0; c < B; ++c)
                if (c != b && contains(c, b) && (parent[b] < 0 || rank[c] < rank[parent[b]]))
                    parent[b] = static_cast<int>(c);
        std::vector<size_t> by_rank(B);
        for (size_t b = 0; b < B; ++b) by_rank[b] = b;
        std::sort(by_rank.begin(), by_rank.end(), [&](size_t a, size_t b) { return rank[a] < rank[b]; });
        std::vector<std::vector<Vec>> full(B), spare(B);
        for (size_t b : by_rank) {
            Span s;
            std::vector<Vec> base;
            for (size_t c = 0; c < B; ++c)
                if (parent[c] == static_cast<int>(b))
                    for (const auto& v : full[c]) {
                        base.push_back(v);
                        s.add(v);
                    }
            const auto& block = node.blocks[b];
            if (!s.add(block.pivot)) throw std::logic_error("A pivot lies in the children of its flat.");
            std::vector<Vec> ordered;
            if (block.flat == top) {
                for (size_t i = 0; i < n; ++i) {
                    Vec e(n);
                    e[i] = 1;
                    ordered.push_back(e);
                }
            } else {
                for (int j : flats[block.flat].basis) ordered.push_back(normals[j]);
            }
            for (const auto& e : ordered)
                if (e != block.pivot && s.add(e)) spare[b].push_back(e);
            if (static_cast<int>(s.rank()) != rank[b]) throw std::logic_error("Incomplete adapted basis.");
            base.push_back(block.pivot);
            base.insert(base.end(), spare[b].begin(), spare[b].end());
            full[b] = std::move(base);
        }
        // Coordinates: u_A, then the free coordinates of A, block by block.
        Variables vars;
        std::vector<size_t> owner;
        std::vector<bool> exceptional;
        std::vector<Vec> rows;
        std::vector<size_t> u_index(B);
        std::vector<std::vector<size_t>> w_index(B);
        for (size_t b = 0; b < B; ++b) {
            u_index[b] = vars.size();
            vars.push_back({"u" + std::to_string(vars.size() + 1), static_cast<long long>(vars.size())});
            owner.push_back(b);
            exceptional.push_back(true);
            rows.push_back(node.blocks[b].pivot);
            for (const auto& f : spare[b]) {
                w_index[b].push_back(vars.size());
                vars.push_back({"u" + std::to_string(vars.size() + 1), static_cast<long long>(vars.size())});
                owner.push_back(b);
                exceptional.push_back(false);
                rows.push_back(f);
            }
        }
        if (vars.size() != n) throw std::logic_error("An arrangement chart needs one coordinate per variable.");
        const auto inv = inverse(rows);
        std::vector<Expr> sym(n);
        for (size_t k = 0; k < n; ++k) sym[k] = symbol(vars[k]);
        auto u_product = [&](size_t b, bool strict_above) {
            Expr out = constant(1);
            for (size_t c = 0; c < B; ++c)
                if (contains(c, b) && !(strict_above && c == b)) out = out * sym[u_index[c]];
            return out;
        };
        std::vector<Expr> values(n);
        for (size_t k = 0; k < n; ++k)
            values[k] = (exceptional[k] ? constant(1) : sym[k]) * u_product(owner[k], false);
        std::vector<Expr> map(n);
        for (size_t i = 0; i < n; ++i) {
            Expr x;
            for (size_t k = 0; k < n; ++k)
                if (inv[i][k] != 0) x = x + scaled(values[k], inv[i][k]);
            map[i] = x;
        }
        // The Jacobian of the values is triangular in this order of the
        // coordinates: each value involves its own coordinate and the u of
        // the blocks containing its own.
        Expr jacobian = constant(1);
        for (size_t k = 0; k < n; ++k) {
            for (const auto& c : values[k].coords()) {
                const size_t at = static_cast<size_t>(c.identity);
                if (at != k && !(exceptional[at] && contains(owner[at], owner[k])))
                    throw std::logic_error("The arrangement chart values are not triangular.");
            }
            Powers e;
            Expr derivative;
            for (const auto& [powers, coefficient] : values[k].terms()) {
                const auto& cs = values[k].coords();
                const auto it = std::find(cs.begin(), cs.end(), vars[k]);
                if (it == cs.end()) continue;
                Powers lowered = powers;
                const size_t p = static_cast<size_t>(it - cs.begin());
                const Q factor = Q(lowered[p]);
                lowered[p] -= 1;
                derivative = derivative + Expr(cs, {{lowered, coefficient * factor}});
            }
            jacobian = jacobian * normal(derivative.coords(), derivative.terms());
        }
        {
            Expr expected = constant(1);
            for (size_t b = 0; b < B; ++b)
                for (int e = 1; e < rank[b]; ++e) expected = expected * sym[u_index[b]];
            if (jacobian != expected) throw std::logic_error("Unexpected Jacobian of an arrangement chart.");
        }
        // The relative equation of a vector of the flat of block a.
        auto relative = [&](const Vec& v, size_t a) {
            Expr out;
            for (size_t k = 0; k < n; ++k) {
                Q c = 0;
                for (size_t i = 0; i < n; ++i) c += v[i] * inv[i][k];
                if (c == 0) continue;
                if (!contains(a, owner[k]))
                    throw std::logic_error("A vector of an arrangement flat leaves its block.");
                Expr term = exceptional[k] ? constant(1) : sym[k];
                for (size_t b = 0; b < B; ++b)
                    if (contains(b, owner[k]) && contains(a, b) && b != a) term = term * sym[u_index[b]];
                out = out + scaled(term, c);
            }
            return out;
        };
        // The affine form on the free coordinates of block a at u = 0.
        auto form = [&](const Expr& f, size_t a) {
            Form out(w_index[a].size() + 1);
            for (const auto& [powers, coefficient] : f.terms()) {
                size_t degree = 0, at = 0;
                bool u_term = false;
                for (size_t i = 0; i < powers.size(); ++i) {
                    if (powers[i] == 0) continue;
                    const size_t k = static_cast<size_t>(f.coords()[i].identity);
                    if (exceptional[k]) u_term = true;
                    degree += powers[i].get_ui();
                    at = k;
                }
                if (u_term) continue;
                if (degree == 0) {
                    out.back() += coefficient;
                    continue;
                }
                const auto it = std::find(w_index[a].begin(), w_index[a].end(), at);
                if (degree != 1 || it == w_index[a].end())
                    throw std::logic_error("A restricted arrangement equation leaves its block.");
                out[static_cast<size_t>(it - w_index[a].begin())] += coefficient;
            }
            return out;
        };
        auto show = [&](const Expr& f) { return text(vars, f); };
        auto form_expr = [&](const Form& f, size_t a) {
            Expr out = constant(f.back());
            for (size_t i = 0; i + 1 < f.size(); ++i)
                if (f[i] != 0) out = out + scaled(sym[w_index[a][i]], f[i]);
            return out;
        };

        V owned, raw;
        V names_json = array();
        for (const auto& c : vars) names_json.append(c.name);
        owned["coordinates"] = raw["coordinates"] = names_json;
        raw["id"] = "A" + std::to_string(number);
        for (size_t i = 0; i < n; ++i) owned["map"][names[i]] = show(map[i]);
        raw["map"] = owned["map"];
        owned["ambient_ideal"] = array();
        owned["fibre"] = array();
        owned["fibre"].append(show(sym[u_index[0]]));
        std::string nested, cells;
        for (size_t b = 0; b < B; ++b) {
            nested += (b ? " " : "") + label(node.blocks[b].flat);
            cells += (b ? " " : "") + std::to_string(node.blocks[b].cell);
        }
        owned["arrangement_chart"]["nested_set"] = nested;
        owned["arrangement_chart"]["cells"] = cells;

        std::vector<std::vector<Form>> region_forms(B), strict_forms(B);
        std::vector<std::vector<std::vector<Form>>> removed_forms(B);
        owned["region"] = array();
        for (size_t b = 1; b < B; ++b) owned["region"].append(show(sym[u_index[b]]));
        for (size_t b = 0; b < B; ++b)
            for (const auto& z : node.blocks[b].zeros) {
                const Form f = form(relative(z, b), b);
                if (zero(f)) continue;
                region_forms[b].push_back(f);
                owned["region"].append(show(form_expr(f, b)));
            }
        owned["removed"] = array();
        for (const auto& [g, a] : node.removed) {
            V ideal = array();
            std::vector<Form> forms;
            for (int j : flats[g].basis) {
                const Form f = form(relative(normals[j], a), a);
                if (zero(f)) continue;
                forms.push_back(f);
                ideal.append(show(form_expr(f, a)));
            }
            if (forms.empty()) throw std::logic_error("A removed arrangement locus has no equations.");
            removed_forms[a].push_back(std::move(forms));
            owned["removed"].append(ideal);
        }

        owned["components"] = array();
        raw["exceptional"] = array();
        auto component = [&](const std::string& id, int multiplicity, int nu, const std::string& equation) {
            V c;
            c["id"] = id;
            c["multiplicity"] = multiplicity;
            c["nu"] = nu;
            c["ideal"] = array();
            c["ideal"].append(equation);
            owned["components"].append(c);
        };
        for (size_t b = 0; b < B; ++b) {
            const int f = node.blocks[b].flat;
            const auto equation = show(sym[u_index[b]]);
            component(label(f), bits(flats[f].mask), flats[f].rank, equation);
            V e;
            e["id"] = label(f);
            e["total_multiplicity"] = bits(flats[f].mask);
            e["equation"] = equation;
            raw["exceptional"].append(e);
        }
        if (intrinsic) {
            raw["ambient_components"] = raw["exceptional"];
            raw["exceptional"] = array();
        }
        Q scalar = unit;
        std::string strict;
        std::vector<int> meets;  // blocks of the sheets that meet the owned part
        for (size_t j = 0; j < normals.size(); ++j) {
            const int a = smallest(node, Mask(1) << j);
            const Expr pi = relative(normals[j], a);
            // Certify the factorization: the linear form pulls back to the
            // monomial in the blocks containing it times its strict transform.
            Expr pulled;
            for (size_t i = 0; i < n; ++i)
                if (normals[j][i] != 0) pulled = pulled + scaled(map[i], normals[j][i]);
            if (pulled != u_product(a, false) * pi)
                throw std::logic_error("An arrangement chart equation fails its pullback identity.");
            const Form f = form(pi, a);
            if (zero(f)) throw std::logic_error("A strict transform contains an exceptional stratum.");
            if (pi.number()) {
                scalar *= pi.scalar();
                continue;
            }
            const auto equation = show(pi);
            component(sheet(j), 1, 1, equation);
            strict += "*(" + equation + ")";
            if (!zero(Form(f.begin(), f.end() - 1))) strict_forms[a].push_back(f);
            if (intrinsic) {
                // Does this sheet meet the owned part of its block? Only
                // then do its branches of the exceptional divisors appear
                // in the displayed chart.
                Span lin, aug;
                for (const auto& r : region_forms[a]) {
                    lin.add(Vec(r.begin(), r.end() - 1));
                    aug.add(r);
                }
                if (lin.contains(Vec(f.begin(), f.end() - 1)) && !aug.contains(f)) continue;
                aug.add(f);
                const bool excluded = std::any_of(
                    removed_forms[a].begin(), removed_forms[a].end(), [&](const std::vector<Form>& ideal) {
                        return std::all_of(ideal.begin(), ideal.end(), [&](const Form& g) { return aug.contains(g); });
                    });
                if (excluded) continue;
                meets.push_back(a);
                for (size_t b = 0; b < B; ++b) {
                    if (!(mask[b] >> j & 1)) continue;
                    V branch;
                    const auto parent_id = label(node.blocks[b].flat);
                    branch["id"] = parent_id + "." + sheet(j);
                    branch["ambient_divisor"] = parent_id;
                    branch["ideal"] = array();
                    branch["ideal"].append(show(sym[u_index[b]]));
                    branch["ideal"].append(equation);
                    branch["equation"] = show(sym[u_index[b]]) + ", " + equation;
                    raw["exceptional"].append(branch);
                }
            }
        }
        if (intrinsic && std::set<int>(meets.begin(), meets.end()).size() > 1)
            throw std::logic_error("Sheets in different blocks meet on an intrinsic arrangement chart.");
        for (size_t b = 0; b < B; ++b) check_block(region_forms[b], strict_forms[b], removed_forms[b]);
        const std::string scalar_text = scalar.get_str();
        if (strict.empty()) raw["strict_transform"] = scalar_text;
        else raw["strict_transform"] = (scalar == 1 ? strict.substr(1) : "(" + scalar_text + ")" + strict);
        return {owned, raw};
    }

    // ------------------------------------------------------------ nested sets

    // T is nested; is T with x nested? Every antichain containing x must have
    // its join outside the building set.
    bool compatible(const std::vector<int>& T, int x) {
        std::vector<int> other;
        for (int y : T) {
            const Mask a = flats[x].mask, b = flats[y].mask;
            if (y == x) return false;
            if (!inside(a, b) && !inside(b, a)) other.push_back(y);
        }
        const size_t k = other.size();
        for (uint32_t s = 1; s < (uint32_t(1) << k); ++s) {
            Mask join = flats[x].mask;
            bool antichain = true;
            for (size_t i = 0; i < k && antichain; ++i) {
                if (!(s >> i & 1)) continue;
                for (size_t j = i + 1; j < k; ++j)
                    if (s >> j & 1) {
                        const Mask a = flats[other[i]].mask, b = flats[other[j]].mask;
                        if (inside(a, b) || inside(b, a)) antichain = false;
                    }
                join |= flats[other[i]].mask;
            }
            if (antichain && building[flat_of(join)]) return false;
        }
        return true;
    }

    const std::map<int, long long>& mu(int f) {
        const auto found = moebius.find(f);
        if (found != moebius.end()) return found->second;
        std::vector<int> above;
        for (size_t x = 0; x < flats.size(); ++x)
            if (inside(flats[f].mask, flats[x].mask)) above.push_back(static_cast<int>(x));
        std::sort(above.begin(), above.end(), [&](int a, int b) { return flats[a].rank < flats[b].rank; });
        std::map<int, long long> values;
        for (int x : above) {
            if (x == f) {
                values[x] = 1;
                continue;
            }
            long long sum = 0;
            for (const auto& [y, value] : values)
                if (y != x && inside(flats[y].mask, flats[x].mask)) sum += value;
            values[x] = -sum;
        }
        return moebius[f] = std::move(values);
    }

    // The Euler characteristic of the complement, in the projective space of
    // functionals on A vanishing on F, of the hyperplanes of the normals in
    // A outside F: the sum of mu(F, X) (rank A - rank X) over F <= X < A.
    long long block_chi(int a, int f) {
        const auto key = std::make_pair(a, f);
        const auto found = blocks_chi.find(key);
        if (found != blocks_chi.end()) return found->second;
        long long chi = 0;
        for (const auto& [x, value] : mu(f))
            if (x != a && inside(flats[x].mask, flats[a].mask)) chi += value * (flats[a].rank - flats[x].rank);
        return blocks_chi[key] = chi;
    }

    long long stratum_chi(const std::vector<int>& T) {
        long long chi = 1;
        for (int a : T) {
            Mask children = 0;
            for (int c : T) {
                if (c == a || !inside(flats[c].mask, flats[a].mask)) continue;
                const bool maximal = std::none_of(T.begin(), T.end(), [&](int d) {
                    return d != a && d != c && inside(flats[c].mask, flats[d].mask) && inside(flats[d].mask, flats[a].mask);
                });
                if (maximal) children |= flats[c].mask;
            }
            chi *= block_chi(a, flat_of(children));
            if (!chi) return 0;
        }
        return chi;
    }

    // Every nested set of `elements` (in their order), with the fixed
    // elements included; `visit` sees each one.
    template <class Visit>
    void nested_sets(const std::vector<int>& elements, std::vector<int> fixed, Visit visit) {
        size_t count = 0;
        std::function<void(std::vector<int>&, size_t)> step = [&](std::vector<int>& T, size_t from) {
            if (++count > MAX_NESTED) throw Capped{};
            visit(T);
            for (size_t i = from; i < elements.size(); ++i) {
                if (!compatible(T, elements[i])) continue;
                T.push_back(elements[i]);
                step(T, i + 1);
                T.pop_back();
            }
        };
        step(fixed, 0);
    }

    std::vector<std::string> component_labels(const std::vector<int>& T) const {
        std::vector<std::pair<std::pair<int, int>, std::string>> keyed;
        for (int f : T) {
            if (flats[f].rank == 1 && position[f] < 0) {
                const int j = __builtin_ctz(flats[f].mask);
                keyed.push_back({{1, j}, sheet(static_cast<size_t>(j))});
            } else {
                keyed.push_back({{0, position[f]}, label(f)});
            }
        }
        std::sort(keyed.begin(), keyed.end());
        std::vector<std::string> out;
        for (auto& item : keyed) out.push_back(item.second);
        return out;
    }

    V strata() {
        std::vector<int> elements(order.begin() + 1, order.end());
        for (size_t j = 0; j < normals.size(); ++j) elements.push_back(index.at(Mask(1) << j));
        std::vector<std::pair<std::vector<std::string>, long long>> rows;
        nested_sets(elements, {top}, [&](const std::vector<int>& T) {
            const long long chi = stratum_chi(T);
            if (chi) rows.push_back({component_labels(T), chi});
        });
        std::map<std::string, size_t> rank_of;
        for (size_t k = 0; k < order.size(); ++k) rank_of[label(order[k])] = k;
        for (size_t j = 0; j < normals.size(); ++j) rank_of[sheet(j)] = order.size() + j;
        std::sort(rows.begin(), rows.end(), [&](const auto& a, const auto& b) {
            if (a.first.size() != b.first.size()) return a.first.size() < b.first.size();
            std::vector<size_t> x, y;
            for (const auto& s : a.first) x.push_back(rank_of[s]);
            for (const auto& s : b.first) y.push_back(rank_of[s]);
            return x < y;
        });
        V out = array();
        for (const auto& [components, chi] : rows) {
            V row;
            row["components"] = array();
            for (const auto& c : components) row["components"].append(c);
            row["euler_characteristic"] = Json::Int64(chi);
            out.append(row);
        }
        return out;
    }

    V complex() {
        V result;
        result["status"] = "complete";
        result["convention"] =
            intrinsic ? "Exceptional divisor on the smooth strict transform in the germ over the origin over Qbar."
                      : "Ambient exceptional divisor in the germ over the origin over Qbar.";
        V vertices = array(), cells = array();
        // Each cell is a nested set of at least two blown-up flats, on one
        // sheet in the intrinsic mode. Its faces omit one vertex each.
        std::map<std::vector<std::string>, std::string> ids;
        std::vector<std::vector<std::string>> simplices;
        auto collect = [&](const std::vector<int>& elements, const std::vector<int>& fixed, const std::string& suffix) {
            nested_sets(elements, fixed, [&](const std::vector<int>& T) {
                std::vector<int> J;
                for (int f : T)
                    if (position[f] >= 0) J.push_back(f);
                if (J.size() < 2) return;
                std::sort(J.begin(), J.end(), [&](int a, int b) { return position[a] < position[b]; });
                std::vector<std::string> names_of;
                for (int f : J) names_of.push_back(label(f) + suffix);
                simplices.push_back(std::move(names_of));
            });
        };
        if (intrinsic) {
            for (int f : order)
                for (size_t j = 0; j < normals.size(); ++j)
                    if (flats[f].mask >> j & 1) {
                        V v;
                        v["id"] = label(f) + "." + sheet(j);
                        v["dimension"] = static_cast<int>(n) - 2;
                        v["ambient_divisor"] = label(f);
                        vertices.append(v);
                    }
            for (size_t j = 0; j < normals.size(); ++j) {
                std::vector<int> elements;
                for (int f : order)
                    if (flats[f].mask >> j & 1) elements.push_back(f);
                collect(elements, {index.at(Mask(1) << j)}, "." + sheet(j));
            }
        } else {
            for (int f : order) {
                V v;
                v["id"] = label(f);
                v["dimension"] = static_cast<int>(n) - 1;
                vertices.append(v);
            }
            collect(order, {}, "");
        }
        std::stable_sort(simplices.begin(), simplices.end(),
                         [](const auto& a, const auto& b) { return a.size() < b.size(); });
        for (const auto& s : simplices) {
            const std::string id = "C" + std::to_string(ids.size() + 1);
            ids[s] = id;
            V cell;
            cell["id"] = id;
            cell["dimension"] = static_cast<int>(s.size()) - 1;
            cell["vertices"] = array();
            for (const auto& v : s) cell["vertices"].append(v);
            if (s.size() == 2) {
                cell["faces"] = cell["vertices"];
            } else {
                cell["faces"] = array();
                for (size_t i = 0; i < s.size(); ++i) {
                    auto face = s;
                    face.erase(face.begin() + static_cast<long>(i));
                    cell["faces"].append(ids.at(face));
                }
            }
            cells.append(cell);
        }
        result["vertices"] = vertices;
        result["cells"] = cells;
        return result;
    }

    V equation(const Vec& v) const {
        atlas::local::Polynomial f;
        for (size_t i = 0; i < n; ++i) {
            if (v[i] == 0) continue;
            Powers e(n);
            e[i] = 1;
            f[e] = v[i];
        }
        return atlas::local::format_polynomial(f, names);
    }

    V build() {
        lattice();
        if (flats[top].rank != static_cast<int>(n)) return {};  // a cylinder over a smaller arrangement
        building_set();
        // Each nested set of blown-up flats through the origin is the set of
        // exceptional divisors at some point of the fibre, and the chart
        // owning that point has this nested set. Too many of them decline
        // before any chart is built.
        size_t lower = 0;
        nested_sets(std::vector<int>(order.begin() + 1, order.end()), {top}, [&](const std::vector<int>&) {
            if (++lower > chart_limit) throw Capped{};
        });
        for (size_t p = 0; p < n; ++p) {
            Node root;
            Block block;
            block.flat = top;
            block.pivot = Vec(n);
            block.pivot[p] = 1;
            block.cell = static_cast<int>(p);
            for (size_t z = 0; z < p; ++z) {
                Vec e(n);
                e[z] = 1;
                block.zeros.push_back(e);
                block.kernel.add(e);
            }
            root.blocks.push_back(std::move(block));
            grow(std::move(root), 1);
        }
        V result, owned = array(), raw = array();
        for (size_t i = 0; i < nodes.size(); ++i) {
            auto [o, r] = chart(nodes[i], i + 1);
            owned.append(std::move(o));
            raw.append(std::move(r));
        }
        V steps = array(), data = array();
        for (int f : order) {
            V step;
            step["id"] = label(f);
            step["type"] = "blowup";
            step["center"] = f == top ? "origin" : "strict transform of an intersection flat";
            step["ideal"] = array();
            if (f == top)
                for (const auto& name : names) step["ideal"].append(name);
            else
                for (int j : flats[f].basis) step["ideal"].append(equation(normals[j]));
            step["hyperplanes"] = array();
            for (size_t j = 0; j < normals.size(); ++j)
                if (flats[f].mask >> j & 1) step["hyperplanes"].append(sheet(j));
            steps.append(step);
            V row;
            row["component"] = label(f);
            row["multiplicity"] = bits(flats[f].mask);
            row["nu"] = flats[f].rank;
            data.append(row);
        }
        for (size_t j = 0; j < normals.size(); ++j) {
            V row;
            row["component"] = sheet(j);
            row["multiplicity"] = 1;
            row["nu"] = 1;
            row["equation"] = equation(normals[j]);
            data.append(row);
        }
        result["charts"] = raw;
        result["atlas"] = owned;
        result["steps"] = steps;
        result["dual_complex"] = complex();
        result["numerical_data"] = data;
        result["strata"] = strata();
        result["building_set"] = intrinsic ? "all flats of rank at least two" : "irreducible flats and the origin";
        result["unit_at_origin"] = unit.get_str();
        return result;
    }
};

}  // namespace

namespace atlas {
Json::Value wonderful_arrangement(const Json::Value& request) {
    std::vector<std::string> names;
    for (const auto& name : request["variables"]) names.push_back(name.asString());
    if (names.size() < 4 || names.size() > 8) return {};
    const local::Polynomial f = sparse_json::read_terms(request["terms"], names.size());
    mpq_class unit;
    const auto factors = arrangement_hyperplanes(f, names.size(), static_cast<int>(names.size()) + 1, &unit);
    if (factors.empty()) return {};
    Arrangement a;
    a.n = names.size();
    a.names = names;
    a.unit = unit;
    a.intrinsic = request["intrinsic"].asBool();
    if (request.isMember("chart_limit"))
        a.chart_limit = std::min<size_t>(request["chart_limit"].asUInt64(), HARD_CHARTS);
    // The product of the unit and the hyperplanes is the input polynomial.
    local::Polynomial product{{local::Powers(names.size()), unit}};
    for (const auto& [factor, multiplicity] : factors) {
        std::vector<mpq_class> normal(names.size());
        for (const auto& [e, c] : factor)
            normal[static_cast<size_t>(std::find(e.begin(), e.end(), 1) - e.begin())] = c;
        a.normals.push_back(normal);
        local::Polynomial next;
        for (const auto& [e1, c1] : product)
            for (const auto& [e2, c2] : factor) {
                local::Powers e(e1.size());
                for (size_t i = 0; i < e.size(); ++i) e[i] = e1[i] + e2[i];
                next[e] += c1 * c2;
            }
        for (auto it = next.begin(); it != next.end();) it = it->second == 0 ? next.erase(it) : std::next(it);
        product = std::move(next);
    }
    if (product != f) throw std::logic_error("The hyperplane factors do not recover the arrangement.");
    std::sort(a.normals.begin(), a.normals.end());
    try {
        return a.build();
    } catch (const Capped&) {
        return {};
    }
}
}  // namespace atlas
