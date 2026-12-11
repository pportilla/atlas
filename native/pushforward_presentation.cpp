// A presentation matrix and the Fitting ideals of the pushforward f_* O of a
// finite polynomial map f = (f_1..f_p) : QQ^n -> QQ^p.
//
// This is a port of the global level (level B) of FiniteMapGlobal.lib
// (GlobPushforward, GlobFitting) with the generators and relations of
// FiniteMapRep.lib (FiniteMapGens, step 2), for a regular source: no source
// ideal I, coefficients in QQ, and all p target coordinates T_1..T_p used at
// once (no change of target coordinates and no separate multiplication
// matrices).
//
// A = QQ[x] is a module over QQ[T] with T_i acting as f_i.
//
// 1. G = the reduced Groebner basis of J = (T_i - f_i) in QQ[x, T] for the
//    lexicographic order with every x above every T (an order whose x-block
//    comes first). A = QQ[x, T]/J.
// 2. L1 = the leading monomials of G that are free of T. S = the x-monomials
//    outside (L1). S is finite iff a pure power of every x_i is in L1, iff A
//    is a finitely generated QQ[T]-module; then S generates it: the standard
//    monomials of J are the s*T^b with s in S that lie outside the leading
//    ideal, and they are a QQ-basis of A.
// 3. F = sum_{s in S} QQ[T] s. The module of relations among S is J cap F.
//    For a monomial m = s*T^c of F in the leading ideal in(J), m - NF(m) lies
//    in J, and NF(m) is a combination of standard monomials, all of them in
//    F. So m - NF(m) is in J cap F with leading monomial m, in(J cap F) =
//    in(J) cap F, and the vectors T^c e_s - NF(s*T^c), for s in S and T^c a
//    minimal generator of {T^c : s*T^c in in(J)}, are a Groebner basis of
//    J cap F. Those T^c come from the elements of G whose leading monomial
//    x^a T^c involves T and has x^a | s. The COLUMNS of the matrix are these
//    relations, the rows are indexed by S.
// 4. Reduction: an entry that is a nonzero constant is a unit of QQ[T]. A
//    column operation clears its row, and the row and the column are removed
//    (the generator of that row is a combination of the others). Only
//    constants are used as pivots, so the result presents the same module
//    over QQ[T], at every point of the target, not only at the origin. Zero
//    columns are dropped. (FiniteMapGlobal also eliminates entries that are
//    units only at the origin; that local reduction is not ported.)
// 5. Fitting ideals: F_j = the ideal of the minors of size r - j of the
//    reduced matrix with r rows (QQ[T] if r - j <= 0, 0 if there are fewer
//    columns), returned as a reduced Groebner basis in QQ[T]. They do not
//    depend on the presentation. F_0 defines the image with its Fitting
//    structure, V(F_j) the points with at least j + 1 preimages counted with
//    multiplicity.
//
// If S is infinite the map is not finite over QQ[T] and no presentation is
// returned. A germ can be finite at the origin without the polynomial map
// being finite; levels C and D of FiniteMapGlobal.lib (local orders on the
// target) cover that case and are not ported.

#include "pushforward_presentation.hpp"
#include "local_io.hpp"
#include "local_monomial.hpp"
#include "primary_decomposition.hpp"

#include <algorithm>
#include <chrono>
#include <functional>
#include <map>
#include <stdexcept>

namespace atlas::local {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Polynomial keys are exponent vectors compared lexicographically with the
// first variable most significant: the last term of the map is the leading
// term of the lexicographic order x_1 > ... > x_n > T_1 > ... > T_p.
const Powers& head(const Polynomial& f) { return f.rbegin()->first; }

void add_scaled(Polynomial& target, const Polynomial& g, const Powers& shift, const mpq_class& factor) {
    for (const auto& [e, c] : g) {
        Powers m = e;
        for (size_t i = 0; i < m.size(); ++i) m[i] += shift[i];
        auto [at, fresh] = target.try_emplace(std::move(m), 0);
        at->second += factor * c;
        if (at->second == 0) target.erase(at);
    }
}

// The normal form of h modulo the Groebner basis G in the lexicographic order.
Polynomial normal_form(Polynomial h, const Basis& G) {
    Polynomial rest;
    while (!h.empty()) {
        const auto lead = std::prev(h.end());
        const Polynomial* divisor = nullptr;
        for (const auto& g : G)
            if (monomial_divides(head(g), lead->first)) { divisor = &g; break; }
        if (!divisor) {
            rest.insert(*lead);
            h.erase(lead);
            continue;
        }
        Powers shift = lead->first;
        for (size_t i = 0; i < shift.size(); ++i) shift[i] -= head(*divisor)[i];
        const mpq_class factor = -lead->second / divisor->rbegin()->second;
        add_scaled(h, *divisor, shift, factor);
    }
    return rest;
}

bool zero_from(const Powers& e, size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) if (e[i] != 0) return false;
    return true;
}

using Column = std::vector<Polynomial>;  // entries in QQ[T], one per row

bool constant(const Polynomial& f) {
    return f.size() == 1 && zero_from(f.begin()->first, 0, f.begin()->first.size());
}

Polynomial sum(Polynomial a, const Polynomial& b, const mpq_class& factor = 1) {
    for (const auto& [e, c] : b) {
        auto [at, fresh] = a.try_emplace(e, 0);
        at->second += factor * c;
        if (at->second == 0) a.erase(at);
    }
    return a;
}

size_t terms(const Column& column) {
    size_t n = 0;
    for (const auto& f : column) n += f.size();
    return n;
}

// Binomial coefficient, saturated at limit + 1.
size_t choose(size_t n, size_t k, size_t limit) {
    if (k > n) return 0;
    k = std::min(k, n - k);
    size_t value = 1;
    for (size_t i = 1; i <= k; ++i) {
        value = value * (n - k + i) / i;
        if (value > limit) return limit + 1;
    }
    return value;
}

void subsets(size_t total, size_t size, const std::function<void(const std::vector<size_t>&)>& visit) {
    std::vector<size_t> pick(size);
    for (size_t i = 0; i < size; ++i) pick[i] = i;
    if (size > total) return;
    while (true) {
        visit(pick);
        size_t i = size;
        while (i > 0 && pick[i - 1] == total - size + i - 1) --i;
        if (i == 0) return;
        ++pick[i - 1];
        for (size_t j = i; j < size; ++j) pick[j] = pick[j - 1] + 1;
    }
}

// The minors of the chosen rows on every set of |rows| columns: Laplace
// expansion along the rows, sharing the minors of the first rows.
void row_minors(const std::vector<Column>& columns, const std::vector<size_t>& rows, size_t p, Basis& out) {
    std::map<std::vector<size_t>, Polynomial> level;
    level[{}] = Polynomial{{Powers(p), mpq_class(1)}};
    for (size_t t = 0; t < rows.size(); ++t) {
        std::map<std::vector<size_t>, Polynomial> next;
        for (const auto& [chosen, minor] : level) {
            if (minor.empty()) continue;
            for (size_t c = 0; c < columns.size(); ++c) {
                if (std::binary_search(chosen.begin(), chosen.end(), c)) continue;
                const Polynomial& entry = columns[c][rows[t]];
                if (entry.empty()) continue;
                std::vector<size_t> extended = chosen;
                const auto at = std::upper_bound(extended.begin(), extended.end(), c);
                // The new column enters row t; it stands after (extended.end() - at) chosen columns.
                const bool negative = (extended.end() - at) % 2 != 0;
                extended.insert(at, c);
                Polynomial product = primary::multiply(minor, entry);
                auto& slot = next[extended];
                slot = sum(std::move(slot), product, negative ? -1 : 1);
            }
        }
        level.swap(next);
    }
    for (auto& [chosen, minor] : level)
        if (!minor.empty()) out.push_back(std::move(minor));
}

}  // namespace

Json::Value pushforward_presentation(const Basis& f, const std::vector<std::string>& names,
                                     const PushforwardOptions& options) {
    if (f.empty() || names.empty())
        throw std::invalid_argument("Provide at least one source coordinate and one map component.");
    const auto started = Clock::now();
    const size_t n = names.size(), p = f.size(), width = n + p;

    // Target names that no source coordinate uses.
    std::string prefix = "T";
    while (std::any_of(names.begin(), names.end(), [&](const std::string& name) {
        return name.compare(0, prefix.size(), prefix) == 0;
    })) prefix += "_";
    std::vector<std::string> target;
    for (size_t i = 0; i < p; ++i) target.push_back(prefix + std::to_string(i + 1));

    Json::Value result(Json::objectValue), phases(Json::objectValue);
    result["method"] = "groebner_lex";
    result["type"] = "pushforward-presentation";
    result["scope"] = "global";
    result["source_dimension"] = Json::UInt64(n);
    result["target_dimension"] = Json::UInt64(p);
    for (const auto& name : target) result["target_variables"].append(name);
    auto finish = [&](const char* status, const std::string& reason) {
        result["status"] = status;
        result["finite"] = std::string(status) == "finite";
        if (!reason.empty()) result["reason"] = reason;
        result["phases_ms"] = phases;
        result["elapsed_ms"] = ms_since(started);
        return result;
    };

    // 1. The graph ideal J = (T_i - f_i) and its reduced lexicographic basis.
    auto start = Clock::now();
    Basis J;
    for (size_t i = 0; i < p; ++i) {
        Polynomial g;
        for (const auto& [e, c] : f[i]) {
            Powers m(width);
            for (size_t v = 0; v < n; ++v) m[v] = e[v];
            g[m] = -c;
        }
        Powers t(width);
        t[n + i] = 1;
        g[t] += 1;
        if (g[t] == 0) g.erase(t);
        J.push_back(std::move(g));
    }
    const Basis G = primary::reduced(J, width, true);
    phases["groebner"] = ms_since(start);
    result["groebner_size"] = Json::UInt64(G.size());

    // 2. The generators S: the x-monomials outside the leading monomials free of T.
    start = Clock::now();
    std::vector<Powers> pure;      // x-parts of the heads free of T
    std::vector<const Polynomial*> mixed;
    for (const auto& g : G) {
        if (zero_from(head(g), n, width)) pure.emplace_back(head(g).begin(), head(g).begin() + n);
        else mixed.push_back(&g);
    }
    std::vector<mpz_class> bound(n, -1);
    for (const auto& e : pure) {
        size_t support = 0, axis = 0;
        for (size_t i = 0; i < n; ++i) if (e[i] != 0) { ++support; axis = i; }
        if (support == 1 && (bound[axis] < 0 || e[axis] < bound[axis])) bound[axis] = e[axis];
        if (support == 0) return finish("not_finite", "The graph ideal is the unit ideal.");
    }
    for (size_t i = 0; i < n; ++i)
        if (bound[i] < 0)
            return finish("not_finite", "The source ring is not a finitely generated module over the polynomial ring "
                          "of the target: " + names[i] + " is not integral over it. A germ that is finite only at "
                          "the origin needs a local order on the target, which this method does not use.");
    mpz_class box = 1;
    for (size_t i = 0; i < n; ++i) {
        box *= bound[i];
        if (box > 4000000) return finish("no_answer", "The box of candidate generators has more than 4000000 monomials.");
    }
    std::vector<Powers> S;
    {
        Powers e(n);
        while (true) {
            if (std::none_of(pure.begin(), pure.end(), [&](const Powers& h) { return monomial_divides(h, e); }))
                S.push_back(e);
            size_t i = 0;
            while (i < n) {
                ++e[i];
                if (e[i] < bound[i]) break;
                e[i] = 0;
                ++i;
            }
            if (i == n) break;
        }
    }
    std::stable_sort(S.begin(), S.end(), [](const Powers& a, const Powers& b) {
        const mpz_class da = total_degree(a), db = total_degree(b);
        return da != db ? da < db : a > b;
    });
    if (S.size() > options.max_generators)
        return finish("no_answer", "The module needs " + std::to_string(S.size()) + " generators, more than "
                      + std::to_string(options.max_generators) + ".");
    std::map<Powers, size_t> index;
    for (size_t i = 0; i < S.size(); ++i) index[S[i]] = i;
    phases["generators"] = ms_since(start);

    // 3. The relations T^c e_s - NF(s T^c).
    start = Clock::now();
    std::vector<Column> columns;
    for (size_t si = 0; si < S.size(); ++si) {
        const Powers& s = S[si];
        std::vector<std::pair<Powers, const Polynomial*>> corners;  // T-exponent and the element of G
        for (const Polynomial* g : mixed) {
            Powers a(head(*g).begin(), head(*g).begin() + n);
            if (!monomial_divides(a, s)) continue;
            corners.push_back({Powers(head(*g).begin() + n, head(*g).end()), g});
        }
        for (size_t i = 0; i < corners.size(); ++i) {
            bool minimal = true;
            for (size_t j = 0; j < corners.size() && minimal; ++j)
                if (j != i && monomial_divides(corners[j].first, corners[i].first)
                    && (corners[j].first != corners[i].first || j < i)) minimal = false;
            if (!minimal) continue;
            const Polynomial& g = *corners[i].second;
            // h = (s/x^a) g/lc(g) = s T^c + tail, and s T^c + NF(tail) lies in J cap F.
            Powers shift(width);
            for (size_t v = 0; v < n; ++v) shift[v] = s[v] - head(g)[v];
            Polynomial h;
            add_scaled(h, g, shift, 1 / g.rbegin()->second);
            h.erase(std::prev(h.end()));
            const Polynomial rest = normal_form(std::move(h), G);
            Column column(S.size());
            column[si][corners[i].first] = 1;
            for (const auto& [e, c] : rest) {
                const auto row = index.find(Powers(e.begin(), e.begin() + n));
                if (row == index.end()) throw std::logic_error("pushforward: a standard monomial lies outside the generators.");
                auto& entry = column[row->second];
                auto [at, fresh] = entry.try_emplace(Powers(e.begin() + n, e.end()), 0);
                at->second += c;
                if (at->second == 0) entry.erase(at);
            }
            columns.push_back(std::move(column));
        }
    }
    phases["relations"] = ms_since(start);
    result["generators_before_reduction"] = Json::UInt64(S.size());
    result["relations_before_reduction"] = Json::UInt64(columns.size());

    // 4. Constant entries are units of QQ[T]: remove their row and column.
    start = Clock::now();
    std::vector<bool> kept(S.size(), true);
    while (true) {
        size_t best = columns.size(), row = 0, size = 0;
        for (size_t c = 0; c < columns.size(); ++c) {
            const size_t count = terms(columns[c]);
            if (best != columns.size() && count >= size) continue;
            for (size_t r = 0; r < S.size(); ++r)
                if (kept[r] && constant(columns[c][r])) { best = c; row = r; size = count; break; }
        }
        if (best == columns.size()) break;
        const Column pivot = std::move(columns[best]);
        columns.erase(columns.begin() + best);
        const mpq_class unit = pivot[row].begin()->second;
        for (auto& column : columns) {
            if (column[row].empty()) continue;
            const Polynomial factor = column[row];
            for (size_t r = 0; r < S.size(); ++r) {
                if (!kept[r] || pivot[r].empty()) continue;
                column[r] = sum(std::move(column[r]), primary::multiply(factor, pivot[r]), -1 / unit);
            }
        }
        kept[row] = false;
    }
    std::vector<size_t> rows;
    for (size_t r = 0; r < S.size(); ++r) if (kept[r]) rows.push_back(r);
    columns.erase(std::remove_if(columns.begin(), columns.end(), [&](const Column& column) {
        return std::all_of(rows.begin(), rows.end(), [&](size_t r) { return column[r].empty(); });
    }), columns.end());
    phases["reduction"] = ms_since(start);

    std::vector<std::string> source_names(names.begin(), names.end());
    for (size_t r : rows) {
        Polynomial s{{S[r], mpq_class(1)}};
        result["generators"].append(format_polynomial(s, source_names));
    }
    if (rows.empty()) result["generators"] = Json::Value(Json::arrayValue);
    Json::Value matrix(Json::arrayValue);
    for (size_t r : rows) {
        Json::Value line(Json::arrayValue);
        for (const auto& column : columns) line.append(format_polynomial(column[r], target));
        matrix.append(line);
    }
    result["matrix"] = matrix;
    result["rows"] = Json::UInt64(rows.size());
    result["columns"] = Json::UInt64(columns.size());

    // 5. Fitting ideals.
    start = Clock::now();
    Json::Value fitting(Json::arrayValue);
    for (unsigned j = 0; j < options.fitting_indices; ++j) {
        Json::Value ideal(Json::objectValue);
        ideal["index"] = j;
        ideal["generators"] = Json::Value(Json::arrayValue);
        if (j >= rows.size()) {
            ideal["generators"].append("1");
            fitting.append(ideal);
            break;  // every later Fitting ideal is the unit ideal too
        }
        const size_t k = rows.size() - j;
        if (k > columns.size()) { fitting.append(ideal); continue; }  // the zero ideal
        const size_t row_sets = choose(rows.size(), k, options.max_minors);
        const size_t column_sets = choose(columns.size(), k, options.max_minors);
        if (row_sets > options.max_minors || column_sets > options.max_minors
            || row_sets * column_sets > options.max_minors) {
            ideal.removeMember("generators");
            ideal["skipped"] = "More than " + std::to_string(options.max_minors) + " minors of size " + std::to_string(k) + ".";
            fitting.append(ideal);
            continue;
        }
        Basis minors;
        subsets(rows.size(), k, [&](const std::vector<size_t>& pick) {
            std::vector<size_t> chosen;
            for (size_t i : pick) chosen.push_back(rows[i]);
            row_minors(columns, chosen, p, minors);
        });
        ideal["minors"] = Json::UInt64(minors.size());
        const Basis basis = minors.empty() ? Basis() : primary::reduced(minors, p, false);
        for (const auto& g : basis) ideal["generators"].append(format_polynomial(g, target));
        fitting.append(ideal);
    }
    result["fitting_ideals"] = fitting;
    phases["fitting"] = ms_since(start);
    return finish("finite", "");
}

}  // namespace atlas::local
