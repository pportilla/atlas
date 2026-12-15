// Exact left Gröbner bases for Bernstein–Sato polynomials and local root tests.
#include "monodromy_weyl.hpp"
#include "bernstein_factors.hpp"
#include "device_rational.hpp"
#include "primary_decomposition.hpp"
#include "local_io.hpp"
#include "resolution_tangents.hpp"
#include "sparse_flint.hpp"
#include <algorithm>
#include <numeric>
#include <set>
#include <queue>

namespace atlas::monodromy_weyl {
using sparse_json::Z;
namespace {
using namespace sparse_json;
using bernstein::rational_power;

// Ordered products u^a s^b d^j x^i, with [s,u]=u and [d_i,x_j]=delta_ij.
// After eliminating u the remaining parameter is central.
struct Monomial {
    Powers e;
    Z block, parameter, total;
    bool operator_first = false;
};
struct Order {
    bool operator()(const Monomial& a, const Monomial& b) const {
        if (a.operator_first != b.operator_first) return a.operator_first < b.operator_first;
        int c = cmp(a.block, b.block);
        if (c) return c < 0;
        c = cmp(a.parameter, b.parameter);
        if (c) return c < 0;
        if (a.operator_first) {
            // Compare d in graded reverse lexicographic order before x.
            const size_t first_derivative = a.e.size()/2 + 1;
            for (size_t j = a.e.size(); j-- > first_derivative;) {
                c = cmp(a.e[j], b.e[j]);
                if (c) return c > 0;
            }
        }
        c = cmp(a.total, b.total);
        if (c) return c < 0;
        for (size_t i = a.e.size(); i-- > 0;) {
            c = cmp(a.e[i], b.e[i]);
            if (c) return c > 0;
        }
        return false;
    }
};
using Poly = std::map<Monomial, Q, Order>;

bool divides(const Powers& a, const Powers& b) {
    for (size_t i = 0; i < a.size(); ++i) if (a[i] > b[i]) return false;
    return true;
}
Powers quotient(Powers a, const Powers& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] -= b[i];
    return a;
}
void add(Poly& p, Monomial m, const Q& c) {
    if (!c) return;
    auto [it, inserted] = p.try_emplace(std::move(m), c);
    if (!inserted) {
        it->second += c;
        if (!it->second) p.erase(it);
    }
}
struct Pair {
    Z filtration, degree;
    size_t i, j;
    bool operator<(const Pair& b) const {
        return std::tie(filtration, degree, j, i) < std::tie(b.filtration, b.degree, b.j, b.i);
    }
};
// With a nonempty trace, each reduction records the signed left
// multiples added to the input. The rows form a triangular system.
struct Use {
    size_t index;
    Powers multiplier;
    Q scale;
};
using Trace = std::vector<Use>;
using History = std::vector<Trace>;

struct BasisState {
    std::vector<Poly> rows;
    std::vector<std::vector<bool>> done;
    std::set<Pair> queue;
};

class Ring {
public:
    enum class Mode { Graph, Central, Taylor };
    size_t n;
    Mode mode;
    Z precision; // Taylor mode alone uses Q[s]/(s^precision).
    // Optional Taylor tests and symbol lifts use a work limit.
    // The full graph elimination is the exact fallback for either.
    size_t* remaining = nullptr;
    struct UseGlobal {};
    Row point;
    Ring(size_t width, Mode order, Z k = 0) : n(width), mode(order), precision(std::move(k)) {}
    Powers one() const { return Powers(2 + 2*n); }
    Monomial monomial(Powers e) const {
        Z total = 0, block = 0;
        for (size_t i = 0; i < e.size(); ++i) {
            total += e[i];
            if (i >= 2+n) block += e[i];
        }
        // In the graph order eliminate u, then give s priority over
        // total degree. After eliminating u this still orders D[s].
        Z parameter = e[1];
        if (mode == Mode::Taylor) {
            // Lowest Taylor order first, then eliminate derivatives. At
            // finite precision this is well ordered. A multiple killing
            // the leading term by truncation kills the whole row.
            parameter = block;
            block = -e[1];
        } else if (mode == Mode::Central) {
            parameter = block;
            block = e[1];
            return {std::move(e), std::move(block), std::move(parameter), std::move(total), true};
        } else block = e[0];
        return {std::move(e), std::move(block), std::move(parameter), std::move(total)};
    }

    // Move derivatives to the left using x d = d x - 1. This keeps
    // left derivative multiples of polynomial rows sparse. For the
    // graph generators use s^a u^b = u^b(s+b)^a.
    // Expand only axes with a nontrivial commutation.
    void multiply(Poly& out, const Powers& left, const Monomial& right, const Q& scale) const {
        const Powers& r = right.e;
        if (mode == Mode::Taylor && left[1] + r[1] >= precision) return;
        if (remaining) {
            const size_t cost = mpz_size(scale.get_num_mpz_t()) + mpz_size(scale.get_den_mpz_t());
            if (*remaining < cost) throw UseGlobal{};
            *remaining -= cost;
        }
        Powers e = left;
        for (size_t j = 0; j < e.size(); ++j) e[j] += r[j];
        auto expand = [&](auto&& self, size_t i, const Q& coeff) -> void {
            while (i < n && (!left[2+i] || !r[2+n+i])) ++i;
            if (i == n) {
                add(out, monomial(e), coeff);
                if (left[1] && r[0]) {
                    Q c = coeff;
                    for (Z k = 1; k <= left[1]; ++k) {
                        --e[1];
                        c *= (left[1] - k + 1) * r[0];
                        c /= k;
                        add(out, monomial(e), c);
                    }
                    e[1] += left[1];
                }
                return;
            }
            self(self, i+1, coeff);
            const size_t x = 2+i, d = 2+n+i;
            const Z& bound = std::min(left[x], r[d]);
            Q c = coeff;
            for (Z k = 1; k <= bound; ++k) {
                --e[x]; --e[d];
                c *= -(left[x] - k + 1) * (r[d] - k + 1);
                c /= k;
                self(self, i+1, c);
            }
            e[x] += bound;
            e[d] += bound;
        };
        expand(expand, 0, scale);
    }
    void multiple(Poly& out, const Powers& m, const Poly& p, const Q& c) const {
        for (const auto& [term, value] : p) multiply(out, m, term, c * value);
    }
    std::vector<Poly>::const_iterator reducer_for(const Powers& term,
                                                   const std::vector<Poly>& gs) const {
        auto reducer = gs.end();
        for (auto g = gs.begin(); g != gs.end(); ++g) {
            if (reducer != gs.end() && g->size() > reducer->size()) continue;
            if (!divides(g->rbegin()->first.e,term)) continue;
            reducer = g;
            if (mode != Mode::Central) break;
        }
        return reducer;
    }
    Poly normal_form(Poly p, const std::vector<Poly>& gs, Trace* trace = nullptr) const {
        Poly remainder;
        while (!p.empty()) {
            auto it = std::prev(p.end());
            const auto reducer = reducer_for(it->first.e,gs);
            if (reducer == gs.end()) {
                remainder.insert(p.extract(it));
            } else {
                auto m = quotient(it->first.e, reducer->rbegin()->first.e);
                const Q c = -it->second; // reducers are monic
                multiple(p, m, *reducer, c);
                if (trace) trace->push_back({size_t(reducer - gs.begin()), std::move(m), c});
            }
        }
        return remainder;
    }
    // In the central order the operator monomial s^a d^b precedes
    // every coordinate. Left multiplication by a polynomial can
    // only change its coefficient and produce lower operator terms.
    bool same_operator(const Powers& a, const Powers& b) const {
        return a[1] == b[1] && std::equal(a.begin()+2+n, a.end(), b.begin()+2+n);
    }
    bool operator_divides(const Powers& a, const Powers& b) const {
        if (a[1] > b[1]) return false;
        for (size_t j = 2+n; j < a.size(); ++j) if (a[j] > b[j]) return false;
        return true;
    }
    Terms leading_coefficient(const Poly& p) const {
        Terms result;
        const auto& op = p.rbegin()->first.e;
        for (auto it = p.rbegin(); it != p.rend() && same_operator(it->first.e, op); ++it) {
            const auto& e = it->first.e;
            result.emplace(Powers(e.begin()+2, e.begin()+2+n), it->second);
        }
        return result;
    }

    Terms local_multiplier(const Poly& p, const std::vector<Poly>& gs, const Row& point) const {
        const auto& op = p.rbegin()->first.e;
        std::vector<Terms> ideal;
        for (const auto& g : gs) {
            if (!operator_divides(g.rbegin()->first.e, op)) continue;
            auto coeff = leading_coefficient(g);
            if (bernstein::is_unit(coeff, point)) return coeff;
            ideal.push_back(std::move(coeff));
        }
        // The leading coefficient c reduces locally iff (ideal : c)
        // contains a unit. Compute generators by dividing the elements
        // of the intersection with (c) by c.
        const auto c = leading_coefficient(p);
        if (ideal.empty() || bernstein::is_unit(c, point)) return {};
        for (const auto& v : primary::intersection_grevlex(ideal, {c}, n)) {
            auto h = primary::divides(v, c, n);
            if (!h) throw std::logic_error("Invalid polynomial intersection.");
            if (bernstein::is_unit(*h, point)) return std::move(*h);
        }
        return {};
    }

    bool local_zero(Poly p, const std::vector<Poly>& gs, const Row& point) const {
        while (!p.empty()) {
            const auto h = local_multiplier(p, gs, point);
            if (h.empty()) return false;
            Poly product;
            for (const auto& [e, c] : h) {
                auto m = one();
                std::copy(e.begin(), e.end(), m.begin()+2);
                multiple(product, m, p, c);
            }
            auto q = normal_form(std::move(product), gs);
            if (!q.empty() && same_operator(q.rbegin()->first.e, p.rbegin()->first.e))
                throw std::logic_error("A local coefficient reduction did not descend.");
            p = std::move(q);
        }
        return true;
    }

    // A unit in the coefficient of lowest Taylor degree remains a
    // unit after adjoining the higher, nilpotent differential terms.
    bool taylor_unit(const Poly& p) const {
        const auto& m = p.rbegin()->first;
        if (m.parameter != 0) return false;
        Q value = 0;
        for (auto it = p.rbegin(); it != p.rend() && it->first.block == m.block; ++it) {
            Q term = it->second;
            for (size_t j = 0; term && j < n; ++j)
                if (it->first.e[2+j]) term *= rational_power(point[j], it->first.e[2+j]);
            value += term;
        }
        return value != 0;
    }

    // Completed critical pairs give the Buchberger chain criterion in these
    // PBW algebras: commutation preserves the leading product and lowers
    // every correction term. Degree ordering is only a scheduling choice.
    // A selected root can sometimes be excluded by relations found
    // while the graph basis is still incomplete. Retain all unfinished
    // pairs so a failed probe costs no repeated graph eliminations.
    bool extend(BasisState& state, std::vector<Poly> input, History* history, bool pause,
                History* relations = nullptr, bool track_inputs = false) const {
        Trace trace;
        auto& gs = state.rows;
        auto& done = state.done;
        auto& queue = state.queue;
        auto append = [&](Poly p) {
            p = normal_form(std::move(p), gs, history ? &trace : nullptr);
            if (p.empty()) {
                if (relations) relations->emplace_back().swap(trace);
                trace.clear();
                return false;
            }
            if (mode == Mode::Taylor && p.rbegin()->first.block == 0 && taylor_unit(p)) {
                gs = {std::move(p)};
                return true;
            }
            const Q lc = p.rbegin()->second;
            if (lc != 1) for (auto& term : p) term.second /= lc;
            if (history) {
                if (lc != 1) for (auto& use : trace) use.scale /= lc;
                history->emplace_back();
                history->back().swap(trace);
            }
            const size_t j = gs.size();
            const Powers& b = p.rbegin()->first.e;
            for (size_t i = 0; i < j; ++i) {
                const Powers& a = gs[i].rbegin()->first.e;
                Z deg = 0, fil = 0;
                for (size_t k = 0; k < a.size(); ++k) {
                    deg += std::max(a[k], b[k]);
                    // Process low operator orders first, also when the
                    // eliminated relations are combined with f and df.
                    // This lets new sparse polynomial rows reduce the
                    // coefficients of subsequent high-order relations.
                    if (mode != Mode::Taylor && (k < 2 || k >= 2+n))
                        fil += std::max(a[k], b[k]);
                }
                queue.insert({std::move(fil), std::move(deg), i, j});
            }
            done.emplace_back(j, false);
            gs.push_back(std::move(p));
            return false;
        };
        // A power lift tracks just the first input f. The symbols
        // computation needs all multipliers and uses distinct sentinels.
        for (size_t j = 0; j < input.size(); ++j) {
            if (history && (!j || track_inputs)) trace.push_back({size_t(-1)-j, one(), 1});
            if (append(std::move(input[j]))) return true;
        }
        while (!queue.empty()) {
            if (pause && queue.begin()->filtration > 2) return false;
            Pair pair = *queue.begin();
            queue.erase(queue.begin());
            const size_t i = pair.i, j = pair.j;
            Powers lcm = gs[i].rbegin()->first.e;
            const auto& b = gs[j].rbegin()->first.e;
            for (size_t k = 0; k < b.size(); ++k) lcm[k] = std::max(lcm[k], b[k]);
            auto finished = [&](size_t a, size_t b) { return done[std::max(a,b)][std::min(a,b)]; };
            bool redundant = false;
            for (size_t k = 0; k < gs.size(); ++k) {
                if (k != i && k != j && finished(i,k) && finished(j,k) &&
                    divides(gs[k].rbegin()->first.e, lcm)) {
                    redundant = true;
                    break;
                }
            }
            if (!redundant) {
                Poly s;
                auto left = quotient(lcm, gs[i].rbegin()->first.e);
                auto right = quotient(lcm, b);
                multiple(s, left, gs[i], 1);
                multiple(s, right, gs[j], -1);
                if (history) {
                    trace.push_back({i, std::move(left), 1});
                    trace.push_back({j, std::move(right), -1});
                }
                if (append(std::move(s))) return true;
            }
            done[j][i] = true;
        }
        return true;
    }
    std::vector<Poly> basis(std::vector<Poly> input, History* history = nullptr) const {
        BasisState state;
        extend(state, std::move(input), history, false);
        if (mode != Mode::Central || history) return std::move(state.rows);
        // After completion retain only minimal leading terms and
        // normalize their tails for the successive powers of s.
        // A traced basis keeps its original indices for back substitution.
        std::sort(state.rows.begin(),state.rows.end(),[](const Poly& g, const Poly& h) {
            return Order{}(g.rbegin()->first,h.rbegin()->first);
        });
        std::vector<Poly> minimal;
        for (auto& g : state.rows)
            if (reducer_for(g.rbegin()->first.e,minimal) == minimal.end())
                minimal.push_back(std::move(g));
        for (auto& g : minimal) {
            auto head = g.extract(std::prev(g.end()));
            Poly rest;
            rest.swap(g);
            g.insert(std::move(head));
            auto reduced = normal_form(std::move(rest),minimal);
            g.merge(reduced);
        }
        return minimal;
    }
};
} // namespace

namespace {
// Applying s repeatedly encounters many of the same leading terms.
// Store one exact PBW reduction for each term reached in this orbit.
// Each edge goes to a smaller term, so a descending queue processes
// each nonzero coefficient at most once per column. On cache overflow
// the caller resumes ordinary division on the same input.
class ScalarAction {
    struct Node {
        const Monomial* term;
        std::vector<std::pair<Node*,Q>> tail;
        Q value = 0;
        bool queued = false;
        bool ready = false;
        bool standard = false;
    };
    struct Compare {
        bool operator()(const Node* a, const Node* b) const {
            return Order{}(*a->term,*b->term);
        }
    };
    const Ring& ring;
    const std::vector<Poly>& basis;
    std::map<Monomial,Node,Order> nodes;
    size_t links = 0;

    Node& node(const Monomial& m) {
        auto [it,fresh] = nodes.try_emplace(m);
        if (fresh) it->second.term = &it->first;
        return it->second;
    }
    void prepare(Node& top) {
        const auto& powers = top.term->e;
        top.ready = true;
        auto reducer = ring.reducer_for(powers,basis);
        if (reducer == basis.end()) {
            top.standard = true;
            return;
        }
        auto multiplier = quotient(powers,reducer->rbegin()->first.e);
        Poly p;
        ring.multiple(p,multiplier,*reducer,-1);
        if (p.empty() || p.rbegin()->first.e != powers || p.rbegin()->second != -1)
            throw std::logic_error("A central PBW multiple lost its leading term.");
        p.erase(std::prev(p.end()));
        top.tail.reserve(p.size());
        for (auto& [m,c] : p) top.tail.emplace_back(&node(m),std::move(c));
        links += p.size();
    }
public:
    ScalarAction(const Ring& ring, const std::vector<Poly>& basis) : ring(ring), basis(basis) {}
    std::optional<Poly> reduce(const Poly& input) {
        std::priority_queue<Node*,std::vector<Node*>,Compare> queue;
        auto push = [&](Node& item, const Q& c) {
            if (!item.queued) {
                queue.push(&item);
                item.queued = true;
            }
            item.value += c;
        };
        for (const auto& [m,c] : input) push(node(m),c);
        Poly result;
        while (!queue.empty()) {
            Node* top = queue.top();
            queue.pop();
            top->queued = false;
            if (!top->value) continue;
            if (!top->ready) {
                prepare(*top);
                if (nodes.size() > 60000 || links > 350000) return std::nullopt;
            }
            if (top->standard) {
                result.emplace_hint(result.begin(),*top->term,top->value);
            } else {
                for (auto& [child,c] : top->tail) push(*child,c * top->value);
            }
            top->value = 0;
        }
        return result;
    }
};

} // namespace

struct Annihilator::Data {
    size_t n;
    Poly f;
    std::vector<Poly> partials, operators, graph;
    std::optional<std::vector<Poly>> ideal;
    std::unique_ptr<BasisState> pending;
    void generate(bool pause);
    std::vector<Poly> global_basis, columns;
    Terms global;
    explicit Data(size_t width) : n(width), partials(width) {}

    const Terms& relation(Poly p);

    Z order_from_global(const Q& alpha, const Row& point) const {
        Ring ring(n, Ring::Mode::Central);
        const Terms linear{{Powers{0}, -alpha}, {Powers{1}, 1}};
        std::vector<Terms> quotients;
        for (;;) {
            auto q = primary::divides(quotients.empty() ? global : quotients.back(), linear, 1);
            if (!q) break;
            quotients.push_back(std::move(*q));
        }
        // Strip a factor precisely when the smaller polynomial still
        // kills the localized generator. The columns are normal forms,
        // so their linear combination needs no initial reduction.
        Z order = quotients.size();
        for (const auto& q : quotients) {
            Poly p;
            for (const auto& [power, c] : q)
                for (const auto& [m, v] : columns.at(power[0].get_ui())) add(p, m, c*v);
            if (!ring.local_zero(std::move(p), global_basis, point)) break;
            --order;
        }
        return order;
    }

    Z order_from_jets(const Q& alpha, const Row& point, bool presence_only) const {
        // At precision k the first local relation occurs at min(k,e).
        // If that value equals k the next lift distinguishes larger orders.
        size_t remaining = 1200000;
        for (Z k = presence_only ? 1 : 2; ; k *= 2) {
            Ring ring(n, Ring::Mode::Taylor, k);
            ring.point = point;
            ring.remaining = &remaining;
            const auto gs = ring.basis(quotient_generators(ring, alpha));
            Z order = k;
            for (const auto& p : gs)
                if (p.rbegin()->first.e[1] < order && ring.taylor_unit(p))
                    order = p.rbegin()->first.e[1];
            if (order < k || presence_only) return order;
        }
    }

    // Change the ordering and, in Taylor mode, translate s to alpha + s.
    std::vector<Poly> quotient_generators(const Ring& ring, const Q& alpha = 0) const {
        std::vector<Poly> rows;
        auto convert = [&](const Poly& p) {
            Poly q;
            for (const auto& [m, coeff] : p) {
                if (ring.mode != Ring::Mode::Taylor || !m.e[1]) {
                    add(q, ring.monomial(m.e), coeff);
                    continue;
                }
                auto e = m.e;
                const Z& power = m.e[1];
                Q binomial = coeff;
                for (e[1] = 0; e[1] <= power && e[1] < ring.precision; ++e[1]) {
                    add(q, ring.monomial(e), binomial * rational_power(alpha, power - e[1]));
                    binomial *= power - e[1];
                    binomial /= e[1] + 1;
                }
            }
            if (!q.empty()) rows.push_back(std::move(q));
        };
        for (const auto& p : ideal ? *ideal : partials) convert(p);
        convert(f);
        for (const auto& p : operators) convert(p);
        return rows;
    }
};

Annihilator::Annihilator(const Terms& f, std::size_t width) : data(std::make_unique<Data>(width)) {
    Ring shift(width, Ring::Mode::Graph);
    data->pending = std::make_unique<BasisState>();
    auto& graph = data->graph;
    graph.resize(width+1);
    auto e = shift.one();
    e[1] = 1;
    add(graph[0], shift.monomial(e), 1);
    for (size_t i = 0; i < width; ++i) {
        e = shift.one();
        e[2+width+i] = 1;
        add(graph[i+1], shift.monomial(e), 1);
    }
    // Eliminate u from <u f+s, d_i + u f_i> to obtain Ann_{D[s]} f^s.
    for (const auto& [powers, coeff] : f) {
        if (powers.size() != width) throw std::invalid_argument("Invalid b-function exponent width.");
        if (!coeff) continue;
        e = shift.one();
        std::copy(powers.begin(), powers.end(), e.begin()+2);
        add(data->f, shift.monomial(e), coeff);
        e[0] = 1;
        add(graph[0], shift.monomial(e), coeff);
        for (size_t i = 0; i < width; ++i) if (powers[i]) {
            --e[2+i];
            add(graph[i+1], shift.monomial(e), coeff*powers[i]);
            e[0] = 0;
            add(data->partials[i], shift.monomial(e), coeff*powers[i]);
            e[0] = 1;
            ++e[2+i];
        }
    }
    if (data->f.empty()) throw std::invalid_argument("Expected a nonzero polynomial for a local b-function.");
}

Annihilator::Annihilator(const Terms& f, size_t width, const std::vector<Terms>& ideal)
    : Annihilator(f,width) {
    Ring ring(width, Ring::Mode::Graph);
    auto& rows = data->ideal.emplace();
    for (const auto& g : ideal) {
        Poly row;
        for (const auto& [e,c] : g) {
            if (e.size() != width) throw std::invalid_argument("Invalid Bernstein ideal dimension.");
            auto a = ring.one();
            std::copy(e.begin(),e.end(),a.begin()+2);
            add(row,ring.monomial(std::move(a)),c);
        }
        if (!row.empty()) rows.push_back(std::move(row));
    }
}

void Annihilator::Data::generate(bool pause) {
    if (!pending || (pause && graph.empty())) return;
    Ring shift(n, Ring::Mode::Graph);
    const bool finished = shift.extend(*pending, std::move(graph), nullptr, pause);
    graph.clear();
    auto& gs = pending->rows;
    operators.clear();
    if (!finished) {
        // Every eliminated operator already annihilates f^s. We use
        // their span for a sufficient unit test only. Its leading
        // terms do not yet justify dropping any generators.
        for (const auto& p : gs)
            if (!p.rbegin()->first.e[0]) operators.push_back(p);
        return;
    }
    std::sort(gs.begin(), gs.end(), [](const Poly& a, const Poly& b) {
        return Order{}(a.rbegin()->first, b.rbegin()->first);
    });
    // The full elimination ideal has a Gröbner basis. Keep just a
    // minimal set of leading monomials now that the queue is empty.
    for (auto& p : gs) {
        if (p.rbegin()->first.block != 0) break;
        if (std::none_of(operators.begin(), operators.end(), [&](const Poly& q) {
                return divides(q.rbegin()->first.e, p.rbegin()->first.e);
            })) operators.push_back(std::move(p));
    }
    pending.reset();
}

Annihilator::~Annihilator() = default;

namespace {
// The first dependent column among NF(1), NF(s), ... gives the
// monic generator of the intersection with Q[s]. Scale each equation
// independently before using the exact rational echelon backend.
Terms first_relation(const std::vector<Poly>& columns) {
    std::map<Monomial, std::pair<slong, Z>, Order> rows;
    for (const auto& p : columns) {
        for (const auto& [m, q] : p) {
            Z& den = rows.try_emplace(m, rows.size(), 1).first->second.second;
            mpz_lcm(den.get_mpz_t(), den.get_mpz_t(), q.get_den_mpz_t());
        }
    }
    const slong count = columns.size();
    if (rows.empty()) return {{Powers{0}, 1}};
    rational::Echelon reduced(rows.size(), count);
    fmpz_mat_t matrix;
    fmpz_mat_init(matrix, rows.size(), count);
    for (slong j = 0; j < count; ++j) {
        for (const auto& [m, q] : columns[j]) {
            const auto& [i, den] = rows.at(m);
            const Z value = (den / q.get_den()) * q.get_num();
            fmpz_set_mpz(fmpz_mat_entry(matrix, i, j), value.get_mpz_t());
        }
    }
    const slong rank = rational::rref(reduced.numerators, reduced.den, matrix);
    fmpz_mat_clear(matrix);
    if (rank == count) return {};
    // The rank equals the first nonpivot index. Multiplying any
    // dependence by s supplies all higher-degree dependences.
    Terms result{{Powers{rank}, 1}};
    Z den;
    fmpz_get_mpz(den.get_mpz_t(), reduced.den);
    for (slong i = 0; i < rank; ++i) {
        Z numerator;
        fmpz_get_mpz(numerator.get_mpz_t(), fmpz_mat_entry(reduced.numerators, i, rank));
        if (numerator) result.emplace(Powers{i}, -Q(numerator) / den);
    }
    return result;
}

#include "bernstein_symbols.inc"

// In the module generated by the delta function at p, a normal
// ordered term d^beta h(x,s) maps to d^beta h(p,s). The x_i-p_i
// differentiate in the formal derivative variables. The submodule
// generated by any list of images therefore contains each of their
// scalar coefficients, by peeling off highest total degrees first.
Terms point_scalar(const std::vector<Poly>& operators, const Row& point) {
    local::Basis coefficients;
    for (const auto& op : operators) {
        std::map<Powers,Terms> by_derivative;
        for (const auto& [m,c] : op) {
            Q value = c;
            for (size_t j = 0; j < point.size() && value; ++j)
                if (m.e[2+j]) value *= rational_power(point[j],m.e[2+j]);
            if (!value) continue;
            Powers derivative(m.e.begin()+2+point.size(),m.e.end());
            auto& polynomial = by_derivative[derivative];
            auto& a = polynomial[Powers{m.e[1]}];
            a += value;
            if (!a) polynomial.erase(Powers{m.e[1]});
        }
        for (auto& [derivative,poly] : by_derivative) if (!poly.empty()) {
            if (poly.rbegin()->first[0] == 0) return {{Powers{0},1}};
            coefficients.push_back(std::move(poly));
        }
    }
    if (coefficients.empty()) throw std::logic_error("The point quotient has no scalar relation.");
    return *local::polynomial_gcd(coefficients,1,true);
}

} // namespace

Terms Annihilator::point_polynomial(const Row& point, bool* symbols) const {
    if (symbols) *symbols = false;
    if (data->n >= 2 && data->n <= 6 && data->f.size() >= 5 && data->f.size() <= 80 &&
        data->f.rbegin()->first.total <= 20) {
        try {
            const auto n = data->n;
            Terms f;
            for (const auto& [m,c] : data->f) f.emplace(Powers(m.e.begin()+2,m.e.begin()+2+n),c);
            if (std::any_of(point.begin(),point.end(),[](const Q& a) { return a != 0; }))
                f = local::translate({f},point).front();
            // The symbol calculation works at zero. Put the common
            // coordinates of the tangent cone first, in increasing
            // order of multiplicity, for the commutative eliminations.
            Powers low;
            Z degree;
            for (const auto& [e,c] : f) {
                Z d = std::accumulate(e.begin(),e.end(),Z(0));
                if (low.empty() || d < degree) { low = e; degree = d; }
                else if (d == degree) for (size_t j = 0; j < n; ++j) low[j] = std::min(low[j],e[j]);
            }
            std::vector<size_t> axes(n);
            std::iota(axes.begin(),axes.end(),0);
            std::stable_sort(axes.begin(),axes.end(),[&](size_t i, size_t j) {
                if ((low[i] == 0) != (low[j] == 0)) return low[j] == 0;
                return low[i] < low[j];
            });
            Terms reordered;
            for (const auto& [e,c] : f) {
                Powers p;
                for (auto j : axes) p.push_back(e[j]);
                reordered.emplace(std::move(p),c);
            }
            Annihilator centered(reordered,n);
            auto ops = SymbolLifter(centered.data->f,centered.data->partials).run();
            auto q = point_scalar(ops,Row(data->n));
            if (symbols) *symbols = true;
            return q;
        } catch (const SymbolLifter::Decline&) {
        } catch (const Ring::UseGlobal&) {
        } catch (const std::runtime_error&) {
            // Optional commutative certificate exceeded a kernel budget.
        }
    }
    data->generate(false);
    return point_scalar(data->operators,point);
}

const Terms& Annihilator::global_polynomial() const {
    if (!data->global.empty()) return data->global;
    data->generate(false);
    Ring ring(data->n, Ring::Mode::Central);
    data->global_basis = ring.basis(data->quotient_generators(ring));
    Poly p;
    add(p, ring.monomial(ring.one()), 1);
    return data->relation(std::move(p));
}

const Terms& Annihilator::Data::relation(Poly p) {
    Ring ring(n, Ring::Mode::Central);
    columns.clear();
    auto s = ring.one();
    s[1] = 1;
    size_t next = 2;
    std::set<Monomial, Order> support;
    std::unique_ptr<ScalarAction> action;
    bool cache = true;
    for (;;) {
        if (cache && !action && p.size() >= 24) action = std::make_unique<ScalarAction>(ring,global_basis);
        auto reduced = action ? action->reduce(p) : std::nullopt;
        if (action && !reduced) {
            cache = false;
            action.reset();
        }
        columns.push_back(reduced ? std::move(*reduced) : ring.normal_form(std::move(p),global_basis));
        // A monomial which never occurred before proves independence
        // of this column. Try the first possible dependence immediately.
        const size_t previous = support.size();
        for (const auto& [m,c] : columns.back()) support.insert(m);
        if ((columns.size() >= next && support.size() == previous) || columns.back().empty()) {
            auto relation = first_relation(columns);
            if (!relation.empty()) {
                global = std::move(relation);
                return global;
            }
            next = columns.size() + std::max<size_t>(1, columns.size()/4);
        }
        p.clear();
        ring.multiple(p, s, columns.back(), 1);
    }
}

Z Annihilator::local_multiplicity(const Q& alpha, const Row& point, bool presence_only) const {
    if (point.size() != data->n) throw std::invalid_argument("Invalid Bernstein point dimension.");
    if (data->global.empty()) {
        data->generate(true);
        if (data->pending) {
            // A unit in a smaller ideal certifies a unit in the true
            // specialization. A nonunit or a budget stop proves nothing.
            try {
                if (!data->order_from_jets(alpha, point, true)) return 0;
            } catch (const Ring::UseGlobal&) {}
            data->generate(false);
        }
        try {
            return data->order_from_jets(alpha, point, presence_only);
        } catch (const Ring::UseGlobal&) {
            global_polynomial();
        }
    }
    return data->order_from_global(alpha, point);
}

namespace {
// For a reduction to zero, recover the coefficient of the input f
// by traversing the basis history in reverse. No history is expanded
// for basis elements that did not contribute to this certificate.
Poly lift_trace(const Ring& ring, const History& history, const Trace& trace) {
    std::vector<Poly> weights(history.size());
    for (const auto& use : trace)
        add(weights.at(use.index), ring.monomial(use.multiplier), -use.scale);
    Poly result;
    for (size_t j = history.size(); j-- > 0;) {
        if (weights[j].empty()) continue;
        for (const auto& use : history[j]) {
            auto& target = use.index == size_t(-1) ? result : weights.at(use.index);
            const auto term = ring.monomial(use.multiplier);
            for (const auto& [m, c] : weights[j]) ring.multiply(target, m.e, term, c * use.scale);
        }
        weights[j].clear();
    }
    return result;
}

Poly times_function(const Ring& ring, const Terms& h, const Poly& p) {
    Poly result;
    for (const auto& [e,c] : h) {
        auto m = ring.one();
        std::copy(e.begin(), e.end(), m.begin()+2);
        ring.multiple(result, m, p, c);
    }
    return result;
}

// Find P with h R(s) g^s = P(s+1) g^{s+1} for a local unit h.
// Return P, expressed in the new variable s+1.
Poly lift_step(const Ring& ring, const std::vector<Poly>& gs, const History& history,
               const Row& point, Poly r) {
    Poly result;
    for (;;) {
        Trace trace;
        r = ring.normal_form(std::move(r), gs, &trace);
        for (const auto& [m,c] : lift_trace(ring, history, trace)) add(result, m, c);
        if (r.empty()) break;
        auto h = ring.local_multiplier(r, gs, point);
        if (h.empty()) throw std::logic_error("A local Bernstein shift failed to lift.");
        r = times_function(ring, h, r);
        result = times_function(ring, h, result);
    }
    Poly translated;
    for (const auto& [m,c] : result) {
        auto e = m.e;
        Q binomial = c;
        for (;;) {
            add(translated, ring.monomial(e), binomial);
            if (!e[1]) break;
            binomial *= -e[1];
            --e[1];
            binomial /= m.e[1] - e[1];
        }
    }
    return translated;
}
} // namespace

std::map<Q, Z> Annihilator::local_power_multiplicities(unsigned long power, const Row& point) const {
    if (!power || point.size() != data->n) throw std::invalid_argument("Invalid Bernstein power input.");
    data->generate(false);
    // M_j = D[s] g^{s+j}. All M_j/M_{j+1} use one basis for
    // Ann(g^s) + D[s]g in the variable s+j. Track the successive
    // orders of the class of g^s along this filtration.
    Ring ring(data->n, Ring::Mode::Central);
    Data step(data->n);
    std::vector<Poly> rows;
    auto convert = [&](const Poly& g) {
        Poly q;
        for (const auto& [m,c] : g) add(q, ring.monomial(m.e), c);
        rows.push_back(std::move(q));
    };
    convert(data->f);
    for (const auto& g : data->operators) convert(g);
    History history;
    step.global_basis = ring.basis(std::move(rows), &history);

    Poly p;
    add(p, ring.monomial(ring.one()), 1);
    using Roots = std::map<Q, Z>;
    std::vector<Roots> increments;
    unsigned long depth = 1;
    for (unsigned long j = 0; j < depth; ++j) {
        // The minimal scalar killing p in this layer is the next
        // factor of the polynomial for the shift by j+1.
        const auto& global = step.relation(p);
        Roots local;
        for (const auto& [factor, multiplicity] : primary::factors(global, 1)) {
            if (factor.empty() || factor.rbegin()->first != Powers{1})
                throw std::logic_error("Expected rational linear Bernstein factors.");
            auto it = factor.find(Powers{0});
            const Q root = it == factor.end() ? Q(0) : Q(-it->second / factor.rbegin()->second);
            const Z order = step.order_from_global(root, point);
            if (order) local.emplace(root, order);
        }
        increments.push_back(std::move(local));
        if (!j) {
            for (const auto& [a, order] : increments.front())
                for (unsigned long gap = depth; gap < power && gap < data->n && a+gap < 0; ++gap)
                    if (increments.front().count(a+gap)) depth = gap + 1;
        }
        if (j+1 == depth) break;
        auto s = ring.one();
        s[1] = 1;
        for (const auto& [root, order] : increments.back())
            for (Z i = 0; i < order; ++i) {
                Poly r;
                ring.multiple(r, s, p, 1);
                for (const auto& [m,c] : p) add(r, m, -root*c);
                p.swap(r);
            }
        p = lift_step(ring, step.global_basis, history, point, std::move(p));
    }

    // At a fixed root drop all initial and final layers where the
    // one-step polynomial is a unit. The remaining interval fits
    // inside the computed depth regardless of the requested power.
    Roots result;
    // Increasing a visits the smallest contributing i first.
    for (const auto& [a, order] : increments.front()) {
        for (unsigned long i = 0; i < power; ++i) {
            const Q root = (a - i) / power;
            if (result.count(root)) continue;
            Z e = order;
            for (unsigned long j = 1; j < depth && j < power-i; ++j) {
                const auto it = increments[j].find(a+j);
                if (it != increments[j].end()) e += it->second;
            }
            result.emplace(root, std::move(e));
        }
    }
    return result;
}

} // namespace atlas::monodromy_weyl
