// The maximum of the invariant of Bierstone and Milman over a closed set of
// a chart, and the locus where it is attained, in one native call: the
// procedure of engine/centres.py `maximum` on the frames of
// engine/centre_frame.py. The definitions and references are in those files.
//
// Every step calls the native operation that the Python procedure called,
// on the same values, in the same order and with the same caches where a
// cache changes a later request, so the value, key and centre are those of
// the step-by-step computation. One test differs only in its order of
// operations: whether a function vanishes on a frame (Frame::vanishes)
// looks for a point of the frame where it does not before building any
// basis, and decides the same question exactly. A packed operation that is
// out of range, or a ring outside the packed kernel, declines the call; the
// caller then runs the arbitrary-width route.
#include "chart_expr.hpp"
#include "membership_certificate.hpp"
#include "finite_locus.hpp"
#include "local_monomial.hpp"
#include "point_jet.hpp"
#include "groebner.hpp"
#include "device_rational.hpp"
#include "centre_record.hpp"

#include <chrono>
#include <cmath>
#include <functional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

extern "C" const char* atlas_affine_centre_maximum(const char*) noexcept;

namespace {
using namespace atlas::chart;

size_t combine(size_t h, size_t v) { return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)); }
size_t hash_of(const Variables& variables) {
    size_t h = variables.size();
    for (const auto& c : variables) h = combine(combine(h, std::hash<std::string>{}(c.name)), size_t(c.identity));
    return h;
}
// A ring with ideals, as a key of the caches that the Python modules keep.
struct RingKey {
    Variables variables;
    std::vector<Ideal> ideals;
    bool operator==(const RingKey& other) const { return variables == other.variables && ideals == other.ideals; }
};
struct RingKeyHash {
    size_t operator()(const RingKey& k) const {
        size_t h = hash_of(k.variables);
        for (const auto& ideal : k.ideals) h = combine(h, IdealHash{}(ideal));
        return h;
    }
};
struct IdealPairHash {
    size_t operator()(const std::pair<Ideal, Ideal>& k) const { return combine(IdealHash{}(k.first), IdealHash{}(k.second)); }
};
struct ExprTextHash {
    size_t operator()(const std::pair<Expr, std::string>& k) const {
        return combine(k.first.hash(), std::hash<std::string>{}(k.second));
    }
};
struct ExprOrderHash {
    size_t operator()(const std::pair<Expr, unsigned>& k) const { return combine(k.first.hash(), k.second); }
};

struct NoContact {
    std::string message;
};

// ---------------------------------------------------------------- invariants

struct Entry {
    bool infinite = false;
    Q q;
    bool operator==(const Entry& other) const { return infinite == other.infinite && (infinite || q == other.q); }
};
using Invariant = std::vector<Entry>;

std::string entry_text(const Entry& e) { return e.infinite ? "inf" : rational_text(e.q); }

V invariant_row(const Invariant& values) {
    V out(Json::arrayValue);
    for (const auto& e : values) out.append(entry_text(e));
    return out;
}

V strings(const Strings& values) {
    V out(Json::arrayValue);
    for (const auto& s : values) out.append(s);
    return out;
}

// ---------------------------------------------------------------- the kernel

namespace recording = atlas::centre_record;
struct Settings {
    const char* record = nullptr;
    std::map<std::string, std::pair<unsigned, recording::Clock::duration>> timings;
    V dimensions{Json::arrayValue};
    bool packed_present = true;
    bool reference_group_split = false;
    std::optional<std::chrono::steady_clock::time_point> deadline;
    long long dummies = 0;
};
thread_local Settings* settings = nullptr;

Coord dummy(const std::string& name) { return Coord{name, -(++settings->dummies)}; }

void check_time() {
    if (settings->deadline && std::chrono::steady_clock::now() > *settings->deadline)
        throw Raise{"GiveUp", "The time allowed for the blowups is over."};
}

// Aggregate inclusive native times. An operation which hits a deadline is
// still accounted for as its stack unwinds.
struct MeasuredCall {
    using Counter = std::pair<unsigned, recording::Clock::duration>;
    Counter* counter = nullptr;
    recording::Clock::time_point start;
    explicit MeasuredCall(std::string_view name) {
        if (settings->record) {
            counter = &settings->timings[std::string(name.substr(0, name.find(' ')))];
            start = recording::Clock::now();
        }
    }
    ~MeasuredCall() {
        if (counter) {
            ++counter->first;
            counter->second += recording::Clock::now() - start;
        }
    }
};
Strings measured_ideal(const std::string& head, const Strings& lines) {
    MeasuredCall measure(head);
    return atlas::chart::ideal_request(head, lines);
}
Strings measured_affine(const Strings& lines) {
    MeasuredCall measure(lines.at(0));
    return atlas::chart::affine_request(lines);
}

// Only serialize operands after an opt-in recorded call. Production callers
// pay one branch and do not read a clock or construct a JSON object here.
template<class Compute>
bool record_predicate(const char* kind, const Variables& variables, const Ideal& equations,
                      const Ideal& extra, Compute compute) {
    if (!settings->record) return compute();
    auto start = recording::Clock::now();
    const bool value = compute();
    auto elapsed = recording::Clock::now() - start;
    recording::inner(settings->record, recording::inputs(kind, variables, equations, extra),
                     settings->packed_present, value, elapsed);
    return value;
}

// engine/groebner.py `groebner` and its native basis.
struct Basis {
    void* handle = nullptr;
    Variables gens;
    Ideal exprs;
    Basis() = default;
    Basis(const Basis&) = delete;
    ~Basis() { if (handle) atlas_groebner_free(handle); }

    bool contains(const Expr& f) const {
        const std::string query = row(gens, f) + "\n";
        MeasuredCall measure("contains");
        const int answer = atlas_groebner_contains(handle, query.data(), query.size());
        if (answer < 0) {
            if (out_of_range(atlas_groebner_error())) throw Declined{atlas_groebner_error()};
            throw Raise{"ArithmeticError", "The native membership test could not be completed."};
        }
        return answer != 0;
    }
    Expr remainder(const Expr& f) const {
        const std::string query = row(gens, f) + "\n";
        MeasuredCall measure("remainder");
        char* answer = atlas_groebner_reduce(handle, query.data(), query.size());
        if (!answer) {
            if (out_of_range(atlas_groebner_error())) throw Declined{atlas_groebner_error()};
            throw Raise{"ArithmeticError", "The native normal form could not be computed."};
        }
        Released hold{answer};
        std::string text = answer;
        if (!text.empty()) text.pop_back();
        return decode(gens, text);
    }
};
using Held = std::shared_ptr<const Basis>;

Held groebner(const Ideal& ideal, const Variables& gens, const std::string& order = "grevlex", size_t known = 0) {
    static const std::map<std::string, int> orders{{"grevlex", 0}, {"lex", 1}, {"first", 2}};
    if (gens.empty())
        throw Raise{"Unavailable", "Native Groebner computation unavailable for the specified ring or order. "
                                   "Build the current kernel with make groebner."};
    if (gens.size() > MAX_VARIABLES) throw Declined{"The basis exceeds the packed variable range."};
    std::string payload = std::to_string(gens.size()) + " " + std::to_string(orders.at(order)) + " " +
                          std::to_string(known) + "\n";
    for (const auto& f : ideal) payload += row(gens, f) + "\n";
    MeasuredCall measure(order);
    void* handle = atlas_groebner(payload.data(), payload.size());
    if (!handle) {
        if (out_of_range(atlas_groebner_error())) throw Declined{atlas_groebner_error()};
        throw Raise{"Unavailable", "Native Groebner computation unavailable for the specified ring or order. "
                                   "Build the current kernel with make groebner."};
    }
    auto basis = std::make_shared<Basis>();
    basis->handle = handle;
    basis->gens = gens;
    basis->exprs = decode_all(gens, split_lines(atlas_groebner_text(handle)));
    return basis;
}

// engine/blowup_ideal.py `_expressions`: distinct nonzero generators.
Ideal distinct(const Ideal& ideal) {
    Ideal out;
    for (const auto& f : ideal)
        if (!f.zero() && std::find(out.begin(), out.end(), f) == out.end()) out.push_back(f);
    return out;
}

Ideal joined(Ideal a, const Ideal& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

void require(const Variables& variables) {
    for (size_t i = 0; i < variables.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            if (variables[i] == variables[j]) throw Raise{"ValueError", "Coordinates must be distinct symbols."};
    if (variables.empty()) throw Raise{"ValueError", "The polynomial ring needs one or more coordinate symbols."};
}

// engine/blowup_ideal.py `_gb` (cached) and `ideal_basis`.
Held held(const Variables& variables, const Ideal& ideal) {
    thread_local std::unordered_map<RingKey, Held, RingKeyHash> cache;
    RingKey k{variables, {ideal}};
    auto found = cache.find(k);
    if (found != cache.end()) return found->second;
    auto basis = groebner(ideal, variables);
    if (cache.size() > 4096) cache.clear();
    cache.emplace(std::move(k), basis);
    return basis;
}

Ideal ideal_basis(const Variables& variables, const Ideal& ideal) {
    require(variables);
    return held(variables, distinct(ideal))->exprs;
}

// Bound the cost of testing a radical on an open fibre with few unknowns.
// The full locus computation accounts for all remaining strata.
const atlas::certificate::CertificateCaps local_caps{2, 32, 64, 72, 640, 48, check_time};
bool ideal_subset_impl(const Variables& variables, const Ideal& smaller, const Ideal& larger) {
    require(variables);
    if (atlas::certificate::enabled()) {
        const bool certified = std::all_of(smaller.begin(), smaller.end(), [&](const Expr& h) {
            return atlas::certificate::certify_member(variables, larger, h, local_caps).certified;
        });
        if (atlas::certificate::trace("ideal_subset", certified)) return true;
    }
    const auto basis = held(variables, distinct(larger));
    for (const auto& f : distinct(smaller))
        if (!basis->contains(f)) return false;
    return true;
}

bool ideal_subset(const Variables& variables, const Ideal& smaller, const Ideal& larger) {
    return record_predicate("ideal_subset", variables, smaller, larger, [&] {
        return ideal_subset_impl(variables, smaller, larger);
    });
}

// engine/kernel.py `present_outside` without holes.
std::optional<bool> packed_present(const Variables& variables, const Ideal& ideal) {
    if (variables.size() < 1 || variables.size() > MAX_VARIABLES) return std::nullopt;
    try {
        const auto answer = measured_ideal("open_locus " + std::to_string(variables.size()) + " " +
                                          std::to_string(ideal.size()) + " 0", rows(variables, ideal));
        if (answer == Strings{"yes"}) return true;
        if (answer == Strings{"no"}) return false;
    } catch (const Unavailable&) {
    }
    return std::nullopt;
}

bool empty_locus_impl(const Variables& variables, const Ideal& ideal) {
    require(variables);
    const Ideal equations = distinct(ideal);
    if (atlas::certificate::enabled() && atlas::certificate::trace("empty_locus",
        atlas::certificate::certify_unit(variables, equations, local_caps).certified)) return true;
    if (settings->packed_present)
        if (auto present = packed_present(variables, equations)) return !*present;
    const Held basis = held(variables, equations);
    return basis->exprs.size() == 1 && basis->exprs[0] == constant(1);
}

bool empty_locus(const Variables& variables, const Ideal& ideal) {
    return record_predicate("empty_locus", variables, ideal, {}, [&] {
        return empty_locus_impl(variables, ideal);
    });
}

// engine/blowup_ideal.py `radical_subset` (engine/kernel.py `radical_subset`).
bool radical_subset_impl(const Variables& variables, const Ideal& smaller, const Ideal& larger) {
    require(variables);
    if (variables.size() + 1 > MAX_VARIABLES) throw Declined{"The radical test exceeds the packed variable range."};
    if (atlas::certificate::enabled()) {
        const bool certified = std::all_of(smaller.begin(), smaller.end(), [&](const Expr& h) {
            return atlas::certificate::certify_radical_member(variables, larger, h, local_caps).certified;
        });
        if (atlas::certificate::trace("radical_subset", certified)) return true;
    }
    try {
        auto small = rows(variables, smaller);
        const size_t count = small.size();
        for (const auto& line : rows(variables, larger)) small.push_back(line);
        return measured_ideal("radical " + std::to_string(variables.size()) + " " + std::to_string(count), small) ==
               Strings{"1"};
    } catch (const Unavailable& error) {
        throw Declined{error.message};
    }
}

bool radical_subset(const Variables& variables, const Ideal& smaller, const Ideal& larger) {
    return record_predicate("radical_subset", variables, smaller, larger, [&] {
        return radical_subset_impl(variables, smaller, larger);
    });
}

// The reduced grevlex basis of ideal : by^infinity, for decisions that depend
// only on the ideal and not on its generators.
Ideal saturate_grevlex(const Variables& variables, const Ideal& ideal, const Expr& by, const char* purpose) {
    MeasuredCall measure(purpose);
    require(variables);
    if (variables.size() + 1 > MAX_VARIABLES) throw Declined{"The saturation exceeds the packed variable range."};
    try {
        auto lines = rows(variables, joined(ideal, {by}));
        return decode_all(variables, measured_ideal("saturate_grevlex " + std::to_string(variables.size()) + " " +
                                                   std::to_string(lines.size() - 1), lines));
    } catch (const Unavailable& error) {
        throw Declined{error.message};
    }
}

// engine/affine_kernel.py `frame_function`.
Expr frame_function(const Variables& variables, const Expr& value) {
    if (variables.empty()) return value;
    for (const auto& c : value.coords())
        if (std::find(variables.begin(), variables.end(), c) == variables.end())
            throw Raise{"ValueError", "Polynomial uses coordinates outside the declared ring."};
    return value;
}

Ideal frame_polys(const std::string& operation, const Variables& variables, const std::optional<Variables>& columns,
                  const Ideal& functions) {
    Strings lines{operation, header(variables)};
    if (columns) {
        std::string line;
        for (const auto& c : *columns) line += (line.empty() ? "" : " ") + std::to_string(index(variables, c));
        lines.push_back(line);
    }
    for (const auto& f : functions) lines.push_back(text(variables, f));
    return decode_all(variables, measured_affine(lines));
}

std::optional<std::pair<Expr, Expr>> frame_linear(const Variables& variables, const Expr& f, const Coord& k) {
    const auto answer = measured_affine({"linear", header(variables), std::to_string(index(variables, k)),
                                        text(variables, f)});
    if (answer == Strings{"none"}) return std::nullopt;
    return std::make_pair(decode(variables, answer.at(0)), decode(variables, answer.at(1)));
}

Expr frame_minor(const Variables& variables, const Ideal& equations, const Variables& columns) {
    return frame_polys("minor", variables, columns, equations).at(0);
}

using Field = std::vector<std::pair<Coord, Expr>>;

Field frame_field(const Variables& variables, const Ideal& equations, const Variables& columns) {
    const auto values = frame_polys("field", variables, columns, equations);
    Field out;
    for (size_t i = 0; i < columns.size() && i < values.size(); ++i)
        if (!values[i].zero()) out.emplace_back(columns[i], values[i]);
    return out;
}

Expr frame_derivative(const Variables& variables, const Expr& f, const Field& field) {
    Variables columns;
    Ideal functions{f};
    for (const auto& [axis, c] : field) {
        columns.push_back(axis);
        functions.push_back(c);
    }
    return frame_polys("derive", variables, columns, functions).at(0);
}

Expr frame_restrict(const Variables& variables, const Expr& f, const Coord& k, const Expr& a, const Expr& b) {
    return frame_polys("restrict", variables, Variables{k}, {f, a, b}).at(0);
}

// engine/affine_kernel.py `frame_locus`: emptiness or the contracted basis on an open frame.
Ideal frame_basis(const Variables& variables, const Ideal& equations, const Ideal& units);
bool frame_empty_impl(const Variables& variables, const Ideal& equations, const Ideal& units) {
    if (variables.empty())
        return std::any_of(equations.begin(), equations.end(), [](const Expr& f) { return !f.zero(); }) ||
               std::any_of(units.begin(), units.end(), [](const Expr& u) { return u.zero(); });
    thread_local std::unordered_map<RingKey, bool, RingKeyHash> cache;
    RingKey k{variables, {equations, units}};
    auto found = cache.find(k);
    if (found != cache.end()) return found->second;
    std::optional<bool> answer;
    if (atlas::certificate::enabled()) {
        // D(u_1 ... u_k) ignores nonzero scalar factors. Bound the product
        // itself before attempting a test of the additional Rabinowitsch equation.
        const auto& caps = local_caps;
        bool certified = false;
        if (units.empty()) certified = atlas::certificate::certify_unit(variables, equations, caps).certified;
        else {
            Expr unit = constant(1);
            bool within = true;
            for (const auto& u : units) {
                if (u.number() && !u.zero()) continue;
                if (!unit.zero() && u.terms().size() > caps.max_nonzeros / unit.terms().size()) {
                    within = false;
                    break;
                }
                unit = unit * u;
            }
            if (within) certified = atlas::certificate::certify_empty_on_open(variables, equations, unit, caps).certified;
        }
        if (atlas::certificate::trace("frame_empty", certified)) answer = true;
    }
    if (!answer && variables.size() <= MAX_VARIABLES) {
        try {
            const auto result = measured_ideal("frame_empty " + std::to_string(variables.size()) + " " +
                                              std::to_string(equations.size()) + " " + std::to_string(units.size()),
                                              rows(variables, joined(equations, units)));
            if (result == Strings{"1"} || result == Strings{"0"}) answer = result == Strings{"1"};
        } catch (const Unavailable&) {
        } catch (const Raise& error) {
            if (error.kind != "KeyError") throw;
        }
    }
    if (!answer) {
        Strings lines{"frame_empty", header(variables), std::to_string(equations.size())};
        for (const auto& f : joined(equations, units)) lines.push_back(text(variables, f));
        answer = measured_affine(lines) == Strings{"1"};
    }
    if (cache.size() > 16384) cache.clear();
    cache.emplace(std::move(k), *answer);
    return *answer;
}

bool frame_empty(const Variables& variables, const Ideal& equations, const Ideal& units) {
    return record_predicate("frame_empty", variables, equations, units, [&] {
        return frame_empty_impl(variables, equations, units);
    });
}

Strings frame_basis_rows(const Variables& variables, const Ideal& equations, const Ideal& units,
                         const Strings& positional) {
    if (variables.size() <= MAX_VARIABLES) {
        try {
            return measured_ideal("frame_basis " + std::to_string(variables.size()) + " " +
                                  std::to_string(equations.size()) + " " + std::to_string(units.size()),
                                  positional);
        } catch (const Unavailable&) {
        } catch (const Raise& error) {
            if (error.kind != "KeyError") throw;
        }
    }
    Strings lines{"frame_basis", header(variables), std::to_string(equations.size())};
    for (const auto& f : joined(equations, units)) lines.push_back(text(variables, f));
    return measured_affine(lines);
}

// The same frames recur on the charts of one resolution, under other
// coordinate names. The answer is a list of rows by position, so the cache
// is keyed by the rows of the request and kept for the thread, with bounded
// entries and characters.
Ideal frame_basis(const Variables& variables, const Ideal& equations, const Ideal& units) {
    if (variables.empty()) return frame_empty(variables, equations, units) ? Ideal{constant(1)} : Ideal{};
    const Strings positional = rows(variables, joined(equations, units));
    std::string key = std::to_string(variables.size()) + " " + std::to_string(equations.size()) + "\n";
    for (const auto& line : positional) key += line + "\n";
    thread_local std::unordered_map<std::string, Strings> cache;
    thread_local size_t characters = 0;
    auto found = cache.find(key);
    if (found != cache.end()) return decode_all(variables, found->second);
    Strings answer = frame_basis_rows(variables, equations, units, positional);
    size_t size = key.size();
    for (const auto& line : answer) size += line.size();
    if (size > (static_cast<size_t>(16) << 20)) return decode_all(variables, answer);
    if (cache.size() >= 4096 || characters + size > (static_cast<size_t>(64) << 20)) {
        cache.clear();
        characters = 0;
    }
    characters += size;
    return decode_all(variables, cache.emplace(std::move(key), std::move(answer)).first->second);
}

// engine/native_polynomial.py `count_ops` (native/point_geometry.cpp, "expression_size").
long count_ops(const Expr& f) { return static_cast<long>(atlas::expression_size(f.terms())); }

V centre_rows(const Variables& variables, const Ideal& generators) {
    V out(Json::arrayValue);
    for (const auto& g : generators) out.append(row(variables, frame_function(variables, g)));
    return out;
}

V maximum_indices(const std::vector<std::optional<std::pair<Invariant, V>>>& values, size_t birth_width = 0) {
    V fields;
    fields["values"] = V(Json::arrayValue);
    for (const auto& item : values) {
        if (!item) {
            fields["values"].append(V());
            continue;
        }
        V pair(Json::arrayValue);
        pair.append(invariant_row(item->first));
        V key(Json::arrayValue);
        for (const auto& x : item->second) key.append(x.isString() ? x : V(rational_text(fraction(x))));
        pair.append(key);
        fields["values"].append(pair);
    }
    fields["birth_width"] = Json::UInt(birth_width);
    return level("maximum", fields);
}

template<class Present>
std::vector<std::vector<std::string>> divisor_subsets(const std::vector<std::string>& labels, Present&& present,
                                                      bool largest = false) {
    V fields;
    fields["count"] = Json::UInt(labels.size());
    fields["largest"] = largest;
    const V selected = centre_search("divisor_subsets", fields, [&](const V& task) -> V {
        std::vector<std::string> chosen;
        for (const auto& j : task["indices"]) chosen.push_back(labels.at(j.asUInt()));
        return present(chosen);
    });
    std::vector<std::vector<std::string>> out;
    for (const auto& line : selected) {
        std::vector<std::string> chosen;
        for (const auto& j : line) chosen.push_back(labels.at(j.asUInt()));
        out.push_back(std::move(chosen));
    }
    return out;
}

template<class Live>
unsigned jet_order(unsigned initial, Live&& live) {
    V fields;
    fields["initial"] = initial;
    const V order = centre_search("jet_order", fields, [&](const V& task) -> V { return live(task["i"].asUInt()); });
    if (order.isNull()) throw Raise{"GiveUp", "An order is beyond the limit."};
    return order.asUInt();
}

// ---------------------------------------------------------------- frames

// An ordered map from labels: engine/centres.py keeps dict insertion order.
template<class T>
struct Labelled {
    std::vector<std::pair<std::string, T>> items;
    const T* find(const std::string& label) const {
        for (const auto& [l, v] : items) if (l == label) return &v;
        return nullptr;
    }
    void set(const std::string& label, const T& value) {
        for (auto& [l, v] : items) if (l == label) { v = value; return; }
        items.emplace_back(label, value);
    }
};

// A computation with a time budget inside the caller's deadline. Done: it
// finished. Expired: it ran out of its budget, and whatever it returned is
// not an answer. Declined: it left the packed kernel or its kernel is
// unavailable. A computation that stops for a deadline answers nothing, so
// the budget changes when an answer arrives, never which answer.
using Budget = std::chrono::steady_clock::duration;
enum class Turn { Done, Expired, Declined };
constexpr Budget first_witness_budget = std::chrono::milliseconds(50);
constexpr Budget last_witness_budget = std::chrono::hours(1);

template<class Compute>
Turn within(Budget budget, Compute&& compute) {
    Turn turn = Turn::Done;
    {
        atlas::DeadlineScope scope(std::chrono::steady_clock::now() + budget);
        try {
            compute();
        } catch (const atlas::Expired&) {
        } catch (const Raise&) {
            // An exhausted budget surfaces as the error of a kernel request.
            if (!scope.expired()) throw;
        } catch (const Unavailable&) {
            turn = Turn::Declined;
        } catch (const Declined&) {
            turn = Turn::Declined;
        }
        if (scope.expired()) turn = Turn::Expired;
    }
    // The caller's own deadline, restored with its scope.
    atlas::check_deadline();
    check_time();
    return turn;
}

// engine/centre_frame.py `Frame`.
class Frame : public std::enable_shared_from_this<Frame> {
public:
    Variables variables, coords;
    Ideal rows, units, solved;

    Frame(Variables variables_, Variables coords_, Ideal rows_ = {}, const Ideal& units_ = {}, Ideal solved_ = {})
        : variables(std::move(variables_)), coords(std::move(coords_)), rows(std::move(rows_)),
          solved(std::move(solved_)) {
        for (const auto& u : units_) if (!u.number() || u.zero()) units.push_back(u);
    }

    const Field& field(const Coord& k) {
        auto found = fields_.find(k.name + "#" + std::to_string(k.identity));
        if (found != fields_.end()) return found->second;
        Variables others;
        for (const auto& v : variables)
            if (std::find(coords.begin(), coords.end(), v) == coords.end()) others.push_back(v);
        Field value;
        if (others.empty()) value = {{k, constant(1)}};
        else {
            others.push_back(k);
            value = frame_field(variables, rows, others);
        }
        return fields_.emplace(k.name + "#" + std::to_string(k.identity), std::move(value)).first->second;
    }

    const Basis& basis() {
        if (!basis_) {
            const auto contracted = frame_basis(variables, rows, units);
            basis_ = groebner(contracted, variables, "grevlex", contracted.size());
        }
        return *basis_;
    }

    std::pair<Coord, Held> over(const Coord& x) {
        auto found = inverted_.find(x.name + "#" + std::to_string(x.identity));
        if (found != inverted_.end()) return found->second;
        const Coord t = dummy("over");
        Variables gens{t};
        gens.insert(gens.end(), variables.begin(), variables.end());
        auto value = std::make_pair(t, groebner(joined(rows, {symbol(t) * symbol(x) - constant(1)}), gens, "first"));
        inverted_.emplace(x.name + "#" + std::to_string(x.identity), value);
        return value;
    }

    Expr unit() {
        if (!unit_) {
            Expr value = constant(1);
            for (const auto& u : units) value = reduced(value * reduced(u));
            unit_ = value;
        }
        return *unit_;
    }

    // `second` is absent (False), constant (None) or a basis.
    struct Cut {
        Held first;
        enum { Absent, Constant, Localized } kind;
        Held second;
        Variables coordinates;
    };
    const Cut& cut(const Coord& x) {
        const auto k = x.name + "#" + std::to_string(x.identity);
        auto found = cuts_.find(k);
        if (found != cuts_.end()) return found->second;
        Cut value;
        value.first = groebner(joined(rows, {symbol(x)}), variables);
        Expr u = constant(1);
        for (const auto& factor : units) {
            const Expr reduced_factor = value.first->remainder(frame_function(variables, factor));
            u = value.first->remainder(frame_function(variables, u * reduced_factor));
        }
        if (u.zero()) value.kind = Cut::Absent;
        else if (u.number()) value.kind = Cut::Constant;
        else {
            const Coord s = dummy("unit");
            value.coordinates = {s};
            value.coordinates.insert(value.coordinates.end(), variables.begin(), variables.end());
            value.kind = Cut::Localized;
            value.second = groebner(joined(value.first->exprs, {symbol(s) * u - constant(1)}), value.coordinates);
        }
        return cuts_.emplace(k, std::move(value)).first->second;
    }

    Expr reduced(const Expr& f) {
        if (rows.empty()) return f;
        return reduced_terms(frame_function(variables, f));
    }

    Expr reduced_terms(const Expr& value) {
        if (!reducer_) reducer_ = groebner(rows, variables);
        return reducer_->remainder(value);
    }

    Expr derivative(const Expr& f, const Coord& k) {
        const auto& d = field(k);
        Expr value = frame_derivative(variables, f, d);
        if (d.size() == 1 && d[0].first == k && d[0].second == constant(1)) return value;
        return reduced_terms(value);
    }

    Ideal derivative_chain(const Expr& f, const Coord& k, unsigned degree) {
        if (!degree) return {f};
        if (degree == 1 || rows.empty()) {
            Ideal chain{f};
            for (unsigned i = 0; i < degree; ++i) chain.push_back(derivative(chain.back(), k));
            return chain;
        }
        Strings lines{"implicit_derivative_chain"};
        for (auto& line : implicit_input(f)) lines.push_back(std::move(line));
        lines.push_back(std::to_string(degree));
        for (auto& line : field_lines(k)) lines.push_back(std::move(line));
        const auto answer = measured_affine(lines);
        Ideal chain{f};
        for (size_t i = 1; i < answer.size(); ++i) chain.push_back(decode(variables, answer[i]));
        return chain;
    }

    Strings field_lines(const Coord& k) {
        const auto& d = field(k);
        Strings out{std::to_string(int(d.size() == 1 && d[0].first == k && d[0].second == constant(1))),
                    std::to_string(d.size())};
        for (const auto& [axis, c] : d) {
            out.push_back(std::to_string(index(variables, axis)));
            out.push_back(row(variables, c));
        }
        return out;
    }

    bool graph_regular(const Expr& f) {
        if (known_scalar_unit(f)) return true;
        auto found = regular_.find(f);
        if (found != regular_.end()) return found->second;
        const auto answer = measured_ideal("graph_regular " + std::to_string(variables.size()) + " " +
                                          std::to_string(rows.size()), atlas::chart::rows(variables, joined(rows, {f})));
        return regular_[f] = answer.at(0) == "yes";
    }

    bool known_scalar_unit(const Expr& f) const { return scalar_units_.count(f) != 0; }

    std::optional<std::vector<atlas::certificate::GaloisOrbit>> working_orbits(
            const Ideal& locus, const std::vector<Ideal>& working) {
        if (!atlas::certificate::enabled() || variables.size() > 8) return std::nullopt;
        const atlas::certificate::CertificateCaps caps{4, 32, 96, 96, 12288, 8, check_time};
        std::vector<atlas::certificate::GaloisOrbit> out;
        for (const auto& piece : working) {
            const auto key = joined(locus, piece);
            auto found = finite_loci_.find(key);
            if (found == finite_loci_.end()) {
                auto centre = atlas::certificate::finite_locus(variables, joined(rows, key), units, caps);
                atlas::certificate::trace("finite_locus", centre.certified);
                found = finite_loci_.emplace(key, std::move(centre)).first;
            }
            if (!found->second.certified) return std::nullopt;
            for (const auto& orbit : found->second.orbits)
                out.push_back(orbit);
        }
        return out;
    }

    std::optional<Strings> working_points(const Ideal& locus, const std::vector<Ideal>& working) {
        Strings points;
        auto add = [](Strings& into, const Strings& values) {
            for (const auto& p : values) if (std::find(into.begin(), into.end(), p) == into.end()) into.push_back(p);
        };
        for (const auto& piece : working) {
            const Ideal k = joined(locus, piece);
            auto found = point_supports_.find(k);
            if (found == point_supports_.end()) {
                const Ideal equations = joined(rows, k);
                const auto answer = measured_ideal("frame_points " + std::to_string(variables.size()) + " " +
                                                  std::to_string(equations.size()) + " " +
                                                  std::to_string(units.size()),
                                                  atlas::chart::rows(variables, joined(equations, units)));
                std::optional<Strings> support;
                if (answer.at(0) == "points") support = Strings(answer.begin() + 1, answer.end());
                else if (auto found = working_orbits(locus, {piece})) {
                    // The locus can be sent to the rational smooth-frame tests
                    // only if it contains no orbits outside QQ.
                    if (std::all_of(found->begin(), found->end(), [](const auto& g) { return g.mu.size() == 2; })) {
                        support = Strings{};
                        for (const auto& orbit : *found) {
                            std::string p;
                            for (const auto& coord : orbit.coordinates)
                                p += (p.empty() ? "" : " ") + (coord.empty() ? std::string("0") : rational_text(coord[0]));
                            support->push_back(std::move(p));
                        }
                    }
                }
                found = point_supports_.emplace(k, support).first;
                if (support && !support->empty()) {
                    known_nonempty_ = true;
                    add(witness_points_, *support);
                }
            }
            if (!found->second) return std::nullopt;
            add(points, *found->second);
        }
        return points;
    }

    std::optional<atlas::certificate::PointJet> orbit_jet(const Expr& f,
            const atlas::certificate::GaloisOrbit& point, unsigned degree) {
        Variables dependent;
        for (const auto& v : variables)
            if (std::find(coords.begin(), coords.end(), v) == coords.end()) dependent.push_back(v);
        const atlas::certificate::CertificateCaps caps{2, 16, 1024, 1024, 131072, 32, check_time};
        return atlas::certificate::frame_jet(variables, rows, dependent, f, point, degree, caps);
    }

    // A single nonzero tangential Taylor coefficient at any known point
    // on x=0 proves that f has order zero along the whole divisor ideal.
    // This can avoid constructing even the cut basis on large frames.
    bool nonzero_on_divisor(const Expr& f, const Coord& x) const {
        if (witness_points_.empty() && finite_loci_.empty()) return false;
        if (std::find(coords.begin(), coords.end(), x) == coords.end()) return false;
        const size_t axis = index(variables, x);
        Variables dependent{x};
        for (const auto& v : variables)
            if (std::find(coords.begin(), coords.end(), v) == coords.end()) dependent.push_back(v);
        const auto equations = joined(rows, {symbol(x)});
        const atlas::certificate::CertificateCaps caps{0, 2, 32, 512, 16384, 8, check_time};
        size_t tried = 0;
        auto proves = [&](const atlas::certificate::GaloisOrbit& point) {
            if (point.coordinates.size() != variables.size()) return false;
            for (const auto& c : point.coordinates[axis]) if (c != 0) return false;
            ++tried;
            const auto jet = atlas::certificate::frame_jet(variables, equations, dependent, f, point, 2, caps);
            return jet && !jet->coefficients.empty();
        };
        for (const auto& text : witness_points_) {
            atlas::certificate::GaloisOrbit point{{0, 1}, {}};
            std::istringstream input(text);
            for (Q c; input >> c;) point.coordinates.push_back({c});
            if (proves(point)) return true;
            if (tried >= 3) return false;
        }
        for (const auto& stored : finite_loci_)
            for (const auto& point : stored.second.orbits) {
                if (proves(point)) return true;
                if (tried >= 3) return false;
            }
        return false;
    }

    std::optional<unsigned> orbit_order(const Ideal& functions, const atlas::certificate::GaloisOrbit& point) {
        for (unsigned degree : {2u, 4u, 8u, 16u}) {
            unsigned order = degree + 1;
            for (const auto& f : functions) {
                if (f.zero()) continue;
                const auto jet = orbit_jet(f, point, degree);
                if (!jet) return {};
                order = std::min(order, atlas::certificate::jet_order(*jet));
            }
            if (order <= degree) return order;
        }
        return {};  // vanishing through the cap is only a lower bound
    }

    std::optional<unsigned> finite_order(const Ideal& functions, const std::vector<Ideal>& working) {
        if (rows.empty()) return {};
        const auto points = working_orbits({}, working);
        if (!points || points->empty()) return {};
        unsigned maximum = 0;
        for (const auto& point : *points) {
            const auto order = orbit_order(functions, point);
            if (!order) return {};
            maximum = std::max(maximum, *order);
        }
        // The original search starts at order one. Its subsequent live-locus
        // test handles a working piece disjoint from the strict transform.
        return std::max(maximum, 1u);
    }

    std::optional<long> point_order(const Expr& f, const std::string& point) {
        const auto k = std::make_pair(f, point);
        auto found = point_orders_.find(k);
        if (found != point_orders_.end()) return found->second;
        auto lines = atlas::chart::rows(variables, rows);
        const auto count = lines.size();
        lines.push_back(point);
        lines.push_back(row(variables, f));
        const auto answer = measured_ideal("smooth_point_order " + std::to_string(variables.size()) + " " +
                                          std::to_string(count) + " 64", lines);
        std::optional<long> value;
        if (answer.at(0) != "unknown") value = std::stol(answer.at(0));
        point_orders_.emplace(k, value);
        return value;
    }

    bool direction_vanishes(const Expr& f, const Coord& k, unsigned degree, const Strings& points) {
        const auto base = atlas::chart::rows(variables, rows);
        const std::string head = "smooth_point_direction " + std::to_string(variables.size()) + " " +
                                 std::to_string(base.size()) + " " + std::to_string(degree) + " " +
                                 std::to_string(index(variables, k));
        std::string free;
        for (const auto& v : coords) free += (free.empty() ? "" : " ") + std::to_string(index(variables, v));
        const auto query = row(variables, f);
        for (const auto& point : points) {
            auto lines = base;
            lines.push_back(point);
            lines.push_back(query);
            lines.push_back(free);
            if (measured_ideal(head, lines) != Strings{"yes"}) return false;
        }
        return true;
    }

    bool orbit_direction_vanishes(const Expr& f, const Coord& k, unsigned degree,
                                  const std::vector<atlas::certificate::GaloisOrbit>& points,
                                  const Ideal& open) {
        const size_t axis = index(coords, k);
        for (const auto& point : points) {
            // Each open factor here is one of the original chart coordinates.
            // Coordinates are their reduced representatives modulo mu.
            if (std::any_of(open.begin(), open.end(), [&](const Expr& factor) {
                const auto& value = point.coordinates[index(variables, factor.coords().at(0))];
                return std::all_of(value.begin(), value.end(), [](const Q& c) { return c == 0; });
            })) continue;
            const auto jet = orbit_jet(f, point, degree);
            if (!jet) return false;
            // Restrict to the free k-axis by setting all other increments to
            // zero. A surviving coefficient requires the ordinary direction
            // test, which also checks the chosen contact on the whole frame.
            for (const auto& term : jet->coefficients) {
                bool on_axis = true;
                for (size_t j = 0; j < term.first.size(); ++j)
                    if (j != axis && term.first[j] != 0) on_axis = false;
                if (on_axis) return false;
            }
        }
        return true;
    }

    Strings contact_open_points(const Strings& points, const Ideal& coordinates) {
        if (coordinates.empty()) return points;
        std::string axes;
        for (const auto& v : coordinates) {
            if (!v.is_symbol()) throw Raise{"ValueError", "Expected a coordinate."};
            axes += (axes.empty() ? "" : " ") + std::to_string(index(variables, v.coords()[0]));
        }
        Strings lines{axes};
        lines.insert(lines.end(), points.begin(), points.end());
        const auto answer = measured_ideal("contact_open_points " + std::to_string(variables.size()), lines);
        return Strings(answer.begin() + 1, answer.end());
    }

    std::string membership(const Ideal& equations, const Expr& f, bool known) const {
        return measured_ideal("frame_membership " + std::to_string(variables.size()) + " " +
                             std::to_string(equations.size()) + " " + std::to_string(int(known)),
                             atlas::chart::rows(variables, joined(equations, {f}))).at(0);
    }

    bool vanishes(const Expr& f) {
        if (f.zero()) return true;
        if (variables.empty()) return empty({});
        if (rows.empty() && std::none_of(units.begin(), units.end(), [](const Expr& u) { return u.zero(); }))
            return false;
        const Expr& k = f;
        auto found = vanishing_.find(k);
        if (found != vanishing_.end()) return found->second;
        const auto result = membership(rows, f, known_nonempty_);
        if (result != "unknown") {
            const bool answer = result == "yes" || (result == "scalar" && empty({}));
            if (!answer) scalar_units_.insert(f);
            return vanishing_[k] = answer;
        }
        if (!witness_pieces_.empty()) {
            for (const auto& piece : witness_pieces_) working_points({}, {piece});
            witness_pieces_.clear();
        }
        for (const auto& p : Strings(witness_points_))
            if (point_order(f, p)) return vanishing_[k] = false;
        MeasuredCall measure("frame_vanishes_global");
        std::optional<Expr> residue;
        auto decide = [&] {
            if (!residue) residue = reduced(f);
            return residue->zero() || basis().contains(*residue);
        };
        // With the basis of the rows at hand, the normal form is cheap and
        // settles f in the rows.
        if (reducer_) {
            residue = reduced(f);
            if (residue->zero()) return vanishing_[k] = true;
        }
        if (basis_ || coords.empty() || units.empty()) return vanishing_[k] = decide();
        // Otherwise a point of the frame where f is nonzero disproves
        // vanishing without any basis. The search for such a point and the
        // decision by the basis take turns of growing length, so that
        // neither waits long on the other, whatever the load of the machine.
        // What a turn completes, such as the basis of the rows, is kept.
        const Expr probe = residue ? *residue : f;
        for (Budget budget = first_witness_budget; budget < last_witness_budget; budget *= 4) {
            const Witness found = witness(probe, budget);
            if (found == Witness::Point) return vanishing_[k] = false;
            if (found == Witness::None) break;
            if (4 * budget <= decide_exceeded_) continue;
            bool answer = false;
            const Turn turn = within(4 * budget, [&] { answer = decide(); });
            if (turn == Turn::Done) return vanishing_[k] = answer;
            if (turn == Turn::Declined) break;
            decide_exceeded_ = 4 * budget;
        }
        return vanishing_[k] = decide();
    }

    // A point of the frame where the units and f are nonzero, in a fibre
    // over fixed values of as many variables as the frame has free
    // coordinates. Such a fibre is finite in general, and a nonempty one is
    // an exact disproof that f vanishes on the frame. The sets of variables
    // are those of witness_sets; each test has `budget`, and a set that
    // exceeded a budget waits for a larger one. Point: one was found. None:
    // no set gives one. Pending: a set waits for a larger budget.
    enum class Witness { Point, None, Pending };
    Witness witness(const Expr& f, Budget budget) {
        if (witness_sets_.empty()) {
            witness_sets_ = witness_sets();
            witness_exceeded_.assign(witness_sets_.size(), Budget::zero());
            witness_declined_.assign(witness_sets_.size(), false);
        }
        bool pending = false;
        for (size_t s = 0; s < witness_sets_.size(); ++s) {
            if (witness_declined_[s]) continue;
            if (witness_exceeded_[s] >= budget) {
                pending = true;
                continue;
            }
            const Variables& fixing = witness_sets_[s];
            bool open = false;
            for (long start : {2L, -3L, 5L}) {
                Ideal fixed;
                for (size_t i = 0; i < fixing.size(); ++i)
                    fixed.push_back(symbol(fixing[i]) - constant(Q(start + static_cast<long>(i))));
                bool empty = true;
                Turn turn = Turn::Done;
                if (const auto known = cached_empty(fixed, {f})) empty = *known;
                else turn = within(budget, [&] { empty = empty_on(fixed, {f}); });
                if (turn == Turn::Expired) {
                    witness_exceeded_[s] = budget;
                    open = true;
                    break;
                }
                if (turn == Turn::Declined) {
                    witness_declined_[s] = true;
                    break;
                }
                if (!empty) return Witness::Point;
            }
            if (open) pending = true;
            // Three empty fibres over the free coordinates: f most likely
            // vanishes, which only the basis can show.
            else if (s == 0 && !witness_declined_[s]) return Witness::None;
        }
        return pending ? Witness::Pending : Witness::None;
    }

    // The sets of variables a witness fixes, in the order they are tried:
    // the free coordinates of the frame, then at most three other sets of as
    // many variables, the least Bezout number of the rows in the remaining
    // variables first. That number bounds the points of a finite fibre, and
    // the fibres over different sets can differ widely in cost: on one frame
    // of a Newton repair, 20 s over the free coordinate and 50 ms over a
    // variable of high degree in the rows.
    std::vector<Variables> witness_sets() const {
        std::vector<Variables> out{coords};
        const size_t n = variables.size(), d = coords.size();
        if (d == 0 || d >= n) return out;
        std::vector<std::pair<double, Variables>> others;
        std::vector<size_t> pick(d);
        for (size_t i = 0; i < d; ++i) pick[i] = i;
        for (size_t count = 0; count < 64; ++count) {
            Variables fixing;
            for (size_t i : pick) fixing.push_back(variables[i]);
            if (!std::is_permutation(fixing.begin(), fixing.end(), coords.begin(), coords.end())) {
                double weight = 0;
                for (const auto& g : rows) {
                    long degree = 0;
                    for (const auto& term : g.terms()) {
                        long remaining = 0;
                        for (size_t j = 0; j < g.coords().size(); ++j)
                            if (std::find(fixing.begin(), fixing.end(), g.coords()[j]) == fixing.end())
                                remaining += term.first[j].get_si();
                        degree = std::max(degree, remaining);
                    }
                    weight += std::log(static_cast<double>(std::max(degree, 1L)));
                }
                others.emplace_back(weight, std::move(fixing));
            }
            // The next combination of d of the n variables.
            size_t i = d;
            while (i > 0 && pick[i - 1] == n - d + i - 1) --i;
            if (i == 0) break;
            ++pick[i - 1];
            for (size_t j = i; j < d; ++j) pick[j] = pick[j - 1] + 1;
        }
        std::stable_sort(others.begin(), others.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < others.size() && i < 3; ++i) out.push_back(std::move(others[i].second));
        return out;
    }

    Ideal jet(const Expr& f, unsigned order) {
        if (!settings->record || rows.empty()) return compute_jet(f, order);
        auto start = recording::Clock::now();
        auto answer = compute_jet(f, order);
        auto elapsed = recording::Clock::now() - start;
        auto r = frame_request("implicit_jet", f);
        r["order"] = order;
        recording::inner(settings->record, r, settings->packed_present, json_rows(variables, answer), elapsed);
        return answer;
    }

    V frame_request(const char* kind, const Expr& f) const {
        auto r = recording::inputs(kind, variables, rows, units);
        r["coordinates"] = V(Json::arrayValue);
        for (const auto& c : coords) r["coordinates"].append(Json::UInt(index(variables, c)));
        r["poly"] = row(variables, f);
        return r;
    }

    Ideal compute_jet(const Expr& f, unsigned order) {
        const auto k = std::make_pair(f, order);
        auto found = jets_.find(k);
        if (found != jets_.end()) return found->second;
        if (order <= 1 || coords.empty() ||
            std::any_of(units.begin(), units.end(), [](const Expr& u) { return u.zero(); }))
            return {f};
        Strings answer;
        if (!rows.empty()) {
            Strings lines{"implicit_jet"};
            for (auto& line : implicit_input(f)) lines.push_back(std::move(line));
            lines.push_back(std::to_string(order));
            for (auto& line : basis_lines(variables, basis())) lines.push_back(std::move(line));
            lines.push_back(std::to_string(coords.size()));
            for (const auto& c : coords)
                for (auto& line : field_lines(c)) lines.push_back(std::move(line));
            answer = measured_affine(lines);
        } else {
            std::string axes;
            for (const auto& c : coords) axes += (axes.empty() ? "" : " ") + std::to_string(index(variables, c));
            answer = measured_affine({"affine_jet", header(variables), std::to_string(order), axes, text(variables, f)});
        }
        Ideal result{f};
        for (size_t i = 1; i < answer.size(); ++i) result.push_back(decode(variables, answer[i]));
        return jets_.emplace(k, std::move(result)).first->second;
    }

    static Strings basis_lines(const Variables& variables, const Basis& basis) {
        Strings out{std::to_string(basis.exprs.size())};
        for (const auto& f : basis.exprs) out.push_back(row(variables, f));
        return out;
    }

    Strings implicit_input(const Expr& f) {
        if (!reducer_) reducer_ = groebner(rows, variables);
        Strings out{std::to_string(variables.size())};
        for (auto& line : basis_lines(variables, *reducer_)) out.push_back(std::move(line));
        out.push_back(row(variables, f));
        return out;
    }

    bool empty(const Ideal& gens) { return empty_on(gens, {}); }
    bool inside(const Expr& unit_, const Ideal& gens) { return empty_on(gens, {unit_}); }

    bool empty_on(const Ideal& gens, const Ideal& extra) {
        auto k = std::make_pair(gens, extra);
        auto found = empty_.find(k);
        if (found != empty_.end()) return found->second;
        const bool value = frame_empty(variables, joined(rows, gens), joined(units, extra));
        empty_.emplace(std::move(k), value);
        if (!value) known_nonempty_ = true;
        return value;
    }
    std::optional<bool> cached_empty(const Ideal& gens, const Ideal& extra) const {
        auto found = empty_.find(std::make_pair(gens, extra));
        if (found == empty_.end()) return std::nullopt;
        return found->second;
    }

    std::shared_ptr<Frame> restricted(const Expr& z, const Coord& k, const Expr& unit_,
                                      const std::vector<Ideal>& witness_loci, const std::vector<Ideal>& working) {
        Variables kept;
        for (const auto& c : coords) if (c != k) kept.push_back(c);
        auto child = std::make_shared<Frame>(variables, kept, joined(rows, {z}), joined(units, {unit_}), solved);
        child->witness_pieces_ = working;
        for (const auto& gens : witness_loci) {
            if (cached_empty(gens, {unit_}) == std::optional<bool>(false) &&
                membership(joined(rows, gens), z, true) == "yes") {
                child->known_nonempty_ = true;
                break;
            }
        }
        return child;
    }

    using Move = std::function<Expr(const Expr&)>;

    std::pair<std::shared_ptr<Frame>, Move> eliminated(const Expr& z, const Coord& k,
                                                       std::optional<std::pair<Expr, Expr>> coefficients) {
        if (!coefficients) coefficients = frame_linear(variables, z, k);
        if (!coefficients) throw Raise{"TypeError", "The contact equation is not linear."};
        const auto [a, b] = *coefficients;
        const Variables source = variables;
        Move move = [source, k, a = a, b = b](const Expr& f) { return frame_restrict(source, f, k, a, b); };
        Ideal kept_rows;
        for (const auto& g : rows) {
            Expr moved = move(g);
            if (!moved.zero()) kept_rows.push_back(std::move(moved));
        }
        Variables kept_variables, kept_coords;
        for (const auto& v : variables) if (v != k) kept_variables.push_back(v);
        for (const auto& c : coords) if (c != k) kept_coords.push_back(c);
        Ideal moved_units;
        for (const auto& u : units) moved_units.push_back(move(u));
        moved_units.push_back(a);
        return {std::make_shared<Frame>(kept_variables, kept_coords, kept_rows, moved_units, joined(solved, {z})),
                move};
    }

    std::shared_ptr<Frame> changed(const std::vector<std::pair<Coord, Expr>>& swap) const {
        auto move = [&](const Ideal& gens) {
            Ideal out;
            for (const auto& g : gens) out.push_back(substitute(g, swap));
            return out;
        };
        return std::make_shared<Frame>(variables, coords, move(rows), move(units), move(solved));
    }

    bool known_nonempty() const { return known_nonempty_; }

private:
    std::map<std::string, Field> fields_;
    Held basis_, reducer_;
    std::map<std::string, std::pair<Coord, Held>> inverted_;
    std::map<std::string, Cut> cuts_;
    std::optional<Expr> unit_;
    std::unordered_map<std::pair<Expr, unsigned>, Ideal, ExprOrderHash> jets_;
    std::unordered_map<Ideal, std::optional<Strings>, IdealHash> point_supports_;
    std::unordered_map<Ideal, atlas::certificate::FiniteLocus, IdealHash> finite_loci_;
    std::unordered_map<std::pair<Expr, std::string>, std::optional<long>, ExprTextHash> point_orders_;
    std::vector<Ideal> witness_pieces_;
    Strings witness_points_;
    std::vector<Variables> witness_sets_;
    std::vector<Budget> witness_exceeded_;
    std::vector<bool> witness_declined_;
    Budget decide_exceeded_ = Budget::zero();
    std::unordered_map<std::pair<Ideal, Ideal>, bool, IdealPairHash> empty_;
    std::unordered_map<Expr, bool, ExprHash> vanishing_, regular_;
    bool known_nonempty_ = false;
    std::unordered_set<Expr, ExprHash> scalar_units_;
};
using FramePtr = std::shared_ptr<Frame>;

// ---------------------------------------------------------------- presentations

using Exponents = Labelled<Q>;

struct Element {
    Exponents exps;
    Expr poly;
    Q weight;
};

// engine/centre_weights.py `Presentation`.
struct Presentation {
    std::vector<std::string> labels;
    Strings lines;

    Presentation(const std::vector<std::string>& labels_, const std::vector<Element>& collection) : labels(labels_) {
        lines.push_back(std::to_string(labels.size()) + " " + std::to_string(collection.size()));
        for (const auto& element : collection) {
            std::string line = rational_text(element.weight);
            for (const auto& h : labels) {
                const Q* e = element.exps.find(h);
                if (!e) throw Raise{"KeyError", h};
                line += " " + rational_text(*e);
            }
            lines.push_back(line);
        }
    }
    Strings request(const std::string& operation, const Strings& extra = {}) const {
        Strings all{operation};
        all.insert(all.end(), lines.begin(), lines.end());
        all.insert(all.end(), extra.begin(), extra.end());
        return measured_affine(all);
    }
    std::vector<Exponents> residual() const {
        std::vector<Exponents> out;
        for (const auto& line : request("bm_residual")) {
            std::istringstream words(line);
            Exponents row;
            size_t j = 0;
            for (std::string word; words >> word; ++j) row.items.emplace_back(labels.at(j), fraction(V(word)));
            out.push_back(std::move(row));
        }
        return out;
    }
    std::vector<Q> candidate_values(const std::vector<std::vector<size_t>>& strata,
                                    const std::vector<std::vector<unsigned>>& bounds) const {
        Strings extra;
        for (size_t i = 0; i < strata.size(); ++i) {
            std::string line = std::to_string(strata[i].size());
            for (auto id : strata[i]) line += " " + std::to_string(id);
            for (auto order : bounds[i]) line += " " + std::to_string(order);
            extra.push_back(line);
        }
        std::vector<Q> out;
        for (const auto& line : request("bm_values", extra)) out.push_back(fraction(V(line)));
        return out;
    }
    Q point_maximum(const std::vector<std::pair<std::vector<size_t>, std::vector<long>>>& point_orders) const {
        Strings extra;
        for (const auto& [ids, orders] : point_orders) {
            std::string line = std::to_string(ids.size());
            for (auto id : ids) line += " " + std::to_string(id);
            for (auto order : orders) line += " " + std::to_string(order);
            extra.push_back(line);
        }
        return fraction(V(request("bm_point_maximum", extra).at(0)));
    }
    std::vector<std::vector<Z>> requirements(const std::vector<std::vector<size_t>>& strata, const Q& value) const {
        Strings extra{rational_text(value)};
        for (const auto& ids : strata) {
            std::string line = std::to_string(ids.size());
            for (auto id : ids) line += " " + std::to_string(id);
            extra.push_back(line);
        }
        std::vector<std::vector<Z>> out;
        for (const auto& line : request("bm_requirements", extra)) {
            std::istringstream words(line);
            std::vector<Z> row;
            for (std::string word; words >> word;) row.emplace_back(word);
            out.push_back(std::move(row));
        }
        return out;
    }
};

// ---------------------------------------------------------------- the invariant

struct State {
    FramePtr frame;
    std::vector<Element> coll;
    Ideal extra;
    std::vector<std::pair<std::string, Coord>> fresh;  // the divisors that are not old so far
    Ideal locus;
    std::vector<Ideal> working;
    Invariant prefix;
    std::vector<std::vector<std::pair<Coord, Expr>>> undo;
};

struct Found {
    Invariant value;
    V key;
    Ideal centre;
    State state;
};

struct Context {
    std::map<std::string, std::optional<V>> records;  // invariant rows, None for given divisors
    std::vector<std::string> births;
    Ideal fixed;
};

const Coord* lookup(const std::vector<std::pair<std::string, Coord>>& fresh, const std::string& label) {
    for (const auto& [h, v] : fresh) if (h == label) return &v;
    return nullptr;
}

bool contains(const Ideal& ideal, const Expr& f) { return std::find(ideal.begin(), ideal.end(), f) != ideal.end(); }

std::vector<Found> level_(const State& st, Context& ctx);

// engine/centres.py `_settle`.
Element settle(const Element& element, const Frame& frame, const std::vector<std::pair<std::string, Coord>>& fresh,
               const std::vector<std::string>& through, const std::vector<std::pair<std::string, Coord>>& rest) {
    std::vector<std::string> keys;
    for (const auto& [h, e] : element.exps.items) keys.push_back(h);
    for (const auto& h : through) if (std::find(keys.begin(), keys.end(), h) == keys.end()) keys.push_back(h);
    V fields;
    fields["exponents"] = V(Json::arrayValue);
    for (const auto& h : keys) {
        const Q* e = element.exps.find(h);
        fields["exponents"].append(rational_text(e ? *e : Q(0)));
    }
    fields["through"] = V(Json::arrayValue);
    for (const auto& h : through)
        fields["through"].append(Json::UInt(std::find(keys.begin(), keys.end(), h) - keys.begin()));
    const V updated = level("settle", fields, {rational_text(element.weight)});
    const Z power_(updated["power"].isString() ? updated["power"].asString() : std::to_string(updated["power"].asInt64()));
    Exponents scaled;
    for (size_t i = 0; i < keys.size(); ++i) scaled.items.emplace_back(keys[i], fraction(updated["exponents"][Json::ArrayIndex(i)]));
    Ideal factors;
    for (const auto& h : through) {
        const Q& e = *scaled.find(h);
        mpz_class n;
        mpz_tdiv_q(n.get_mpz_t(), e.get_num_mpz_t(), e.get_den_mpz_t());
        factors.push_back(power(symbol(*lookup(fresh, h)), n));
    }
    Element out;
    for (const auto& [h, e] : scaled.items)
        if (lookup(rest, h) && e != 0) out.exps.items.emplace_back(h, e);
    out.poly = frame_function(frame.variables, power(element.poly, power_) * product(factors));
    out.weight = fraction(updated["weight"]);
    return out;
}

// engine/centres.py `_remove_coordinate_powers`.
std::pair<std::vector<Z>, Expr> coordinate_powers(Frame& frame, const Expr& poly, const Variables& divisors, bool scalar_unit) {
    Strings answer;
    if (!frame.rows.empty() && !scalar_unit) {
        Strings lines{"implicit_coordinates"};
        for (auto& line : frame.implicit_input(poly)) lines.push_back(std::move(line));
        lines.push_back(row(frame.variables, frame.unit()));
        lines.push_back(std::to_string(divisors.size()));
        bool unchanged = atlas::certificate::enabled() && !poly.zero();
        for (const auto& v : divisors) {
            if (unchanged && frame.nonzero_on_divisor(poly, v)) {
                lines.push_back("absent");
                continue;
            }
            const auto& cut = frame.cut(v);
            if (cut.kind == Frame::Cut::Absent) {
                lines.push_back("absent");
                continue;
            }
            // Until a division takes place the residual is still poly. Its
            // first coefficient on this divisor is the class modulo (R,v)
            // on the specified open set. A nonzero class proves order zero,
            // exactly the stopping test of implicit_coordinates. In that
            // case no inverse-variable elimination basis is needed.
            if (unchanged && !cut.first->contains(poly) &&
                (cut.kind == Frame::Cut::Constant || !cut.second->contains(poly))) {
                lines.push_back("absent");
                continue;
            }
            unchanged = false;
            const auto [t, over] = frame.over(v);
            lines.push_back("present");
            for (auto& line : Frame::basis_lines(frame.variables, *cut.first)) lines.push_back(std::move(line));
            if (cut.kind == Frame::Cut::Constant) lines.push_back("0");
            else for (auto& line : Frame::basis_lines(cut.coordinates, *cut.second)) lines.push_back(std::move(line));
            Variables extended{t};
            extended.insert(extended.end(), frame.variables.begin(), frame.variables.end());
            for (auto& line : Frame::basis_lines(extended, *over)) lines.push_back(std::move(line));
        }
        answer = measured_affine(lines);
        if (answer == Strings{"quotient_unavailable"})
            throw Raise{"GiveUp", "A quotient by the equation of a divisor was not found."};
    } else {
        std::string axes;
        for (const auto& v : divisors) axes += (axes.empty() ? "" : " ") + std::to_string(index(frame.variables, v));
        answer = measured_affine({"coordinate_residual", header(frame.variables), axes, text(frame.variables, poly)});
    }
    std::vector<Z> orders;
    for (size_t i = 0; i + 1 < answer.size(); ++i) orders.emplace_back(answer[i]);
    return {orders, decode(frame.variables, answer.back())};
}

V powers_result(const Variables& vars, const std::pair<std::vector<Z>, Expr>& answer) {
    V value;
    value["orders"] = atlas::sparse_json::strings(answer.first);
    value["residual"] = row(vars, answer.second);
    return value;
}

std::pair<std::vector<Z>, Expr> remove_coordinate_powers(Frame& frame, const Expr& poly, const Variables& divisors) {
    bool scalar = frame.known_scalar_unit(poly);
    if (!settings->record) return coordinate_powers(frame, poly, divisors, scalar);
    auto start = recording::Clock::now();
    auto answer = coordinate_powers(frame, poly, divisors, scalar);
    auto elapsed = recording::Clock::now() - start;
    auto r = frame.frame_request("remove_coordinate_powers", poly);
    r["scalar_unit"] = scalar;
    r["divisors"] = V(Json::arrayValue);
    for (const auto& v : divisors) r["divisors"].append(Json::UInt(index(frame.variables, v)));
    recording::inner(settings->record, r, settings->packed_present, powers_result(frame.variables, answer), elapsed);
    return answer;
}

V replay_inner(const V& r) {
    Variables vars;
    for (Json::ArrayIndex i = 0; i < r["names"].size(); ++i)
        vars.push_back({r["names"][i].asString(), r["identities"][i].asInt64()});
    auto read = [&](const V& lines) {
        Ideal out;
        for (const auto& line : lines) out.push_back(decode(vars, line.asString()));
        return out;
    };
    const auto eq = read(r["equations"]), extra = read(r["extra"]);
    const std::string kind = r["kind"].asString();
    if (kind == "empty_locus") return empty_locus(vars, eq);
    if (kind == "frame_empty") return frame_empty(vars, eq, extra);
    if (kind == "ideal_subset") return ideal_subset(vars, eq, extra);
    if (kind == "radical_subset") return radical_subset(vars, eq, extra);
    auto axes = [&](const V& indices) {
        Variables selected;
        for (const auto& i : indices) selected.push_back(vars.at(i.asUInt()));
        return selected;
    };
    Frame frame(vars, axes(r["coordinates"]), eq, extra);
    auto poly = decode(vars, r["poly"].asString());
    if (kind == "implicit_jet") return json_rows(vars, frame.jet(poly, r["order"].asUInt()));
    if (kind == "remove_coordinate_powers")
        return powers_result(vars, coordinate_powers(frame, poly, axes(r["divisors"]), r["scalar_unit"].asBool()));
    throw std::invalid_argument("Unknown recorded centre operation.");
}

// engine/centres.py `_contact`: each state on an open set with maximal
// contact is handed to `yield_` with the choice made.
using Choice = std::tuple<size_t, Coord, unsigned>;

void contact(const State& st, Context& ctx, const std::vector<Choice>& banned,
             const std::function<void(const State&, const Choice&)>& yield_) {
    std::vector<Ideal> remaining = st.working;
    State current = st;
    unsigned attempts = 0;
    while (!remaining.empty()) {
        check_time();
        bool yielded = false;
        FramePtr frame = current.frame;
        const auto& fresh = current.fresh;
        V ranks(Json::arrayValue);
        Strings weights;
        for (const auto& element : current.coll) {
            Invariant rank{{false, element.weight}, {false, Q(long(element.exps.items.size()))},
                           {false, Q(count_ops(element.poly))}};
            ranks.append(invariant_row(rank));
            weights.push_back(rational_text(element.weight));
        }
        V fields;
        fields["ranks"] = ranks;
        fields["integral_weight"] = true;
        const V ranked = level("candidate_order", fields, weights);
        for (const auto& position : ranked) {
            const size_t index_ = position.asUInt();
            const Element element = current.coll.at(index_);
            const Expr& poly = element.poly;
            if (frame->vanishes(poly)) continue;
            std::vector<std::string> names;
            for (const auto& [h, e] : element.exps.items) if (lookup(fresh, h)) names.push_back(h);
            V candidate_fields;
            candidate_fields["exponents"] = V(Json::arrayValue);
            for (const auto& h : names) candidate_fields["exponents"].append(rational_text(*element.exps.find(h)));
            const V candidate = level("contact_candidate", candidate_fields, {rational_text(element.weight)});
            Ideal factors;
            for (const auto& i : candidate["support"]) factors.push_back(symbol(*lookup(fresh, names.at(i.asUInt()))));
            const Expr monomial = product(factors);
            const unsigned degree = static_cast<unsigned>(std::stoul(candidate["degree"].isString()
                                                                         ? candidate["degree"].asString()
                                                                         : std::to_string(candidate["degree"].asUInt64())));
            std::optional<Strings> points;
            std::optional<std::vector<atlas::certificate::GaloisOrbit>> orbits;
            if (!frame->rows.empty() && candidate["probe_direction"].asBool()) {
                points = frame->working_points({}, remaining);
                if (!points) points = frame->working_points(current.locus, remaining);
                if (!points) orbits = frame->working_orbits(current.locus, remaining);
            }
            const Variables coords = frame->coords;
            for (const auto& k : coords) {
                if (std::find(banned.begin(), banned.end(), Choice{index_, k, attempts}) != banned.end()) continue;
                bool absent = false;
                std::vector<std::string> absent_labels;
                for (const auto& [h, v] : fresh) if (v == k) { absent = true; absent_labels.push_back(h); }
                if (points || orbits) {
                    Ideal open = factors;
                    if (absent) open.push_back(symbol(k));
                    if (points) {
                        const auto active = frame->contact_open_points(*points, open);
                        if (active.empty() || frame->direction_vanishes(poly, k, degree, active)) continue;
                    } else if (frame->orbit_direction_vanishes(poly, k, degree, *orbits, open)) continue;
                }
                const Ideal chain = frame->derivative_chain(poly, k, degree);
                const Expr z = chain[chain.size() - 2], top = chain.back();
                if (frame->vanishes(top)) continue;
                const Expr unit = frame_function(frame->variables, top * monomial * (absent ? symbol(k) : constant(1)));
                std::vector<Ideal> hit;
                for (const auto& w : remaining)
                    if (!frame->inside(unit, joined(current.locus, w))) hit.push_back(w);
                if (hit.empty()) continue;
                FramePtr inside;
                Frame::Move move;
                std::optional<std::pair<Expr, Expr>> coefs;
                if (frame->rows.empty()) coefs = frame_linear(frame->variables, z, k);
                if (frame->rows.empty() && coefs) {
                    auto [eliminated, mover] = frame->eliminated(z, k, coefs);
                    move = mover;
                    Ideal units = eliminated->units;
                    units.push_back(move(monomial));
                    if (absent) units.push_back(move(symbol(k)));
                    inside = std::make_shared<Frame>(eliminated->variables, eliminated->coords, eliminated->rows, units,
                                                     eliminated->solved);
                } else {
                    std::vector<Ideal> loci;
                    for (const auto& w : hit) loci.push_back(joined(current.locus, w));
                    inside = frame->restricted(z, k, unit, loci, hit);
                    const Variables target = inside->variables;
                    move = [target](const Expr& f) { return frame_function(target, f); };
                }
                std::vector<Element> coll;
                Strings marks_weights;
                for (const auto& e : current.coll) marks_weights.push_back(rational_text(e.weight));
                const V marks = level("contact", V(Json::objectValue), marks_weights);
                for (size_t i = 0; i < current.coll.size(); ++i) {
                    const Element& item = current.coll[i];
                    const V& row_marks = marks[Json::ArrayIndex(i)];
                    Exponents e;
                    for (const auto& [h, x] : item.exps.items)
                        if (std::find(absent_labels.begin(), absent_labels.end(), h) == absent_labels.end())
                            e.items.emplace_back(h, x);
                    Ideal derivatives;
                    if (item.poly == poly && row_marks.size() <= chain.size()) derivatives = chain;
                    else derivatives = frame->derivative_chain(item.poly, k, row_marks.size() - 1);
                    for (size_t j = 0; j < derivatives.size() && j < row_marks.size(); ++j) {
                        Expr moved = move(derivatives[j]);
                        if (!inside->vanishes(moved)) coll.push_back({e, moved, fraction(row_marks[Json::ArrayIndex(j)])});
                    }
                }
                auto ideal = [&](const Ideal& gens) {
                    Ideal out;
                    for (const auto& g : gens) {
                        Expr moved = move(g);
                        if (!moved.zero()) out.push_back(std::move(moved));
                    }
                    return out;
                };
                for (const auto& g : ideal(current.extra))
                    if (!inside->vanishes(g)) coll.push_back({Exponents{}, g, Q(1)});
                State next = current;
                next.frame = inside;
                next.coll = std::move(coll);
                next.extra.clear();
                next.locus = ideal(current.locus);
                next.fresh.clear();
                for (const auto& [h, v] : current.fresh)
                    if (std::find(absent_labels.begin(), absent_labels.end(), h) == absent_labels.end())
                        next.fresh.emplace_back(h, v);
                next.working.clear();
                for (const auto& w : hit) next.working.push_back(ideal(w));
                yielded = true;
                yield_(next, Choice{index_, k, attempts});
                std::vector<Ideal> following;
                for (const auto& w : remaining)
                    if (std::find(hit.begin(), hit.end(), w) == hit.end()) following.push_back(w);
                for (const auto& w : hit) following.push_back(joined(w, {unit}));
                remaining.clear();
                for (const auto& w : following)
                    if (!frame->empty(joined(current.locus, w))) remaining.push_back(w);
                if (remaining.empty()) return;
            }
        }
        // Some point has no pure derivative of the right order that is not zero:
        // change the complementary coordinates linearly.
        ++attempts;
        Variables free, bases;
        for (const auto& c : frame->coords) {
            if (!contains(ctx.fixed, symbol(c))) free.push_back(c);
            bool divisor = false;
            for (const auto& [h, v] : fresh) if (v == c) divisor = true;
            if (!divisor) bases.push_back(c);
        }
        if (attempts > 8 || bases.empty() || free.size() < 1) throw NoContact{"No hypersurface of maximal contact was found."};
        // With one free coordinate that is the only base every shear is empty.
        // An attempt that yielded nothing, with no choice banned for it, then
        // repeats in every later attempt, which may try only fewer choices.
        if (!yielded && free.size() == 1 && bases == free &&
            std::none_of(banned.begin(), banned.end(), [&](const Choice& c) { return std::get<2>(c) == attempts - 1; }))
            throw NoContact{"No hypersurface of maximal contact was found."};
        V shear_fields;
        shear_fields["attempt"] = attempts;
        shear_fields["free"] = Json::UInt(free.size());
        shear_fields["bases"] = Json::UInt(bases.size());
        const V shear = level("contact_shear", shear_fields);
        const Coord base = bases.at(shear["base"].asUInt());
        std::vector<std::pair<Coord, Expr>> swap, back;
        for (size_t i = 0; i < free.size() && i < shear["coefficients"].size(); ++i) {
            if (free[i] == base) continue;
            const Expr value = symbol(free[i]) + scaled(symbol(base), fraction(shear["coefficients"][Json::ArrayIndex(i)]));
            swap.emplace_back(free[i], value);
            back.emplace_back(free[i], symbol(free[i]) - (value - symbol(free[i])));
        }
        if (swap.empty()) continue;
        auto move = [&](const Ideal& gens) {
            Ideal out;
            for (const auto& g : gens) out.push_back(frame_function(frame->variables, substitute(g, swap)));
            return out;
        };
        State next = current;
        next.frame = frame->changed(swap);
        for (auto& element : next.coll) element.poly = frame_function(frame->variables, substitute(element.poly, swap));
        next.extra = move(current.extra);
        next.locus = move(current.locus);
        next.working.clear();
        for (const auto& w : current.working) next.working.push_back(move(w));
        next.undo.push_back(back);
        current = std::move(next);
        for (auto& w : remaining) w = move(w);
    }
}

std::vector<Found> residue(const State& st, Context& ctx);

// A working ideal is passed on unchanged only when all its geometric points
// remain in the current locus/open and agree on this coefficient. Subsequent
// contact decisions may consult the working ideal before adding the locus.
std::optional<bool> coordinate_line_piece(const State& st, const Ideal& piece, const Expr& f) {
    const Frame& frame = *st.frame;
    const atlas::certificate::CertificateCaps caps{2, 32, 96, 128, 16384, 8, check_time};
    const auto points = atlas::certificate::finite_locus(frame.variables, piece, {}, caps);
    if (!points.certified || points.orbits.empty()) return {};
    std::optional<bool> common;
    for (const auto& point : points.orbits) {
        auto matches = [&](const Ideal& equations, bool zero) {
            return std::all_of(equations.begin(), equations.end(), [&](const Expr& g) {
                const auto value = atlas::certificate::taylor_jet(frame.variables, g, point, 0, caps);
                return value && value->coefficients.empty() == zero;
            });
        };
        if (!matches(st.locus, true) || !matches(frame.units, false)) return {};
        auto on = atlas::certificate::nonzero_on_coordinate_line(frame.variables, frame.rows,
                                                                  frame.coords.front(), f, point, caps);
        if (!on || (common && *on != *common)) return {};
        common = on;
    }
    return common;
}

// engine/centres.py `_groups`.
std::vector<std::pair<std::vector<Ideal>, std::vector<Element>>> groups(const State& st) {
    Frame& frame = *st.frame;
    if (frame.rows.empty()) {
        std::vector<Element> nonzero;
        for (const auto& item : st.coll) if (!item.poly.zero()) nonzero.push_back(item);
        return {{st.working, nonzero}};
    }
    auto distinct_pieces = [&](const std::vector<Ideal>& ideals, bool check_empty) {
        std::vector<Ideal> pieces;
        for (const auto& w : ideals) if (std::find(pieces.begin(), pieces.end(), w) == pieces.end()) pieces.push_back(w);
        if (check_empty) {
            std::vector<Ideal> kept;
            for (const auto& w : pieces) if (!frame.empty(joined(st.locus, w))) kept.push_back(w);
            pieces = std::move(kept);
        }
        if (pieces.size() < 2) return pieces;
        std::vector<std::pair<Ideal, Ideal>> representatives;
        for (const auto& w : pieces) {
            const Ideal basis = ideal_basis(frame.variables, joined(joined(frame.rows, st.locus), w));
            if (std::none_of(representatives.begin(), representatives.end(),
                             [&](const auto& item) { return item.first == basis; }))
                representatives.emplace_back(basis, w);
        }
        std::vector<Ideal> out;
        for (auto& item : representatives) out.push_back(std::move(item.second));
        return out;
    };
    std::vector<Ideal> ideals;
    auto pack = [&](const std::vector<Ideal>& work) {
        V out(Json::arrayValue);
        for (const auto& w : work) {
            auto found = std::find(ideals.begin(), ideals.end(), w);
            if (found == ideals.end()) {
                ideals.push_back(w);
                found = ideals.end() - 1;
            }
            out.append(Json::UInt(found - ideals.begin()));
        }
        return out;
    };
    V fields;
    fields["work"] = pack(distinct_pieces(st.working, false));
    fields["count"] = Json::UInt(st.coll.size());
    const V found = centre_search("grouped_loci", fields, [&](const V& task) -> V {
        const Expr& f = st.coll.at(task["i"].asUInt()).poly;
        const auto operation = task["query"].asString();
        if (operation == "regular") return frame.graph_regular(f);
        if (operation == "vanishes") return frame.vanishes(f);
        std::vector<Ideal> work;
        for (const auto& i : task["work"]) work.push_back(ideals.at(i.asUInt()));
        if (operation == "working_orders") {
            auto points = frame.working_points({}, work);
            if (!points && !st.locus.empty()) points = frame.working_points(st.locus, work);
            V orders(Json::arrayValue);
            if (!points) {
                const auto orbits = frame.working_orbits(st.locus, work);
                if (!orbits) return V();
                for (const auto& point : *orbits) {
                    const auto order = frame.orbit_order({f}, point);
                    orders.append(order ? V(*order) : V());
                }
                return orders;
            }
            for (const auto& p : *points) {
                const auto order = frame.point_order(f, p);
                orders.append(order ? V(Json::Int64(*order)) : V());
            }
            return orders;
        }
        if (operation == "live") {
            std::vector<Ideal> live;
            for (const auto& w : work) if (!frame.empty(joined(st.locus, w))) live.push_back(w);
            return pack(live);
        }
        // In the automatic race, speeding up the Newton worker's split can
        // change which resolution is published within its head start.
        if (!settings->reference_group_split && atlas::certificate::enabled() && frame.coords.size() == 1 &&
            frame.variables.size() == frame.rows.size() + 1) {
            V local;
            local["on"] = V(Json::arrayValue);
            local["off"] = V(Json::arrayValue);
            local["overlap"] = false;
            bool proved = true;
            for (const auto& i : task["work"]) {
                const auto on = coordinate_line_piece(st, ideals.at(i.asUInt()), f);
                if (!on) { proved = false; break; }
                local[*on ? "on" : "off"].append(i);
            }
            if (atlas::certificate::trace("finite_coordinate_line_split", proved)) return local;
        }
        // Only the zero sets of these pieces matter, so the cheaper grevlex
        // bases serve: a lexicographic basis of a curve can be enormous.
        const Ideal support = saturate_grevlex(frame.variables, frame.rows, f, "group_support_saturation");
        std::vector<Ideal> on_pieces, off_pieces;
        for (const auto& w : work) on_pieces.push_back(joined(w, support));
        for (const auto& w : work)
            for (const auto& g : support)
                off_pieces.push_back(saturate_grevlex(frame.variables, joined(joined(frame.rows, st.locus), w), g,
                                                      "group_off_saturation"));
        const auto on = distinct_pieces(on_pieces, true), off = distinct_pieces(off_pieces, true);
        V answer;
        answer["on"] = pack(on);
        answer["off"] = pack(off);
        bool overlap = false;
        for (const auto& w : off)
            if (!frame.empty(joined(joined(st.locus, w), support))) { overlap = true; break; }
        answer["overlap"] = overlap;
        return answer;
    });
    if (found.isNull()) throw Raise{"GiveUp", "A function vanishes identically near only part of a locus."};
    std::vector<std::pair<std::vector<Ideal>, std::vector<Element>>> out;
    for (const auto& item : found) {
        std::vector<Ideal> work;
        for (const auto& i : item[0]) work.push_back(ideals.at(i.asUInt()));
        std::vector<Element> selected;
        for (const auto& i : item[1]) selected.push_back(st.coll.at(i.asUInt()));
        out.emplace_back(std::move(work), std::move(selected));
    }
    return out;
}

// engine/centres.py `_residual`.
std::vector<Found> residual(const State& st, Context& ctx) {
    std::vector<Found> out;
    for (auto& [working, coll] : groups(st)) {
        State next = st;
        next.working = working;
        if (coll.empty()) {
            Invariant value = st.prefix;
            value.push_back({true, Q(0)});
            out.push_back({value, V(Json::arrayValue), st.locus, next});
        } else {
            next.coll = coll;
            for (auto& item : residue(next, ctx)) out.push_back(std::move(item));
        }
    }
    return out;
}

// engine/centres.py `_level`.
std::vector<Found> level_(const State& st, Context& ctx) {
    check_time();
    Frame& frame = *st.frame;
    const auto& fresh = st.fresh;
    auto here = [&](const Ideal& gens) {
        for (const auto& w : st.working)
            if (!frame.empty(joined(joined(st.locus, gens), w))) return true;
        return false;
    };
    std::vector<std::string> labels;
    for (const auto& [h, v] : fresh) labels.push_back(h);
    V records(Json::arrayValue);
    for (const auto& h : labels) {
        auto found = ctx.records.find(h);
        if (found == ctx.records.end() || !found->second) {
            records.append(V());
            continue;
        }
        V row(Json::arrayValue);
        for (Json::ArrayIndex i = 0; i < found->second->size() && i < st.prefix.size(); ++i)
            row.append((*found->second)[i]);
        records.append(row);
    }
    V fields;
    fields["records"] = records;
    fields["prefix"] = invariant_row(st.prefix);
    std::vector<std::string> old;
    for (const auto& i : level("old_divisors", fields)) old.push_back(labels.at(i.asUInt()));
    std::vector<std::string> through;
    for (const auto& h : old) if (here({symbol(*lookup(fresh, h))})) through.push_back(h);
    const auto subsets = divisor_subsets(through, [&](const std::vector<std::string>& chosen) {
        Ideal gens;
        for (const auto& h : chosen) gens.push_back(symbol(*lookup(fresh, h)));
        return here(gens);
    }, true);
    std::vector<Found> out;
    for (const auto& chosen : subsets) {
        Ideal locus = st.locus;
        for (const auto& h : chosen) locus.push_back(symbol(*lookup(fresh, h)));
        std::vector<Ideal> working;
        for (const auto& w : st.working) if (!frame.empty(joined(locus, w))) working.push_back(w);
        std::vector<std::pair<std::string, Coord>> rest;
        for (const auto& [h, v] : fresh)
            if (std::find(old.begin(), old.end(), h) == old.end()) rest.emplace_back(h, v);
        std::vector<Element> coll;
        for (const auto& element : st.coll) coll.push_back(settle(element, frame, fresh, chosen, rest));
        State start = st;
        start.coll = coll;
        start.extra.clear();
        for (const auto& h : chosen) start.extra.push_back(symbol(*lookup(fresh, h)));
        start.fresh = rest;
        start.locus = locus;
        start.working = working;
        start.prefix.push_back({false, Q(long(chosen.size()))});
        std::vector<Choice> banned;
        while (true) {
            std::vector<Found> part;
            std::optional<Choice> choice;
            try {
                contact(start, ctx, banned, [&](const State& piece, const Choice& made) {
                    choice = made;
                    for (auto& item : residual(piece, ctx)) part.push_back(std::move(item));
                    choice.reset();
                });
            } catch (const NoContact&) {
                if (!choice || std::find(banned.begin(), banned.end(), *choice) != banned.end()) throw;
                banned.push_back(*choice);
                continue;
            }
            for (auto& item : part) out.push_back(std::move(item));
            break;
        }
    }
    return out;
}

// engine/centres.py `_residue`.
std::vector<Found> residue(const State& st, Context& ctx) {
    check_time();
    Frame& frame = *st.frame;
    const auto& fresh = st.fresh;
    auto here = [&](const Ideal& gens) {
        for (const auto& w : st.working)
            if (!frame.empty(joined(joined(st.locus, gens), w))) return true;
        return false;
    };
    std::vector<std::string> live;
    for (const auto& [h, v] : fresh) if (here({symbol(v)})) live.push_back(h);
    std::vector<Element> normal_;
    for (const auto& element : st.coll) {
        Exponents exps;
        for (const auto& h : live) {
            const Q* e = element.exps.find(h);
            exps.items.emplace_back(h, e ? *e : Q(0));
        }
        Expr poly = element.poly;
        if (!live.empty()) {
            Variables divisors;
            for (const auto& h : live) divisors.push_back(*lookup(fresh, h));
            auto [orders, residual_] = remove_coordinate_powers(frame, poly, divisors);
            poly = residual_;
            V fields;
            fields["orders"] = V(Json::arrayValue);
            for (const auto& o : orders) fields["orders"].append(o.get_str());
            Strings weights;
            for (const auto& [h, e] : exps.items) weights.push_back(rational_text(e));
            const V adjusted = level("add_orders", fields, weights);
            Exponents updated;
            for (size_t i = 0; i < live.size(); ++i) updated.items.emplace_back(live[i], fraction(adjusted[Json::ArrayIndex(i)]));
            exps = std::move(updated);
        }
        normal_.push_back({exps, poly, element.weight});
    }
    const auto presentation = Presentation(live, normal_).residual();
    const Exponents alpha = presentation.at(0);
    std::vector<Element> rest;
    for (size_t i = 0; i < normal_.size(); ++i) rest.push_back({presentation.at(i + 1), normal_[i].poly, normal_[i].weight});
    const Presentation table(live, rest);
    const auto strata = divisor_subsets(live, [&](const std::vector<std::string>& chosen) {
        Ideal gens;
        for (const auto& h : chosen) gens.push_back(symbol(*lookup(fresh, h)));
        return here(gens);
    });
    std::vector<std::vector<size_t>> indices;
    for (const auto& chosen : strata) {
        std::vector<size_t> ids;
        for (const auto& h : chosen) ids.push_back(std::find(live.begin(), live.end(), h) - live.begin());
        indices.push_back(std::move(ids));
    }
    auto conditions = [&](const Q& value) {
        std::vector<Ideal> out;
        const auto required = table.requirements(indices, value);
        for (size_t s = 0; s < strata.size() && s < required.size(); ++s) {
            Ideal gens;
            for (const auto& h : strata[s]) gens.push_back(symbol(*lookup(fresh, h)));
            for (size_t i = 0; i < rest.size() && i < required[s].size(); ++i)
                if (required[s][i] >= 1)
                    for (auto& d : frame.jet(rest[i].poly, static_cast<unsigned>(required[s][i].get_ui()))) gens.push_back(d);
            out.push_back(std::move(gens));
        }
        return out;
    };
    auto point_maximum = [&]() -> std::optional<Q> {
        std::vector<std::pair<std::vector<size_t>, std::vector<long>>> orders;
        for (size_t s = 0; s < strata.size(); ++s) {
            check_time();
            Ideal divisor;
            for (const auto& h : strata[s]) divisor.push_back(symbol(*lookup(fresh, h)));
            const Ideal support = joined(st.locus, divisor);
            const auto points = frame.working_points(support, st.working);
            if (!points) {
                auto orbits = frame.working_orbits(support, st.working);
                if (!orbits) return std::nullopt;
                for (const auto& point : *orbits) {
                    std::vector<long> row;
                    for (const auto& item : rest) {
                        const auto order = frame.orbit_order({item.poly}, point);
                        if (!order) return std::nullopt;
                        row.push_back(*order);
                    }
                    orders.emplace_back(indices[s], std::move(row));
                }
                continue;
            }
            for (const auto& point : *points) {
                std::vector<long> row;
                for (const auto& item : rest) {
                    const auto order = frame.point_order(item.poly, point);
                    if (!order) return std::nullopt;
                    row.push_back(*order);
                }
                orders.emplace_back(indices[s], row);
            }
        }
        if (orders.empty()) return std::nullopt;
        return table.point_maximum(orders);
    };
    std::optional<Q> value;
    if (!frame.rows.empty()) value = point_maximum();
    if (!value) {
        std::vector<std::vector<unsigned>> bounds;
        for (const auto& chosen : strata) {
            Ideal divisor;
            for (const auto& h : chosen) divisor.push_back(symbol(*lookup(fresh, h)));
            std::vector<unsigned> orders;
            for (const auto& item : rest)
                orders.push_back(jet_order(0, [&](unsigned k) { return here(joined(divisor, frame.jet(item.poly, k))); }));
            bounds.push_back(std::move(orders));
        }
        const auto values = table.candidate_values(indices, bounds);
        V fields;
        fields["count"] = Json::UInt(values.size());
        const V selected = centre_search("maximum_threshold", fields, [&](const V& task) -> V {
            check_time();
            for (const auto& gens : conditions(values.at(task["i"].asUInt())))
                if (here(gens)) return true;
            return false;
        });
        value = values.at(selected.asUInt());
    }
    if (*value == 0) {
        // The monomial case [BM, (3.2)].
        V fields;
        fields["strata"] = V(Json::arrayValue);
        for (const auto& ids : indices) {
            V row(Json::arrayValue);
            for (auto id : ids) row.append(Json::UInt(id));
            fields["strata"].append(row);
        }
        Strings weights;
        for (const auto& h : live) weights.push_back(rational_text(*alpha.find(h)));
        std::vector<std::vector<std::string>> sets;
        for (const auto& i : level("monomial", fields, weights)) sets.push_back(strata.at(i.asUInt()));
        if (sets.empty()) throw Raise{"GiveUp", "The monomial part of a presentation has order less than one."};
        V birth_fields;
        birth_fields["births"] = strings(ctx.births);
        birth_fields["groups"] = V(Json::arrayValue);
        for (const auto& set : sets) birth_fields["groups"].append(strings(set));
        const V keys = level("birth_keys", birth_fields);
        std::vector<std::optional<std::pair<Invariant, V>>> ranked;
        for (const auto& k : keys) ranked.emplace_back(std::make_pair(Invariant{}, k));
        const size_t chosen = maximum_indices(ranked)[0].asUInt();
        Invariant prefix = st.prefix;
        prefix.push_back({false, Q(0)});
        Ideal centre = st.locus;
        for (const auto& h : sets.at(chosen)) centre.push_back(symbol(*lookup(fresh, h)));
        return {{prefix, keys[Json::ArrayIndex(chosen)], centre, st}};
    }
    V fields;
    fields["threshold"] = V(Json::arrayValue);
    fields["threshold"].append(rational_text(*value));
    Strings weights;
    for (const auto& item : rest) weights.push_back(rational_text(item.weight));
    const V next_weights = level("next_level", fields, weights);
    std::vector<Element> coll;
    for (size_t i = 0; i < rest.size(); ++i)
        coll.push_back({rest[i].exps, rest[i].poly, fraction(next_weights["scaled"][Json::ArrayIndex(i)])});
    if (next_weights.isMember("extra")) coll.push_back({alpha, constant(1), fraction(next_weights["extra"])});
    std::vector<Found> out;
    for (const auto& gens : conditions(*value)) {
        std::vector<Ideal> working;
        for (const auto& w : st.working) if (!frame.empty(joined(joined(st.locus, gens), w))) working.push_back(w);
        if (working.empty()) continue;
        State next = st;
        next.coll = coll;
        next.locus = joined(st.locus, gens);
        next.working = working;
        next.prefix.push_back({false, *value});
        for (auto& item : level_(next, ctx)) out.push_back(std::move(item));
    }
    return out;
}

// engine/centres.py `_principal`.
Expr principal(const Variables& variables, const Ideal& ambient, const Ideal& ideal) {
    V fields;
    fields["width"] = Json::UInt(variables.size());
    fields["ranks"] = V(Json::arrayValue);
    for (const auto& g : ideal) {
        const bool coordinate = g.is_symbol() &&
            std::find(variables.begin(), variables.end(), g.coords()[0]) != variables.end();
        fields["ranks"].append(invariant_row({{false, Q(coordinate ? 0 : 1)}, {false, Q(count_ops(g))}}));
    }
    fields["ambient"] = centre_rows(variables, ambient);
    fields["ideal"] = centre_rows(variables, ideal);
    const V selected = level("principal", fields);
    if (selected.isNull()) throw Raise{"GiveUp", "A divisor is not given by one equation on a chart."};
    return ideal.at(selected.asUInt());
}

// The intersection of two ideals by a lexicographic basis, or by a grevlex
// one, which costs less, for a caller that takes the ideal and not the basis.
Ideal intersection(const Variables& variables, const Ideal& first, const Ideal& second, bool grevlex = false) {
    V fields;
    fields["width"] = Json::UInt(variables.size());
    fields["grevlex"] = grevlex;
    fields["first"] = centre_rows(variables, first);
    fields["second"] = centre_rows(variables, second);
    Ideal out;
    for (const auto& line : level("locus_intersection", fields)) out.push_back(decode(variables, line.asString()));
    return out;
}

Ideal cover_products(const Variables& variables, const std::vector<Ideal>& holes) {
    V fields;
    fields["width"] = Json::UInt(variables.size());
    fields["holes"] = V(Json::arrayValue);
    for (const auto& hole : holes) fields["holes"].append(centre_rows(variables, hole));
    Ideal out;
    for (const auto& line : level("cover_products", fields)) out.push_back(decode(variables, line.asString()));
    return out;
}

// engine/centres.py `_frames` with `eliminate`.
struct Piece {
    FramePtr frame;
    std::vector<Ideal> live;
    Frame::Move move;
};

std::vector<Piece> frames(const Variables& variables, const Ideal& ambient, unsigned dimension, const Ideal& divisors,
                          const std::vector<Ideal>& working, const Ideal& units) {
    std::vector<Ideal> remaining = working;
    std::vector<Piece> found;
    const std::optional<Expr> gate = units.empty() ? std::nullopt
                                                   : std::optional<Expr>(frame_function(variables, product(units)));
    auto left = [&](const Ideal& w) {
        return !empty_locus(variables, joined(ambient, w)) &&
               (!gate || !radical_subset(variables, {*gate}, joined(ambient, w)));
    };
    const Frame::Move same = [](const Expr& f) { return f; };
    V fields;
    fields["width"] = Json::UInt(variables.size());
    fields["dimension"] = dimension;
    fields["equations"] = Json::UInt(ambient.size());
    fields["divisors"] = V(Json::arrayValue);
    for (const auto& v : variables) fields["divisors"].append(contains(divisors, symbol(v)));
    const V complete = centre_search("frame_cover", fields, [&](const V& task) -> V {
        if (task["query"].asString() == "affine") {
            found.push_back({std::make_shared<Frame>(variables, variables, Ideal{}, units), remaining, same});
            return true;
        }
        Variables dependent;
        for (const auto& j : task["dependent"]) dependent.push_back(variables.at(j.asUInt()));
        Ideal equations;
        for (const auto& j : task["rows"]) equations.push_back(ambient.at(j.asUInt()));
        const Expr minor = frame_minor(variables, equations, dependent);
        if (minor.zero()) return false;
        Ideal factors{minor};
        for (const auto& v : dependent) if (contains(divisors, symbol(v))) factors.push_back(symbol(v));
        factors.push_back(product(units));
        const Expr away = frame_function(variables, product(factors));
        std::vector<Ideal> hit;
        for (const auto& w : remaining) if (!radical_subset(variables, {away}, joined(ambient, w))) hit.push_back(w);
        if (hit.empty()) return false;
        Variables coords;
        for (const auto& v : variables)
            if (std::find(dependent.begin(), dependent.end(), v) == dependent.end()) coords.push_back(v);
        auto frame = std::make_shared<Frame>(variables, coords, equations, Ideal{away});
        std::optional<std::pair<Expr, Expr>> coefs;
        if (task["linear"].asBool()) coefs = frame_linear(variables, equations.at(0), dependent.at(0));
        if (task["linear"].asBool() && coefs) {
            auto [inside, move] = Frame(variables, variables).eliminated(equations.at(0), dependent.at(0), coefs);
            Ideal moved_units = inside->units;
            if (contains(divisors, symbol(dependent.at(0)))) moved_units.push_back(move(symbol(dependent.at(0))));
            for (const auto& u : units) moved_units.push_back(move(u));
            found.push_back({std::make_shared<Frame>(inside->variables, inside->coords, inside->rows, moved_units,
                                                     inside->solved), hit, move});
        } else {
            found.push_back({frame, hit, same});
        }
        std::vector<Ideal> following;
        for (const auto& w : remaining) if (std::find(hit.begin(), hit.end(), w) == hit.end()) following.push_back(w);
        for (const auto& w : hit) following.push_back(joined(w, {away}));
        remaining.clear();
        for (const auto& w : following) if (left(w)) remaining.push_back(w);
        return remaining.empty();
    });
    if (!complete.asBool()) throw Raise{"GiveUp", "No coordinates were found on a chart."};
    return found;
}

// engine/centres.py `_affine_maximum`: the complete native descent on ordinary affine charts.
std::optional<V> affine_maximum(const V& request, const Variables& variables, const Ideal& ambient, unsigned dimension,
                                const Ideal& strict, const std::vector<std::pair<std::string, Ideal>>& divisors,
                                const std::vector<Ideal>& working, const std::vector<Ideal>& away) {
    if (!ambient.empty() || !away.empty() || dimension != variables.size() || dimension > 3 || strict.size() != 1 ||
        divisors.size() > 1 || request["gpu"].asBool())
        return std::nullopt;
    V fields;
    fields["width"] = dimension;
    fields["strict"] = json_rows(variables, strict);
    fields["working"] = V(Json::arrayValue);
    for (const auto& w : working) fields["working"].append(json_rows(variables, w));
    fields["divisor"] = V();
    fields["birth"] = V();
    if (!divisors.empty()) {
        fields["divisor"] = json_rows(variables, divisors[0].second);
        const auto& records = request["records"];
        if (records.isMember(divisors[0].first) && !records[divisors[0].first].isNull())
            fields["birth"] = records[divisors[0].first];
    }
    MeasuredCall measure("affine_maximum");
    const V result = kernel_json(atlas_affine_centre_maximum, "maximum", fields);
    if (result.isNull()) return std::nullopt;
    V out;
    out["value"] = V(Json::arrayValue);
    for (const auto& entry : result["value"])
        out["value"].append(entry.isIntegral() ? V(std::to_string(entry.asInt64())) : entry);
    out["key"] = V(Json::arrayValue);
    out["centre"] = V(Json::arrayValue);
    for (const auto& line : result["ideal"]) out["centre"].append(row(variables, decode(variables, line.asString())));
    return out;
}

// Dimensions of constructible sets on the current smooth frame. The graph
// t*u=1 is isomorphic to the open u!=0, even for a reducible locus.
void record_dimensions(Frame& frame, const Ideal& locus, const std::vector<Ideal>& working,
                       unsigned order) {
    V data;
    data["order"] = order;
    try {
        // Profiling a very large localized ideal can be harder than solving
        // its actual centre. Log partial metadata if this extra query declines.
        atlas::DeadlineScope budget(recording::Clock::now() + std::chrono::milliseconds(30));
        Variables variables = frame.variables;
        Ideal base = frame.rows;
        if (!frame.units.empty()) {
            Coord inverse{"_atlas_measure", 0};
            while (std::find(variables.begin(), variables.end(), inverse) != variables.end()) ++inverse.identity;
            variables.push_back(inverse);
            base.push_back(symbol(inverse) * product(frame.units) - constant(1));
        }
        auto dimension = [&](const Ideal& equations) {
            return std::stoi(atlas::chart::ideal_request("dimension " + std::to_string(variables.size()),
                             rows(variables, joined(base, equations))).at(0));
        };
        data["order_locus"] = dimension(locus);
        int work = -1, intersection = -1;
        for (const auto& piece : working) {
            work = std::max(work, dimension(piece));
            intersection = std::max(intersection, dimension(joined(piece, locus)));
        }
        data["working"] = work;
        data["order_locus_on_working"] = intersection;
    } catch (const atlas::Expired&) {
        data["dimension_status"] = "timeout";
    } catch (const Declined&) {
        data["dimension_status"] = "outside packed range";
    } catch (const Unavailable&) {
        data["dimension_status"] = "unavailable";
    }
    settings->dimensions.append(std::move(data));
}

// The largest monomial dividing f, by its exponents over `variables`, and the cofactor.
std::pair<Powers, Expr> monomial_content(const Variables& variables, const Expr& f) {
    const auto terms = spread(f, variables);
    Powers least(variables.size(), 0);
    bool first = true;
    for (const auto& [e, c] : terms) {
        if (first) {
            least = e;
            first = false;
            continue;
        }
        for (size_t i = 0; i < e.size(); ++i)
            if (e[i] < least[i]) least[i] = e[i];
    }
    std::map<Powers, Q> rest;
    for (const auto& [e, c] : terms) {
        Powers p = e;
        for (size_t i = 0; i < p.size(); ++i) p[i] -= least[i];
        rest.emplace(std::move(p), c);
    }
    return {least, normal(variables, rest)};
}

// f on the coordinate hyperplane axis = 0: its terms free of the coordinate.
Expr on_hyperplane(const Expr& f, const Coord& axis) {
    const auto at = std::find(f.coords().begin(), f.coords().end(), axis);
    if (at == f.coords().end()) return f;
    const size_t i = static_cast<size_t>(at - f.coords().begin());
    std::map<Powers, Q> kept;
    for (const auto& [e, c] : f.terms())
        if (e[i] == 0) kept.emplace(e, c);
    return normal(f.coords(), kept);
}

// The components of V(gens, fixed) through the points of a set, found on
// coordinate hyperplanes. `fixed` lists the coordinates already set to zero
// in `gens`, and `working` the pieces of the set.
//
// Let m*h be a generator, with m a monomial and h without zeros at the
// points of the set on the locus. Near such a point h is a unit, so the
// locus lies in V(m) there, and an irreducible component through the point
// lies in one hyperplane x = 0 with x in m. Inside it the component is a
// component of V(gens at x = 0, x), whose generators have lost every term
// divisible by x. The union over the coordinates of m of these smaller loci
// is appended to `out`, each found in the same way. It lies in V(gens) and
// contains every component through the set. A component of the union that
// is not one of V(gens) lies in a component of V(gens) off the hyperplane
// and misses the set: otherwise the larger one passes through the set and
// was itself confined to a hyperplane of m, where the union contains it.
//
// With no such generator the locus itself is appended. Returns whether some
// generator confined the locus.
bool confine_locus(const Variables& variables, const Ideal& gens, const Ideal& fixed,
                   const std::vector<Ideal>& working, std::vector<Ideal>& out) {
    check_time();
    Ideal live;
    for (const auto& g : distinct(gens)) {
        if (g.number()) return true;  // a nonzero constant: the locus is empty here
        live.push_back(g);
    }
    std::vector<Ideal> here;
    for (const auto& w : working) {
        Ideal on = joined(w, fixed);
        if (!empty_locus(variables, on)) here.push_back(std::move(on));
    }
    // No point of the set on these hyperplanes: no component through it lies here.
    if (here.empty()) return true;
    std::optional<Powers> pivot;
    size_t width = 0;
    for (const auto& g : live) {
        const auto [powers, rest] = monomial_content(variables, g);
        const size_t support = static_cast<size_t>(std::count_if(powers.begin(), powers.end(),
                                                                 [](const Z& e) { return e != 0; }));
        if (!support || (pivot && support >= width)) continue;
        const bool unit = rest.number() || std::all_of(here.begin(), here.end(), [&](const Ideal& w) {
            return empty_locus(variables, joined(w, {rest})) || empty_locus(variables, joined(joined(w, live), {rest}));
        });
        if (unit) {
            pivot = powers;
            width = support;
        }
    }
    if (!pivot) {
        out.push_back(joined(live, fixed));
        return false;
    }
    for (size_t i = 0; i < variables.size(); ++i) {
        if ((*pivot)[i] == 0) continue;
        Ideal next;
        for (const auto& g : live) next.push_back(on_hyperplane(g, variables[i]));
        confine_locus(variables, next, joined(fixed, {symbol(variables[i])}), working, out);
    }
    return true;
}

// The partial derivative of f in a coordinate.
Expr partial(const Expr& f, const Coord& axis) {
    const auto at = std::find(f.coords().begin(), f.coords().end(), axis);
    if (at == f.coords().end()) return constant(0);
    const size_t i = static_cast<size_t>(at - f.coords().begin());
    std::map<Powers, Q> out;
    for (const auto& [e, c] : f.terms()) {
        if (e[i] == 0) continue;
        Powers p = e;
        p[i] -= 1;
        out.emplace(std::move(p), c * Q(e[i]));
    }
    return normal(f.coords(), out);
}

// f and its partial derivatives of order below `order`: their common zeros
// are the points where f has order at least `order`.
Ideal jets_below(const Variables& variables, const Expr& f, unsigned order) {
    Ideal all{f}, level{f};
    for (unsigned k = 1; k < order; ++k) {
        Ideal next;
        for (const auto& h : level)
            for (const auto& v : variables) {
                Expr d = partial(h, v);
                if (!d.zero() && std::find(next.begin(), next.end(), d) == next.end()) next.push_back(std::move(d));
            }
        all.insert(all.end(), next.begin(), next.end());
        level = std::move(next);
    }
    return distinct(all);
}

// The part of f of least weight, for nonnegative weights of the coordinates.
Expr initial_form(const Variables& variables, const Expr& f, const std::vector<Z>& weights) {
    const auto terms = spread(f, variables);
    auto weight = [&](const Powers& e) {
        Z total = 0;
        for (size_t i = 0; i < e.size(); ++i) total += weights[i] * e[i];
        return total;
    };
    std::optional<Z> least;
    for (const auto& [e, c] : terms) {
        const Z value = weight(e);
        if (!least || value < *least) least = value;
    }
    std::map<Powers, Q> kept;
    for (const auto& [e, c] : terms)
        if (weight(e) == *least) kept.emplace(e, c);
    return normal(variables, kept);
}

// The weights of two coordinates on the compact edges of the Newton polygon
// of f in them, the other coordinates being coefficients: both positive.
std::vector<std::pair<Z, Z>> edge_weights(const Variables& variables, const Expr& f, size_t a, size_t b) {
    std::set<std::pair<Z, Z>> points;
    for (const auto& [e, c] : spread(f, variables)) points.emplace(e[a], e[b]);
    // The points with no other below and to the left, then their lower hull.
    std::vector<std::pair<Z, Z>> hull;
    for (const auto& p : points) {
        if (!hull.empty() && p.second >= hull.back().second) continue;
        while (hull.size() >= 2) {
            const auto& o = hull[hull.size() - 2];
            const auto& q = hull.back();
            const Z cross = (q.first - o.first) * (p.second - o.second) - (q.second - o.second) * (p.first - o.first);
            if (cross > 0) break;
            hull.pop_back();
        }
        hull.push_back(p);
    }
    std::vector<std::pair<Z, Z>> out;
    for (size_t i = 0; i + 1 < hull.size(); ++i)
        out.emplace_back(hull[i].second - hull[i + 1].second, hull[i + 1].first - hull[i].first);
    return out;
}

// Whether the components through a set of the locus where f has order at
// least `order` lie in the coordinate subspace L of `axes`. The set lies in
// L, and `weights` are positive on `axes` and zero on the other coordinates.
//
// Let G be the part of f of least weight, and suppose that over the points
// of the set G has order below `order` off L. Take a component through a
// point p of the set that is not inside L, and an arc on it through p that
// leaves L: its coordinates x_i on `axes` are a_i t^(e_i) + ..., not all
// zero. Put r = min e_i / w_i and b_i = a_i when e_i = r w_i, zero
// otherwise. A polynomial of weight d takes on the arc the value
// t^(r d) (its value at the point q with coordinates b on `axes` and those of p elsewhere) + higher
// powers, so each derivative of G of order below `order`, which is the part
// of least weight of that derivative of f and vanishes on the arc with it,
// vanishes at q. Then G has order at least `order` at q, which is over p and
// off L: a contradiction.
bool initial_form_confines(const Variables& variables, const Expr& f, unsigned order,
                           const std::vector<size_t>& axes, const std::vector<Z>& weights,
                           const std::vector<Ideal>& working) {
    const Ideal jets = jets_below(variables, initial_form(variables, f, weights), order);
    Ideal normals;
    for (size_t i : axes) normals.push_back(symbol(variables[i]));
    for (const auto& w : working) {
        // The set lies in L: its points are those of its equations on L.
        Ideal base;
        for (auto h : w) {
            for (size_t i : axes) h = on_hyperplane(h, variables[i]);
            if (!h.zero()) base.push_back(std::move(h));
        }
        if (!radical_subset(variables, normals, joined(jets, base))) return false;
    }
    return true;
}

// A coordinate subspace through the set, by its coordinates, that contains
// the components through the set of the locus where f has order at least
// `order`: `initial_form_confines` for a pair of coordinates and an edge of
// the Newton polygon in them, or for one coordinate.
std::optional<std::vector<size_t>> confining_subspace(const Variables& variables, const Expr& f, unsigned order,
                                                      const std::vector<Ideal>& working) {
    std::vector<size_t> through;
    for (size_t i = 0; i < variables.size(); ++i)
        if (std::all_of(working.begin(), working.end(), [&](const Ideal& w) {
                return radical_subset(variables, {symbol(variables[i])}, w);
            }))
            through.push_back(i);
    // Pairs first: the smaller subspace leaves less to compute.
    for (size_t a : through)
        for (size_t b : through) {
            if (a >= b) continue;
            for (const auto& [first, second] : edge_weights(variables, f, a, b)) {
                check_time();
                std::vector<Z> weights(variables.size(), 0);
                weights[a] = first;
                weights[b] = second;
                if (initial_form_confines(variables, f, order, {a, b}, weights, working))
                    return std::vector<size_t>{a, b};
            }
        }
    for (size_t a : through) {
        std::vector<Z> weights(variables.size(), 0);
        weights[a] = 1;
        if (initial_form_confines(variables, f, order, {a}, weights, working)) return std::vector<size_t>{a};
    }
    return std::nullopt;
}

// The reduced bases of the loci that are not empty, each once: the curve
// through two of the points comes twice.
std::vector<Ideal> distinct_bases(const Variables& variables, const std::vector<Ideal>& parts) {
    std::vector<Ideal> bases;
    for (const auto& part : parts) {
        Ideal basis = ideal_basis(variables, part);
        if (basis.size() == 1 && basis[0] == constant(1)) continue;
        if (std::find(bases.begin(), bases.end(), basis) == bases.end()) bases.push_back(std::move(basis));
    }
    return bases;
}

// The union of loci as one basis, or nothing when all are empty. The callers
// take the ideal and not the basis, so the intersections are by grevlex bases.
std::optional<Ideal> union_basis(const Variables& variables, const std::vector<Ideal>& parts) {
    const std::vector<Ideal> bases = distinct_bases(variables, parts);
    std::optional<Ideal> all;
    for (const auto& basis : bases) all = all ? intersection(variables, *all, basis, true) : basis;
    return all;
}

// An ideal with the components through the set `working` of V(gens), the
// locus where the hypersurface `strict` has order at least `order`, inside
// V(gens) and with no further component meeting the set. The locus is
// confined to coordinate hyperplanes by its generators (`confine_locus`) or
// to a coordinate subspace by an initial form of the equation
// (`confining_subspace`), and only its part there is computed. Nothing when
// neither confines it.
std::optional<Ideal> confined_locus(const Variables& variables, const Ideal& gens, const Ideal& strict, unsigned order,
                                    const std::vector<Ideal>& working) {
    std::vector<Ideal> parts;
    if (!confine_locus(variables, gens, {}, working, parts)) {
        parts.clear();
        if (strict.size() != 1) return std::nullopt;
        const auto axes = confining_subspace(variables, strict[0], order, working);
        if (!axes) return std::nullopt;
        Ideal on = gens, fixed;
        for (size_t i : *axes) {
            for (auto& g : on) g = on_hyperplane(g, variables[i]);
            fixed.push_back(symbol(variables[i]));
        }
        confine_locus(variables, on, fixed, working, parts);
    }
    return union_basis(variables, parts);
}

// The minimal primes of an ideal, by reduced grevlex bases.
std::vector<Ideal> minimal_primes(const Variables& variables, const Ideal& ideal) {
    Strings lines{"minimal_primes", header(variables), "grevlex"};
    for (auto& line : rows(variables, ideal)) lines.push_back(std::move(line));
    const Strings reply = measured_affine(lines);
    std::vector<Ideal> out;
    size_t at = 1;
    for (size_t k = 0, count = std::stoul(reply.at(0)); k < count; ++k) {
        std::istringstream sizes(reply.at(at++));
        size_t primary = 0, prime = 0;
        sizes >> primary >> prime;
        at += primary;
        out.push_back(decode_all(variables, reply, at, prime));
        at += prime;
    }
    return out;
}

bool vanishes_at_origin(const Expr& f) {
    for (const auto& [e, c] : f.terms())
        if (std::all_of(e.begin(), e.end(), [](const Z& x) { return x == 0; })) return false;
    return true;
}

// The coordinates of the rational point with this reduced basis, or nothing.
std::optional<std::vector<Q>> rational_point(const Variables& variables, const Ideal& prime) {
    if (prime.size() != variables.size()) return std::nullopt;
    std::vector<std::optional<Q>> at(variables.size());
    for (const auto& f : prime) {
        std::optional<size_t> axis;
        Q lead = 0, rest = 0;
        for (const auto& [e, c] : spread(f, variables)) {
            Z degree = 0;
            size_t where = 0;
            for (size_t i = 0; i < e.size(); ++i) {
                degree += e[i];
                if (e[i] != 0) where = i;
            }
            if (degree == 0) {
                rest = c;
            } else if (degree == 1 && !axis) {
                axis = where;
                lead = c;
            } else {
                return std::nullopt;
            }
        }
        if (!axis || at[*axis]) return std::nullopt;
        at[*axis] = -rest / lead;
    }
    std::vector<Q> point;
    for (const auto& c : at) {
        if (!c) return std::nullopt;
        point.push_back(*c);
    }
    return point;
}

// f(x + sign * point).
Expr translated(const Variables& variables, const Expr& f, const std::vector<Q>& point, int sign) {
    std::vector<std::pair<Coord, Expr>> images;
    for (size_t i = 0; i < variables.size(); ++i)
        if (point[i] != 0) images.emplace_back(variables[i], symbol(variables[i]) + constant(Q(sign) * point[i]));
    return images.empty() ? f : substitute(f, images);
}

// Power series in one parameter t by their coefficients below a precision.
using Series = std::vector<Q>;

Series series_product(const Series& a, const Series& b, size_t precision) {
    Series out(precision, 0);
    for (size_t i = 0; i < a.size() && i < precision; ++i) {
        if (a[i] == 0) continue;
        for (size_t j = 0; j < b.size() && i + j < precision; ++j)
            if (b[j] != 0) out[i + j] += a[i] * b[j];
    }
    return out;
}

// The inverse of a series with nonzero constant term.
Series series_inverse(const Series& a, size_t precision) {
    Series out(precision, 0);
    out[0] = 1 / a[0];
    for (size_t k = 1; k < precision; ++k) {
        Q sum = 0;
        for (size_t i = 1; i <= k && i < a.size(); ++i) sum += a[i] * out[k - i];
        out[k] = -sum * out[0];
    }
    return out;
}

// The values on a branch of polynomials: x_parameter = t and x_i =
// images[i](t) for the other coordinates, which have no constant term, so a
// term contributes from the power of t of its degree on. The powers of the
// images are computed once for all the polynomials. A polynomial is summed
// one coordinate at a time, from the last: the terms that share the powers
// of the earlier coordinates are added before they are multiplied, so the
// products of two long series number as many as the distinct powers of
// those coordinates, and the others have a polynomial in t as one factor.
class BranchValues {
public:
    BranchValues(const Variables& variables, size_t parameter, const std::vector<Series>& images, size_t precision)
        : variables_(variables), parameter_(parameter), images_(images), precision_(precision),
          powers_(variables.size()) {
        for (size_t i = 0; i < variables.size(); ++i)
            if (i != parameter) dependent_.push_back(i);
    }

    // The value of f below `precision`, which is at most that of the table.
    Series operator()(const Expr& f, size_t precision) {
        using Key = std::vector<unsigned long>;
        std::map<Key, Series> groups;
        for (const auto& [e, c] : spread(f, variables_)) {
            Z degree = 0;
            for (const auto& x : e) degree += x;
            if (degree >= Z(static_cast<unsigned long>(precision))) continue;
            Key key;
            for (size_t i : dependent_) key.push_back(e[i].get_ui());
            Series& in_t = groups[key];
            const size_t at = e[parameter_].get_ui();
            if (in_t.size() <= at) in_t.resize(at + 1, 0);
            in_t[at] += c;
        }
        for (size_t level = dependent_.size(); level-- > 0;) {
            std::map<Key, Series> sums;
            for (auto& [key, series] : groups) {
                const unsigned long k = key[level];
                Series term = k == 0 ? std::move(series) : series_product(series, power(dependent_[level], k), precision);
                Series& sum = sums[Key(key.begin(), key.begin() + static_cast<std::ptrdiff_t>(level))];
                if (sum.size() < term.size()) sum.resize(term.size(), 0);
                for (size_t j = 0; j < term.size(); ++j) sum[j] += term[j];
            }
            groups = std::move(sums);
        }
        Series out(precision, 0);
        if (!groups.empty()) {
            const Series& all = groups.begin()->second;
            for (size_t j = 0; j < all.size() && j < precision; ++j) out[j] = all[j];
        }
        return out;
    }

private:
    const Series& power(size_t i, unsigned long k) {
        auto& table = powers_[i];
        if (table.empty()) table.push_back(Series{Q(1)});
        while (table.size() <= k) table.push_back(series_product(table.back(), images_[i], precision_));
        return table[k];
    }

    const Variables& variables_;
    size_t parameter_;
    const std::vector<Series>& images_;
    size_t precision_;
    std::vector<size_t> dependent_;
    std::vector<std::vector<Series>> powers_;
};

// The solution of a square linear system over the series, whose matrix is
// invertible at t = 0: elimination with pivots that are units.
std::vector<Series> series_solve(std::vector<std::vector<Series>> a, std::vector<Series> b, size_t precision) {
    const size_t m = b.size();
    auto subtract = [&](Series& from, const Series& what) {
        for (size_t j = 0; j < precision; ++j) from[j] -= what[j];
    };
    for (size_t col = 0; col < m; ++col) {
        size_t pivot = col;
        while (pivot < m && a[pivot][col][0] == 0) ++pivot;
        if (pivot == m) throw Declined{"The linear system over the series is singular."};
        std::swap(a[pivot], a[col]);
        std::swap(b[pivot], b[col]);
        const Series inverse = series_inverse(a[col][col], precision);
        for (size_t j = col; j < m; ++j) a[col][j] = series_product(a[col][j], inverse, precision);
        b[col] = series_product(b[col], inverse, precision);
        for (size_t row = 0; row < m; ++row) {
            if (row == col) continue;
            const Series factor = a[row][col];
            for (size_t j = col; j < m; ++j) subtract(a[row][j], series_product(factor, a[col][j], precision));
            subtract(b[row], series_product(factor, b[col], precision));
        }
    }
    return b;
}

// The branch through the origin of the common zeros of as many equations as
// there are coordinates other than the parameter, whose Jacobian matrix in
// those coordinates is invertible at the origin: the coordinates as series
// in the parameter below the precision, by Newton's iteration. `images`
// gives the coefficients already known, and the iteration goes on from
// them. With k coefficients known the equations vanish below t^k on them,
// so the step that doubles k needs the Jacobian matrix only below t^k.
std::vector<Series> lifted_branch(const Variables& variables, const Ideal& equations, size_t parameter,
                                  size_t precision, std::vector<Series> images = {}) {
    std::vector<size_t> dependent;
    for (size_t i = 0; i < variables.size(); ++i)
        if (i != parameter) dependent.push_back(i);
    const size_t m = dependent.size();
    std::vector<Ideal> jacobian(m);
    for (size_t k = 0; k < m; ++k)
        for (size_t l = 0; l < m; ++l) jacobian[k].push_back(partial(equations[k], variables[dependent[l]]));
    if (images.empty()) images.assign(variables.size(), Series(1, 0));
    for (size_t known = images[dependent.at(0)].size(); known < precision;) {
        check_time();
        const size_t next = std::min(2 * known, precision), width = next - known;
        BranchValues on_branch(variables, parameter, images, next);
        std::vector<Series> value;
        std::vector<std::vector<Series>> matrix(m);
        for (size_t k = 0; k < m; ++k) {
            const Series whole = on_branch(equations[k], next);
            value.emplace_back(whole.begin() + static_cast<std::ptrdiff_t>(known), whole.end());
            for (size_t l = 0; l < m; ++l) matrix[k].push_back(on_branch(jacobian[k][l], width));
        }
        const auto step = series_solve(std::move(matrix), std::move(value), width);
        for (size_t l = 0; l < m; ++l) {
            Series& y = images[dependent[l]];
            y.resize(next, 0);
            for (size_t j = 0; j < width; ++j) y[known + j] -= step[l][j];
        }
        known = next;
    }
    return images;
}

// The reduced echelon form of a rational matrix: its pivot columns, and the
// rows of pivots over a common denominator.
struct RationalEchelon {
    std::vector<size_t> pivots;
    std::vector<std::vector<Z>> rows;
    Z denominator;
};

RationalEchelon rational_echelon(const std::vector<std::vector<Q>>& matrix, size_t width) {
    RationalEchelon out;
    if (matrix.empty() || !width) return out;
    fmpz_mat_t integers, echelon;
    fmpz_t denominator;
    fmpz_mat_init(integers, static_cast<slong>(matrix.size()), static_cast<slong>(width));
    fmpz_mat_init(echelon, static_cast<slong>(matrix.size()), static_cast<slong>(width));
    fmpz_init(denominator);
    for (size_t i = 0; i < matrix.size(); ++i) {
        Z scale = 1;
        for (const auto& c : matrix[i]) mpz_lcm(scale.get_mpz_t(), scale.get_mpz_t(), c.get_den_mpz_t());
        for (size_t j = 0; j < width; ++j) {
            const Z entry = matrix[i][j].get_num() * (scale / matrix[i][j].get_den());
            fmpz_set_mpz(fmpz_mat_entry(integers, static_cast<slong>(i), static_cast<slong>(j)), entry.get_mpz_t());
        }
    }
    const slong rank = atlas::rational::rref(echelon, denominator, integers);
    fmpz_get_mpz(out.denominator.get_mpz_t(), denominator);
    for (slong i = 0, j = 0; i < rank; ++i, ++j) {
        while (fmpz_is_zero(fmpz_mat_entry(echelon, i, j))) ++j;
        out.pivots.push_back(static_cast<size_t>(j));
        std::vector<Z> row(width);
        for (size_t k = 0; k < width; ++k)
            fmpz_get_mpz(row[k].get_mpz_t(), fmpz_mat_entry(echelon, i, static_cast<slong>(k)));
        out.rows.push_back(std::move(row));
    }
    fmpz_clear(denominator);
    fmpz_mat_clear(echelon);
    fmpz_mat_clear(integers);
    return out;
}

std::vector<size_t> pivot_columns(const std::vector<std::vector<Q>>& matrix, size_t width) {
    return rational_echelon(matrix, width).pivots;
}

// The polynomials of degree at most `degree` in the coordinates a and b
// whose value on a branch vanishes below the precision: `images` gives
// every coordinate as a series in the parameter. The monomials are taken by
// increasing degree, so each relation is a monomial minus a combination of
// earlier ones; a monomial divisible by that of an earlier relation adds
// nothing to the ideal.
Ideal branch_relations(const Variables& variables, const std::vector<Series>& images, size_t a, size_t b,
                       size_t degree, size_t precision) {
    std::vector<std::pair<size_t, size_t>> monomials;
    for (size_t d = 0; d <= degree; ++d)
        for (size_t i = 0; i <= d; ++i) monomials.emplace_back(i, d - i);
    std::vector<Series> first{Series{Q(1)}}, second{Series{Q(1)}};
    while (first.size() <= degree) first.push_back(series_product(first.back(), images[a], precision));
    while (second.size() <= degree) second.push_back(series_product(second.back(), images[b], precision));
    std::vector<std::vector<Q>> matrix(precision, std::vector<Q>(monomials.size(), 0));
    for (size_t col = 0; col < monomials.size(); ++col) {
        const Series value = series_product(first[monomials[col].first], second[monomials[col].second], precision);
        for (size_t row = 0; row < precision; ++row) matrix[row][col] = value[row];
    }
    const auto echelon = rational_echelon(matrix, monomials.size());
    Ideal out;
    std::vector<std::pair<size_t, size_t>> heads;
    for (size_t col = 0; col < monomials.size(); ++col) {
        if (std::find(echelon.pivots.begin(), echelon.pivots.end(), col) != echelon.pivots.end()) continue;
        const auto [i, j] = monomials[col];
        if (std::any_of(heads.begin(), heads.end(), [&](const auto& h) { return h.first <= i && h.second <= j; }))
            continue;
        heads.emplace_back(i, j);
        std::map<Powers, Q> terms;
        auto add = [&](size_t which, const Z& coefficient) {
            if (coefficient == 0) return;
            Powers e(variables.size(), 0);
            e[a] = static_cast<unsigned long>(monomials[which].first);
            e[b] = static_cast<unsigned long>(monomials[which].second);
            terms[e] += Q(coefficient);
        };
        add(col, echelon.denominator);
        for (size_t k = 0; k < echelon.pivots.size(); ++k) add(echelon.pivots[k], -echelon.rows[k][col]);
        out.push_back(normal(variables, terms));
    }
    return out;
}

// The polynomials in all the coordinates whose value on a branch vanishes
// below the precision, by increasing degree. The monomials are taken in the
// graded lexicographic order, so each relation is a monomial, its head,
// minus a combination of earlier ones: the relations are the part, up to
// the degree reached, of a reduced Groebner basis of the polynomials that
// vanish to this precision. A multiple of a head adds nothing, so only the
// monomials that are independent on the branch take a column. The degrees
// stop before the columns number more than half the precision, which keeps
// twice as many conditions as unknown coefficients.
Ideal graded_relations(const Variables& variables, const std::vector<Series>& images, size_t precision) {
    using Exponent = std::vector<unsigned long>;
    const size_t n = variables.size();
    std::vector<Exponent> standard{Exponent(n, 0)}, heads;
    std::vector<Series> values{Series(precision, 0)};
    values[0][0] = 1;
    std::map<Exponent, size_t> place{{standard[0], 0}};
    Ideal out;
    for (size_t first = 0;;) {
        check_time();
        // The monomials of the next degree outside the multiples of the heads,
        // in increasing order: each is a coordinate times one of the last degree.
        std::set<Exponent> fresh;
        for (size_t s = first; s < standard.size(); ++s)
            for (size_t j = 0; j < n; ++j) {
                Exponent e = standard[s];
                ++e[j];
                if (std::none_of(heads.begin(), heads.end(), [&](const Exponent& h) {
                        for (size_t i = 0; i < n; ++i) if (h[i] > e[i]) return false;
                        return true; }))
                    fresh.insert(std::move(e));
            }
        if (fresh.empty() || 2 * (standard.size() + fresh.size()) > precision) break;
        const size_t known = standard.size(), width = known + fresh.size();
        std::vector<Exponent> columns(standard);
        std::vector<Series> column_values(values);
        for (const auto& e : fresh) {
            size_t j = 0;
            while (e[j] == 0) ++j;
            Exponent below = e;
            --below[j];
            columns.push_back(e);
            column_values.push_back(series_product(values[place.at(below)], images[j], precision));
        }
        std::vector<std::vector<Q>> matrix(precision, std::vector<Q>(width, 0));
        for (size_t col = 0; col < width; ++col)
            for (size_t row = 0; row < precision; ++row) matrix[row][col] = column_values[col][row];
        const auto echelon = rational_echelon(matrix, width);
        first = standard.size();
        for (size_t col = known; col < width; ++col) {
            if (std::find(echelon.pivots.begin(), echelon.pivots.end(), col) != echelon.pivots.end()) {
                place[columns[col]] = standard.size();
                standard.push_back(columns[col]);
                values.push_back(std::move(column_values[col]));
                continue;
            }
            heads.push_back(columns[col]);
            std::map<Powers, Q> terms;
            auto add = [&](size_t which, const Z& coefficient) {
                if (coefficient == 0) return;
                Powers e(n, 0);
                for (size_t i = 0; i < n; ++i) e[i] = columns[which][i];
                terms[e] += Q(coefficient);
            };
            add(col, echelon.denominator);
            for (size_t k = 0; k < echelon.pivots.size(); ++k) add(echelon.pivots[k], -echelon.rows[k][col]);
            out.push_back(normal(variables, terms));
        }
    }
    return out;
}

// The locus V(gens) near the origin, a point of it, when the differentials
// of the generators there have rank r at least one less than the number n
// of coordinates.
//
// With r = n the origin is an isolated point of the locus. With r = n - 1
// take n - 1 generators with independent differentials: by the implicit
// function theorem their common zeros near the origin are one smooth curve
// germ C, which contains the locus there. The branch is lifted as series in
// the remaining coordinate t, and the polynomials of bounded degree in two
// coordinates that vanish on the series to a high order are candidates for
// equations of the plane projections of its closure. They are only
// candidates: the answer is a minimal prime P of theirs of dimension one,
// through the origin, that contains every generator. Then V(P) is an irreducible curve
// through the origin inside the locus, so its germ lies in C and is C, and
// every component of the locus through the origin is V(P).
std::optional<Ideal> smooth_germ(const Variables& variables, const Ideal& gens) {
    const size_t n = variables.size();
    std::vector<std::vector<Q>> linear;
    Ideal through;
    for (const auto& g : gens) {
        std::vector<Q> row(n, 0);
        bool any = false;
        for (const auto& [e, c] : spread(g, variables)) {
            Z degree = 0;
            size_t where = 0;
            for (size_t i = 0; i < e.size(); ++i) {
                degree += e[i];
                if (e[i] != 0) where = i;
            }
            if (degree == 0) return std::nullopt;
            if (degree == 1) {
                row[where] = c;
                any = true;
            }
        }
        if (any) {
            linear.push_back(std::move(row));
            through.push_back(g);
        }
    }
    if (linear.empty()) return std::nullopt;
    std::vector<std::vector<Q>> transposed(n, std::vector<Q>(linear.size()));
    for (size_t i = 0; i < linear.size(); ++i)
        for (size_t j = 0; j < n; ++j) transposed[j][i] = linear[i][j];
    const auto chosen = pivot_columns(transposed, linear.size());
    if (chosen.size() == n) {
        Ideal point;
        for (const auto& v : variables) point.push_back(symbol(v));
        return point;
    }
    if (chosen.size() + 1 != n) return std::nullopt;
    Ideal equations;
    std::vector<std::vector<Q>> rows_chosen;
    for (size_t k : chosen) {
        equations.push_back(through[k]);
        rows_chosen.push_back(linear[k]);
    }
    const auto pivots = pivot_columns(rows_chosen, n);
    size_t parameter = 0;
    while (std::find(pivots.begin(), pivots.end(), parameter) != pivots.end()) ++parameter;
    // The relations in two coordinates at a time are the plane projections of
    // the branch, and those in all the coordinates are what a curve that is
    // not a complete intersection needs. The lift goes on from one precision
    // to the next.
    std::vector<Series> branch;
    for (const size_t degree : {2u, 4u, 6u, 8u, 10u, 12u}) {
        check_time();
        // Twice as many conditions as unknown coefficients.
        const size_t precision = (degree + 1) * (degree + 2);
        {
            MeasuredCall lift("germ_lift");
            branch = lifted_branch(variables, equations, parameter, precision, std::move(branch));
        }
        std::vector<Series> images = branch;
        images[parameter] = Series{Q(0), Q(1)};
        Ideal candidates;
        auto add = [&](Ideal found) {
            for (auto& f : found)
                if (std::find(candidates.begin(), candidates.end(), f) == candidates.end())
                    candidates.push_back(std::move(f));
        };
        {
            MeasuredCall solve("germ_relations");
            for (size_t a = 0; a < n; ++a)
                for (size_t b = a + 1; b < n; ++b) add(branch_relations(variables, images, a, b, degree, precision));
            add(graded_relations(variables, images, precision));
        }
        // Fewer equations than the codimension of a curve cut out none.
        if (candidates.size() + 1 < n) continue;
        MeasuredCall verify("germ_verify");
        for (const auto& prime : minimal_primes(variables, candidates)) {
            if (!std::all_of(prime.begin(), prime.end(), vanishes_at_origin)) continue;
            if (std::stoi(atlas::chart::ideal_request("dimension " + std::to_string(n), rows(variables, prime)).at(0)) != 1)
                continue;
            const auto basis = held(variables, prime);
            if (std::all_of(gens.begin(), gens.end(), [&](const Expr& g) { return basis->contains(g); })) return prime;
        }
    }
    return std::nullopt;
}

// At a singular point of f, each coordinate projection is a zero of
// Res_i(f, d_i f). This remains true when the leading coefficient vanishes.
// Split by two such products *before* taking radicals. Only factors through
// the point matter. For every pair keep the original jets: the projections
// are necessary conditions, never a substitute for checking the locus.
std::optional<std::vector<Ideal>> projected_germ(const Variables& variables, const Ideal& gens,
                                                 const Expr& f, const std::vector<Q>& point) {
    if (variables.size() != 3 || f.terms().size() > 128) return std::nullopt;
    // Keep this optional elimination small. In particular do not turn a
    // sparse polynomial with a wide exponent into a dense resultant.
    for (const auto& [e, c] : f.terms())
        for (const auto& d : e)
            if (d > 12) return std::nullopt;
    // The equations pulled back from a frame can include units and graph
    // equations. Use the elimination only for an actual Jacobian ideal.
    for (const auto& jet : jets_below(variables, f, 2))
        if (!contains(gens, jet)) return std::nullopt;
    MeasuredCall measure("projected_germ");
    std::vector<std::pair<Coord, Expr>> values;
    for (size_t i = 0; i < variables.size(); ++i)
        values.emplace_back(variables[i], constant(point[i]));
    auto through = [&](const Expr& g) { return substitute(g, values).zero(); };
    if (!std::all_of(gens.begin(), gens.end(), through)) return std::nullopt;
    auto factors = [&](size_t i) {
        Ideal out;
        const Expr derivative = partial(f, variables[i]);
        if (derivative.number()) return out;
        check_time();
        const auto result = measured_affine({"resultant", header(variables), std::to_string(i),
                                             text(variables, f), text(variables, derivative)});
        const auto disc = decode(variables, result.at(0));
        if (disc.number() || disc.terms().size() > 2048) return out;
        const auto rows = measured_affine({"factor", header(variables), text(variables, disc)});
        for (size_t k = 2; k < rows.size(); k += 2) {
            Expr g = decode(variables, rows[k]);
            if (through(g)) out.push_back(std::move(g));
        }
        return out;
    };
    // Eliminate the two nonzero coordinates first on a coordinate plane.
    std::vector<size_t> axes{0, 1, 2};
    std::stable_partition(axes.begin(), axes.end(), [&](size_t i) { return point[i] != 0; });
    const Ideal left = factors(axes[0]), right = factors(axes[1]);
    if (left.empty() || right.empty() || left.size() * right.size() > 32) return std::nullopt;
    std::vector<Ideal> curves;
    auto dim = [&](const Ideal& ideal) {
        return std::stoi(measured_ideal("dimension 3", rows(variables, ideal)).at(0));
    };
    for (const auto& a : left) for (const auto& b : right) {
        check_time();
        const Ideal piece = ideal_basis(variables, joined(gens, {a, b}));
        const int dimension = dim(piece);
        if (!dimension) continue;
        if (dimension != 1) return std::nullopt;
        for (const auto& prime : minimal_primes(variables, piece))
            if (std::all_of(prime.begin(), prime.end(), through) && dim(prime) == 1)
                curves.push_back(prime);
    }
    // A point component is minimal precisely when no curve passes through it.
    if (curves.empty()) {
        Ideal origin;
        for (size_t i = 0; i < variables.size(); ++i)
            origin.push_back(symbol(variables[i]) - constant(point[i]));
        curves.push_back(std::move(origin));
    }
    return distinct_bases(variables, curves);
}

// The reduced basis of an ideal with the components through the set
// `working` of V(gens), the locus where the hypersurface `strict` has order
// at least `order`. It lies inside V(gens) and no further component meets
// the set. First on the whole set (`confined_locus`). Otherwise, when the
// part of the set on the locus is a finite set of rational points, point by
// point with the point moved to the origin: `confined_locus` there, or the
// curve germ of `smooth_germ`, then the projected Jacobian components.
// Nothing when a point is left undecided.
// `primes` receives the prime ideals whose intersection is the answer when
// every point gave certified prime components.
std::optional<Ideal> locus_near(const Variables& variables, const Ideal& gens, const Ideal& strict, unsigned order,
                                const std::vector<Ideal>& working, std::vector<Ideal>* primes = nullptr) {
    MeasuredCall measure("locus_near");
    std::vector<Ideal> live;
    for (const auto& w : working)
        if (!empty_locus(variables, joined(w, gens))) live.push_back(w);
    if (live.empty()) return std::nullopt;
    {
        MeasuredCall whole_set("near_whole");
        if (auto whole = confined_locus(variables, gens, strict, order, live)) return whole;
    }
    std::vector<std::vector<Q>> points;
    auto taken = [&](const Ideal& prime) {
        const auto point = rational_point(variables, prime);
        if (point && std::find(points.begin(), points.end(), *point) == points.end()) points.push_back(*point);
        return point.has_value();
    };
    for (const auto& w : live)
        for (const auto& prime : minimal_primes(variables, w)) {
            if (empty_locus(variables, joined(prime, gens)) || taken(prime)) continue;
            // A component of the set that is not a point: its points on the locus.
            for (const auto& on : minimal_primes(variables, joined(prime, gens)))
                if (!taken(on)) return std::nullopt;
        }
    Ideal origin;
    for (const auto& v : variables) origin.push_back(symbol(v));
    std::vector<Ideal> parts;
    for (const auto& point : points) {
        check_time();
        Ideal moved, equation;
        for (const auto& g : gens) moved.push_back(translated(variables, g, point, 1));
        for (const auto& g : strict) equation.push_back(translated(variables, g, point, 1));
        std::optional<Ideal> near;
        {
            MeasuredCall at_point("near_point");
            near = confined_locus(variables, moved, equation, order, {origin});
        }
        if (near) primes = nullptr;
        if (!near) {
            MeasuredCall germ("near_germ");
            near = smooth_germ(variables, distinct(moved));
        }
        if (!near && order == 2 && strict.size() == 1) {
            if (auto split = projected_germ(variables, gens, strict.front(), point)) {
                parts.insert(parts.end(), split->begin(), split->end());
                continue;
            }
        }
        if (!near) return std::nullopt;
        Ideal back;
        for (const auto& g : *near) back.push_back(translated(variables, g, point, -1));
        parts.push_back(std::move(back));
    }
    if (primes) *primes = distinct_bases(variables, parts);
    return union_basis(variables, parts);
}

// engine/centres.py `isolated_points`: whether no curve of singular points of
// the hypersurface passes through the given points. Each of them is then a
// smooth point of it or an isolated singular point. The singular locus is
// taken near the points when a certificate of `locus_near` applies.
V isolated_points(const V& request) {
    Variables variables;
    for (Json::ArrayIndex i = 0; i < request["names"].size(); ++i)
        variables.push_back({request["names"][i].asString(), request["identities"][i].asInt64()});
    const Expr f = decode(variables, request["strict"].asString());
    Ideal points;
    for (const auto& line : request["points"]) points.push_back(decode(variables, line.asString()));
    const Ideal gens = jets_below(variables, f, 2);
    if (empty_locus(variables, joined(points, gens))) return true;
    Ideal locus;
    if (auto near = locus_near(variables, gens, {f}, 2, {points})) locus = *near;
    else locus = ideal_basis(variables, gens);
    // A curve through one of the points leaves the zero set of some
    // generator of their ideal, and its closure off that set contains the point.
    for (const auto& g : points) {
        check_time();
        if (!empty_locus(variables, joined(saturate_grevlex(variables, locus, g, "isolated_points"), points)))
            return false;
    }
    return true;
}

// On affine space without a boundary, independent affine-linear jets
// below order d cut out a single reduced point. At an order-d point
// their linear parts are (d-1)-st partials of the initial form. Thus the
// tangent form needs all the parameters. Each maximal contact removes
// one parameter and the initial coefficients still need all the others:
// a missing direction would also annihilate the original tangent form.
// The successive residual orders are therefore one, then infinity.
// Use whole linear equations, not linearizations, to certify the locus
// on the entire chart. The caller has already checked it is nonempty.
std::optional<V> linear_jet_point(const Variables& variables, const Ideal& jets, unsigned order) {
    Ideal linear;
    for (const auto& g : jets)
        if (atlas::local::max_total_degree(g.terms()) == 1) linear.push_back(g);
    if (linear.size() < variables.size()) return {};
    const Ideal point = ideal_basis(variables, linear);
    if (!rational_point(variables, point)) return {};
    Invariant value;
    for (size_t i = 0; i < variables.size(); ++i) {
        value.push_back({false, Q(i == 0 ? order : 1)});
        value.push_back({false, Q(0)});
    }
    value.push_back({true, Q(0)});
    V out;
    out["value"] = invariant_row(value);
    out["key"] = V(Json::arrayValue);
    out["centre"] = json_rows(variables, point);
    return out;
}

// engine/centres.py `maximum`.
V maximum(const V& request) {
    Variables original;
    for (Json::ArrayIndex i = 0; i < request["names"].size(); ++i)
        original.push_back({request["names"][i].asString(), request["identities"][i].asInt64()});
    auto ideal_of = [&](const V& lines) {
        Ideal out;
        for (const auto& line : lines) out.push_back(decode(original, line.asString()));
        return out;
    };
    const Ideal chart = ideal_of(request["ambient"]);
    const unsigned dimension = request["dimension"].asUInt();
    Ideal strict = ideal_of(request["strict"]);
    std::vector<std::pair<std::string, Ideal>> divisors;
    // Order is intrinsic on a smooth chart. Only the later entries of
    // the invariant need coordinates adapted to the exceptional divisors.
    // Their graph equations can make the frame saturation very expensive.
    if (!request["order_only"].asBool())
        for (const auto& item : request["divisors"]) divisors.emplace_back(item[0].asString(), ideal_of(item[1]));
    std::vector<Ideal> working, away;
    for (const auto& w : request["working"]) working.push_back(ideal_of(w));
    for (const auto& z : request["away"]) away.push_back(ideal_of(z));
    if (!request["order_only"].asBool() &&
        (!settings->deadline || std::chrono::steady_clock::now() <= *settings->deadline)) {
        if (auto direct = affine_maximum(request, original, chart, dimension, strict, divisors, working, away)) {
            check_time();
            if (settings->record) {
                Frame affine(original, original);
                const auto order = static_cast<unsigned>(std::stoul((*direct)["value"][0].asString()));
                record_dimensions(affine, affine.jet(strict[0], order), working, order);
            }
            return *direct;
        }
    }
    Ideal kept;
    for (const auto& g : strict) if (!ideal_subset(original, {g}, chart)) kept.push_back(g);
    strict = kept;
    std::vector<Ideal> live;
    for (const auto& w : working) if (!empty_locus(original, joined(joined(chart, strict), w))) live.push_back(w);
    working = live;
    if (working.empty() || strict.empty()) return V();
    // For the full invariant each divisor through the set must be a
    // coordinate hyperplane. Its graph supplies a coordinate if needed.
    std::vector<std::pair<std::string, Coord>> names;
    std::vector<std::pair<Coord, Expr>> graph;
    Variables variables = original;
    Ideal ambient = chart;
    for (const auto& [label, ideal] : divisors) {
        if (std::all_of(working.begin(), working.end(),
                        [&](const Ideal& w) { return empty_locus(original, joined(joined(chart, ideal), w)); }))
            continue;
        Expr g = principal(original, chart, ideal);
        if (!(g.is_symbol() && std::find(original.begin(), original.end(), g.coords()[0]) != original.end())) {
            const Coord name = dummy("divisor_" + label);
            variables.push_back(name);
            graph.emplace_back(name, g);
            ambient.push_back(symbol(name) - g);
            g = symbol(name);
        }
        names.emplace_back(label, g.coords()[0]);
    }
    Context ctx;
    for (const auto& name : request["records"].getMemberNames()) {
        const V& record = request["records"][name];
        ctx.records[name] = record.isNull() ? std::nullopt : std::optional<V>(record);
    }
    for (const auto& label : request["births"]) ctx.births.push_back(label.asString());
    Ideal divisor_names;
    for (const auto& [label, v] : names) divisor_names.push_back(symbol(v));
    ctx.fixed = divisor_names;
    std::vector<Ideal> meeting;
    for (const auto& z : away)
        if (std::any_of(working.begin(), working.end(), [&](const Ideal& w) {
                return !empty_locus(original, joined(joined(joined(chart, strict), z), w));
            }))
            meeting.push_back(z);
    const Ideal covers = cover_products(original, meeting);
    std::vector<std::pair<Ideal, std::vector<Ideal>>> pieces;
    std::vector<Ideal> left = working;
    Ideal seen;
    for (const auto& unit : covers) {
        if (contains(seen, unit)) continue;
        seen.push_back(unit);
        if (unit == constant(1)) {
            pieces.emplace_back(Ideal{}, left);
            break;
        }
        std::vector<Ideal> part;
        for (const auto& w : left)
            if (!radical_subset(original, {unit}, joined(joined(chart, strict), w))) part.push_back(w);
        if (!part.empty()) pieces.emplace_back(Ideal{unit}, part);
        std::vector<Ideal> next;
        for (const auto& w : left) {
            const Ideal extended = joined(w, {unit});
            if (!empty_locus(original, joined(joined(chart, strict), extended))) next.push_back(extended);
        }
        left = std::move(next);
        if (left.empty()) break;
    }
    std::vector<Found> found;
    std::vector<Piece> all;
    for (const auto& [units, part] : pieces)
        for (auto& piece : frames(variables, ambient, dimension, divisor_names, part, units)) all.push_back(std::move(piece));
    for (auto& piece : all) {
        Frame& frame = *piece.frame;
        Ideal own;
        for (const auto& g : strict) {
            Expr moved = piece.move(g);
            if (!moved.zero()) own.push_back(std::move(moved));
        }
        std::vector<Ideal> pieces_live;
        for (const auto& w : piece.live) {
            Ideal moved_piece;
            for (const auto& g : w) {
                Expr moved = piece.move(g);
                if (!moved.zero()) moved_piece.push_back(std::move(moved));
            }
            pieces_live.push_back(std::move(moved_piece));
        }
        std::vector<std::pair<std::string, Coord>> present;
        for (const auto& [label, v] : names)
            if (std::find(frame.variables.begin(), frame.variables.end(), v) != frame.variables.end())
                present.emplace_back(label, v);
        const auto known = frame.finite_order(own, pieces_live);
        const unsigned order = known ? *known : jet_order(1, [&](unsigned k) {
            Ideal jets;
            for (const auto& g : own) for (auto& d : frame.jet(g, k)) jets.push_back(std::move(d));
            for (const auto& w : pieces_live) if (!frame.empty(joined(jets, w))) return true;
            return false;
        });
        Ideal locus;
        for (const auto& g : own) for (auto& d : frame.jet(g, order)) locus.push_back(std::move(d));
        std::vector<Ideal> live_pieces;
        for (const auto& w : pieces_live) if (!frame.empty(joined(locus, w))) live_pieces.push_back(w);
        if (settings->record) record_dimensions(frame, locus, pieces_live, order);
        if (order > 1 && !request["order_only"].asBool() && !live_pieces.empty() && strict.size() == 1 &&
            chart.empty() && divisors.empty() && away.empty() && dimension == original.size() &&
            atlas::certificate::enabled()) {
            if (auto point = linear_jet_point(original, locus, order)) return *point;
        }
        State state;
        state.frame = piece.frame;
        for (const auto& g : own) state.coll.push_back({Exponents{}, g, Q(long(order))});
        state.fresh = present;
        state.locus = locus;
        state.working = live_pieces;
        state.prefix = {{false, Q(long(order))}};
        if (request["order_only"].asBool()) {
            // The maximal order of the strict transform over the working
            // set and the locus where its order is at least that much:
            // the first entry of the invariant, without maximal contact.
            if (live_pieces.empty()) continue;
            found.push_back({state.prefix, V(Json::arrayValue), locus, state});
            continue;
        }
        for (auto& item : level_(state, ctx)) found.push_back(std::move(item));
    }
    if (found.empty()) return V();
    std::vector<std::optional<std::pair<Invariant, V>>> ranked;
    for (const auto& item : found) ranked.emplace_back(std::make_pair(item.value, item.key));
    const V indices = maximum_indices(ranked);
    const Found& best = found.at(indices[0].asUInt());
    if (request["order_only"].asBool() && !best.value.at(0).infinite && best.value.at(0).q == 1) {
        // Order one over the whole set: the locus is the hypersurface, which
        // its equations on the chart define. A basis of them would cost a
        // Groebner computation that no caller uses, since the rule of
        // maximal order has no centre to take from a smooth hypersurface.
        V out;
        out["value"] = invariant_row(best.value);
        out["key"] = best.key;
        out["centre"] = json_rows(original, distinct(joined(chart, strict)));
        return out;
    }
    std::optional<Ideal> centre;
    // The prime ideals whose intersection is the centre, while every locus
    // taken so far came with them.
    std::optional<std::vector<Ideal>> components = std::vector<Ideal>{};
    for (const auto& position : indices) {
        const Found& item = found.at(position.asUInt());
        const Frame& frame = *item.state.frame;
        auto back = [&](Ideal gens) {
            for (auto swap = item.state.undo.rbegin(); swap != item.state.undo.rend(); ++swap)
                for (auto& g : gens) g = frame_function(variables, substitute(g, *swap));
            Ideal out;
            for (const auto& g : gens) {
                Expr moved = frame_function(original, substitute(g, graph));
                if (!moved.zero()) out.push_back(std::move(moved));
            }
            return out;
        };
        // `back` is a substitution, a ring map: the images of any generators
        // of the locus generate its image. The basis in the frame, where the
        // centre is simplest, keeps the generators carried back small.
        Ideal locus = joined(joined(item.centre, frame.rows), frame.solved);
        // The maximal order rule keeps the components through the points
        // over the fibre where the strict transform is singular. They are
        // all in the working set, so the locus near it is enough: after
        // many blowups its basis in the whole chart costs far more.
        // On a chart with equations they are among the generators, and the
        // certificate by initial forms, which is one for a hypersurface of
        // affine space, is left out.
        std::optional<Ideal> near;
        std::vector<Ideal> primes;
        if (request["order_only"].asBool() && !item.value.at(0).infinite && item.value.at(0).q > 1) {
            const auto equations = joined(chart, back(locus));
            // For a certified isolated germ the maximal-order rule starts
            // with the origin and blows up inside the singular locus as
            // long as the order exceeds one. Inductively the map is an
            // isomorphism off the origin near the fibre. All components
            // through the working set therefore lie on the full fibre
            // (including points owned by other charts). Only their
            // reduced support is used to choose the next smooth centre.
            if (!request["isolated_fibre"].empty())
                near = joined(equations, ideal_of(request["isolated_fibre"]));
            else
                near = locus_near(original, equations, chart.empty() ? strict : Ideal{},
                                  static_cast<unsigned>(item.value.at(0).q.get_num().get_ui()), working, &primes);
        }
        Ideal gens;
        if (near) {
            gens = *near;
        } else {
            if (variables.size() <= MAX_VARIABLES) {
                try {
                    locus = ideal_basis(variables, locus);
                } catch (const Declined&) {
                }
            }
            gens = ideal_basis(original, joined(chart, back(locus)));
        }
        // Only the ideal matters: its reduced basis is taken next, so the
        // grevlex saturation replaces the far costlier lexicographic one.
        const Ideal units = back(frame.units);
        for (const auto& unit : units) gens = saturate_grevlex(original, gens, unit, "frame_unit_saturation");
        gens = ideal_basis(original, gens);
        centre = !centre || *centre == gens ? gens : intersection(original, *centre, gens);
        if (primes.empty()) components.reset();
        if (!components) continue;
        // The saturation of an intersection is that of its members, and that
        // of a prime by a unit is the prime, or nothing when it contains the unit.
        for (auto& prime : primes) {
            const auto basis = held(original, prime);
            if (std::any_of(units.begin(), units.end(), [&](const Expr& unit) { return basis->contains(unit); }))
                continue;
            if (std::find(components->begin(), components->end(), prime) == components->end())
                components->push_back(std::move(prime));
        }
    }
    V out;
    out["value"] = invariant_row(best.value);
    out["key"] = best.key;
    out["centre"] = json_rows(original, *centre);
    if (components && !components->empty()) {
        out["components"] = V(Json::arrayValue);
        for (const auto& prime : *components) out["components"].append(json_rows(original, prime));
    }
    return out;
}


// ---------------------------------------------------------------- surfaces

struct NoModel {
    std::string message;
};

extern "C" const char* atlas_surface_centre_choice(const char*) noexcept;

// The key of a step of engine/surface.py: (kind, top, flag, labels).
struct SurfaceStep {
    V kind, top, flag;
    std::vector<std::string> labels;
    std::string type;  // "curve" or "points"
    Ideal centre;
};

V surface_row(const SurfaceStep& step) {
    V row(Json::arrayValue), head(Json::arrayValue);
    for (const V* value : {&step.kind, &step.top, &step.flag})
        head.append(value->isString() ? *value : V(value->isUInt64() ? std::to_string(value->asUInt64())
                                                                     : std::to_string(value->asInt64())));
    row.append(head);
    row.append(strings(step.labels));
    return row;
}

std::vector<size_t> ordered_parts(const Variables& variables, const std::vector<Ideal>& parts) {
    std::vector<std::pair<Coord, size_t>> sorted;
    for (size_t i = 0; i < variables.size(); ++i) sorted.emplace_back(variables[i], i);
    std::sort(sorted.begin(), sorted.end());
    const size_t width = std::to_string(variables.size()).size();
    std::vector<std::string> keys(variables.size());
    for (size_t rank = 0; rank < sorted.size(); ++rank) {
        std::string key = std::to_string(rank);
        keys[sorted[rank].second] = std::string(width > key.size() ? width - key.size() : 0, '0') + key;
    }
    V fields;
    fields["coordinate_keys"] = strings(keys);
    fields["parts"] = V(Json::arrayValue);
    for (const auto& part : parts) fields["parts"].append(centre_rows(variables, part));
    fields["degrees"] = V(Json::arrayValue);
    std::vector<size_t> out;
    for (const auto& i : level("ordered_parts", fields)) out.push_back(i.asUInt());
    return out;
}

// engine/surface.py `_best`.
std::optional<SurfaceStep> best(const Variables& variables, const std::vector<SurfaceStep>& found) {
    if (found.empty()) return std::nullopt;
    V fields;
    fields["values"] = V(Json::arrayValue);
    for (const auto& step : found) fields["values"].append(surface_row(step));
    const V indices = level("surface_maximum", fields);
    SurfaceStep out = found.at(indices[0].asUInt());
    std::vector<Ideal> centres;
    for (const auto& i : indices) {
        const Ideal& c = found.at(i.asUInt()).centre;
        if (std::find(centres.begin(), centres.end(), c) == centres.end()) centres.push_back(c);
    }
    const auto order = ordered_parts(variables, centres);
    Ideal centre = centres.at(order[0]);
    for (size_t j = 1; j < order.size(); ++j)
        centre = ideal_basis(variables, intersection(variables, centre, centres.at(order[j])));
    out.centre = centre;
    return out;
}

// engine/surface.py `_line_centre`: the native rational-graph certificate in an affine threefold.
std::optional<SurfaceStep> line_centre(const Variables& variables, const Ideal& ambient, const Ideal& strict,
                                       const std::vector<std::pair<std::string, Ideal>>& divisors,
                                       const std::vector<Ideal>& working, const std::vector<Ideal>& away) {
    if (variables.size() != 3 || !ambient.empty() || strict.size() != 1 ||
        std::any_of(divisors.begin(), divisors.end(), [](const auto& d) { return d.second.size() != 1; }))
        return std::nullopt;
    V fields;
    fields["surface"] = row(variables, strict[0]);
    fields["divisors"] = V(Json::arrayValue);
    for (const auto& [label, ideal] : divisors) {
        V item(Json::arrayValue);
        item.append(label);
        item.append(row(variables, ideal[0]));
        fields["divisors"].append(item);
    }
    fields["work"] = V(Json::arrayValue);
    for (const auto& w : working) fields["work"].append(json_rows(variables, w));
    fields["holes"] = V(Json::arrayValue);
    for (const auto& h : away) fields["holes"].append(json_rows(variables, h));
    const V found = kernel_json(atlas_surface_centre_choice, "curve", fields);
    if (found.isNull()) return std::nullopt;
    SurfaceStep step{V(2), found["top"], V(0), {}, "curve", {}};
    for (const auto& label : found["labels"]) step.labels.push_back(label.asString());
    for (const auto& line : found["ideal"]) step.centre.push_back(decode(variables, line.asString()));
    return step;
}

// One model of engine/surface.py `_models`.
struct Model {
    Variables names;
    Ideal units;
    std::vector<std::pair<std::string, Expr>> functions;
    std::vector<Ideal> work;
    Ideal left;
    size_t threefold = 0;
};

bool open_empty(const Variables& variables, const Ideal& units, const Ideal& gens) {
    return frame_empty(variables, gens, units);
}

// engine/surface.py `_models`: each model is handed to `yield_` as it is found.
void models(const Variables& variables, const Ideal& equations, const std::vector<std::pair<std::string, Expr>>& functions,
            const std::vector<Ideal>& working, size_t threefold, const std::function<void(const Model&)>& yield_) {
    struct Pending {
        Variables names;
        std::vector<std::pair<Expr, bool>> tagged;
        std::vector<std::pair<std::string, Expr>> fns;
        Ideal units;
        std::vector<Ideal> work;
    };
    std::vector<Pending> pending;
    {
        Pending first{variables, {}, functions, {}, working};
        for (size_t i = 0; i < equations.size(); ++i)
            if (!equations[i].zero()) first.tagged.emplace_back(equations[i], i < threefold);
        pending.push_back(std::move(first));
    }
    while (!pending.empty()) {
        Pending item = std::move(pending.back());
        pending.pop_back();
        Ideal eqs;
        for (const auto& [e, flag] : item.tagged) eqs.push_back(e);
        if (eqs.empty()) {
            if (item.names.size() != 2) throw NoModel{"A chart does not reduce to a plane."};
            yield_(Model{item.names, item.units, item.fns, item.work, {}, 0});
            continue;
        }
        std::optional<std::pair<Expr, Expr>> selected;
        V fields;
        fields["width"] = Json::UInt(item.names.size());
        fields["costs"] = V(Json::arrayValue);
        for (const auto& [e, flag] : item.tagged) fields["costs"].append(Json::Int64(count_ops(e)));
        const V choice = centre_search("surface_model", fields, [&](const V& task) -> V {
            const Expr& e = item.tagged.at(task["i"].asUInt()).first;
            const Coord& y = item.names.at(task["axis"].asUInt());
            const auto linear = frame_linear(item.names, e, y);
            if (!linear) return V();
            V hit(Json::arrayValue);
            Ideal units = item.units;
            units.push_back(linear->first);
            for (size_t j = 0; j < item.work.size(); ++j)
                if (!open_empty(item.names, units, joined(eqs, item.work[j]))) hit.append(Json::UInt(j));
            if (hit.empty()) return V();
            selected = linear;
            return hit;
        });
        if (!choice.isNull()) {
            const size_t chosen = choice["i"].asUInt();
            const Coord y = item.names.at(choice["axis"].asUInt());
            const auto [a, b] = *selected;
            std::vector<Ideal> hit;
            for (const auto& j : choice["hit"]) hit.push_back(item.work.at(j.asUInt()));
            Variables rest;
            for (const auto& v : item.names) if (v != y) rest.push_back(v);
            const Variables names = item.names;
            auto move = [&](const Expr& f) { return frame_restrict(names, f, y, a, b); };
            auto ideal = [&](const Ideal& gens) {
                Ideal out;
                for (const auto& g : gens) {
                    Expr moved = move(g);
                    if (!moved.zero()) out.push_back(std::move(moved));
                }
                return out;
            };
            Pending next{rest, {}, {}, ideal(item.units), {}};
            for (size_t i = 0; i < item.tagged.size(); ++i) {
                if (i == chosen) continue;
                Expr moved = move(item.tagged[i].first);
                if (!moved.zero()) next.tagged.emplace_back(std::move(moved), item.tagged[i].second);
            }
            for (const auto& [label, f] : item.fns) next.fns.emplace_back(label, move(f));
            next.units.push_back(a);
            for (const auto& w : hit) next.work.push_back(ideal(w));
            pending.push_back(std::move(next));
            std::vector<Ideal> left;
            for (const auto& w : item.work) if (std::find(hit.begin(), hit.end(), w) == hit.end()) left.push_back(w);
            if (!a.number()) for (const auto& w : hit) left.push_back(joined(w, {a}));
            std::vector<Ideal> kept;
            for (const auto& w : left) if (!open_empty(item.names, item.units, joined(eqs, w))) kept.push_back(w);
            if (!kept.empty()) pending.push_back(Pending{item.names, item.tagged, item.fns, item.units, kept});
        } else {
            std::vector<Ideal> work;
            for (const auto& w : item.work) if (!open_empty(item.names, item.units, joined(eqs, w))) work.push_back(w);
            if (!work.empty()) {
                Ideal left;
                size_t first = 0;
                for (const auto& [e, flag] : item.tagged) if (flag) { left.push_back(e); ++first; }
                for (const auto& [e, flag] : item.tagged) if (!flag) left.push_back(e);
                yield_(Model{item.names, item.units, item.fns, work, left, first});
            }
        }
    }
}

// engine/surface.py `_on_model` with the kernel's op "surface".
std::vector<SurfaceStep> on_model(const Model& model) {
    V label_fields;
    std::vector<std::string> names;
    for (const auto& [label, f] : model.functions) names.push_back(label);
    label_fields["labels"] = strings(names);
    std::vector<std::string> labels;
    for (const auto& l : level("label_order", label_fields)) labels.push_back(l.asString());
    Ideal functions;
    for (const auto& label : labels)
        for (const auto& [l, f] : model.functions) if (l == label) { functions.push_back(f); break; }
    const Variables& variables = model.names;
    if (variables.size() + 1 > MAX_VARIABLES) throw Declined{"The surface step exceeds the packed variable range."};
    Ideal lines = joined(joined(model.left, functions), model.units);
    std::string sizes;
    for (const auto& w : model.work) {
        sizes += " " + std::to_string(w.size());
        lines = joined(lines, w);
    }
    Strings answer;
    try {
        answer = measured_ideal("surface " + std::to_string(variables.size()) + " " + std::to_string(model.threefold) +
                               " " + std::to_string(model.left.size()) + " " + std::to_string(functions.size()) + " " +
                               std::to_string(model.units.size()) + " " + std::to_string(model.work.size()) + sizes,
                               rows(variables, lines));
    } catch (const Unavailable& error) {
        throw Declined{error.message};
    }
    if (answer == Strings{"nomodel"}) throw NoModel{"No two variables are coordinates of the surface near some point."};
    std::vector<SurfaceStep> out;
    for (size_t at = 0; at < answer.size() && answer[at] != "none";) {
        std::istringstream words(answer[at]);
        Strings fields;
        for (std::string word; words >> word;) fields.push_back(word);
        const size_t count_labels = std::stoul(fields.at(4));
        const size_t count = std::stoul(fields.at(5 + count_labels));
        SurfaceStep step{V(Json::Int64(std::stoll(fields[1]))), V(fields[2]), V(Json::Int64(std::stoll(fields[3]))), {},
                         "", decode_all(variables, answer, at + 1, count)};
        for (size_t j = 0; j < count_labels; ++j) step.labels.push_back(labels.at(std::stoul(fields[5 + j])));
        step.type = step.kind.asInt64() == 2 && step.flag.asInt64() == 0 ? "curve" : "points";
        out.push_back(std::move(step));
        at += 1 + count;
    }
    return out;
}

// engine/surface.py `_step`.
std::optional<SurfaceStep> surface_steps(const Variables& variables, const Ideal& ambient, const Ideal& strict,
                                         const std::vector<std::pair<std::string, Expr>>& functions,
                                         const std::vector<Ideal>& working) {
    std::vector<SurfaceStep> found;
    models(variables, joined(ambient, strict), functions, working, ambient.size(), [&](const Model& model) {
        for (auto& step : on_model(model)) {
            Ideal centre = ideal_basis(variables, joined(joined(ambient, strict), step.centre));
            for (const auto& unit : model.units)
                if (!unit.number()) centre = saturate_grevlex(variables, centre, unit, "surface_unit_saturation");
            centre = ideal_basis(variables, centre);
            if (centre.size() == 1 && centre[0] == constant(1)) continue;
            step.centre = centre;
            found.push_back(std::move(step));
        }
    });
    return best(variables, found);
}

// engine/surface.py `step`.
std::optional<SurfaceStep> surface_step(const Variables& variables, const Ideal& ambient, const Ideal& strict,
                                        const std::vector<std::pair<std::string, Ideal>>& divisors,
                                        std::vector<Ideal> working, const std::vector<Ideal>& away) {
    if (auto direct = line_centre(variables, ambient, strict, divisors, working, away)) return direct;
    std::vector<Ideal> live;
    for (const auto& w : working) if (!empty_locus(variables, joined(joined(ambient, strict), w))) live.push_back(w);
    working = live;
    if (working.empty()) return std::nullopt;
    std::vector<Ideal> holes;
    for (const auto& z : away)
        if (std::any_of(working.begin(), working.end(), [&](const Ideal& w) {
                return !empty_locus(variables, joined(joined(joined(ambient, strict), z), w));
            }))
            holes.push_back(z);
    if (!holes.empty()) {
        const Ideal covers = cover_products(variables, holes);
        const Coord t = dummy("off");
        Variables extended{t};
        extended.insert(extended.end(), variables.begin(), variables.end());
        std::vector<SurfaceStep> found;
        std::vector<Ideal> left = working;
        Ideal seen;
        for (const auto& unit : covers) {
            if (contains(seen, unit)) continue;
            seen.push_back(unit);
            auto inner = surface_step(extended, joined(ambient, {symbol(t) * unit - constant(1)}), strict, divisors,
                                      left, {});
            if (inner) {
                Ideal closed;
                const Held eliminated = groebner(inner->centre, extended, "first");
                for (const auto& g : eliminated->exprs)
                    if (!g.has(t)) closed.push_back(g);
                inner->centre = ideal_basis(variables, closed);
                found.push_back(std::move(*inner));
            }
            std::vector<Ideal> next;
            for (const auto& w : left) {
                const Ideal extended_piece = joined(w, {unit});
                if (!empty_locus(variables, joined(joined(ambient, strict), extended_piece))) next.push_back(extended_piece);
            }
            left = std::move(next);
            if (left.empty()) break;
        }
        return best(variables, found);
    }
    std::vector<std::pair<std::string, Expr>> functions;
    for (const auto& [label, ideal] : divisors)
        if (std::any_of(working.begin(), working.end(), [&](const Ideal& w) {
                return !empty_locus(variables, joined(joined(joined(ambient, strict), ideal), w));
            }))
            functions.emplace_back(label, principal(variables, ambient, ideal));
    return surface_steps(variables, ambient, strict, functions, working);
}

V surface(const V& request) {
    Variables variables;
    for (Json::ArrayIndex i = 0; i < request["names"].size(); ++i)
        variables.push_back({request["names"][i].asString(), request["identities"][i].asInt64()});
    auto ideal_of = [&](const V& lines) {
        Ideal out;
        for (const auto& line : lines) out.push_back(decode(variables, line.asString()));
        return out;
    };
    std::vector<std::pair<std::string, Ideal>> divisors;
    for (const auto& item : request["divisors"]) divisors.emplace_back(item[0].asString(), ideal_of(item[1]));
    std::vector<Ideal> working, away;
    for (const auto& w : request["working"]) working.push_back(ideal_of(w));
    for (const auto& z : request["away"]) away.push_back(ideal_of(z));
    const auto found = surface_step(variables, ideal_of(request["ambient"]), ideal_of(request["strict"]), divisors,
                                    working, away);
    if (!found) return V();
    V out;
    out["key"] = surface_row(*found);
    out["kind"] = found->type;
    out["centre"] = json_rows(variables, found->centre);
    return out;
}

V execute(const V& request) {
    Settings local;
    if (request["operation"] != "replay_inner") {
        local.record = std::getenv("ATLAS_RECORD_REQUESTS");
        if (local.record && !*local.record) local.record = nullptr;
    }
    local.packed_present = request["packed_present"].asBool();
    local.reference_group_split = request["reference_group_split"].asBool();
    if (!request["seconds"].isNull())
        local.deadline = std::chrono::steady_clock::now() +
                         std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                             std::chrono::duration<double>(request["seconds"].asDouble()));
    Settings* outer = settings;
    settings = &local;
    struct Restore {
        Settings* value;
        ~Restore() { settings = value; }
    } restore{outer};
    // The Groebner computations of this call stop at the same deadline. Once
    // one has stopped, whatever the call answers is a timeout: a step that
    // caught the exception may have gone on with a default.
    std::optional<atlas::DeadlineScope> limit;
    if (local.deadline) limit.emplace(*local.deadline);
    auto failure = [](const std::string& kind, const std::string& message) {
        V out;
        out["raise"] = kind;
        out["message"] = message;
        return out;
    };
    auto out_of_time = [&] { return failure("GiveUp", "The time allowed for the blowups is over."); };
    auto timed_out = [&] {
        return limit && (limit->expired() || std::chrono::steady_clock::now() > *local.deadline);
    };
    auto compute = [&]() -> V {
        V out;
        try {
            if (request["operation"].asString() == "maximum")
                out["maximum"] = maximum(request);
            else if (request["operation"] == "replay_inner")
                out = replay_inner(request);
            else if (request["operation"].asString() == "surface_step")
                out["step"] = surface(request);
            else if (request["operation"].asString() == "isolated_points")
                out["isolated"] = isolated_points(request);
            else
                throw std::invalid_argument("Unknown centre maximum operation.");
        } catch (const atlas::Expired&) {
            return out_of_time();
        } catch (const NoModel& error) {
            return timed_out() ? out_of_time() : failure("NoModel", error.message);
        } catch (const NoContact& error) {
            return timed_out() ? out_of_time() : failure("NoContact", error.message);
        } catch (const Raise& error) {
            return timed_out() ? out_of_time() : failure(error.kind, error.message);
        } catch (const Unavailable& error) {
            return timed_out() ? out_of_time() : failure("Unavailable", error.message);
        } catch (const Declined& error) {
            // Past the deadline the stepwise route in Python must not start over.
            if (timed_out()) return out_of_time();
            V declined;
            declined["declined"] = error.reason;
            return declined;
        } catch (const std::exception&) {
            if (timed_out()) return out_of_time();
            throw;
        }
        if (limit && limit->expired()) return out_of_time();
        return out;
    };
    V result = compute();
    if (local.record && request["operation"] == "maximum") {
        V stats;
        stats["request"] = request;
        stats["dimensions"] = std::move(local.dimensions);
        stats["response"] = result;
        for (const auto& [name, measure] : local.timings) {
            stats["operations"][name]["calls"] = measure.first;
            stats["operations"][name]["us"] = Json::Int64(std::chrono::duration_cast<std::chrono::microseconds>(measure.second).count());
        }
        recording::append(local.record, "centre-profile", stats);
    }
    return result;
}
}  // namespace

extern "C" const char* atlas_centre_maximum(const char* input) noexcept {
    return atlas::sparse_json::invoke(input, execute);
}
