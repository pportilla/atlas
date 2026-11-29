// A small structured writer for target-independent Triton IR.
//
// Kernels in the device linear-algebra layer (device_matrix.cpp and the
// kernels built on it) are written with this builder instead of raw text.
// Values carry their MLIR type, so arithmetic on a scalar and a tensor
// splats the scalar, 1-D tensors can be broadcast into 2-D tiles, and the
// structured loops and conditionals of the scf dialect take C++ lambdas.
// The output is the same textual IR that the Python launcher compiles with
// triton.compiler.compile for the active CUDA, HIP or XPU device.
#pragma once

#include <cstdint>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace atlas::ttir {

struct Value {
    std::string name;
    std::string element;      // i1, i32, i64, or !tt.ptr<i32> ...
    std::vector<int> shape;   // empty for a scalar

    bool tensor() const { return !shape.empty(); }
    std::string type() const {
        if (shape.empty()) return element;
        std::string text = "tensor<";
        for (int extent : shape) text += std::to_string(extent) + "x";
        return text + element + ">";
    }
};

inline std::string pointer(const std::string& element) { return "!tt.ptr<" + element + ">"; }

class Builder {
    std::ostringstream body_;
    std::vector<std::string> arguments_;
    int serial_ = 0;
    int indent_ = 2;

    std::string fresh() { return "%v" + std::to_string(++serial_); }
    void line(const std::string& text) { body_ << std::string(2 * indent_, ' ') << text << "\n"; }
    Value emit(const std::string& operation, const std::string& element, const std::vector<int>& shape) {
        Value value{fresh(), element, shape};
        line(value.name + " = " + operation);
        return value;
    }
    static std::vector<int> common_shape(const Value& a, const Value& b) {
        if (a.tensor() && b.tensor() && a.shape != b.shape)
            throw std::invalid_argument("Triton IR operands have different shapes.");
        return a.tensor() ? a.shape : b.shape;
    }

public:
    // Kernel arguments in declaration order. Pointers get Triton's usual
    // 16-byte divisibility hint only when the caller guarantees it.
    Value argument(const std::string& name, const std::string& element) {
        arguments_.push_back("%" + name + ": " + element);
        return Value{"%" + name, element, {}};
    }

    Value constant(int64_t value, const std::string& element = "i32") {
        if (element == "i1") return emit(std::string("arith.constant ") + (value ? "true" : "false"), "i1", {});
        return emit("arith.constant " + std::to_string(value) + " : " + element, element, {});
    }
    Value dense(int64_t value, const std::string& element, const std::vector<int>& shape) {
        Value shaped{"", element, shape};
        return emit("arith.constant dense<" + std::to_string(value) + "> : " + shaped.type(), element, shape);
    }
    Value program_id(int axis = 0) {
        return emit(std::string("tt.get_program_id ") + "xyz"[axis] + " : i32", "i32", {});
    }
    Value range(int size) {
        if (size < 1 || (size & (size - 1))) throw std::invalid_argument("Triton ranges need a power-of-two size.");
        Value shaped{"", "i32", {size}};
        return emit("tt.make_range {end = " + std::to_string(size) + " : i32, start = 0 : i32} : " + shaped.type(),
                    "i32", {size});
    }
    Value splat(const Value& scalar, const std::vector<int>& shape) {
        if (scalar.tensor()) {
            if (scalar.shape == shape) return scalar;
            return broadcast(scalar, shape);
        }
        Value shaped{"", scalar.element, shape};
        return emit("tt.splat " + scalar.name + " : " + scalar.type() + " -> " + shaped.type(), scalar.element, shape);
    }
    // Insert a unit axis: (n) -> (n x 1) for axis 1, (1 x n) for axis 0.
    Value expand(const Value& value, int axis) {
        if (value.shape.size() != 1 || (axis != 0 && axis != 1))
            throw std::invalid_argument("Triton IR tiles expand 1-D tensors.");
        const std::vector<int> shape = axis ? std::vector<int>{value.shape[0], 1} : std::vector<int>{1, value.shape[0]};
        Value shaped{"", value.element, shape};
        return emit("tt.expand_dims " + value.name + " {axis = " + std::to_string(axis) + " : i32} : " +
                    value.type() + " -> " + shaped.type(), value.element, shape);
    }
    Value broadcast(const Value& value, const std::vector<int>& shape) {
        if (value.shape == shape) return value;
        Value shaped{"", value.element, shape};
        return emit("tt.broadcast " + value.name + " : " + value.type() + " -> " + shaped.type(), value.element, shape);
    }
    // A 1-D tensor as the rows (axis 0) or columns (axis 1) of a tile.
    Value rows(const Value& column, int width) { return broadcast(expand(column, 1), {column.shape[0], width}); }
    Value cols(const Value& row, int height) { return broadcast(expand(row, 0), {height, row.shape[0]}); }

    // Arithmetic with automatic splatting of a scalar operand.
    Value binary(const std::string& op, Value a, Value b) {
        const auto shape = common_shape(a, b);
        if (!shape.empty()) { a = splat(a, shape); b = splat(b, shape); }
        if (a.element != b.element) throw std::invalid_argument("Triton IR operands have different element types.");
        return emit("arith." + op + " " + a.name + ", " + b.name + " : " + a.type(), a.element, shape);
    }
    Value add(const Value& a, const Value& b) { return binary("addi", a, b); }
    Value sub(const Value& a, const Value& b) { return binary("subi", a, b); }
    Value mul(const Value& a, const Value& b) { return binary("muli", a, b); }
    Value logical_and(const Value& a, const Value& b) { return binary("andi", a, b); }
    Value logical_or(const Value& a, const Value& b) { return binary("ori", a, b); }
    Value min(const Value& a, const Value& b) { return binary("minsi", a, b); }
    Value max(const Value& a, const Value& b) { return binary("maxsi", a, b); }
    Value mulhi(Value a, Value b) {
        const auto shape = common_shape(a, b);
        if (!shape.empty()) { a = splat(a, shape); b = splat(b, shape); }
        return emit("tt.mulhiui " + a.name + ", " + b.name + " : " + a.type(), a.element, shape);
    }
    Value compare(const std::string& predicate, Value a, Value b) {
        const auto shape = common_shape(a, b);
        if (!shape.empty()) { a = splat(a, shape); b = splat(b, shape); }
        return emit("arith.cmpi " + predicate + ", " + a.name + ", " + b.name + " : " + a.type(), "i1", shape);
    }
    Value select(Value mask, Value a, Value b) {
        auto shape = common_shape(a, b);
        if (mask.tensor()) shape = mask.shape;
        if (!shape.empty()) { a = splat(a, shape); b = splat(b, shape); mask = splat(mask, shape); }
        return emit("arith.select " + mask.name + ", " + a.name + ", " + b.name + " : " +
                    (mask.tensor() ? mask.type() + ", " : "") + a.type(), a.element, shape);
    }
    Value cast(const Value& value, const std::string& op, const std::string& element) {
        if (value.element == element) return value;
        Value shaped{"", element, value.shape};
        return emit("arith." + op + " " + value.name + " : " + value.type() + " to " + shaped.type(), element, value.shape);
    }
    Value wide(const Value& value) { return cast(value, value.element == "i1" ? "extui" : "extsi", "i64"); }
    Value narrow(const Value& value) { return cast(value, "trunci", "i32"); }

    // Pointer arithmetic. A scalar base with tensor offsets is splatted first.
    Value offset(Value base, Value index) {
        if (index.tensor() && !base.tensor()) base = splat(base, index.shape);
        else if (base.tensor() && !index.tensor()) index = splat(index, base.shape);
        return emit("tt.addptr " + base.name + ", " + index.name + " : " + base.type() + ", " + index.type(),
                    base.element, base.shape);
    }
    static std::string pointee(const Value& address) {
        const std::string prefix = "!tt.ptr<";
        if (address.element.compare(0, prefix.size(), prefix) || address.element.back() != '>')
            throw std::invalid_argument("Triton IR loads and stores need a pointer.");
        return address.element.substr(prefix.size(), address.element.size() - prefix.size() - 1);
    }
    Value load(const Value& address) {
        const auto element = pointee(address);
        return emit("tt.load " + address.name + " : " + address.type(), element, address.shape);
    }
    Value load(const Value& address, const Value& mask, int64_t other = 0) {
        const auto element = pointee(address);
        const auto fill = dense(other, element, address.shape);
        return emit("tt.load " + address.name + ", " + mask.name + ", " + fill.name + " : " + address.type(),
                    element, address.shape);
    }
    void store(const Value& address, const Value& value) {
        line("tt.store " + address.name + ", " + value.name + " : " + address.type());
    }
    void store(const Value& address, const Value& value, const Value& mask) {
        line("tt.store " + address.name + ", " + value.name + ", " + mask.name + " : " + address.type());
    }
    Value reduce(const Value& value, const std::string& op, int axis = 0) {
        auto shape = value.shape;
        shape.erase(shape.begin() + axis);
        Value result{fresh(), value.element, shape};
        const auto e = value.element;
        line(result.name + " = \"tt.reduce\"(" + value.name + ") <{axis = " + std::to_string(axis) + " : i32}> ({");
        line("^bb0(%a: " + e + ", %b: " + e + "):");
        line("  %r = arith." + op + " %a, %b : " + e);
        line("  tt.reduce.return %r : " + e);
        line("}) : (" + value.type() + ") -> " + result.type());
        return result;
    }
    // Synchronize the program's threads between dependent global writes and reads.
    void barrier() { line("gpu.barrier"); }

    // for (iv = lo; iv < hi; iv += step), carrying `state` through the body.
    std::vector<Value> loop(const Value& lo, const Value& hi, const Value& step, const std::vector<Value>& state,
                            const std::function<std::vector<Value>(const Value&, const std::vector<Value>&)>& body) {
        const auto iv = fresh();
        std::vector<Value> carried;
        std::string head, types;
        for (const auto& value : state) {
            Value inner{fresh(), value.element, value.shape};
            head += (head.empty() ? "" : ", ") + inner.name + " = " + value.name;
            types += (types.empty() ? "" : ", ") + value.type();
            carried.push_back(inner);
        }
        const auto result = state.empty() ? std::string() : fresh();
        std::string text = "scf.for " + iv + " = " + lo.name + " to " + hi.name + " step " + step.name;
        if (!state.empty()) text = result + (state.size() > 1 ? ":" + std::to_string(state.size()) : "") +
                                    " = " + text + " iter_args(" + head + ") -> (" + types + ")";
        line(text + " : " + lo.element + " {");
        ++indent_;
        const auto next = body(Value{iv, lo.element, {}}, carried);
        if (next.size() != state.size()) throw std::invalid_argument("A Triton loop must yield its carried values.");
        yield(next);
        --indent_;
        line("}");
        return results(result, state);
    }
    // if (condition) then_body else else_body, each yielding `types`.
    std::vector<Value> branch(const Value& condition, const std::vector<Value>& types,
                              const std::function<std::vector<Value>()>& then_body,
                              const std::function<std::vector<Value>()>& else_body = {}) {
        const auto result = types.empty() ? std::string() : fresh();
        std::string list;
        for (const auto& value : types) list += (list.empty() ? "" : ", ") + value.type();
        std::string text = "scf.if " + condition.name;
        if (!types.empty()) text = result + (types.size() > 1 ? ":" + std::to_string(types.size()) : "") + " = " +
                                   text + " -> (" + list + ")";
        line(text + " {");
        ++indent_;
        yield(then_body());
        --indent_;
        if (else_body || !types.empty()) {
            line("} else {");
            ++indent_;
            yield(else_body ? else_body() : std::vector<Value>{});
            --indent_;
        }
        line("}");
        return results(result, types);
    }

    std::string module(const std::string& name) const {
        std::string args;
        for (const auto& argument : arguments_) args += (args.empty() ? "" : ", ") + argument;
        return "module {\n  tt.func public @" + name + "(" + args + ") {\n" + body_.str() + "    tt.return\n  }\n}\n";
    }

private:
    void yield(const std::vector<Value>& values) {
        if (values.empty()) return;
        std::string names, types;
        for (const auto& value : values) {
            names += (names.empty() ? "" : ", ") + value.name;
            types += (types.empty() ? "" : ", ") + value.type();
        }
        line("scf.yield " + names + " : " + types);
    }
    static std::vector<Value> results(const std::string& result, const std::vector<Value>& types) {
        std::vector<Value> values;
        for (size_t i = 0; i < types.size(); ++i)
            values.push_back(Value{types.size() == 1 ? result : result + "#" + std::to_string(i),
                                   types[i].element, types[i].shape});
        return values;
    }
};

// Residues modulo a runtime prime p, in one of two representations.
//
// Narrow (p < 2^31): 32-bit storage and canonical residues. A product
// x y < 2^62 is reduced with the Barrett reciprocal m = floor((2^64-1)/p):
// q = mulhi(x y, m) underestimates floor(x y / p) by at most two for any
// 64-bit input, so two conditional subtractions give the residue.
//
// Wide (odd p < 2^62): 64-bit storage, Montgomery form x R mod p with
// R = 2^64 inside kernels. redc(T) = T R^{-1} mod p for T = hi 2^64 + lo
// < p^2: with m = lo (-p^{-1}) mod 2^64, T + m p is divisible by 2^64,
// its low words cancel with a carry exactly when lo != 0, and the quotient
// hi + mulhi(m, p) + carry lies below 2p.
//
// Kernels call enter() on loaded residues and leave() before storing them
// (both the identity in the narrow form) and use the operations below,
// which act on the internal form and keep every value in [0, p).
struct Field {
    Builder& b;
    bool wide;
    Value p;  // i64
    Value barrett, negative_inverse, r1, r2;

    Field(Builder& builder, const Value& prime, bool wide_residues) : b(builder), wide(wide_residues), p(builder.wide(prime)) {
        if (!wide) {
            barrett = b.binary("divui", b.constant(-1, "i64"), p);
            return;
        }
        // p^{-1} mod 2^64 by Newton's iteration from p (correct to 3 bits).
        auto inverse = b.loop(b.constant(0), b.constant(5), b.constant(1), {p},
                              [&](const Value&, const std::vector<Value>& x) {
            return std::vector<Value>{b.mul(x[0], b.sub(b.constant(2, "i64"), b.mul(p, x[0])))};
        })[0];
        negative_inverse = b.sub(b.constant(0, "i64"), inverse);
        r1 = b.binary("remui", b.sub(b.constant(0, "i64"), p), p);  // 2^64 mod p
        r2 = b.loop(b.constant(0), b.constant(64), b.constant(1), {r1}, [&](const Value&, const std::vector<Value>& r) {
            auto twice = b.add(r[0], r[0]);
            return std::vector<Value>{b.select(b.compare("uge", twice, p), b.sub(twice, p), twice)};
        })[0];
    }

    std::string storage() const { return wide ? "i64" : "i32"; }
    // A stored residue as a 64-bit lane, and back.
    Value widen(const Value& stored) const { return wide ? stored : b.wide(stored); }
    Value store(const Value& value) const { return wide ? value : b.narrow(value); }

    Value one() const { return wide ? r1 : b.constant(1, "i64"); }
    Value redc(const Value& hi, const Value& lo) const {
        auto m = b.mul(lo, negative_inverse);
        auto carry = b.wide(b.compare("ne", lo, b.constant(0, "i64")));
        auto u = b.add(b.add(hi, b.mulhi(m, p)), carry);
        return b.select(b.compare("uge", u, p), b.sub(u, p), u);
    }
    Value enter(const Value& x) const { return wide ? multiply(x, r2) : x; }
    Value leave(const Value& x) const { return wide ? redc(b.constant(0, "i64"), x) : x; }

    // Narrow form: x < 2^64 to its canonical residue.
    Value reduce(const Value& x) const {
        auto q = b.mulhi(x, barrett);
        auto r = b.sub(x, b.mul(q, p));
        r = b.select(b.compare("uge", r, p), b.sub(r, p), r);
        return b.select(b.compare("uge", r, p), b.sub(r, p), r);
    }
    Value multiply(const Value& x, const Value& y) const {
        if (wide) return redc(b.mulhi(x, y), b.mul(x, y));
        return reduce(b.mul(x, y));
    }
    Value subtract(const Value& x, const Value& y) const {
        auto d = b.sub(x, y);
        return b.select(b.compare("slt", d, b.constant(0, "i64")), b.add(d, p), d);
    }
    Value add(const Value& x, const Value& y) const {
        auto s = b.add(x, y);
        return b.select(b.compare("uge", s, p), b.sub(s, p), s);
    }
    Value negate(const Value& x) const {
        return b.select(b.compare("eq", x, b.constant(0, "i64")), x, b.sub(p, x));
    }
    // Fermat inversion of a nonzero scalar residue.
    Value invert(const Value& x) const {
        const int bits = wide ? 62 : 31;
        auto state = b.loop(b.constant(0), b.constant(bits), b.constant(1),
                            {one(), x, b.sub(p, b.constant(2, "i64"))},
                            [&](const Value&, const std::vector<Value>& s) {
            auto odd = b.compare("ne", b.binary("andi", s[2], b.constant(1, "i64")), b.constant(0, "i64"));
            auto value = b.select(odd, multiply(s[0], s[1]), s[0]);
            return std::vector<Value>{value, multiply(s[1], s[1]), b.binary("shrui", s[2], b.constant(1, "i64"))};
        });
        return state[0];
    }
};

}  // namespace atlas::ttir
