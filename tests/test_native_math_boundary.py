"""Architecture regressions for the C++ computation boundary defined in AGENTS.md."""
import ast
import json
import os
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
import unittest
from unittest.mock import patch

from engine.session_expressions import Evaluator, SessionError


ENGINE = Path(__file__).resolve().parents[1] / "engine"

# Python may exchange symbolic expressions with existing callers and compare
# them in diagnostic modes. New production modules must use the native APIs.
SYMBOLIC_INTERFACES = {"field_coefficient"}
ARRAY_TRANSPORT = {"gpu_rank", "gpu_replay", "gpu_trace"}
MATH_PACKAGES = {"math", "sympy", "numpy", "scipy", "gmpy2", "flint", "mpmath"}
# Membership answers are the kernel's verdicts, on every route.
MEMBERSHIP = {
    "groebner": ("NativeBasis.contains",),
    "field_wide": ("WideBlockBasis.contains",),
    "wide_basis": ("WideBasis.contains",),
    "field_polynomial": ("FieldBasis.contains",),
    "gpu_normal_form": ("membership", "_device_reduction", "_apply"),
}
REMAINDERS = {"remainder", "_remainder_row", "_rows", "_cpu_remainder", "reduce", "normal_form"}
ARITHMETIC_FREE = {
    "hilbert_series", "hilbert_samuel", "kernel_json", "local_kernel", "point_geometry",
    "point_initial_form", "point_order", "quotient_monomials",
}


def scalar_formula(function):
    """Identify standalone formulas even when they use no math package."""
    body = function.body
    if ast.get_docstring(function) is not None:
        body = body[1:]
    if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
        return False
    operators = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub)
    expressions = [body[-1].value]
    calculation = False
    for stmt in body[:-1]:
        if isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) for t in stmt.targets):
            expressions.append(stmt.value)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) and isinstance(stmt.op, operators):
            expressions.append(stmt.value)
            calculation = True
        else:
            return False
    for expression in expressions:
        for node in ast.walk(expression):
            if isinstance(node, operators):
                calculation = True
            elif isinstance(node, (ast.Name, ast.Load, ast.BinOp, ast.UnaryOp)):
                continue
            elif not (isinstance(node, ast.Constant) and type(node.value) in (int, float, complex)):
                return False
    return calculation


class NativeMathBoundaryTests(unittest.TestCase):
    def test_computational_dependencies(self):
        violations = []
        for path in sorted(ENGINE.rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and scalar_formula(node):
                    violations.append(f"{path.name}:{node.lineno} defines a Python arithmetic formula")
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"divmod", "pow"}:
                    violations.append(f"{path.name}:{node.lineno} calls {node.func.id}")
                if isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module or ""]
                    if node.module == "math" and all(a.name == "isfinite" for a in node.names):
                        continue
                elif isinstance(node, ast.Import):
                    modules = [a.name for a in node.names]
                else:
                    continue
                for module in modules:
                    package = module.split(".")[0]
                    if package == "sympy" and path.stem in SYMBOLIC_INTERFACES:
                        continue
                    if package == "numpy" and path.stem in ARRAY_TRANSPORT:
                        continue
                    if package in MATH_PACKAGES or module == "triton.language":
                        violations.append(f"{path.name}:{node.lineno} imports {module}")
        self.assertEqual(violations, [], "Implement new mathematics in native/.")

    def test_cli_fallbacks_and_replay_do_not_load_python_math(self):
        from engine.native_library import _kernel
        if _kernel() is None:
            self.skipTest("Build the native solver to exercise production routes")
        cases = (("check", "(x+y+z)^2-z*(x-y)^2", "embedded", "1/(1-T^2)"),
                 ("sympy", "(x+y)^2+z^3+x^3", "embedded", "(1-T^3)/((1-T^2)*(1-T^6))"),
                 ("native", "x*y*z+x^4+y^4+z^4", "intrinsic", "1/(1-T^4)^3"))
        guard = """import os, sys
from pathlib import Path
class ReferenceGuard:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("sympy", "tests"):
            Path(os.environ["ATLAS_IMPORT_SENTINEL"]).write_text(name)
            raise AssertionError("Unexpected Python mathematical reference: " + name)
sys.meta_path.insert(0, ReferenceGuard())
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "sitecustomize.py").write_text(guard)
            sentinel = path / "failed"
            cli = ENGINE.parent / "atlas"
            for setting, equation, mode, expression in cases:
                with self.subTest(equation=equation):
                    env = dict(os.environ, ATLAS_GROEBNER=setting, ATLAS_IMPORT_SENTINEL=str(sentinel),
                               PYTHONPATH=os.pathsep.join([directory, str(ENGINE.parent)]))
                    flags = ["--vars", "x,y,z", "--mode", mode, "--compute", "cpu", "--monodromy", "--json"]
                    record = json.loads(subprocess.check_output([cli, "resolve", equation, *flags],
                                                                env=env, cwd=ENGINE.parent, timeout=90))
                    self.assertEqual((record["status"], record["mode"]), ("resolved", mode))
                    monodromy = record.pop("monodromy_zeta")
                    self.assertEqual(monodromy["expression"], expression)
                    for key in ("topological_zeta", "monodromy_check", "dual_complex"):
                        record.pop(key, None)
                    answer = subprocess.check_output([cli, "monodromy", "-", "--json"], input=json.dumps(record),
                                                     text=True, env=env, cwd=ENGINE.parent, timeout=90)
                    self.assertEqual(json.loads(answer), monodromy)
                    # A timing-dependent search can return a different certified atlas.
                    # Exercise projective graph replay even when the canonical solver won.
                    if setting == "check":
                        saved = (ENGINE.parent / "tests/fixtures/inclined-pinch-graph.json").read_text()
                        replayed = subprocess.check_output([cli, "monodromy", "-", "--json"], input=saved,
                                                           text=True, env=env, cwd=ENGINE.parent, timeout=90)
                        self.assertEqual(json.loads(replayed)["expression"], expression)
                    self.assertFalse(sentinel.exists(), sentinel.read_text() if sentinel.exists() else None)

    def test_hilbert_and_point_adapters_contain_only_transport(self):
        for name in sorted(ARITHMETIC_FREE):
            with self.subTest(module=name):
                tree = ast.parse((ENGINE / (name + ".py")).read_text())
                for node in ast.walk(tree):
                    self.assertNotIsInstance(node, (ast.BinOp, ast.AugAssign), ast.dump(node))
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, ("divmod", "pow", "round", "sum"))


    def test_jacobian_ring_adapter_contains_only_transport(self):
        # Cohomology values move rows and present results; arithmetic is limited to wall-clock timing.
        tree = ast.parse((ENGINE / "jacobian_ring.py").read_text())
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) or function.name in ("_timed", "_execution"):
                continue
            for node in ast.walk(function):
                self.assertNotIsInstance(node, (ast.BinOp, ast.AugAssign), f"{function.name}: {ast.dump(node)}")
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, ("divmod", "pow", "sum", "abs", "min", "max"))


    def test_membership_adapters_take_the_kernel_verdict(self):
        # A membership answer never comes from a remainder that Python inspects.
        for module, names in sorted(MEMBERSHIP.items()):
            tree = ast.parse((ENGINE / (module + ".py")).read_text())
            found = {}
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        found[f"{node.name}.{child.name}" if isinstance(node, ast.ClassDef) else child.name] = child
            for name in names:
                with self.subTest(function=f"{module}.{name}"):
                    self.assertIn(name, found)
                    for node in ast.walk(found[name]):
                        if isinstance(node, ast.Call):
                            callee = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                            self.assertNotIn(callee, REMAINDERS, ast.dump(node))
                        if isinstance(node, ast.Compare):
                            for op, right in zip(node.ops, node.comparators):
                                self.assertFalse(isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(right, ast.Constant)
                                                 and right.value in (0, ""), ast.dump(node))


class NativeMembershipTests(unittest.TestCase):
    def setUp(self):
        from engine.native_library import _kernel
        if _kernel() is None:
            self.skipTest("Build the native solver to exercise membership routes")

    @staticmethod
    def guarded():
        from contextlib import ExitStack
        from engine.field_polynomial import FieldBasis
        from engine.field_wide import WideBlockBasis
        from engine.groebner import NativeBasis
        stack = ExitStack()
        guard = AssertionError("membership read a remainder")
        for owner, name in ((NativeBasis, "_cpu_remainder"), (WideBlockBasis, "_remainder_row"),
                            (FieldBasis, "_rows")):
            stack.enter_context(patch.object(owner, name, side_effect=guard))
        return stack

    def test_requests_take_the_kernel_verdict_on_every_route(self):
        from engine.algebra import dispatch
        big = str(3**200)
        many = [f"x{j}" for j in range(40)]
        cases = (
            ("packed", ["x", "y"], ["x^2-y"], ("x^4-y^2", True), ("x^3-y", False), ("0", True)),
            ("wide exponents", ["x", "y"], ["x^40000-y"], ("x^80000-y^2", True), ("x^80000-y", False)),
            ("wide coefficients", ["x", "y"], [f"{big}*x-y"], (f"{big}*x^2-x*y", True), (f"{big}*x-y+1", False)),
            ("wide variables", many, ["x0-x39"], ("x0^2-x39^2", True), ("x0+x39", False)),
            ("unit ideal", ["x"], ["1"], ("x^5/3", True),),
        )
        with self.guarded():
            for label, variables, ideal, *queries in cases:
                for polynomial, expected in queries:
                    with self.subTest(route=label, polynomial=polynomial[-16:]):
                        request = {"operation": "membership", "compute": "cpu",
                                   "ring": {"variables": variables, "field": "QQ", "order": "grevlex"},
                                   "operands": {"ideal": ideal, "polynomial": polynomial}}
                        self.assertIs(dispatch(request)["result"]["value"], expected)

    def test_prompt_and_command_line_take_the_same_verdict(self):
        from engine.session import new_session
        session = new_session(None)
        script = ('R = ring("x", "y")\nI = ideal(x^40000 - y)\n'
                  'a = membership(x^80000 - y^2, I).value\nb = membership(x^80000 - y, I).value\n')
        with self.guarded():
            list(session.run(script))
        self.assertEqual((session.variables["a"], session.variables["b"]), (True, False))
        cli = ENGINE.parent / "atlas"
        for polynomial, expected in (("x^80000-y^2", True), ("x^80000-y", False)):
            answer = subprocess.run([cli, "algebra", "membership", "--vars", "x,y", "--gen", "x^40000-y",
                                     "--poly", polynomial, "--json"], capture_output=True, text=True,
                                    cwd=ENGINE.parent, timeout=90, check=True)
            record = json.loads(answer.stdout)
            self.assertIs(record["result"]["value"], expected)
            stage = next(s for s in record["execution"]["stages"] if s["operation"] == "membership")
            self.assertEqual(stage.get("algorithm"), "wide")

    def test_number_field_bases_take_the_kernel_verdict(self):
        try:
            import sympy as sp
        except ImportError:
            self.skipTest("The algebraic field route takes SymPy domains")
        from engine import groebner as gb
        x, y = sp.symbols("x y")
        a = sp.sqrt(2)
        field = sp.QQ.algebraic_field(a)
        with self.guarded():
            basis = gb.groebner((a*x - y,), (x, y), domain=field)
            # Degree 32768 exceeds the packed basis and takes the wide block route.
            for f, expected in ((a*x**2 - x*y, True), (x - y, False), (y**2 - 2*x**2, True),
                                (x**32768*(a*x - y), True), (x**32768 + y, False)):
                with self.subTest(f=str(f)[:24]):
                    self.assertIs(basis.contains(f), expected)


class NativePolynomialValueTests(unittest.TestCase):
    def test_caller_terms_are_canonicalized_by_the_kernel(self):
        from engine import native_polynomial as np
        from engine.native_library import affine_request

        class Opaque(Fraction):
            def __bool__(self):
                raise AssertionError("a coefficient was decided in Python")

        x, y = np.symbols("x y")
        with patch("engine.native_polynomial.affine_request", wraps=affine_request) as native:
            f = np.from_terms((x, y), {(1, 0): Opaque(0), (0, 1): Opaque(2, 4), (2, 0): 3, (0, 0): Opaque(0)})
            zero = np.from_terms((x, y), {(1, 0): Opaque(0), (0, 0): 0})
            constant = np.from_terms((x, y), {(0, 0): Opaque(-6, 4)})
        self.assertEqual({call.args[0][0] for call in native.call_args_list}, {"canonical_row"})
        self.assertEqual(f, 3*x**2 + y/2)
        self.assertEqual((zero._coords, zero._terms), ((), ()))
        self.assertFalse(zero)
        self.assertEqual(zero, 0)
        self.assertEqual(constant, Fraction(-3, 2))
        self.assertEqual(np.coerce(Opaque(9, 6)), Fraction(3, 2))
        self.assertEqual(np.coerce(Opaque(0)), 0)
        self.assertFalse(np.coerce(Opaque(0)))
        with self.assertRaises(ArithmeticError):
            np.from_terms((x,), {(-1,): 1})

    def test_equality_and_truth_agree_with_the_kernel(self):
        import random
        from engine import native_polynomial as np
        from engine.native_library import affine_request
        rng = random.Random(11)
        x, y, z = np.symbols("x y z")
        names = {x: "x", y: "y", z: "z"}
        values = [np.from_terms((x, y, z), {tuple(rng.randrange(3) for _ in range(3)):
                                            Fraction(rng.randrange(-3, 4), rng.randrange(1, 4))
                                            for _ in range(rng.randrange(4))}) for _ in range(24)]
        values += [values[3] + 0, values[5] * 1, (values[2] + x) - x, values[7] - values[7], np.coerce(2**70)]
        for f in values:
            for g in values:
                difference, = affine_request(["function", "x y z", f"({f.text(names)})-({g.text(names)})"])
                with self.subTest(f=str(f), g=str(g)):
                    self.assertIs(f == g, not difference)
                    self.assertIs(bool(f - g), bool(difference))
                    if f == g:
                        self.assertEqual(hash(f), hash(g))
        self.assertEqual(np.coerce(Fraction(4, 2)), 2)
        self.assertEqual(hash(np.coerce(Fraction(4, 2))), hash(2))
        self.assertNotEqual(x, 0)
        self.assertEqual(x - x, Fraction(0))


class NativeScalarTests(unittest.TestCase):
    def test_prompt_scalar_arithmetic_uses_the_kernel_and_preserves_types(self):
        evaluator = Evaluator({})
        from engine.native_library import affine_request
        with patch("engine.native_polynomial.affine_request", wraps=affine_request) as native:
            expressions = ["2^100", "(5/7)^-3", "3/1", "-4", "7/3 > 2"]
            results = [value for _, value in evaluator.run("\n".join(expressions))]
            self.assertEqual(results, [2**100, Fraction(343, 125), Fraction(3), -4, True])
            self.assertIs(type(results[0]), int)
            self.assertIs(type(results[2]), Fraction)
            # Constants take their canonical form from the kernel as well.
            requests = {call.args[0][0] for call in native.call_args_list}
            self.assertLessEqual(requests, {"scalar_arithmetic", "canonical_row"})
            self.assertIn("scalar_arithmetic", requests)
            self.assertIn("compare", [call.args[0][1] for call in native.call_args_list])
        with self.assertRaisesRegex(SessionError, "Division by zero"):
            list(evaluator.run("0^-1"))
