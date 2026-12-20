import asyncio
import unittest
from fractions import Fraction
from unittest.mock import patch

from mcp import Client
from sympy import Poly, Symbol

from sct_math_mcp import worker
from sct_math_mcp.expressions import ordinary_symbol, parse, render
from sct_math_mcp.numeric import calculate, number_theory, statistics
from sct_math_mcp.server import mcp
from sct_math_mcp.structures import geometry, logic
from sct_math_mcp.symbolic import (
    calculus,
    format_expression,
    ode,
    polynomial,
    rewrite,
    solve,
)


def _frac(value: str) -> Fraction:
    return Fraction(str(parse(value)))


class ExactArithmetic(unittest.TestCase):
    def test_decimals_match_independent_rationals(self):
        self.assertEqual(_frac("0.1") + _frac("0.2"), Fraction(3, 10))
        self.assertEqual(parse("0.1 + 0.2"), parse("3/10"))
        self.assertEqual(
            calculate("0.1 + 0.2")["value"],
            str(Fraction("0.1") + Fraction("0.2")),
        )

    def test_each_operator_alone(self):
        self.assertEqual(calculate("7 // 2")["value"], "3")
        self.assertEqual(calculate("-7 // 2")["value"], "-4")
        self.assertEqual(calculate("Mod(-5, 3)")["value"], "1")
        self.assertEqual(calculate("Mod(5, -3)")["value"], "-1")
        self.assertEqual(calculate("rem(-5, 3)")["value"], "-2")
        self.assertEqual(calculate("rem(5, -3)")["value"], "2")
        self.assertEqual(calculate("round(5/2)")["value"], "3")
        self.assertEqual(calculate("round(-5/2)")["value"], "-2")

    def test_undefined_intermediates_are_errors(self):
        for source in (
            "1/(0**(-1))",
            "(0**(-1))**0",
            "(0**(-1)) == (0**(-1))",
            "1/(tan(pi/2))",
            "tan(pi/2)",
            "divisors(0)",
            "min()",
            "gcd([])",
            "log(0)",
            "log(8, 0)",
            "log(8, 1)",
            "1/atanh(1)",
            "log(8, sin(1)**2 + cos(1)**2)",
            "1/(sin(1)**2 + cos(1)**2 - 1)",
        ):
            with (
                self.subTest(source=source),
                self.assertRaises(ValueError),
            ):
                calculate(source)

    def test_boolean_arithmetic_stays_exact(self):
        self.assertEqual(calculate("isprime(5)")["value"], True)
        self.assertEqual(
            calculate(
                "(isprime(2)+isprime(3))/(isprime(2)+isprime(3)+isprime(5))"
            )["value"],
            "2/3",
        )

    def test_unicode_and_wildcard_symbols(self):
        self.assertEqual(ordinary_symbol("𝑥"), Symbol("x"))
        self.assertEqual(calculus("derivative", "𝑥**2", "𝑥")["result"], "2*x")
        with self.assertRaises(ValueError):
            calculus("derivative", "x**2", " x ")
        with self.assertRaises(ValueError):
            calculus("derivative", "x_**2", "x_")

    def test_precision_does_not_collapse_cancellation(self):
        value = calculate("sqrt(10**500+1)-10**250", 15)["value"]
        self.assertAlmostEqual(float(value) / 5e-251, 1.0, places=6)
        value = calculate("exp(1e-200)-1", 12)["value"]
        self.assertAlmostEqual(float(value) / 1e-200, 1.0, places=4)

    def test_mpz_like_integers_are_json_safe(self):
        class mpz:
            def __init__(self, value):
                self.value = value

            def __int__(self):
                return self.value

        mpz.__module__ = "gmpy2"
        self.assertEqual(render(mpz(3)), 3)
        self.assertEqual(render([mpz(3), mpz(3)]), [3, 3])
        self.assertEqual(render(2**53), "9007199254740992")


class StatisticsAndNumberTheory(unittest.TestCase):
    def test_decimal_text_is_exact_or_rejected(self):
        self.assertEqual(
            statistics("sum", ["0.1", "0.2"])["value"],
            str(Fraction("0.1") + Fraction("0.2")),
        )
        with self.assertRaises(ValueError):
            statistics("sum", [" 9007199254740993.1 "])
        with self.assertRaises(ValueError):
            statistics("sum", ["1_000"])
        with self.assertRaises(TypeError):
            statistics("sum", [True])

    def test_variance_is_translation_invariant(self):
        sample = [1, 2, 3, 4]
        shifted = [value + 10 for value in sample]
        self.assertEqual(
            statistics("variance", sample)["value"],
            statistics("variance", shifted)["value"],
        )

    def test_zero_divisors_are_rejected_everywhere(self):
        with self.assertRaises(ValueError):
            number_theory("divisors", 0)
        with self.assertRaises(ValueError):
            calculate("divisors(0)")


class Solving(unittest.TestCase):
    def test_exclude_zeros_of_the_whole_denominator(self):
        for operation in ("exact", "set", "integer"):
            for equation in (
                "(x-1)/(x-1) == x",
                "(x**2-1)/(x**2-1) == x**2",
                "x/x - 1 == x",
                "log(x) - log(x) == x",
            ):
                with self.subTest(operation=operation, equation=equation):
                    self.assertEqual(
                        solve(operation, [equation])["status"], "none"
                    )
            reply = solve(operation, ["(x-1)/(x-1) == x**2"])
            self.assertEqual(reply["solutions"], [{"x": "-1"}])

    def test_restrictions_on_parameters_are_not_dropped(self):
        for op in ("exact", "integer"):
            with self.subTest(op=op):
                reply = solve(op, ["x/x + x + y == 1"])
                self.assertEqual(reply["status"], "unresolved")
        reply = solve("exact", ["x/x + y == 1"])
        self.assertEqual(reply["status"], "unresolved")

    def test_conditional_pole_does_not_exclude_another_branch(self):
        expr = "Piecewise((1/x, x != 0), (0, True)) == 0"
        reply = solve("exact", [expr], domain="real")
        if reply["status"] != "unresolved":
            self.assertEqual(reply["solutions"], [{"x": "0"}])

    def test_non_equality_does_not_force_real_domain(self):
        for eqs in (["x**2+1", "x!=0"], ["x!=0", "x**2+1"]):
            self.assertEqual(
                solve("exact", eqs)["solutions"], [{"x": "-I"}, {"x": "I"}]
            )
        for op in ("exact", "set"):
            reply = solve(op, ["x**2 != -1"])
            self.assertEqual(reply["status"], "ok")
            self.assertIn("-I", str(reply["solutions"]))
            self.assertEqual(
                solve(op, ["x**2 != -1"], domain="real")["status"], "all"
            )

    def test_parametric_domains(self):
        for domain, equation in (
            ("integer", "x+y == 1/2"),
            ("real", "x**2+y**2+1"),
        ):
            with self.subTest(domain=domain):
                self.assertEqual(
                    solve("exact", [equation], domain=domain)["status"], "none"
                )
        self.assertEqual(
            solve("exact", ["x**2+y**2"], domain="real")["status"],
            "unresolved",
        )
        self.assertEqual(
            solve("exact", ["x+y == 1"], domain="integer")["status"], "ok"
        )

    def test_constant_identity_uses_mathematical_equality(self):
        zero = "sin(1)**2 + cos(1)**2 - 1"
        self.assertEqual(solve("exact", [zero])["status"], "all")
        self.assertEqual(solve("exact", [zero + " + 1"])["status"], "none")
        self.assertEqual(
            solve("exact", [zero, "x-2"])["solutions"], [{"x": "2"}]
        )

    def test_numeric_rejects_false_convergence(self):
        for equations, guesses in (
            (["exp(-x)"], ["10**10"]),
            (["exp(-x**2)"], ["10**30"]),
            (["(3*x-1)/(3*x-1) == 3*x"], ["1"]),
            (["(x**2-2)/(x**2-2) == x**2-1"], ["1"]),
            (["x-1", "x-1-1e-90"], ["1"]),
            (["x-1", "1e-15*(x-2)"], ["1"]),
            (["1e-15*(x-2)", "x-1"], ["1"]),
            (["x-1", "1e-100*(x-2)"], ["1"]),
            (["x-1", "exp(-y)"], ["1", "10**10"]),
            (["x/x - 1 == x"], ["1"]),
        ):
            with self.subTest(equations=equations):
                reply = solve(
                    "numeric", equations, guesses=guesses, domain="real"
                )
                self.assertEqual(reply["status"], "unresolved")
        for expr in ("x**2-2", "1e-30*(x**2-2)"):
            row = solve("numeric", [expr], guesses=["1"])["solutions"][0]
            self.assertAlmostEqual(float(row["x"]) ** 2, 2, places=13)

    def test_verified_numerical_domains(self):
        for expr, domain, guess, expected in (
            ("x**2+1", "complex", "I", "ok"),
            ("x**2+2", "complex", "I", "ok"),
            ("x**2+1", "real", "I", "unresolved"),
            ("x**2-2", "integer", "1", "unresolved"),
            ("(x-2)/(x-2)==x**2-1", "real", "1", "ok"),
            ("x/x-1==x", "integer", "1", "unresolved"),
        ):
            with self.subTest(expr=expr, domain=domain):
                result = solve(
                    "numeric", [expr], guesses=[guess], domain=domain
                )
                self.assertEqual(result["status"], expected)

    def test_numerical_system_needs_a_common_root(self):
        reply = solve("numeric", ["x**2-2", "y-x"], guesses=["1", "1"])
        row = reply["solutions"][0]
        self.assertAlmostEqual(float(row["x"]) ** 2, 2, places=13)
        self.assertEqual(row["x"], row["y"])
        with self.assertRaises(ValueError):
            solve("numeric", ["x + y"], guesses=["1"])

    def test_partial_solution_families_are_not_reported_as_complete(self):
        for op, equations in (
            ("integer", ["x/x+y==1"]),
            ("exact", ["sin(x)", "y-1"]),
            ("exact", ["1/(exp(x)-x)==1/(exp(x)-x)"]),
        ):
            with self.subTest(equations=equations):
                self.assertEqual(solve(op, equations)["status"], "unresolved")

    def test_undecidable_system_does_not_claim_no_solutions(self):
        self.assertEqual(
            solve("exact", ["sin(x)-x", "y-x"])["status"], "unresolved"
        )
        self.assertEqual(
            solve("exact", ["x==0", "y==1", "x/x==1"])["status"], "none"
        )
        self.assertEqual(
            solve("exact", ["x/x==1", "y/y==1"])["status"], "unresolved"
        )
        self.assertEqual(solve("exact", ["x-x==1"])["status"], "none")
        self.assertEqual(
            solve("exact", ["x - y"], variables=["x"])["status"], "unresolved"
        )
        self.assertEqual(solve("exact", ["exp(x)-x"])["status"], "unresolved")
        with self.assertRaises(ValueError):
            solve("exact", ["x+y"], ["x", "𝑥"])

    def test_singularities_are_not_solutions(self):
        none = solve("exact", ["x/x - 1 == x"])
        self.assertEqual(none["status"], "none")
        identity = solve("exact", ["x/x == 1"])
        self.assertNotEqual(identity["status"], "all")
        self.assertIn("0", str(identity["solutions"]))
        self.assertEqual(solve("set", ["x/x - 1 == x"])["status"], "none")

    def test_zero_equation_is_an_identity(self):
        reply = solve("exact", ["x-x"], ["x"])
        self.assertEqual(reply["status"], "all")

    def test_unknown_membership_is_not_none(self):
        reply = solve("exact", ["x + y - 1"], domain="real")
        self.assertEqual(reply["status"], "ok")
        self.assertEqual(parse(reply["solutions"][0]["x"]), parse("1 - y"))

    def test_integer_inequality_has_no_gap_solution(self):
        reply = solve("exact", ["x > 0", "x < 1"], domain="integer")
        self.assertEqual(reply["status"], "none")

    def test_numeric_roots_are_verified(self):
        missing = solve("numeric", ["1/x"], guesses=["10**10"], domain="real")
        self.assertEqual(missing["status"], "unresolved")
        missing = solve("numeric", ["exp(-x)"], guesses=["100"], domain="real")
        self.assertEqual(missing["status"], "unresolved")

    def test_numeric_integer_domain_rounds_and_checks(self):
        reply = solve("numeric", ["x - 1"], guesses=["0"], domain="integer")
        self.assertEqual(reply["status"], "ok")
        self.assertEqual(reply["solutions"], [{"x": "1"}])

    def test_univariate_exact_keeps_solution_families(self):
        reply = solve("exact", ["sin(x)"], domain="real")
        self.assertEqual(reply["status"], "ok")
        self.assertIn("pi", reply["solutions"][0]["x"])
        reply = solve("exact", ["exp(x) == 1"])
        self.assertIn("I", reply["solutions"][0]["x"])

    def test_polynomial_roots_are_complete(self):
        reply = polynomial("roots", "(x - 1)*(x**5 - x + 1)")
        self.assertEqual(sum(reply["result"].values()), 6)
        self.assertTrue(reply["complete"])
        x = Symbol("x")
        poly = Poly((x - 1) * (x**5 - x + 1), x)
        for root, multiplicity in reply["result"].items():
            self.assertGreater(multiplicity, 0)
            value = parse(root)
            residual = poly.as_expr().subs(x, value).evalf(20)
            self.assertLess(abs(complex(residual)), 1e-12)
        with self.assertRaises(ValueError):
            polynomial("roots", "0")
        with self.assertRaises(ValueError):
            polynomial("coefficient", "sin(x)", power=1)
        with self.assertRaises(ValueError):
            polynomial("groebner")

    def test_ode_rejects_false_solutions(self):
        with self.assertRaises(ValueError):
            ode("check", "diff(y(x), x) == 1", solution="x == 0")
        mixed = ode("check", "diff(y(x), x) == 1", solution="y(x)**2 == x**2")
        self.assertFalse(mixed["correct"])
        good = ode("check", "diff(y(x), x) == 1", solution="y(x) == x")
        self.assertTrue(good["correct"])

    def test_ode_normalizes_identifiers(self):
        reply = ode(
            "check",
            "diff(𝑦(𝑥), 𝑥) == 1",
            function="𝑦",
            variable="𝑥",
            solution="y(x) == x",
        )
        self.assertTrue(reply["correct"])
        with self.assertRaises(ValueError):
            ode("solve", "diff(y(x), x) == 1", function="𝑥")
        for name in ("x_", "sin", "pi", " x "):
            with self.subTest(name=name), self.assertRaises(ValueError):
                ode("solve", "diff(y(x), x) == 1", variable=name)


class StructuresAndFormat(unittest.TestCase):
    def test_parallelism_is_tristate(self):
        line = "Line(Point(0,0), Point(1,0))"
        for slope, expected in (("a", None), ("1", False), ("0", True)):
            other = f"Line(Point(0,1), Point(1,1+{slope}))"
            with self.subTest(slope=slope):
                self.assertIs(
                    geometry("is_parallel", line, other)["result"], expected
                )

    def test_every_printer_uses_strict_precision(self):
        expr = "exp(1e-200)-1"
        for output in ("text", "latex", "mathml", "python", "structure"):
            with self.subTest(output=output):
                value = format_expression(expr, output, 12)["result"]
                self.assertIn("-200", value)
        for output in ("latex", "python", "structure", "mathml"):
            with self.subTest(output=output):
                value = format_expression("[[pi], 1/3]", output, 4)["result"]
                self.assertIn("3.14", value)
                self.assertIn("0.333", value)

    def test_cancelled_poles_survive_substitution(self):
        for expr in ("x/x", "log(x)-log(x)", "x**2/x", "x**-1*x"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                rewrite("substitute", expr, substitutions={"x": "0"})
        self.assertEqual(
            rewrite("substitute", "x/x", substitutions={"x": "2"})["result"],
            "1",
        )

    def test_discrete_bounds_check_poles(self):
        for op in ("sum", "product"):
            with self.subTest(op=op), self.assertRaises(ValueError):
                calculus(op, "x/x", lower="0", upper="1")
            with self.subTest(op=op), self.assertRaises(ValueError):
                calculus(op, "(x-2)/(x-2)", lower="1", upper="4")
            self.assertEqual(
                calculus(op, "x/x", lower="1", upper="2")["result"],
                "2" if op == "sum" else "1",
            )
            for lo, hi in (("1", "-1"), ("a", "b")):
                with self.subTest(lo=lo, hi=hi), self.assertRaises(ValueError):
                    calculus(op, "x/x", lower=lo, upper=hi)
            with self.subTest(op=op):
                deferred = calculus(
                    op, "x/x", lower="1", upper="2", evaluate=False
                )
                self.assertIn(op.title(), deferred["result"])

    def test_polynomial_rejects_removable_singularities(self):
        for op in ("roots", "degree", "coefficients", "coefficient", "horner"):
            with self.subTest(op=op), self.assertRaises(ValueError):
                polynomial(op, "x**2/x")
        self.assertEqual(polynomial("roots", "x**2/2")["result"], {"0": 2})

    def test_geometry_measures_are_nonnegative(self):
        self.assertEqual(
            geometry("perimeter", "Circle(Point(0, 0), -2)")["result"],
            "4*pi",
        )

    def test_symbolic_parallel_distance_is_unknown(self):
        reply = geometry(
            "distance",
            "Line(Point(0, 0), Point(1, 0))",
            "Line(Point(0, 1), Point(1, a + 1))",
        )
        self.assertIsNone(reply["result"])

    def test_tautology_has_no_invented_variable(self):
        reply = logic("satisfiable", "p | ~p")
        self.assertEqual(reply, {"satisfiable": True, "model": {}})
        reply = logic("satisfiable", "True")
        self.assertEqual(reply, {"satisfiable": True, "model": {}})

    def test_format_is_recursive_and_uses_digits(self):
        self.assertEqual(
            format_expression("[1/3, pi]", "text", 4)["result"],
            "[0.3333, 3.142]",
        )
        self.assertEqual(
            format_expression("[True, 1]", "text")["result"],
            "[true, 1]",
        )
        self.assertEqual(
            format_expression("[[1, 2], [3, 4]]", "text")["result"],
            "[[1, 2], [3, 4]]",
        )

    def test_rewrite_requires_targets(self):
        with self.assertRaises(ValueError):
            rewrite("rewrite", "sin(x)")

    def test_substitute_undefined_is_an_error(self):
        with self.assertRaises(ValueError):
            rewrite("substitute", "1/x", substitutions={"x": "0"})

    def test_divergent_integral_is_an_error(self):
        with self.assertRaises(ValueError):
            calculus("integral", "1/x", lower="-1", upper="1")


class SchemaAndWorker(unittest.IsolatedAsyncioTestCase):
    async def test_statistics_schema_rejects_bools_and_padded_decimals(self):
        async with Client(mcp) as client:
            for numbers in ([True], [" 1.5 "], ["1_000"]):
                with self.subTest(numbers=numbers):
                    reply = await client.call_tool(
                        "statistics",
                        {"operation": "sum", "numbers": numbers},
                    )
                    self.assertTrue(reply.is_error)

    async def test_queued_call_gets_a_full_deadline(self):
        await worker.call("calculate", {"expression": "1"})
        with patch.object(worker, "DEADLINE", 0.5):
            async with worker._lock():
                queued = asyncio.create_task(
                    worker.call("calculate", {"expression": "2 + 2"})
                )
                done, _ = await asyncio.wait({queued}, timeout=0.6)
                self.assertFalse(done)
            self.assertEqual(await queued, {"value": "4"})

    async def test_mcp_distinguishes_errors_from_unsolved_equations(self):
        async with Client(mcp) as client:
            for tool, args in (
                ("calculate", {"expression": "log(8,0)"}),
                ("polynomial", {"operation": "roots", "expression": "x**2/x"}),
                (
                    "rewrite",
                    {
                        "operation": "substitute",
                        "expression": "x/x",
                        "substitutions": {"x": "0"},
                    },
                ),
            ):
                with self.subTest(tool=tool):
                    self.assertTrue(
                        (await client.call_tool(tool, args)).is_error
                    )
            result = await client.call_tool(
                "solve",
                {
                    "operation": "numeric",
                    "equations": ["exp(-x)"],
                    "guesses": ["10**10"],
                },
            )
            self.assertEqual(
                result.structured_content,
                {"status": "unresolved", "solutions": []},
            )

    def test_main_entry_exports_server_main(self):
        from sct_math_mcp.__main__ import main
        from sct_math_mcp.server import main as server_main

        self.assertIs(main, server_main)


try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
except ImportError:
    pass
else:

    class Invariants(unittest.TestCase):
        @settings(max_examples=500, deadline=None)
        @given(
            st.fractions(min_value=-100, max_value=100),
            st.fractions(min_value=-100, max_value=100).filter(
                lambda n: n != 0
            ),
        )
        def test_field_invariants(self, left, right):
            a, b = str(left), str(right)
            self.assertEqual(_frac(f"({a}) + ({b})"), left + right)
            self.assertEqual(_frac(f"({a}) / ({b})"), left / right)
            self.assertEqual(parse(f"({a}) + ({b}) - ({b})"), parse(a))
            self.assertEqual(parse(f"(({a}) / ({b})) * ({b})"), parse(a))

        @settings(max_examples=500, deadline=None)
        @given(st.integers(-1000, 1000), st.integers(-1000, 1000).filter(bool))
        def test_divmod_reassembles(self, left, right):
            a, b = str(left), str(right)
            self.assertEqual(_frac(f"({a}) // ({b})"), left // right)
            self.assertEqual(_frac(f"({a}) % ({b})"), left % right)
            self.assertEqual(
                parse(f"(({a}) // ({b})) * ({b}) + Mod({a}, {b})"),
                parse(a),
            )


if __name__ == "__main__":
    unittest.main()
