import unittest

from sympy import (
    And,
    Derivative,
    Eq,
    FiniteSet,
    Function,
    Integer,
    Interval,
    Matrix,
    Not,
    Piecewise,
    Range,
    Rational,
    Symbol,
    Wild,
    factorial,
    oo,
)

from sct_math_mcp.expressions import MAX_ITEMS, parse, render

X = Symbol("x")


class Parsing(unittest.TestCase):
    def refuses(self, source, message, declared=None):
        with self.assertRaisesRegex(ValueError, message):
            parse(source, declared)

    def test_numbers_are_exact(self):
        self.assertEqual(parse("0.1 + 0.2"), Rational(3, 10))
        self.assertEqual(parse("1e-3 * 1.5E+3"), Rational(3, 2))
        self.assertEqual(parse("2.50 / 0.5"), Integer(5))
        self.assertEqual(parse("10**20"), Integer(10) ** 20)

    def test_operators_calls_and_comparisons(self):
        cases = [
            ("(x + 1)**2 - x*x", (X + 1) ** 2 - X**2),
            ("Mod(-5, 3)", Integer(1)),
            ("rem(-5, 3)", Integer(-2)),
            ("rem(5, -3)", Integer(2)),
            ("round(5/2) + round(-5/2)", Integer(1)),
            ("degrees(pi/2) + radians(180)", 90 + parse("pi")),
            ("x == 2", Eq(X, 2)),
            ("(x > 0) & (x < 1)", And(X > 0, X < 1)),
            ("~(x > 0)", Not(X > 0)),
            (
                "Piecewise((1, x > 0), (0, True))",
                Piecewise((1, X > 0), (0, True)),
            ),
            ("abs(-2) + min(1, 2) + max(1, 2)", Integer(5)),
            ("7 // 2 + -7 // 2", Integer(-1)),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(parse(source), expected)

    def test_symbols_wildcards_and_declared_functions(self):
        self.assertIsInstance(parse("a_"), Wild)
        self.assertEqual(parse("c_").name, "c")
        self.assertEqual(parse("sin(x)").free_symbols, {X})
        y = Function("y")
        declared = {"y": y}
        self.assertEqual(parse("diff(y(x), x)", declared), Derivative(y(X), X))
        self.assertEqual(parse("y(0)", declared), y(0))
        self.refuses("y + 1", "call it as y", declared)

    def test_rejects_unsafe_or_oversized_input(self):
        wide = f"max({', '.join(['x'] * 300)})"
        for source, message in [
            ("__import__('os').system('id')", "unknown function|unsupported"),
            ("x.__class__", "unsupported syntax: Attribute"),
            ("lambda: 1", "unsupported syntax: Lambda"),
            ("f(x)", "unknown function 'f'"),
            ("open('/etc/passwd')", "unknown function|unsupported syntax"),
            ("[i for i in x]", "unsupported syntax: ListComp"),
            ("2j", "unsupported syntax"),
            ("{1: 2}", "unsupported syntax"),
            ("1/0", "division by zero"),
            ("[0**(-1)]", "undefined"),
            ("[oo - oo]", "undefined"),
            ("x / (x - x)", "division by zero"),
            ("7 // 0", "division by zero"),
            ("Mod(5, 0)", "Modulo by zero"),
            ("_x", "invalid symbol name"),
            ("factorial", "is a function"),
            ("a < b < c", "chained"),
            ("", "empty"),
            ("10**1000000", "exceed 100000"),
            ("x" * 5000, "4096 characters"),
            (wide, "256 nodes"),
            ("+" * 60 + "1", "32 levels"),
        ]:
            with self.subTest(source=source[:30]):
                self.refuses(source, message)


class Rendering(unittest.TestCase):
    def test_scalars_and_containers(self):
        self.assertEqual(render(Rational(1, 3), 5), "0.33333")
        self.assertEqual(render(Rational(1, 2)), "1/2")
        self.assertEqual(render(factorial(5000)), str(factorial(5000)))
        with self.assertRaisesRegex(ValueError, "65536 digits"):
            render(factorial(20000))
        self.assertEqual(render(2**53 - 1), 9007199254740991)
        self.assertEqual(render(2**53), "9007199254740992")
        self.assertEqual(
            render(Interval(0, 1, True, False)),
            {"left": "0", "right": "1", "left_open": True, "right_open": False},
        )
        self.assertEqual(render(Interval.open(0, oo))["right"], "oo")
        self.assertEqual(render(FiniteSet(3, 1, 2)), ["1", "2", "3"])
        self.assertEqual(render(Range(0, 10, 2)), ["0", "2", "4", "6", "8"])
        self.assertEqual(
            render(Range(0, 10**6)),
            {"start": "0", "stop": "1000000", "step": "1", "count": "1000000"},
        )
        self.assertEqual(render(Matrix([[1, Rational(1, 2)]])), [["1", "1/2"]])
        self.assertEqual(render({2: 3}), {"2": 3})
        self.assertEqual(render({Symbol("b"), Symbol("a")}), ["a", "b"])
        with self.assertRaisesRegex(ValueError, str(MAX_ITEMS)):
            render(list(range(2000)))


if __name__ == "__main__":
    unittest.main()
