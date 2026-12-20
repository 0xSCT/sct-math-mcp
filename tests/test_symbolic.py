import unittest

from mcp import Client

from sct_math_mcp import worker
from sct_math_mcp.expressions import parse
from sct_math_mcp.server import mcp


def tearDownModule():
    worker.close()


async def ask(client, name, **arguments):
    reply = await client.call_tool(name, arguments)
    assert not reply.is_error, reply.content
    return reply.structured_content


async def same(client, name, expected, **arguments):
    reply = await ask(client, name, **arguments)
    assert parse(reply["result"]) == parse(expected), reply


class Algebra(unittest.IsolatedAsyncioTestCase):
    async def test_rules(self):
        cases = [
            ("expand", "(x + 1)**3", "x**3 + 3*x**2 + 3*x + 1"),
            ("factor", "x**2 - 1", "(x - 1)*(x + 1)"),
            ("simplify", "sin(x)**2 + cos(x)**2", "1"),
            ("cancel", "(x**2 - 1)/(x - 1)", "x + 1"),
            ("together", "1/x + 1/y", "(x + y)/(x*y)"),
            ("apart", "1/(x**2 - 1)", "1/(2*(x - 1)) - 1/(2*(x + 1))"),
            ("collect", "x**2 + x*y + x", "x**2 + x*(y + 1)"),
            ("trigsimp", "sin(x)**2 + cos(x)**2 + 1", "2"),
            ("expand_trig", "sin(x + y)", "sin(x)*cos(y) + sin(y)*cos(x)"),
            ("powsimp", "x**a * x**b", "x**(a + b)"),
            ("rewrite", "sin(x)", "-I*(exp(I*x) - exp(-I*x))/2"),
        ]
        async with Client(mcp) as client:
            for operation, expression, expected in cases:
                arguments = {"expression": expression}
                if operation == "rewrite":
                    arguments["targets"] = ["exp"]
                with self.subTest(operation=operation):
                    await same(
                        client,
                        "rewrite",
                        expected,
                        operation=operation,
                        **arguments,
                    )

    async def test_substitution_and_wildcards(self):
        async with Client(mcp) as client:
            await same(
                client,
                "rewrite",
                "10",
                operation="substitute",
                expression="x**2 + 1",
                substitutions={"x": "3"},
            )
            await same(
                client,
                "rewrite",
                "x + y",
                operation="substitute",
                expression="x + y",
                substitutions={"x": "y", "y": "x"},
            )
            self.assertEqual(
                await ask(
                    client,
                    "rewrite",
                    operation="match",
                    expression="x**2 + 2*x + 1",
                    pattern="a_*x + b_",
                ),
                {"matches": {"a_": "2", "b_": "x**2 + 1"}},
            )
            self.assertEqual(
                await ask(
                    client,
                    "rewrite",
                    operation="match",
                    expression="sin(x)",
                    pattern="cos(a_)",
                ),
                {"matches": None},
            )
            await same(
                client,
                "rewrite",
                "3*x + 2",
                operation="replace",
                expression="2*x + 3",
                pattern="a_*x + b_",
                replacement="b_*x + a_",
            )
            reply = await client.call_tool(
                "rewrite",
                {
                    "operation": "rewrite",
                    "expression": "sin(x)",
                    "targets": ["nope"],
                },
            )
            self.assertTrue(reply.is_error)
            reply = await client.call_tool(
                "rewrite",
                {"operation": "substitute", "expression": "x + 1"},
            )
            self.assertTrue(reply.is_error)
            self.assertNotIn("NoneType", reply.content[0].text)

    async def test_inspect(self):
        async with Client(mcp) as client:
            report = await ask(
                client, "inspect_expression", expression="x**2 - 2*x + 1"
            )
            self.assertEqual(report["type"], "Add")
            self.assertEqual(report["symbols"], ["x"])
            self.assertEqual(report["atoms"], ["-2", "1", "2", "x"])
            self.assertEqual(report["assumptions"], {})
            self.assertEqual(
                parse(report["parts"]["numerator"]), parse("x**2 - 2*x + 1")
            )
            self.assertEqual(report["parts"]["denominator"], "1")
            self.assertGreater(report["operation_count"], 0)
            four = await ask(client, "inspect_expression", expression="4")
            self.assertEqual(four["type"], "Integer")
            self.assertEqual(
                four["assumptions"],
                {
                    "is_real": True,
                    "is_integer": True,
                    "is_rational": True,
                    "is_positive": True,
                    "is_negative": False,
                    "is_zero": False,
                    "is_even": True,
                    "is_odd": False,
                    "is_prime": False,
                },
            )


class Equations(unittest.IsolatedAsyncioTestCase):
    async def test_solve(self):
        open_interval = {
            "left": "0",
            "right": "oo",
            "left_open": True,
            "right_open": True,
        }
        cases = [
            (
                {"operation": "exact", "equations": ["x**2 - 4"]},
                {"status": "ok", "solutions": [{"x": "-2"}, {"x": "2"}]},
            ),
            (
                {
                    "operation": "exact",
                    "equations": ["x + y - 3", "x - y - 1"],
                },
                {"status": "ok", "solutions": [{"x": "2", "y": "1"}]},
            ),
            (
                {"operation": "exact", "equations": ["x**2 + 1 == 0"]},
                {"status": "ok", "solutions": [{"x": "-I"}, {"x": "I"}]},
            ),
            (
                {
                    "operation": "set",
                    "equations": ["x**2 - 4"],
                    "domain": "real",
                },
                {"status": "ok", "solutions": [{"x": "-2"}, {"x": "2"}]},
            ),
            (
                {
                    "operation": "set",
                    "equations": ["x**2 + 1"],
                    "domain": "real",
                },
                {"status": "none", "solutions": []},
            ),
            (
                {"operation": "set", "equations": ["x > 0"], "domain": "real"},
                {"status": "ok", "solutions": [{"x": open_interval}]},
            ),
            (
                {"operation": "set", "equations": ["exp(x) - x"]},
                {
                    "status": "unresolved",
                    "solutions": [],
                    "condition": "Eq(-x + exp(x), 0)",
                },
            ),
            (
                {
                    "operation": "numeric",
                    "equations": ["cos(x) - x"],
                    "guesses": ["1"],
                },
                {"status": "ok", "solutions": [{"x": "0.739085133215161"}]},
            ),
            (
                {
                    "operation": "numeric",
                    "equations": ["x + y - 3", "x - y - 1"],
                    "guesses": ["0", "0"],
                },
                {
                    "status": "ok",
                    "solutions": [
                        {"x": "2.00000000000000", "y": "1.00000000000000"}
                    ],
                },
            ),
            (
                {"operation": "integer", "equations": ["2*x + 3*y - 5"]},
                {
                    "status": "ok",
                    "solutions": [{"x": "3*t_0 - 5", "y": "5 - 2*t_0"}],
                },
            ),
            (
                {"operation": "integer", "equations": ["x**2 - 4"]},
                {"status": "ok", "solutions": [{"x": "-2"}, {"x": "2"}]},
            ),
            (
                {"operation": "exact", "equations": ["x == x"]},
                {"status": "all", "solutions": []},
            ),
            (
                {"operation": "exact", "equations": ["x > 1", "x < 0"]},
                {"status": "none", "solutions": []},
            ),
            (
                {
                    "operation": "exact",
                    "equations": ["x**2 + 1"],
                    "domain": "real",
                },
                {"status": "none", "solutions": []},
            ),
            (
                {
                    "operation": "exact",
                    "equations": ["x**2 - 2"],
                    "domain": "integer",
                },
                {"status": "none", "solutions": []},
            ),
        ]
        async with Client(mcp) as client:
            for arguments, expected in cases:
                with self.subTest(operation=arguments["operation"]):
                    self.assertEqual(
                        await ask(client, "solve", **arguments), expected
                    )
            reply = await ask(
                client, "solve", operation="exact", equations=["x**2 > 4"]
            )
            self.assertEqual(
                parse(reply["solutions"][0]["x"]),
                parse("((-oo < x) & (x < -2)) | ((2 < x) & (x < oo))"),
            )
            for arguments in (
                {
                    "operation": "numeric",
                    "equations": ["x**2 - 1"],
                    "guesses": [],
                },
                {
                    "operation": "set",
                    "equations": ["x + y"],
                    "variables": ["x", "y"],
                },
                {"operation": "integer", "equations": ["x", "y"]},
            ):
                with self.subTest(arguments=arguments):
                    reply = await client.call_tool("solve", arguments)
                    self.assertTrue(reply.is_error)

    async def test_ode(self):
        equation = "diff(y(x), x) + y(x) - x"
        answer = "C1*exp(-x) + x - 1"
        async with Client(mcp) as client:
            hints = await ask(
                client, "ode", operation="classify", equation=equation
            )
            self.assertIn("1st_exact", hints["hints"])
            solved = await ask(
                client, "ode", operation="solve", equation=equation
            )
            self.assertEqual(solved["status"], "ok")
            self.assertEqual(parse(solved["solutions"][0]), parse(answer))
            solved = await ask(
                client,
                "ode",
                operation="solve",
                equation="diff(y(x), x) - y(x)",
                initial={"y(0)": "1"},
            )
            self.assertEqual(parse(solved["solutions"][0]), parse("exp(x)"))
            self.assertEqual(
                await ask(
                    client,
                    "ode",
                    operation="check",
                    equation=equation,
                    solution=answer,
                ),
                {"correct": True, "residual": "0"},
            )
            checked = await ask(
                client,
                "ode",
                operation="check",
                equation=equation,
                solution="x",
            )
            self.assertFalse(checked["correct"])

            for source, solution, correct in (
                ("diff(y(x), x) == 1", "2*y(x) == x", False),
                ("diff(y(x), x) == 1", "2*y(x) == 2*x", True),
                ("diff(y(x), x) == 2*x", "x**2 == y(x)", True),
            ):
                with self.subTest(solution=solution):
                    reply = await ask(
                        client,
                        "ode",
                        operation="check",
                        equation=source,
                        solution=solution,
                    )
                    self.assertEqual(reply["correct"], correct)


class Analysis(unittest.IsolatedAsyncioTestCase):
    async def test_calculus(self):
        cases = [
            (
                {"operation": "derivative", "expression": "sin(x)**2"},
                "2*sin(x)*cos(x)",
            ),
            (
                {"operation": "derivative", "expression": "x**4", "order": 2},
                "12*x**2",
            ),
            ({"operation": "integral", "expression": "1/x"}, "log(x)"),
            (
                {
                    "operation": "integral",
                    "expression": "x**2",
                    "lower": "0",
                    "upper": "2",
                },
                "8/3",
            ),
            (
                {"operation": "limit", "expression": "sin(x)/x", "point": "0"},
                "1",
            ),
            (
                {
                    "operation": "limit",
                    "expression": "1/x",
                    "point": "0",
                    "direction": "-",
                },
                "-oo",
            ),
            (
                {"operation": "series", "expression": "exp(x)", "order": 3},
                "1 + x + x**2/2 + O(x**3)",
            ),
            (
                {
                    "operation": "sum",
                    "expression": "1/n**2",
                    "variable": "n",
                    "lower": "1",
                    "upper": "oo",
                },
                "pi**2/6",
            ),
            (
                {
                    "operation": "product",
                    "expression": "k",
                    "variable": "k",
                    "lower": "1",
                    "upper": "5",
                },
                "120",
            ),
            (
                {
                    "operation": "derivative",
                    "expression": "sin(x)",
                    "evaluate": False,
                },
                "Derivative(sin(x), x)",
            ),
            (
                {
                    "operation": "integral",
                    "expression": "x",
                    "lower": "0",
                    "upper": "1",
                    "evaluate": False,
                },
                "Integral(x, (x, 0, 1))",
            ),
        ]
        async with Client(mcp) as client:
            for arguments, expected in cases:
                with self.subTest(arguments=arguments):
                    reply = await ask(client, "calculus", **arguments)
                    self.assertEqual(reply, {"result": expected})
            integral = await ask(
                client,
                "calculus",
                operation="integral",
                expression="exp(-x**2)",
            )
            await same(
                client,
                "calculus",
                "exp(-x**2)",
                operation="derivative",
                expression=integral["result"],
            )
            reply = await client.call_tool(
                "calculus",
                {"operation": "sum", "expression": "k", "variable": "k"},
            )
            self.assertTrue(reply.is_error)

    async def test_polynomial(self):
        cases = [
            ({"operation": "degree", "expression": "x**3 + x"}, 3),
            (
                {"operation": "coefficients", "expression": "x**3 + x"},
                ["1", "0", "1", "0"],
            ),
            (
                {
                    "operation": "coefficient",
                    "expression": "x**3 + 3*x**2 + 3*x + 1",
                    "power": 2,
                },
                "3",
            ),
            (
                {
                    "operation": "coefficient",
                    "expression": "(x + 1)**3",
                    "power": 2,
                },
                "3",
            ),
            ({"operation": "degree", "expression": "0"}, "-oo"),
            (
                {"operation": "roots", "expression": "x**2 - 1"},
                {"-1": 1, "1": 1},
            ),
            (
                {"operation": "gcd", "expressions": ["x**2 - 1", "x**2 + x"]},
                "x + 1",
            ),
            (
                {"operation": "lcm", "expressions": ["x**2 - 1", "x**2 + x"]},
                "x**3 - x",
            ),
            (
                {
                    "operation": "horner",
                    "expression": "x**3 + 2*x**2 + 3*x + 4",
                },
                "x*(x*(x + 2) + 3) + 4",
            ),
            (
                {
                    "operation": "groebner",
                    "expressions": ["x**2 - 1", "x**3 - 1"],
                },
                ["x - 1"],
            ),
        ]
        async with Client(mcp) as client:
            for arguments, expected in cases:
                with self.subTest(arguments=arguments):
                    reply = await ask(client, "polynomial", **arguments)
                    if arguments["operation"] == "roots":
                        self.assertEqual(reply["result"], expected)
                        self.assertTrue(reply["complete"])
                    else:
                        self.assertEqual(reply, {"result": expected})
            reply = await ask(
                client,
                "polynomial",
                operation="roots",
                expression="x**5 - x - 1",
            )
            self.assertEqual(len(reply["result"]), 5)
            self.assertTrue(reply["complete"])
            self.assertTrue(
                any(
                    abs(parse(root).evalf() - parse("1.1673")) < parse("0.0001")
                    for root in reply["result"]
                )
            )
            reply = await client.call_tool(
                "polynomial", {"operation": "gcd", "expressions": ["x"]}
            )
            self.assertTrue(reply.is_error)

    async def test_format_expression(self):
        async with Client(mcp) as client:
            await same(
                client,
                "format_expression",
                "x**2 + 1/2",
                expression="x**2 + 1/2",
            )
            self.assertEqual(
                await ask(
                    client,
                    "format_expression",
                    expression="x**2 + 1/2",
                    output="latex",
                ),
                {"result": "x^{2} + \\frac{1}{2}"},
            )
            self.assertEqual(
                await ask(
                    client,
                    "format_expression",
                    expression="x**2 + 1/2",
                    output="structure",
                ),
                {"result": "Add(Pow(Symbol('x'), Integer(2)), Rational(1, 2))"},
            )
            for output in ("mathml", "python"):
                with self.subTest(output=output):
                    reply = await ask(
                        client,
                        "format_expression",
                        expression="x**2 + 1/2",
                        output=output,
                    )
                    self.assertIn("x", reply["result"])
            self.assertEqual(
                await ask(
                    client,
                    "format_expression",
                    expression="pi",
                    output="text",
                    digits=5,
                ),
                {"result": "3.1416"},
            )
            self.assertEqual(
                await ask(
                    client,
                    "format_expression",
                    expression="[1/2]",
                    output="text",
                ),
                {"result": "[1/2]"},
            )

    async def test_reply_limit(self):
        async with Client(mcp) as client:
            reply = await client.call_tool(
                "rewrite", {"operation": "expand", "expression": "(x + 1)**900"}
            )
            self.assertTrue(reply.is_error)
            self.assertIn("64 KiB", reply.content[0].text)


if __name__ == "__main__":
    unittest.main()
