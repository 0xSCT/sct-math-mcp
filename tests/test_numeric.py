import asyncio
import unittest

from mcp import Client

from sct_math_mcp import worker
from sct_math_mcp.expressions import parse
from sct_math_mcp.server import mcp

TOOLS = {
    "calculate",
    "statistics",
    "number_theory",
    "rewrite",
    "inspect_expression",
    "solve",
    "ode",
    "calculus",
    "polynomial",
    "matrix",
    "sets",
    "logic",
    "geometry",
    "format_expression",
}


async def ask(client, name, **arguments):
    reply = await client.call_tool(name, arguments)
    assert not reply.is_error, reply.content
    return reply.structured_content


class Catalog(unittest.IsolatedAsyncioTestCase):
    async def test_discovery(self):
        async with Client(mcp) as client:
            tools = (await client.list_tools()).tools
        self.assertEqual({tool.name for tool in tools}, TOOLS)
        self.assertTrue(all(tool.annotations.read_only_hint for tool in tools))
        self.assertTrue(
            all(tool.annotations.open_world_hint is False for tool in tools)
        )


class Numbers(unittest.IsolatedAsyncioTestCase):
    async def test_calculate(self):
        cases = [
            ("0.1 + 0.2", "3/10"),
            ("sqrt(8)", "2*sqrt(2)"),
            ("sin(pi/4)", "sqrt(2)/2"),
            ("asin(1/2)", "pi/6"),
            ("cos(pi)", "-1"),
            ("tanh(0) + sinh(0)", "0"),
            ("log(8, 2)", "3"),
            ("exp(I*pi)", "-1"),
            ("factorial(5) + binomial(5, 2)", "130"),
            ("fibonacci(10) + lucas(3) + catalan(4)", "73"),
            ("gamma(1/2)", "sqrt(pi)"),
            ("zeta(2)", "pi**2/6"),
            ("erf(oo)", "1"),
            ("cbrt(27) + root(16, 4)", "5"),
            ("re(3 + 4*I) + im(3 + 4*I)", "7"),
            ("gcd(12, 18, 8) + lcm(4, 6, 10)", "62"),
            ("7 // 2", "3"),
            ("-7 // 2", "-4"),
            ("Mod(-5, 3) + Mod(5, -3)", "0"),
            ("rem(-5, 3) + rem(5, 3)", "0"),
            ("round(2.5) + round(-2.5)", "1"),
            ("floor(-7/2) + ceiling(-7/2)", "-7"),
            ("degrees(pi/2) + radians(180)", "90 + pi"),
            ("10**20", "100000000000000000000"),
            ("prevprime(3)/prevprime(4)", "2/3"),
            ("gcd([6, 9]) + lcm([6, 9])", "21"),
            ("Abs(-2) + Min(3, 5)", "5"),
            ("besselj(0, 0) + polylog(2, 0)", "1"),
        ]
        async with Client(mcp) as client:
            for expression, expected in cases:
                with self.subTest(expression=expression):
                    reply = await ask(
                        client, "calculate", expression=expression
                    )
                    self.assertEqual(parse(reply["value"]), parse(expected))
            self.assertEqual(
                await ask(
                    client, "calculate", expression="1/3 + 1/6", digits=4
                ),
                {"value": "0.5000"},
            )
            self.assertEqual(
                await ask(client, "calculate", expression="factorint(360)"),
                {"value": {"2": 3, "3": 2, "5": 1}},
            )

            for expression in ("10**1001", "10**1001 + 1", "1 + 1e-1001"):
                with self.subTest(expression=expression):
                    reply = await ask(
                        client, "calculate", expression=expression
                    )
                    self.assertEqual(reply["value"], str(parse(expression)))

    async def test_calculate_reports_domain_errors(self):
        async with Client(mcp) as client:
            for expression in (
                "1/0",
                "sqrt(-4)/0",
                "unknown(1)",
                "factorial(-1)",
                "[0**(-1)]",
                "[oo - oo]",
            ):
                with self.subTest(expression=expression):
                    reply = await client.call_tool(
                        "calculate", {"expression": expression}
                    )
                    self.assertTrue(reply.is_error, expression)
                    self.assertNotIn("Traceback", reply.content[0].text)
            reply = await client.call_tool(
                "calculate", {"expression": "x" * 5000}
            )
            self.assertTrue(reply.is_error)
            self.assertNotIn("Traceback", reply.content[0].text)

    async def test_statistics(self):
        sample = [0.1, 0.2, 0.7, 0.4, 0.4]
        expected = {
            "sum": "9/5",
            "min": "1/10",
            "max": "7/10",
            "mean": "9/25",
            "median": "2/5",
        }
        async with Client(mcp) as client:
            for operation, value in expected.items():
                with self.subTest(operation=operation):
                    reply = await ask(
                        client,
                        "statistics",
                        operation=operation,
                        numbers=sample,
                    )
                    self.assertEqual(reply, {"value": value})
            self.assertEqual(
                await ask(
                    client,
                    "statistics",
                    operation="mean",
                    numbers=sample,
                    digits=3,
                ),
                {"value": "0.360"},
            )
            self.assertEqual(
                await ask(
                    client,
                    "statistics",
                    operation="median",
                    numbers=[1, 3, 2, 4],
                ),
                {"value": "5/2"},
            )
            self.assertEqual(
                await ask(
                    client,
                    "statistics",
                    operation="mode",
                    numbers=[1, 2, 2, 3, 3],
                ),
                {"modes": ["2", "3"], "count": 2},
            )
            self.assertEqual(
                await ask(
                    client, "statistics", operation="count", numbers=sample
                ),
                {"value": 5},
            )
            self.assertEqual(
                await ask(
                    client,
                    "statistics",
                    operation="sum",
                    numbers=["0.1", "0.2"],
                ),
                {"value": "3/10"},
            )
            reply = await client.call_tool(
                "statistics", {"operation": "sum", "numbers": ["1/2"]}
            )
            self.assertTrue(reply.is_error)
            for operation, sample, value in (
                ("variance", False, "5/4"),
                ("stdev", False, "sqrt(5)/2"),
                ("variance", True, "5/3"),
                ("stdev", True, "sqrt(15)/3"),
            ):
                with self.subTest(operation=operation, sample=sample):
                    reply = await ask(
                        client,
                        "statistics",
                        operation=operation,
                        numbers=[1, 2, 3, 4],
                        sample=sample,
                    )
                    self.assertEqual(reply, {"value": value})
            self.assertEqual(
                await ask(
                    client, "statistics", operation="variance", numbers=[3]
                ),
                {"value": "0"},
            )
            reply = await client.call_tool(
                "statistics",
                {"operation": "variance", "numbers": [3], "sample": True},
            )
            self.assertTrue(reply.is_error)
            for bad in (
                {"operation": "mean", "numbers": []},
                {"operation": "sum", "numbers": [1, "x"]},
                {"operation": "mean", "numbers": [1.0, 2.0], "digits": 0},
            ):
                with self.subTest(bad=bad):
                    reply = await client.call_tool("statistics", bad)
                    self.assertTrue(reply.is_error)

    async def test_number_theory(self):
        cases = [
            ("is_prime", {"n": 97}, True),
            ("nth_prime", {"n": 5}, 11),
            ("next_prime", {"n": 10}, 11),
            ("prev_prime", {"n": 13}, 11),
            ("prime_count", {"n": 10}, 4),
            ("factorize", {"n": 360}, {"2": 3, "3": 2, "5": 1}),
            ("divisors", {"n": 12}, [1, 2, 3, 4, 6, 12]),
            ("divisor_sum", {"n": 10, "m": 2}, 130),
            ("totient", {"n": 10}, 4),
            ("gcd", {"n": 12, "m": 18}, 6),
            ("lcm", {"n": 4, "m": 6}, 12),
            ("is_square", {"n": 81}, True),
            ("perfect_power", {"n": 27}, [3, 3]),
            ("perfect_power", {"n": 11}, False),
            ("to_base", {"n": 255, "base": 16}, "ff"),
            ("to_base", {"n": 255, "base": 2}, "11111111"),
            ("to_base", {"n": 1000, "base": 36}, "rs"),
            ("to_base", {"n": 3735928559, "base": 16}, "deadbeef"),
            ("to_base", {"n": -255, "base": 16}, "-ff"),
            ("to_base", {"n": 0, "base": 36}, "0"),
            ("to_base", {"n": 2026, "base": 7}, "5623"),
            ("from_base", {"numeral": "zz", "base": 36}, "1295"),
            ("from_base", {"numeral": "-FF", "base": 16}, "-255"),
            ("from_base", {"numeral": "11111111", "base": 2}, "255"),
            ("from_base", {"numeral": "rs", "base": 36}, "1000"),
            ("lcm", {"n": 100000001, "m": 100000003}, "10000000400000003"),
            ("divisor_sum", {"n": 2, "m": 53}, "9007199254740993"),
        ]
        async with Client(mcp) as client:
            for operation, arguments, value in cases:
                with self.subTest(operation=operation):
                    reply = await ask(
                        client,
                        "number_theory",
                        operation=operation,
                        **arguments,
                    )
                    self.assertEqual(reply, {"result": value})
            for bad in (
                {"operation": "gcd", "n": 4},
                {"operation": "is_prime"},
                {"operation": "is_prime", "n": -7},
                {"operation": "to_base", "n": 255, "base": 37},
                {"operation": "to_base", "n": 255},
                {"operation": "from_base", "numeral": "zz", "base": 16},
                {"operation": "from_base", "numeral": "ff_0", "base": 16},
                {"operation": "from_base", "base": 16},
                {"operation": "divisors", "n": 0},
            ):
                with self.subTest(bad=bad):
                    reply = await client.call_tool("number_theory", bad)
                    self.assertTrue(reply.is_error)

    async def test_dead_worker_is_restarted(self):
        worker.close()
        async with Client(mcp) as client:
            first = await ask(client, "calculate", expression="1 + 1")
            worker._worker[0].kill()  # as after an out of memory exit
            second = await ask(client, "calculate", expression="2 + 2")
        self.assertEqual([first, second], [{"value": "2"}, {"value": "4"}])

    async def test_concurrent_calls_restart_a_dead_worker(self):
        # Do not kill the worker that handled earlier tests.
        worker.close()
        async with Client(mcp) as client:
            await ask(client, "calculate", expression="1 + 1")
            worker._worker[0].kill()
            worker._worker[0].join(2)
            replies = await asyncio.gather(
                *(
                    client.call_tool("calculate", {"expression": f"{n} + {n}"})
                    for n in range(2, 6)
                )
            )
        self.assertEqual(
            [reply.structured_content["value"] for reply in replies],
            [str(2 * n) for n in range(2, 6)],
        )

    async def test_concurrent_calls_do_not_mix(self):
        async with Client(mcp) as client:
            replies = await asyncio.gather(
                *(
                    client.call_tool("calculate", {"expression": f"{n} + {n}"})
                    for n in range(8)
                )
            )
        self.assertEqual(
            [reply.structured_content["value"] for reply in replies],
            [str(2 * n) for n in range(8)],
        )


if __name__ == "__main__":
    unittest.main()
