import unittest

from mcp import Client

from sct_math_mcp.server import mcp


async def ask(client, name, **arguments):
    reply = await client.call_tool(name, arguments)
    assert not reply.is_error, reply.content
    return reply.structured_content


A = {"rows": [["1", "2"], ["3", "4"]]}


class Structures(unittest.IsolatedAsyncioTestCase):
    async def test_matrix(self):
        cases = [
            ({**A, "operation": "determinant"}, {"result": "-2"}),
            (
                {**A, "operation": "transpose"},
                {"result": [["1", "3"], ["2", "4"]]},
            ),
            (
                {**A, "operation": "inverse"},
                {"result": [["-2", "1"], ["3/2", "-1/2"]]},
            ),
            (
                {
                    **A,
                    "operation": "multiply",
                    "other": [["1", "0"], ["0", "1"]],
                },
                {"result": A["rows"]},
            ),
            (
                {**A, "operation": "add", "other": [["1", "1"], ["1", "1"]]},
                {"result": [["2", "3"], ["4", "5"]]},
            ),
            (
                {"operation": "identity", "size": 2},
                {"result": [["1", "0"], ["0", "1"]]},
            ),
            (
                {"operation": "zeros", "size": 2},
                {"result": [["0", "0"], ["0", "0"]]},
            ),
            (
                {"operation": "ones", "size": 2},
                {"result": [["1", "1"], ["1", "1"]]},
            ),
            (
                {"operation": "diagonal", "elements": ["1", "x"]},
                {"result": [["1", "0"], ["0", "x"]]},
            ),
            (
                {"rows": [["1", "2"], ["2", "4"]], "operation": "rank"},
                {"result": 1},
            ),
            (
                {"rows": [["1", "2"], ["2", "4"]], "operation": "nullspace"},
                {"result": [[["-2"], ["1"]]]},
            ),
            (
                {"rows": [["2", "0"], ["0", "3"]], "operation": "eigenvalues"},
                {"result": {"2": 1, "3": 1}},
            ),
            (
                {**A, "operation": "lu"},
                {
                    "L": [["1", "0"], ["3", "1"]],
                    "U": [["1", "2"], ["0", "-2"]],
                    "swaps": 0,
                    "permutation": [],
                },
            ),
            (
                {
                    "operation": "lu",
                    "rows": [["0", "1", "0"], ["1", "0", "0"], ["0", "0", "1"]],
                },
                {
                    "L": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
                    "U": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
                    "swaps": 1,
                    "permutation": [[0, 1]],
                },
            ),
            (
                {
                    "operation": "lu",
                    "rows": [["1", "0", "0"], ["0", "0", "1"], ["0", "1", "0"]],
                },
                {
                    "L": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
                    "U": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
                    "swaps": 1,
                    "permutation": [[1, 2]],
                },
            ),
            (
                {
                    "operation": "solve",
                    "rows": [["1", "1"], ["1", "-1"]],
                    "vector": ["3", "1"],
                },
                {"result": [["2"], ["1"]]},
            ),
            (
                {
                    "operation": "solve",
                    "rows": [["2", "0"], ["0", "4"]],
                    "vector": ["1", "1"],
                },
                {"result": [["1/2"], ["1/4"]]},
            ),
        ]
        async with Client(mcp) as client:
            for arguments, expected in cases:
                with self.subTest(operation=arguments["operation"]):
                    self.assertEqual(
                        await ask(client, "matrix", **arguments), expected
                    )
            vectors = await ask(
                client,
                "matrix",
                operation="eigenvectors",
                rows=[["2", "0"], ["0", "2"]],
            )
            self.assertEqual(
                vectors["result"],
                [
                    {
                        "value": "2",
                        "multiplicity": 2,
                        "vectors": [[["1"], ["0"]], [["0"], ["1"]]],
                    }
                ],
            )
            first = await ask(
                client, "matrix", operation="random", size=2, seed=7
            )
            second = await ask(
                client, "matrix", operation="random", size=2, seed=7
            )
            self.assertEqual(first, second)
            for arguments in (
                {"operation": "inverse", "rows": [["1", "2"], ["2", "4"]]},
                {
                    "operation": "multiply",
                    "rows": [["1", "2"]],
                    "other": [["1", "2"]],
                },
                {"operation": "transpose"},
                {"operation": "identity", "size": 17},
                {"operation": "solve", "rows": [["1"]]},
                {
                    "operation": "solve",
                    "rows": [["1", "2"], ["2", "4"]],
                    "vector": ["1", "2"],
                },
                {"operation": "solve", "rows": [["1"]], "vector": ["1", "2"]},
                {
                    "operation": "solve",
                    "rows": [["1"], ["2"]],
                    "vector": ["3", "6"],
                },
                {"operation": "diagonal"},
            ):
                with self.subTest(arguments=arguments):
                    reply = await client.call_tool("matrix", arguments)
                    self.assertTrue(reply.is_error)

    async def test_sets(self):
        opened = {
            "left": "0",
            "right": "1",
            "left_open": True,
            "right_open": False,
        }
        cases = [
            (
                {
                    "operation": "evaluate",
                    "expression": "Interval(0, 1, True, False)",
                },
                {"result": opened},
            ),
            (
                {"operation": "evaluate", "expression": "FiniteSet(3, 1, 2)"},
                {"result": ["1", "2", "3"]},
            ),
            (
                {"operation": "evaluate", "expression": "Range(0, 10, 3)"},
                {"result": ["0", "3", "6", "9"]},
            ),
            (
                {"operation": "evaluate", "expression": "Range(0, 10**6)"},
                {
                    "result": {
                        "start": "0",
                        "stop": "1000000",
                        "step": "1",
                        "count": "1000000",
                    }
                },
            ),
            (
                {
                    "operation": "evaluate",
                    "expression": "Union(Interval(0, 1), Interval(2, 3))",
                },
                {"result": "Union(Interval(0, 1), Interval(2, 3))"},
            ),
            (
                {
                    "operation": "evaluate",
                    "expression": (
                        "Intersection(Interval(0, 2), Interval(1, 3))"
                    ),
                },
                {
                    "result": {
                        "left": "1",
                        "right": "2",
                        "left_open": False,
                        "right_open": False,
                    }
                },
            ),
            (
                {
                    "operation": "contains",
                    "expression": "Interval(0, 1, True, False)",
                    "element": "0",
                },
                {"result": False},
            ),
            (
                {
                    "operation": "contains",
                    "expression": "Range(0, 10, 3)",
                    "element": "9",
                },
                {"result": True},
            ),
            (
                {
                    "operation": "is_subset",
                    "expression": "Naturals",
                    "other": "Integers",
                },
                {"result": True},
            ),
            (
                {
                    "operation": "is_subset",
                    "expression": "Interval(0, 1)",
                    "other": "Interval(0, 1, True, False)",
                },
                {"result": False},
            ),
            (
                {
                    "operation": "is_subset",
                    "expression": "FiniteSet(x)",
                    "other": "Reals",
                },
                {"result": None},
            ),
            (
                {
                    "operation": "contains",
                    "expression": "ProductSet(Integers, Integers)",
                    "element": "(1, 2)",
                },
                {"result": True},
            ),
            (
                {"operation": "evaluate", "expression": "Range(0, n)"},
                {
                    "result": {
                        "start": "0",
                        "stop": "n",
                        "step": "1",
                        "count": None,
                    }
                },
            ),
        ]
        async with Client(mcp) as client:
            for arguments, expected in cases:
                with self.subTest(arguments=arguments["expression"]):
                    self.assertEqual(
                        await ask(client, "sets", **arguments), expected
                    )
            reply = await client.call_tool(
                "sets", {"operation": "evaluate", "expression": "x + 1"}
            )
            self.assertTrue(reply.is_error)

    async def test_logic(self):
        cases = [
            (
                {"operation": "evaluate", "expression": "(x > 0) & (x > 1)"},
                {"result": "x > 1"},
            ),
            (
                {"operation": "evaluate", "expression": "(x > 0) | (x < 1)"},
                {"result": True},
            ),
            (
                {"operation": "evaluate", "expression": "Implies(True, False)"},
                {"result": False},
            ),
            (
                {
                    "operation": "evaluate",
                    "expression": "Not(True) | Xor(True, True)",
                },
                {"result": False},
            ),
            (
                {"operation": "satisfiable", "expression": "p & ~q"},
                {"satisfiable": True, "model": {"p": True, "q": False}},
            ),
            (
                {"operation": "satisfiable", "expression": "p & ~p"},
                {"satisfiable": False, "model": {}},
            ),
            (
                {"operation": "satisfiable", "expression": "p"},
                {"satisfiable": True, "model": {"p": True}},
            ),
            (
                {"operation": "evaluate", "expression": "p & True"},
                {"result": "p"},
            ),
        ]
        async with Client(mcp) as client:
            for arguments, expected in cases:
                with self.subTest(arguments=arguments):
                    self.assertEqual(
                        await ask(client, "logic", **arguments), expected
                    )
            for expression in ("x + 1", "(x > 1) & (x + y < 3)"):
                with self.subTest(expression=expression):
                    reply = await client.call_tool(
                        "logic",
                        {"operation": "satisfiable", "expression": expression},
                    )
                    self.assertTrue(reply.is_error)

    async def test_geometry(self):
        cases = [
            (
                {
                    "operation": "construct",
                    "expression": "Circle(Point(0, 0), 2)",
                },
                {"result": "Circle(Point2D(0, 0), 2)"},
            ),
            (
                {
                    "operation": "area",
                    "expression": (
                        "Triangle(Point(0, 0), Point(4, 0), Point(0, 3))"
                    ),
                },
                {"result": "6"},
            ),
            (
                {
                    "operation": "perimeter",
                    "expression": (
                        "Triangle(Point(0, 0), Point(4, 0), Point(0, 3))"
                    ),
                },
                {"result": "12"},
            ),
            (
                {"operation": "area", "expression": "Circle(Point(0, 0), 2)"},
                {"result": "4*pi"},
            ),
            (
                {
                    "operation": "perimeter",
                    "expression": "Circle(Point(0, 0), 2)",
                },
                {"result": "4*pi"},
            ),
            (
                {
                    "operation": "area",
                    "expression": (
                        "Polygon(Point(0, 0), Point(1, 0), Point(1, 1))"
                    ),
                },
                {"result": "1/2"},
            ),
            (
                {
                    "operation": "length",
                    "expression": "Segment(Point(0, 0), Point(3, 4))",
                },
                {"result": "5"},
            ),
            (
                {
                    "operation": "distance",
                    "expression": "Point(1, 0)",
                    "other": "Line(Point(1, 1), Point(2, 2))",
                },
                {"result": "sqrt(2)/2"},
            ),
            (
                {
                    "operation": "distance",
                    "expression": "Point3D(0, 0, 0)",
                    "other": "Point3D(1, 2, 2)",
                },
                {"result": "3"},
            ),
            (
                {
                    "operation": "intersection",
                    "expression": "Line(Point(-2, 0), Point(2, 0))",
                    "other": "Circle(Point(0, 0), 2)",
                },
                {"result": ["Point2D(-2, 0)", "Point2D(2, 0)"]},
            ),
            (
                {
                    "operation": "is_parallel",
                    "expression": "Line(Point(0, 0), Point(1, 1))",
                    "other": "Line(Point(0, 1), Point(1, 2))",
                },
                {"result": True},
            ),
            (
                {
                    "operation": "area",
                    "expression": (
                        "Triangle(Point(0, 0), Point(0, 1), Point(1, 0))"
                    ),
                },
                {"result": "1/2"},
            ),
            (
                {
                    "operation": "distance",
                    "expression": "Point2D(1, 2)",
                    "other": "Point2D(1, 2)",
                },
                {"result": "0"},
            ),
            (
                {
                    "operation": "intersection",
                    "expression": "Circle(Point(0, 0), 1)",
                    "other": "Circle(Point(0, 0), 1)",
                },
                {"result": ["Circle(Point2D(0, 0), 1)"]},
            ),
            (
                {
                    "operation": "distance",
                    "expression": "Line(Point(0, 0), Point(1, 0))",
                    "other": "Line(Point(0, 1), Point(1, 1))",
                },
                {"result": "1"},
            ),
            (
                {
                    "operation": "distance",
                    "expression": "Line2D(Point2D(0, 0), Point2D(1, 0))",
                    "other": "Line2D(Point2D(0, 1), Point2D(1, 1))",
                },
                {"result": "1"},
            ),
            (
                {
                    "operation": "length",
                    "expression": "Segment2D(Point2D(0, 0), Point2D(3, 4))",
                },
                {"result": "5"},
            ),
        ]
        async with Client(mcp) as client:
            for arguments, expected in cases:
                with self.subTest(arguments=arguments):
                    self.assertEqual(
                        await ask(client, "geometry", **arguments), expected
                    )
            reply = await client.call_tool(
                "geometry", {"operation": "area", "expression": "x"}
            )
            self.assertTrue(reply.is_error)


if __name__ == "__main__":
    unittest.main()
