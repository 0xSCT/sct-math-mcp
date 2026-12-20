import time
import unittest
from importlib.metadata import version
from math import prod

from mcp import Client, StdioServerParameters
from sympy import primerange
from test_numeric import TOOLS


class InstalledServer(unittest.IsolatedAsyncioTestCase):
    async def test_stdio(self):
        modes = {"auto": "2026-07-28", "legacy": "2025-11-25"}
        for mode, revision in modes.items():
            with self.subTest(mode=mode):
                params = StdioServerParameters(
                    command="sct-math-mcp", env={"PYTHONWARNINGS": "error"}
                )
                async with Client(params, mode=mode) as client:
                    self.assertEqual(client.protocol_version, revision)
                    tools = (await client.list_tools()).tools
                    self.assertEqual({tool.name for tool in tools}, TOOLS)
                    self.assertTrue(
                        all(t.annotations.read_only_hint for t in tools)
                    )
                    self.assertEqual(
                        client.server_info.version, version("sct-math-mcp")
                    )
                    reply = await client.call_tool(
                        "calculate", {"expression": "1/3 + 1/6"}
                    )
                    self.assertFalse(reply.is_error, reply.content)
                    self.assertEqual(reply.structured_content, {"value": "1/2"})
                    error = await client.call_tool(
                        "solve",
                        {"operation": "numeric", "equations": ["x - 1"]},
                    )
                    self.assertTrue(error.is_error)
                    self.assertNotIn("Traceback", error.content[0].text)

    async def test_deadline_keeps_server_available(self):
        params = StdioServerParameters(
            command="sct-math-mcp", env={"PYTHONWARNINGS": "error"}
        )
        async with Client(params) as client:
            started = time.monotonic()
            reply = await client.call_tool(
                "calculate", {"expression": "factorial(10**7)"}
            )
            self.assertTrue(reply.is_error, reply.content)
            self.assertIn("exceeded", reply.content[0].text)
            self.assertLess(time.monotonic() - started, 20)
            reply = await client.call_tool("calculate", {"expression": "2 + 2"})
            self.assertFalse(reply.is_error, reply.content)
            self.assertEqual(reply.structured_content, {"value": "4"})

    async def test_memory_cap_keeps_server_available(self):
        params = StdioServerParameters(
            command="sct-math-mcp", env={"PYTHONWARNINGS": "error"}
        )
        async with Client(params) as client:
            # 37 prime factors give 2**37 divisors; a slow machine may hit
            # the deadline before the memory cap.
            reply = await client.call_tool(
                "number_theory",
                {"operation": "divisors", "n": prod(primerange(2, 160))},
            )
            self.assertTrue(reply.is_error, reply.content)
            self.assertRegex(reply.content[0].text, "out of memory|exceeded")
            reply = await client.call_tool("calculate", {"expression": "2 + 2"})
            self.assertFalse(reply.is_error, reply.content)
            self.assertEqual(reply.structured_content, {"value": "4"})


if __name__ == "__main__":
    unittest.main()
