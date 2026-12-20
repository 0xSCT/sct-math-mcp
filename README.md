# SCT Math MCP Server

![Version](https://img.shields.io/badge/version-0.3.0-blue)
![Python](https://img.shields.io/badge/python-3.14%2B-3776AB)
![License](https://img.shields.io/badge/license-SCT--PL-green)
![MCP](https://img.shields.io/badge/MCP-stdio-050505)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

MATH MCP Server. This MCP server uses [SymPy][01] as a dependency.

## Install

From PyPI, with Python 3.14 or newer:

```bash
python -m pip install sct-math-mcp
```

Or from this repository. I personally use pyenv, this is an optional
part for you:

```bash
export PYENV_ROOT="$HOME/.pyenv"
[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
pyenv shell 3.14.3
python -m pip install .
```

To install the wheel instead, replace the last command with:

```bash
python -m pip install dist/sct_math_mcp-*.whl
```

Be sure `sct-math-mcp` is on `PATH`. Both clients below use stdio.

## Wrapper for agent configs

Because I use different `pyenv` versions I have created a wrapper for
my mcp server. This is totally personal preference.

```sh
#!/usr/bin/env sh

set -e

# pyenv setup
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"

eval "$(pyenv init -)"

# Select Python version
pyenv shell 3.14.4

exec sct-math-mcp
```

### OpenCode v2

`opencode.jsonc`:

```json
{
  "mcp": {
    "servers": {
      "math": { "type": "local", "command": ["sct-math-mcp"] }
    }
  }
}
```

### Oh-My-Pi

`.omp/mcp.json`:

```json
{
  "mcpServers": {
    "math": { "type": "stdio", "command": "sct-math-mcp" }
  }
}
```

Optional:

```json
{
  "mcpServers": {
    "math": {
      "type": "stdio",
      "command": "/opt/scttools/mcp/sct-math-mcp/sct-run.sh"
    }
  }
}
```

## How to use

Ask your agent: `Solve x**2 - 4 = 0 for x, then integrate 1/x from 1 to E.`

Expressions use SymPy text, such as `x**2 - 2*x + 1`, `sin(pi/4)` or
`sqrt(2)`. Decimals are read exactly; pass `digits` for decimal output.
`digits` is significant digits, not decimal places. If that precision
cannot be reached, the tool errors instead of rounding to a silent zero.
Symbols are local to each call. The server never executes input. Euler's
number is `E`; `e` reads as a symbol. Identifiers are NFKC-normalised.

`solve` status is `ok`, `all`, `none` or `unresolved`. `none` means no
solution exists. `unresolved` means the solver could not verify the result,
including domain restrictions on free parameters. Numeric solutions are
approximations. The solver checks candidates before rounding them for display.
It rejects unverified candidates even when their residuals are small.

Cancellation does not make a pole valid. For example, substituting zero
into `x/x`, summing it over a range containing zero, or treating `x**2/x`
as a polynomial raises an error. Polynomial `roots` include `complete`
and `form` (`exact` or `numeric`). Geometry returns `null` for unknown
parallelism or an indeterminate distance between planar lines.

| Tool | Use |
| --- | --- |
| `calculate` | Evaluate arithmetic, trig and special functions. |
| `statistics` | Count, sum, extrema, mean, median, modes, variance. |
| `number_theory` | Primes, factors, divisors, GCD, LCM, base conversion. |
| `rewrite` | Simplify, expand, factor, substitute, match, replace. |
| `inspect_expression` | Type, symbols, parts and assumptions. |
| `solve` | Exact, set, numeric and integer solutions. |
| `ode` | Classify, solve and check differential equations. |
| `calculus` | Derivatives, integrals, limits, series, sums, products. |
| `polynomial` | Degree, coefficients, roots, GCD, Groebner bases. |
| `matrix` | Build, combine, decompose matrices; solve A x = b. |
| `sets` | Intervals, ranges, finite sets and set algebra. |
| `logic` | Evaluate Boolean formulas, find models. |
| `geometry` | Points, lines, circles, polygons and measures. |
| `format_expression` | Text, LaTeX, MathML, Python, structure. |

Every tool is read-only. Each call runs in a child process with a 5 second
execution deadline and a 768 MiB memory cap on Linux. Queued calls wait
their turn, then get a full deadline. Replies are capped at 64 KiB after
JSON encoding, which is smaller than 65536 raw digits.

## How to build

Run from the repository root (I am using python 3.14+):

```bash
python -m pip install build
python -m build
```

This creates a wheel (`.whl`) and a source archive (`.tar.gz`) in `dist/`.

## Test

After installation, with Ruff on `PATH`:

```bash
python -m pip install -e ".[dev]"
python -W error -m coverage run -m unittest discover -s tests -v
python -m coverage combine
python -m coverage report
ruff check src tests
ruff format --check src tests
```

CI requires at least 90% combined statement and branch coverage. Combine
the subprocess data before reporting because the math runs in workers.

## Author

Blue DeviL // SCT

## LICENSE

SCT-PL

[01]: https://github.com/sympy/sympy/wiki/
