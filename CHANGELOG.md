# Changelog

## [Unreleased]

## [0.3.0] - 2026-12-19

### Fixed

- `solve` keeps denominator restrictions, so `x/x == 1` is not an identity
  at zero and `x/x - 1 == x` has no solution.
- `solve exact` keeps parametric real and integer solutions instead of
  reporting `none` when membership is unknown.
- Integer inequalities use the integer domain. `0 < x < 1` is `none`.
- Univariate `exact` uses set solving, so `sin(x)` and `exp(x) == 1` keep
  their solution families.
- `solve numeric` verifies candidates. Missed roots stay `unresolved`.
  Integer-domain numeric solving rounds and checks exactly.
- `polynomial roots` returns a complete set, with `complete` and `form`.
  The zero polynomial is rejected. Non-polynomials are rejected.
- Decimal `digits` raise instead of returning a silent zero on cancellation.
- Undefined intermediates such as `1/(0**(-1))` are errors.
- Boolean values stay Boolean; arithmetic on them is exact integer math.
- Statistics reject booleans, underscores and padded decimal strings.
- `calculate("divisors(0)")` matches `number_theory` and rejects zero.
- Unicode letters such as `𝑥` and wildcard names are valid variables only
  after NFKC normalisation, and not as calculus symbols when they are
  wildcards.
- `ode check` requires the dependent function and checks every branch.
- Geometry perimeters and lengths are never negative. Symbolic parallel
  distance is `null` when unknown.
- Tautologies return an empty satisfiable model.
- `format_expression` prints nested lists and applies `digits` inside them.
- `rewrite` requires `targets`. Substituting into a pole is an error.
- Optional `gmpy2` integers serialise as JSON numbers or digit strings.
- The 64 KiB reply cap is enforced in the worker before the parent reads
  the result. Queued calls do not spend the execution deadline waiting.

### Changed

- Package version is 0.3.0. Pydantic is a direct dependency.
- A `dev` extra installs Ruff, coverage, Hypothesis, build and Twine.

## [0.2.1] - 2026-12-19

### Fixed

- `polynomial coefficient` expands the expression first, so a factored
  input gives the right coefficient.
- `ode check` reads a solution written as an equation with the function on
  either side, such as `2*y(x) == x`, or as an implicit expression.
- `solve exact` reports `all` for an identity and `none` for contradictory
  equations, and applies `domain` to `exact` and `numeric`.
- `logic satisfiable` refuses comparisons of numbers instead of returning a
  wrong model. A lone symbol is a valid formula.
- `sets is_subset` gives `null` when the answer is unknown.
- `calculate` prints integers and rationals up to 65536 digits exactly.
  Past that limit it asks for `digits` instead of rounding in silence.
- `calculate` keeps prime functions exact, accepts `gcd` and `lcm` on a
  list, and reads the `Abs`, `Min` and `Max` spellings it prints.
- `calculate` rejects undefined values inside a list.
- `geometry area` is never negative. `distance` works on two lines, and
  identical objects intersect in one object.
- `geometry` reads the `Point2D`, `Line2D` and `Segment2D` spellings it
  prints.
- `sets` accepts a tuple in a product set and evaluates a `Range` with
  symbolic bounds.
- `format_expression` prints a list as text.
- `polynomial roots` gives numeric roots when no closed form exists.
- `number_theory divisors` rejects zero.
- Two calls that arrive after the worker died both get an answer.
- `rewrite substitute`, `polynomial degree` and `calculus series` report
  clear errors instead of internal text or a silent no-op.

### Changed

- `matrix lu` adds `permutation`, the ordered row swaps with `P A = L U`.
- `matrix solve` rejects a non-square matrix. `matrix diagonal` needs
  `elements`.
- `statistics` accepts decimals as text.
- Integers above 2**53 come back as text.

## [0.2.0] - 2026-12-19

### Added

- `statistics`: `count`, `variance` and `stdev`; `sample` true gives sample
  values.
- `number_theory`: `to_base` and `from_base` for bases 2 to 36.
- `calculate`: the `//` floor division operator.
- `matrix`: `solve` for `A x = b` with a square, non-singular matrix.

### Fixed

- `gcd` and `lcm` in `calculate` ignored numbers after the second one.

## [0.1.0] - 2026-12-18

### Added

- Fourteen math tools for local MCP clients over stdio: `calculate`,
  `statistics`, `number_theory`, `rewrite`, `inspect_expression`, `solve`,
  `ode`, `calculus`, `polynomial`, `matrix`, `sets`, `logic`, `geometry`
  and `format_expression`.
- Exact decimal input, optional significant digits and structured replies.
- An allowlisted expression parser: no `eval`, bounded size and depth.
- A killable worker with a 5 second deadline and a memory cap on Linux.
- Config snippets for OpenCode v2 and Oh-My-Pi, plus an optional pyenv
  wrapper example.
