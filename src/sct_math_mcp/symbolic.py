"""Algebra, equations, calculus, polynomials and printing."""

from functools import reduce
from typing import Any

from sympy import (
    Basic,
    Complement,
    ConditionSet,
    Derivative,
    Dummy,
    Eq,
    Expr,
    FiniteSet,
    Function,
    Ge,
    Gt,
    Integer,
    Integral,
    Interval,
    Le,
    Limit,
    Lt,
    MatrixBase,
    N,
    Ne,
    Poly,
    Product,
    Range,
    Rational,
    S,
    Sum,
    Symbol,
    Tuple,
    apart,
    cancel,
    checkodesol,
    classify_ode,
    collect,
    count_ops,
    default_sort_key,
    degree,
    diff,
    diophantine,
    dsolve,
    expand,
    expand_complex,
    expand_log,
    expand_trig,
    factor,
    gcd,
    groebner,
    horner,
    integrate,
    latex,
    lcm,
    limit,
    mathml,
    nsolve,
    powsimp,
    product,
    pycode,
    radsimp,
    series,
    simplify,
    solveset,
    srepr,
    summation,
    together,
    trigsimp,
)
from sympy import solve as _solve
from sympy.calculus.util import continuous_domain
from sympy.logic.boolalg import Boolean
from sympy.polys.polyerrors import PolynomialError

from .expressions import (
    FUNCTIONS,
    UncertainDomain,
    _checked,
    _undefined,
    ordinary_symbol,
    parse,
    render,
    strict_number,
    text,
)

_RULES = {
    "simplify": simplify,
    "expand": expand,
    "factor": factor,
    "cancel": cancel,
    "together": together,
    "radsimp": radsimp,
    "powsimp": powsimp,
    "trigsimp": trigsimp,
    "expand_trig": expand_trig,
    "expand_log": expand_log,
    "expand_complex": expand_complex,
    "apart": apart,
    "collect": collect,
}
_DOMAINS = {"complex": S.Complexes, "real": S.Reals, "integer": S.Integers}
_OPEN = (Lt, Le, Gt, Ge)
_UNSOLVED = {"status": "unresolved", "solutions": []}
_NONE = {"status": "none", "solutions": []}
_ALL = {"status": "all", "solutions": []}


def _zero(value: Basic) -> bool | None:
    flag = value.is_zero
    return simplify(value).is_zero if flag is None else flag


def _constraint(expr: Any) -> Any:
    if isinstance(expr, Eq):
        expr = expr.lhs - expr.rhs
    if isinstance(expr, Basic) and expr.is_number:
        if _undefined(expr):
            raise ValueError("undefined equation")
        zero = _zero(expr)
        if zero is None:
            raise UncertainDomain("cannot determine whether equation is zero")
        return S.true if zero else S.false
    return expr


def _allowed(assignment: dict, restrictions: list) -> bool:
    for divisor in restrictions:
        value = divisor.subs(assignment, simultaneous=True)
        if _undefined(value) or value.is_finite is False:
            return False
        zero = _zero(value)
        if zero is None:
            raise UncertainDomain(
                "cannot verify nonzero denominator or function argument"
            )
        if zero:
            return False
    return True


def _explicit(candidate: Basic, applied: Any) -> list[Basic]:
    """Explicit solutions behind a value, an equation or an implicit form."""
    if isinstance(candidate, Eq):
        if not candidate.has(applied):
            raise ValueError(f"solution must involve {applied}")
        equation = candidate.lhs - candidate.rhs
    else:
        equation = candidate
    if isinstance(equation, Boolean) and not isinstance(equation, Symbol):
        raise TypeError("solution must be an expression or an equation")
    if not equation.has(applied):
        return [equation]
    found = [
        item for item in _solve(equation, applied) if not item.has(applied)
    ]
    if not found:
        raise ValueError(f"cannot solve the solution for {applied}")
    return found


_ASSUME = (
    "is_real",
    "is_integer",
    "is_rational",
    "is_positive",
    "is_negative",
    "is_zero",
    "is_even",
    "is_odd",
    "is_prime",
)


def rewrite(
    operation: str,
    expression: str,
    variable: str = "x",
    substitutions: dict[str, str] | None = None,
    pattern: str = "",
    replacement: str = "",
    targets: list[str] | None = None,
) -> dict:
    restrictions = []
    expr = parse(
        expression,
        restrictions=restrictions if operation == "substitute" else None,
    )
    match operation:
        case "substitute":
            if not substitutions:
                raise ValueError("substitute needs substitutions")
            pairs = {
                parse(old): parse(new) for old, new in substitutions.items()
            }
            if not _allowed(pairs, restrictions):
                raise ValueError("substitution is outside the original domain")
            expr = _checked(expr.subs(pairs, simultaneous=True))
        case "match":
            found = expr.match(parse(pattern))
            matches = (
                None
                if found is None
                else {str(key): render(value) for key, value in found.items()}
            )
            return {"matches": matches}
        case "replace":
            expr = expr.replace(parse(pattern), parse(replacement))
        case "rewrite":
            if not targets:
                raise ValueError("rewrite needs targets")
            unknown = [target for target in targets if target not in FUNCTIONS]
            if unknown:
                raise ValueError(f"unknown function '{unknown[0]}'")
            expr = expr.rewrite(*[FUNCTIONS[target] for target in targets])
        case "apart" | "collect":
            expr = _RULES[operation](expr, parse(variable))
        case _:
            expr = _RULES[operation](expr)
    return {"result": render(_checked(expr))}


def inspect(expression: str) -> dict:
    expr = parse(expression)
    if not isinstance(expr, Basic):
        raise TypeError("inspect needs a scalar expression")
    report = {
        "type": type(expr).__name__,
        "symbols": sorted(symbol.name for symbol in expr.free_symbols),
        "atoms": [
            text(atom) for atom in sorted(expr.atoms(), key=default_sort_key)
        ],
        "arguments": [render(arg) for arg in expr.args],
        "assumptions": {
            key: value
            for key in _ASSUME
            if (value := getattr(expr, key, None)) is not None
        },
    }
    if isinstance(expr, Expr):
        real, imaginary = expr.as_real_imag()
        numerator, denominator = expr.as_numer_denom()
        report["operation_count"] = count_ops(expr)
        report["parts"] = {
            "real": render(real),
            "imaginary": render(imaginary),
            "numerator": render(numerator),
            "denominator": render(denominator),
        }
    return report


def _excluded(divisor: Basic, symbol: Symbol, domain: Any) -> Any:
    if divisor.free_symbols - {symbol}:
        raise UncertainDomain("restriction depends on an unknown parameter")
    holes = solveset(divisor, symbol, domain)
    if holes.has(ConditionSet):
        raise UncertainDomain("cannot determine excluded values")
    return holes


def _as_set_reply(
    found: Any, name: str, domain: Any, *, relational: bool = False
) -> dict:
    if isinstance(found, ConditionSet):
        return _UNSOLVED | {"condition": text(found.condition)}
    if found.has(ConditionSet):
        return _UNSOLVED
    if found is S.EmptySet:
        return _NONE
    if found == domain:
        return _ALL
    if isinstance(found, FiniteSet):
        values = sorted(found.args, key=default_sort_key)
        return {
            "status": "ok",
            "solutions": [{name: render(value)} for value in values],
        }
    if relational:
        relation = found.as_relational(Symbol(name))
        return {"status": "ok", "solutions": [{name: render(relation)}]}
    return {"status": "ok", "solutions": [{name: render(found)}]}


def _univariate(
    operation: str,
    constraints: list,
    symbol: Symbol,
    domain: str,
    restrictions: list,
) -> dict:
    ordered = any(isinstance(expr, _OPEN) for expr in constraints)
    base = S.Reals if ordered and domain == "complex" else _DOMAINS[domain]
    found = base
    for query in constraints:
        if query.free_symbols - {symbol}:
            return _UNSOLVED
        if isinstance(query, Ne):
            restrictions.append(query.lhs - query.rhs)
            continue
        piece = solveset(query, symbol, base)
        if piece.has(ConditionSet):
            return _as_set_reply(piece, symbol.name, base)
        found = found.intersect(piece)
    for divisor in restrictions:
        found = Complement(found, _excluded(divisor, symbol, base))
    return _as_set_reply(
        found, symbol.name, base, relational=operation == "exact" and ordered
    )


def _system(
    operation: str,
    constraints: list,
    symbols: list,
    domain: str,
    restrictions: list,
) -> dict:
    if any(isinstance(expr, (*_OPEN, Ne)) for expr in constraints):
        raise ValueError("inequalities need one variable")
    # solve() can return only principal branches for transcendental systems.
    # A verified sample is not a description of the full solution family.
    if any(
        not isinstance(expr, Expr) or not expr.is_polynomial(*symbols)
        for expr in constraints
    ):
        return _UNSOLVED
    if operation == "integer":
        if constraints[0].free_symbols != set(symbols):
            return _UNSOLVED
        found = diophantine(constraints[0], syms=symbols)
        rows = [
            dict(zip(symbols, row, strict=True))
            for row in sorted(found, key=default_sort_key)
        ]
    else:
        rows = _solve(constraints, symbols, dict=True)
        # An empty heuristic solve result is not a proof of inconsistency.
        if not rows:
            return _UNSOLVED
    inputs = set().union(
        *(expr.free_symbols for expr in constraints + restrictions)
    )
    if not inputs.issubset(symbols):
        return _UNSOLVED
    solutions = []
    for row in rows:
        # Check parameters under the requested domain, without changing their
        # public names or assuming that an unknown predicate is true.
        parameters = (
            inputs.union(*(v.free_symbols for v in row.values())) - row.keys()
        )
        assumptions = {p: Dummy(**{domain: True}) for p in parameters}
        values = {k: v.xreplace(assumptions) for k, v in row.items()}
        membership = [getattr(v, f"is_{domain}") for v in values.values()]
        if False in membership:
            continue
        if None in membership:
            return _UNSOLVED
        assignment = assumptions | values
        if not _allowed(assignment, restrictions):
            continue
        if any(
            _zero(expr.xreplace(assignment)) is not True for expr in constraints
        ):
            return _UNSOLVED
        solutions.append({str(k): render(v) for k, v in row.items()})
    return {"status": "ok", "solutions": solutions} if solutions else _NONE


def _verified_root(
    equations: list, symbols: list, point: dict, domain: str, restrictions: list
) -> bool:
    """A small residual alone can be an asymptote or a cancelled pole."""
    if not _allowed(point, restrictions):
        return False
    residuals = [expr.xreplace(point) for expr in equations]
    if all(value.is_zero is True for value in residuals):
        return True
    tolerance = Rational(1, 10**25)
    for value in residuals:
        error = abs(strict_number(value, 35))
        if error.is_finite is not True or error > tolerance:
            return False
    if len(equations) == len(symbols) == 1 and point[symbols[0]].is_real:
        symbol, expr = symbols[0], equations[0]
        center = point[symbol]
        radius = (abs(center) or 1) * Rational(1, 10**20)
        bracket = Interval(center - radius, center + radius)
        if continuous_domain(expr, symbol, bracket) != bracket:
            return False
        if any(
            _excluded(d, symbol, bracket) is not S.EmptySet
            for d in restrictions
        ):
            return False
        left = expr.xreplace({symbol: bracket.start})
        right = expr.xreplace({symbol: bracket.end})
        return (left * right).is_negative is True

    # A sign change cannot certify a complex root or a common root of a
    # system. Require an exact witness near the numerical candidate instead.
    for candidate in _solve(equations, symbols, dict=True):
        if candidate.keys() != point.keys():
            continue
        if any(
            getattr(v, f"is_{domain}") is not True for v in candidate.values()
        ):
            continue
        if not _allowed(candidate, restrictions):
            continue
        if any(
            _zero(expr.xreplace(candidate)) is not True for expr in equations
        ):
            continue
        if all(
            abs(strict_number(candidate[s] - point[s], 35))
            <= tolerance * (abs(point[s]) or 1)
            for s in symbols
        ):
            return True
    return False


def _numeric_solution(
    equations: list, symbols: list, start: list, domain: str, restrictions: list
) -> dict:
    if not equations or any(not isinstance(expr, Expr) for expr in equations):
        return _UNSOLVED
    # Remove exact scalar factors so rescaling a constraint cannot hide it.
    equations = [expr.as_content_primitive()[1] for expr in equations]
    if any(expr.is_zero is False for expr in equations):
        return _UNSOLVED
    found = nsolve(equations, symbols, start, prec=60)
    row = list(found) if isinstance(found, MatrixBase) else [found]
    if any(v.is_finite is not True for v in row):
        return _UNSOLVED
    if domain != "complex" and any(v.is_real is not True for v in row):
        return _UNSOLVED
    if domain == "integer":
        row = [Integer(v.round()) for v in row]
        assignment = dict(zip(symbols, row, strict=True))
        if any(
            _zero(expr.xreplace(assignment)) is not True for expr in equations
        ):
            return _UNSOLVED
        if not _allowed(assignment, restrictions):
            return _UNSOLVED
    else:
        # Substituting Floats directly can round a nonzero residual to zero.
        # Verify at their exact binary values and round only for display.
        assignment = {}
        for symbol, value in zip(symbols, row, strict=True):
            real, imag = value.as_real_imag()
            assignment[symbol] = Rational(real) + S.ImaginaryUnit * Rational(
                imag
            )
        if not _verified_root(
            equations, symbols, assignment, domain, restrictions
        ):
            return _UNSOLVED
        row = [N(v, 15) for v in row]
    result = {s.name: render(v) for s, v in zip(symbols, row, strict=True)}
    return {"status": "ok", "solutions": [result]}


def solve(
    operation: str,
    equations: list[str],
    variables: list[str] | None = None,
    domain: str = "complex",
    guesses: list[str] | None = None,
) -> dict:
    restrictions: list = []
    try:
        parsed = [
            _constraint(parse(equation, restrictions=restrictions))
            for equation in equations
        ]
    except UncertainDomain:
        return _UNSOLVED
    if variables:
        symbols = [ordinary_symbol(name) for name in variables]
    else:
        found = {
            symbol
            for expr in parsed
            if isinstance(expr, Basic)
            for symbol in expr.free_symbols
        }
        for condition in restrictions:
            found.update(condition.free_symbols)
        symbols = sorted(found, key=str)
    if len(set(symbols)) != len(symbols):
        raise ValueError("duplicate variables")
    if operation == "set" and (len(parsed) != 1 or len(symbols) > 1):
        raise ValueError("set needs one equation and one variable")
    if operation == "integer":
        if len(parsed) != 1:
            raise ValueError("integer needs one equation")
        domain = "integer"
    if any(expr is S.false for expr in parsed):
        return _NONE
    constraints = [expr for expr in parsed if expr is not S.true]
    if not constraints and not restrictions:
        return _ALL
    if not symbols:
        return _UNSOLVED
    if operation == "numeric":
        start = [parse(guess) for guess in guesses or []]
        if len(start) != len(symbols):
            raise ValueError("numeric needs one guess per variable")
        try:
            return _numeric_solution(
                constraints, symbols, start, domain, restrictions
            )
        except ValueError, TypeError, ArithmeticError, NotImplementedError:
            return _UNSOLVED
    try:
        if len(symbols) == 1:
            return _univariate(
                operation, constraints, symbols[0], domain, restrictions
            )
        if not constraints:
            return _UNSOLVED
        return _system(operation, constraints, symbols, domain, restrictions)
    except NotImplementedError, UncertainDomain:
        return _UNSOLVED


def ode(
    operation: str,
    equation: str,
    function: str = "y",
    variable: str = "x",
    solution: str = "",
    initial: dict[str, str] | None = None,
) -> dict:
    function = ordinary_symbol(function).name
    var = ordinary_symbol(variable)
    if function == var.name:
        raise ValueError("function and variable must have different names")
    declared = {function: Function(function)}
    applied = declared[function](var)
    parsed = parse(equation, declared)
    match operation:
        case "classify":
            return {"hints": list(classify_ode(parsed, applied))}
        case "solve":
            conditions = {
                parse(k, declared): parse(v, declared)
                for k, v in (initial or {}).items()
            }
            try:
                found = dsolve(parsed, applied, ics=conditions or None)
            except NotImplementedError:
                return _UNSOLVED
            items = found if isinstance(found, list) else [found]
            return {
                "status": "ok",
                "solutions": [
                    render(i.rhs if isinstance(i, Eq) else i) for i in items
                ],
            }
        case "check":
            candidate = parse(solution, declared)
            checks = [
                checkodesol(parsed, item, applied)
                for item in _explicit(candidate, applied)
            ]
            correct = all(pair[0] for pair in checks)
            residual = next(
                (pair[1] for pair in checks if not pair[0]), checks[0][1]
            )
            return {"correct": bool(correct), "residual": text(residual)}


def calculus(
    operation: str,
    expression: str,
    variable: str = "x",
    order: int = 1,
    point: str = "",
    direction: str = "+",
    lower: str = "",
    upper: str = "",
    evaluate: bool = True,
) -> dict:
    restrictions = []
    discrete = operation in ("sum", "product")
    expr = parse(expression, restrictions=restrictions if discrete else None)
    var = ordinary_symbol(variable)
    match operation:
        case "derivative":
            result = (
                diff(expr, var, order)
                if evaluate
                else Derivative(expr, (var, order))
            )
        case "integral":
            if bool(lower) != bool(upper):
                raise ValueError("integral needs both bounds or none")
            bounds = (var, parse(lower), parse(upper)) if lower else (var,)
            result = (
                integrate(expr, bounds) if evaluate else Integral(expr, bounds)
            )
        case "limit":
            at = parse(point)
            result = (
                limit(expr, var, at, direction)
                if evaluate
                else Limit(expr, var, at, direction)
            )
        case "series":
            if not evaluate:
                raise ValueError("series is always evaluated; drop evaluate")
            result = series(expr, var, parse(point) if point else 0, order)
        case "sum" | "product":
            if not (lower and upper):
                raise ValueError(f"{operation} needs lower and upper bounds")
            bounds = (var, parse(lower), parse(upper))
            if restrictions:
                _, lo, hi = bounds
                if (lo <= hi) is S.true:
                    indices = Range(lo, hi + 1)
                elif (lo > hi) is S.true:
                    # Reversed sums/products use the interior indices.
                    indices = Range(hi + 1, lo)
                else:
                    raise UncertainDomain("cannot verify discrete bounds")
                for divisor in restrictions:
                    holes = _excluded(divisor, var, S.Integers)
                    if indices.intersect(holes).is_empty is not True:
                        raise UncertainDomain(
                            "possible undefined term in range"
                        )
            if evaluate:
                result = (
                    summation(expr, bounds)
                    if operation == "sum"
                    else product(expr, bounds)
                )
            else:
                result = (
                    Sum(expr, bounds)
                    if operation == "sum"
                    else Product(expr, bounds)
                )
    return {"result": render(_checked(result))}


def polynomial(
    operation: str,
    expression: str = "",
    expressions: list[str] | None = None,
    variable: str = "x",
    variables: list[str] | None = None,
    power: int = 1,
    order: str = "lex",
) -> dict:
    var = ordinary_symbol(variable)

    def checked_polynomial(source: str) -> Expr:
        restrictions = []
        value = parse(source, restrictions=restrictions)
        if restrictions:
            raise ValueError(
                "expression has domain restrictions; not a polynomial"
            )
        return value

    match operation:
        case "degree":
            found = degree(checked_polynomial(expression), var)
            result = int(found) if found.is_Integer else found
        case "coefficients":
            try:
                result = Poly(checked_polynomial(expression), var).all_coeffs()
            except PolynomialError as exc:
                raise ValueError("expression is not a polynomial") from exc
        case "coefficient":
            try:
                result = Poly(expand(checked_polynomial(expression)), var).nth(
                    power
                )
            except PolynomialError as exc:
                raise ValueError("expression is not a polynomial") from exc
        case "roots":
            try:
                poly = Poly(checked_polynomial(expression), var)
            except PolynomialError as exc:
                raise ValueError("expression is not a polynomial") from exc
            if poly.degree() < 0:
                raise ValueError(
                    "the zero polynomial has infinitely many roots"
                )
            try:
                found = poly.all_roots()
            except NotImplementedError, PolynomialError:
                numeric = poly.nroots()
                return {
                    "result": render(numeric),
                    "complete": len(numeric) == int(poly.degree()),
                    "form": "numeric",
                }
            counts: dict[Any, int] = {}
            for root in found:
                counts[root] = counts.get(root, 0) + 1
            complete = sum(counts.values()) == int(poly.degree())
            if not complete:
                numeric = poly.nroots()
                return {
                    "result": render(numeric),
                    "complete": len(numeric) == int(poly.degree()),
                    "form": "numeric",
                }
            return {
                "result": {text(root): count for root, count in counts.items()},
                "complete": True,
                "form": "exact",
            }
        case "gcd" | "lcm":
            items = [checked_polynomial(item) for item in expressions or []]
            if len(items) < 2:
                raise ValueError(f"{operation} needs at least two expressions")
            result = reduce(gcd if operation == "gcd" else lcm, items)
        case "horner":
            result = horner(checked_polynomial(expression), var)
        case "groebner":
            if not expressions:
                raise ValueError("groebner needs expressions")
            basis = groebner(
                [checked_polynomial(item) for item in expressions],
                *[ordinary_symbol(name) for name in variables or [variable]],
                order=order,
            )
            result = basis.exprs
    return {"result": render(result)}


def _print_text(value: Any, digits: int | None) -> str:
    if isinstance(value, list):
        inner = ", ".join(_print_text(item, digits) for item in value)
        return f"[{inner}]"
    rendered = text(value, digits)
    if isinstance(rendered, bool):
        return "true" if rendered else "false"
    return str(rendered)


def format_expression(
    expression: str, output: str = "text", digits: int | None = None
) -> dict:
    def prepare(value):
        if isinstance(value, list):
            items = [prepare(item) for item in value]
            return Tuple(*items) if output == "mathml" else items
        if digits is not None and isinstance(value, Expr):
            return strict_number(value, digits)
        return value

    expr = parse(expression)
    if output == "text":
        return {"result": _print_text(expr, digits)}
    expr = prepare(expr)
    match output:
        case "latex":
            result = latex(expr)
        case "mathml":
            result = mathml(expr, printer="presentation")
        case "python":
            result = pycode(expr)
        case "structure":
            result = srepr(expr)
    return {"result": result}
