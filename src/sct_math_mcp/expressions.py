"""Turn allowlisted expression text into SymPy objects. No eval, ever."""

import ast
import sys
import unicodedata
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from functools import reduce
from typing import Any

from sympy import (
    Abs,
    And,
    Basic,
    Catalan,
    Chi,
    Ci,
    Circle,
    Complement,
    Complexes,
    CRootOf,
    E,
    Ei,
    EmptySet,
    Eq,
    EulerGamma,
    FiniteSet,
    Function,
    Ge,
    GoldenRatio,
    Gt,
    ImageSet,
    Implies,
    Integer,
    Integers,
    Intersection,
    Interval,
    Lambda,
    Le,
    Line,
    Lt,
    Max,
    Min,
    Mod,
    N,
    Nand,
    Naturals,
    Naturals0,
    Ne,
    Nor,
    Not,
    Or,
    Piecewise,
    Point,
    Point3D,
    Polygon,
    ProductSet,
    Range,
    Rational,
    Reals,
    S,
    Segment,
    Shi,
    Si,
    Symbol,
    Triangle,
    Union,
    Wild,
    Xor,
    acos,
    acosh,
    acot,
    acoth,
    acsc,
    acsch,
    airyai,
    airybi,
    arg,
    asec,
    asech,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    besseli,
    besselj,
    besselk,
    bessely,
    binomial,
    catalan,
    cbrt,
    ceiling,
    conjugate,
    cos,
    cosh,
    cot,
    coth,
    csc,
    csch,
    default_sort_key,
    diff,
    digamma,
    dirichlet_eta,
    divisor_sigma,
    divisors,
    erf,
    erfc,
    erfi,
    exp,
    factorial,
    factorint,
    fibonacci,
    floor,
    fresnelc,
    fresnels,
    gamma,
    gcd,
    im,
    isprime,
    lcm,
    li,
    log,
    loggamma,
    lucas,
    nextprime,
    oo,
    perfect_power,
    pi,
    polylog,
    prevprime,
    prime,
    primepi,
    re,
    real_root,
    root,
    sec,
    sech,
    sign,
    simplify,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
    totient,
    zeta,
)
from sympy.core.containers import Tuple
from sympy.core.evalf import PrecisionExhausted
from sympy.logic.boolalg import BooleanAtom
from sympy.matrices import MatrixBase

_MAX_SOURCE = 4096
_MAX_NODES = 256
_MAX_DEPTH = 32
_MAX_RESULT_BITS = 332_200  # 100000 decimal digits
_MAX_DIGITS = 65_536  # the reply cap in bytes
_MAX_BITS = (10**_MAX_DIGITS).bit_length()
_SAFE_INTEGER = 2**53  # above it JSON numbers lose digits in some clients
_TOO_LONG = "result has more than 65536 digits; pass digits for a decimal"
MAX_ITEMS = 1024
_notes: ContextVar[list | None] = ContextVar("notes", default=None)
sys.set_int_max_str_digits(_MAX_DIGITS)  # print exact integers up to the cap


def _integer_like(value: Any) -> bool:
    if isinstance(value, bool | Basic):
        return False
    if isinstance(value, int):
        return True
    return type(value).__name__ == "mpz"


def _as_int(value: Any) -> int:
    return int(value)


def symbol_name(name: str) -> str:
    if name != name.strip() or not name:
        raise ValueError(f"invalid symbol name '{name[:32]}'")
    name = unicodedata.normalize("NFKC", name)
    if name.startswith("_") or len(name) > 64 or not name.isidentifier():
        raise ValueError(f"invalid symbol name '{name[:32]}'")
    return name


def ordinary_symbol(name: str) -> Symbol:
    name = symbol_name(name)
    if name.endswith("_"):
        raise ValueError("wildcards cannot be used as variables")
    if name in FUNCTIONS or name in _CONSTANTS:
        raise ValueError(f"'{name}' is not a free variable")
    return Symbol(name)


def _numeric(value: Any) -> Any:
    if isinstance(value, bool | BooleanAtom):
        return Integer(bool(value))
    return value


def _undefined(value: Any) -> bool:
    if isinstance(value, list):
        return any(_undefined(item) for item in value)
    return isinstance(value, Basic) and value.has(S.ComplexInfinity, S.NaN)


def _checked(value: Any) -> Any:
    if _undefined(value):
        raise ValueError("undefined result, such as division by zero")
    return value


class UncertainDomain(ValueError):
    """An operation cannot safely use an expression's original domain."""


def _note_nonzero(value: Any) -> None:
    """Record the expression whose zeros are excluded, before cancellation."""
    zero = getattr(value, "is_zero", None)
    if zero is None and getattr(value, "is_number", False):
        zero = simplify(value).is_zero
        if zero is None:
            raise UncertainDomain("cannot establish a nonzero argument")
    if zero is True:
        raise ValueError("undefined result, such as division by zero")
    notes = _notes.get()
    if notes is not None and zero is None:
        notes.append(value)


def _divisors(n: Any, *args: Any) -> Any:
    if n == 0:
        raise ValueError("zero has infinitely many divisors")
    return divisors(n, *args)


def strict_number(value: Any, digits: int) -> Any:
    maxn = max(50, digits * 4)
    last: Exception | None = None
    while maxn <= max(400, digits * 40, 4000):
        try:
            return _checked(N(value, digits, maxn=maxn, strict=True))
        except PrecisionExhausted as exc:
            last = exc
            maxn *= 2
    raise ValueError("could not compute the requested digits") from last


def _round(value: Any) -> Any:
    return floor(value + S.Half)


def _rem(value: Any, modulus: Any) -> Any:
    if value.is_real is not True or modulus.is_real is not True:
        raise ValueError("rem needs real numbers")
    if modulus.is_zero:
        raise ValueError("division by zero")
    quotient = value / modulus
    return value - modulus * sign(quotient) * floor(Abs(quotient))


def _degrees(value: Any) -> Any:
    return 180 * value / pi


def _radians(value: Any) -> Any:
    return pi * value / 180


FUNCTIONS: dict[str, Callable] = {
    "abs": Abs,
    "Abs": Abs,
    "min": Min,
    "Min": Min,
    "max": Max,
    "Max": Max,
    "round": _round,
    "rem": _rem,
    "degrees": _degrees,
    "radians": _radians,
    "sqrt": sqrt,
    "cbrt": cbrt,
    "root": root,
    "real_root": real_root,
    "exp": exp,
    "log": log,
    "floor": floor,
    "ceiling": ceiling,
    "sign": sign,
    "sin": sin,
    "cos": cos,
    "tan": tan,
    "cot": cot,
    "sec": sec,
    "csc": csc,
    "asin": asin,
    "acos": acos,
    "atan": atan,
    "acot": acot,
    "asec": asec,
    "acsc": acsc,
    "atan2": atan2,
    "sinh": sinh,
    "cosh": cosh,
    "tanh": tanh,
    "coth": coth,
    "sech": sech,
    "csch": csch,
    "asinh": asinh,
    "acosh": acosh,
    "atanh": atanh,
    "acoth": acoth,
    "asech": asech,
    "acsch": acsch,
    "re": re,
    "im": im,
    "arg": arg,
    "conjugate": conjugate,
    "factorial": factorial,
    "binomial": binomial,
    "fibonacci": fibonacci,
    "lucas": lucas,
    "catalan": catalan,
    "Mod": Mod,
    "gcd": gcd,
    "lcm": lcm,
    "isprime": isprime,
    "prime": prime,
    "nextprime": nextprime,
    "prevprime": prevprime,
    "primepi": primepi,
    "totient": totient,
    "divisors": _divisors,
    "CRootOf": CRootOf,
    "factorint": factorint,
    "divisor_sigma": divisor_sigma,
    "perfect_power": perfect_power,
    "gamma": gamma,
    "loggamma": loggamma,
    "digamma": digamma,
    "zeta": zeta,
    "dirichlet_eta": dirichlet_eta,
    "polylog": polylog,
    "erf": erf,
    "erfc": erfc,
    "erfi": erfi,
    "Ei": Ei,
    "li": li,
    "Si": Si,
    "Ci": Ci,
    "Shi": Shi,
    "Chi": Chi,
    "fresnelc": fresnelc,
    "fresnels": fresnels,
    "besselj": besselj,
    "bessely": bessely,
    "besseli": besseli,
    "besselk": besselk,
    "airyai": airyai,
    "airybi": airybi,
    "diff": diff,
    "Piecewise": Piecewise,
    "Eq": Eq,
    "Ne": Ne,
    "Lt": Lt,
    "Le": Le,
    "Gt": Gt,
    "Ge": Ge,
    "And": And,
    "Or": Or,
    "Not": Not,
    "Xor": Xor,
    "Nand": Nand,
    "Nor": Nor,
    "Implies": Implies,
    "Interval": Interval,
    "FiniteSet": FiniteSet,
    "Range": Range,
    "Union": Union,
    "Intersection": Intersection,
    "Complement": Complement,
    "ProductSet": ProductSet,
    "ImageSet": ImageSet,
    "Lambda": Lambda,
    "Point": Point,
    "Point2D": Point,
    "Point3D": Point3D,
    "Line": Line,
    "Line2D": Line,
    "Line3D": Line,
    "Segment": Segment,
    "Segment2D": Segment,
    "Segment3D": Segment,
    "Circle": Circle,
    "Triangle": Triangle,
    "Polygon": Polygon,
}

_CONSTANTS: dict[str, Basic] = {
    "pi": pi,
    "E": E,
    "I": S.ImaginaryUnit,
    "oo": oo,
    "GoldenRatio": GoldenRatio,
    "EulerGamma": EulerGamma,
    "Catalan": Catalan,
    "Reals": Reals,
    "Integers": Integers,
    "Naturals": Naturals,
    "Naturals0": Naturals0,
    "Complexes": Complexes,
    "EmptySet": EmptySet,
    "UniversalSet": S.UniversalSet,
}

_COMPARE = {
    ast.Eq: Eq,
    ast.NotEq: Ne,
    ast.Lt: Lt,
    ast.LtE: Le,
    ast.Gt: Gt,
    ast.GtE: Ge,
}


def _name(name: str, declared: Mapping[str, Function]) -> Any:
    name = symbol_name(name)
    if name in declared:
        raise ValueError(f"'{name}' is a function; call it as {name}(x)")
    if name in _CONSTANTS:
        return _CONSTANTS[name]
    if name in FUNCTIONS:
        raise ValueError(f"'{name}' is a function; call it as {name}(argument)")
    if name.endswith("_"):
        return Wild(name.rstrip("_"))
    return Symbol(name)


def _power(base: Any, exponent: Any) -> Any:
    exact = isinstance(base, Rational) and isinstance(exponent, Integer)
    if exact and exponent.is_nonnegative:
        growth = int(exponent) * (base.p.bit_length() + base.q.bit_length())
        if growth > _MAX_RESULT_BITS:
            raise ValueError("result would exceed 100000 digits")
    return base**exponent


def _binary(op: ast.operator, left: Any, right: Any) -> Any:
    match op:
        case ast.Add():
            return _checked(_numeric(left) + _numeric(right))
        case ast.Sub():
            return _checked(_numeric(left) - _numeric(right))
        case ast.Mult():
            return _checked(_numeric(left) * _numeric(right))
        case ast.Div() | ast.FloorDiv():
            right = _numeric(right)
            if getattr(right, "is_zero", None) is True:
                raise ValueError("division by zero")
            _note_nonzero(right)
            if isinstance(op, ast.FloorDiv):
                return _checked(_numeric(left) // right)
            return _checked(_numeric(left) / right)
        case ast.Pow():
            if getattr(right, "is_negative", None) is True:
                _note_nonzero(_numeric(left))
            return _checked(_power(_numeric(left), _numeric(right)))
        case ast.Mod():
            _note_nonzero(_numeric(right))
            return _checked(Mod(_numeric(left), _numeric(right)))
        case ast.BitAnd():
            return And(left, right)
        case ast.BitOr():
            return Or(left, right)
        case _:
            raise ValueError(f"unsupported operator: {type(op).__name__}")


def _call(name: str, args: list[Any], declared: Mapping[str, Function]) -> Any:
    function = declared.get(name, FUNCTIONS.get(name))
    if function is None:
        raise ValueError(f"unknown function '{name}'")
    try:
        # SymPy drops a third integer silently
        if function in (gcd, lcm):
            if not args or (len(args) == 1 and args[0] == []):
                raise ValueError("needs an argument")
            if len(args) == 1 and isinstance(args[0], list):
                return _checked(function(args[0]))
            return _checked(reduce(function, args))
        if function in (Min, Max) and not args:
            raise ValueError("needs an argument")
        if function is log and args:
            _note_nonzero(args[0])
            if len(args) == 2:
                _note_nonzero(args[1])
                _note_nonzero(args[1] - 1)
        elif function in (Mod, _rem) and len(args) == 2:
            if function is Mod and args[1] == 0:
                raise ValueError("Modulo by zero")
            _note_nonzero(args[1])
        elif function in (tan, sec) and args:
            _note_nonzero(cos(args[0]))
        elif function in (cot, csc) and args:
            _note_nonzero(sin(args[0]))
        elif function in (atanh, acoth) and args:
            _note_nonzero(1 - args[0] ** 2)
        result = function(*args)
    except Exception as exc:
        detail = " ".join(str(exc).split())[:200] or type(exc).__name__
        raise ValueError(f"{name}: {detail}") from exc
    if _integer_like(result):
        result = Integer(_as_int(result))
    return Integer(result) if type(result) is int else _checked(result)


def parse(
    source: str,
    declared: Mapping[str, Function] | None = None,
    restrictions: list | None = None,
) -> Any:
    """Build the SymPy object for expression text."""
    if not source.strip():
        raise ValueError("empty expression")
    if len(source) > _MAX_SOURCE:
        raise ValueError(f"expression exceeds {_MAX_SOURCE} characters")
    declared = declared or {}
    token = _notes.set(restrictions)
    try:
        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"invalid expression: {exc.msg}") from exc
        except ValueError as exc:  # literal beyond Python's integer digit limit
            raise ValueError(f"invalid expression: {exc}") from exc
        nodes = _MAX_NODES

        def build(node: ast.expr, depth: int) -> Any:
            nonlocal nodes
            nodes -= 1
            if nodes < 0:
                raise ValueError(f"expression exceeds {_MAX_NODES} nodes")
            if depth > _MAX_DEPTH:
                raise ValueError(
                    f"expression nests deeper than {_MAX_DEPTH} levels"
                )
            match node:
                case ast.Constant(bool() as value):
                    return S.true if value else S.false
                case ast.Constant(int() as value):
                    return Integer(value)
                case ast.Constant(float()):
                    return Rational(ast.get_source_segment(source, node))
                case ast.Name(id=name):
                    return _name(name, declared)
                case ast.UnaryOp(ast.USub(), operand):
                    return _checked(-_numeric(build(operand, depth + 1)))
                case ast.UnaryOp(ast.UAdd(), operand):
                    return _checked(+_numeric(build(operand, depth + 1)))
                case ast.UnaryOp(ast.Invert(), operand):
                    return Not(build(operand, depth + 1))
                case ast.BinOp(left, op, right):
                    return _binary(
                        op, build(left, depth + 1), build(right, depth + 1)
                    )
                case ast.Compare(_, [op], [right]):
                    return _COMPARE[type(op)](
                        build(node.left, depth + 1), build(right, depth + 1)
                    )
                case ast.Compare():
                    raise ValueError("chained comparisons are not supported")
                case ast.Tuple(elts) | ast.List(elts):
                    return [build(item, depth + 1) for item in elts]
                case ast.Call(ast.Name(id=name), args, []):
                    before = (
                        len(restrictions) if restrictions is not None else 0
                    )
                    values = [build(arg, depth + 1) for arg in args]
                    if (
                        name == "Piecewise"
                        and restrictions is not None
                        and len(restrictions) != before
                    ):
                        # An inactive branch cannot exclude a valid solution.
                        raise UncertainDomain(
                            "cannot verify branch-specific restrictions"
                        )
                    return _call(name, values, declared)
                case _:
                    raise ValueError(
                        f"unsupported syntax: {type(node).__name__}"
                    )

        return _checked(build(tree.body, 0))
    finally:
        _notes.reset(token)


def _decimal(value: int) -> str:
    if value.bit_length() > _MAX_BITS:
        raise ValueError(_TOO_LONG)
    return str(value)


def text(value: Any, digits: int | None = None) -> Any:
    """Render one scalar: exact text, or decimal text with `digits` digits."""
    if _integer_like(value):
        value = _as_int(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return _decimal(value)
    if not isinstance(value, Basic):
        return value
    if isinstance(value, BooleanAtom):
        return bool(value)
    if value.is_number and digits is not None:
        return str(strict_number(value, digits))
    try:
        return str(value)
    except ValueError:  # an integer past the digit limit
        raise ValueError(_TOO_LONG) from None


def _sequence(items: Any, digits: int | None) -> list[Any]:
    items = list(items)
    if len(items) > MAX_ITEMS:
        raise ValueError(
            f"result has {len(items)} items; the limit is {MAX_ITEMS}"
        )
    return [render(item, digits) for item in items]


def render(value: Any, digits: int | None = None) -> Any:
    """Turn SymPy objects into JSON data: strings, numbers, lists and bools."""
    match value:
        case BooleanAtom() | bool():
            return bool(value)
        case MatrixBase():
            return [
                [text(entry, digits) for entry in row] for row in value.tolist()
            ]
        case Interval():
            return {
                "left": text(value.start, digits),
                "right": text(value.end, digits),
                "left_open": bool(value.left_open),
                "right_open": bool(value.right_open),
            }
        case FiniteSet():
            return _sequence(value.args, digits)
        case Range():
            try:
                size: Any = value.size
            except ValueError:  # symbolic bounds have no size
                size = None
            if size is not None and size.is_Integer and size <= MAX_ITEMS:
                return _sequence(value, digits)
            return {
                "start": text(value.start, digits),
                "stop": text(value.stop, digits),
                "step": text(value.step, digits),
                "count": text(size, digits),
            }
        case dict():
            return {
                str(key): render(item, digits) for key, item in value.items()
            }
        case list() | tuple() | set() | frozenset() | Tuple():
            if isinstance(value, set | frozenset):
                value = sorted(value, key=default_sort_key)
            return _sequence(value, digits)
        case _ if _integer_like(value):
            value = _as_int(value)
            return (
                value
                if -_SAFE_INTEGER < value < _SAFE_INTEGER
                else _decimal(value)
            )
        case int():
            return (
                value
                if -_SAFE_INTEGER < value < _SAFE_INTEGER
                else _decimal(value)
            )
        case Basic():
            return text(value, digits)
        case _:
            if type(value).__name__ in ("mpq", "MPQ"):
                return text(
                    Rational(int(value.numerator), int(value.denominator)),
                    digits,
                )
            return value
