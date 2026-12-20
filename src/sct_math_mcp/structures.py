"""Matrices, sets, logic and geometry."""

from itertools import combinations

from sympy import (
    Abs,
    Matrix,
    S,
    Symbol,
    diag,
    eye,
    ones,
    randMatrix,
    satisfiable,
    simplify,
    zeros,
)
from sympy.core.containers import Tuple
from sympy.core.relational import Relational
from sympy.geometry.entity import GeometryEntity
from sympy.geometry.line import Line2D
from sympy.logic.boolalg import BooleanAtom, BooleanFunction
from sympy.sets.sets import Set

from .expressions import parse, render, text


def _matrix(rows: list[list[str]] | None) -> Matrix:
    if not rows:
        raise ValueError("this operation needs rows")
    return Matrix([[parse(entry) for entry in row] for row in rows])


def matrix(
    operation: str,
    rows: list[list[str]] | None = None,
    other: list[list[str]] | None = None,
    vector: list[str] | None = None,
    size: int | None = None,
    elements: list[str] | None = None,
    seed: int | None = None,
) -> dict:
    match operation:
        case "identity":
            result = eye(size)
        case "zeros":
            result = zeros(size)
        case "ones":
            result = ones(size)
        case "random":
            result = randMatrix(size, size, seed=seed)
        case "diagonal":
            if not elements:
                raise ValueError("diagonal needs elements")
            result = diag(*[parse(element) for element in elements])
        case _:
            result = _matrix(rows)
            match operation:
                case "add":
                    result = result + _matrix(other)
                case "multiply":
                    result = result * _matrix(other)
                case "solve":
                    if not vector:
                        raise ValueError("solve needs vector")
                    if result.rows != result.cols:
                        raise ValueError("solve needs a square matrix")
                    column = Matrix([[parse(entry)] for entry in vector])
                    result = result.LUsolve(column)
                case "inverse":
                    result = result.inv()
                case "transpose":
                    result = result.T
                case "determinant":
                    return {"result": text(result.det())}
                case "rank":
                    return {"result": result.rank()}
                case "nullspace":
                    return {"result": [render(v) for v in result.nullspace()]}
                case "eigenvalues":
                    values = {
                        text(k): int(v) for k, v in result.eigenvals().items()
                    }
                    return {"result": values}
                case "eigenvectors":
                    found = [
                        {
                            "value": text(value),
                            "multiplicity": int(count),
                            "vectors": [render(v) for v in vectors],
                        }
                        for value, count, vectors in result.eigenvects()
                    ]
                    return {"result": found}
                case "lu":
                    lower, upper, swaps = result.LUdecomposition()
                    return {
                        "L": render(lower),
                        "U": render(upper),
                        "swaps": len(swaps),
                        "permutation": [list(pair) for pair in swaps],
                    }
    return {"result": render(result)}


def sets(
    operation: str, expression: str, element: str = "", other: str = ""
) -> dict:
    target = parse(expression)
    if not isinstance(target, Set):
        raise TypeError("expression is not a set")
    match operation:
        case "evaluate":
            return {"result": render(target)}
        case "contains":
            item = parse(element)
            if isinstance(item, list):
                item = Tuple(*item)  # a tuple literal, as in a product set
            return {"result": render(target.contains(item))}
        case "is_subset":
            return {"result": render(target.is_subset(parse(other)))}


def logic(operation: str, expression: str) -> dict:
    formula = parse(expression)
    if not isinstance(
        formula, BooleanAtom | BooleanFunction | Relational | Symbol
    ):
        raise TypeError("expression is not a logical formula")
    formula = simplify(formula)
    match operation:
        case "evaluate":
            return {"result": render(formula)}
        case "satisfiable":
            if formula.atoms(Relational):
                # the solver would treat each comparison as a free flag
                raise ValueError("satisfiable needs propositions; use solve")
            model = satisfiable(formula)
            if model is True or model is S.true:
                return {"satisfiable": True, "model": {}}
            assignment = model or {}
            return {
                "satisfiable": bool(model),
                "model": {
                    text(key): bool(value)
                    for key, value in assignment.items()
                    if not isinstance(key, BooleanAtom | bool)
                },
            }


def _parallel(left, right) -> bool | None:
    a = _member(left, "direction").args
    b = _member(right, "direction").args
    if len(a) != len(b):
        raise ValueError("directions must have the same dimension")
    # All 2x2 minors must vanish, including for spatial lines.
    unknown = False
    for i, j in combinations(range(len(a)), 2):
        zero = simplify(a[i] * b[j] - a[j] * b[i]).is_zero
        if zero is False:
            return False
        if zero is None:
            unknown = True
    return None if unknown else True


def geometry(operation: str, expression: str, other: str = "") -> dict:
    shape = parse(expression)
    if not isinstance(shape, GeometryEntity):
        raise TypeError("expression is not a geometric object")
    match operation:
        case "construct":
            return {"result": str(shape)}
        case "area":
            return {"result": text(Abs(_member(shape, "area")))}
        case "perimeter":
            name = (
                "perimeter" if hasattr(shape, "perimeter") else "circumference"
            )
            return {"result": text(Abs(_member(shape, name)))}
        case "length":
            return {"result": text(Abs(_member(shape, "length")))}
        case "distance":
            target = parse(other)
            if isinstance(shape, Line2D) and isinstance(target, Line2D):
                parallel = _parallel(shape, target)
                if parallel is None:
                    return {"result": None}
                if not parallel:
                    return {"result": "0"}
                target = target.p1  # parallel lines keep one distance
            return {"result": text(_member(shape, "distance")(target))}
        case "intersection":
            found = shape.intersection(parse(other))
            if not isinstance(found, list):
                found = [found]  # identical objects return one entity
            return {"result": [str(s) for s in found]}
        case "is_parallel":
            return {"result": _parallel(shape, parse(other))}


def _member(shape: GeometryEntity, name: str) -> object:
    if not hasattr(shape, name):
        raise ValueError(f"{type(shape).__name__} has no {name}")
    return getattr(shape, name)
