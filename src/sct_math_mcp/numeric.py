"""Scalar evaluation, descriptive statistics and number theory."""

import re
import string
from collections import Counter
from math import isfinite, isqrt

from sympy import (
    Integer,
    Rational,
    divisor_sigma,
    divisors,
    factorint,
    gcd,
    ilcm,
    isprime,
    nextprime,
    perfect_power,
    prevprime,
    prime,
    primepi,
    sqrt,
    totient,
)
from sympy.ntheory.digits import digits as places

from .expressions import parse, render, text

_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d{1,3})?$")


def calculate(expression: str, digits: int | None = None) -> dict:
    return {"value": render(parse(expression), digits)}


def _exact(number: float | str) -> Rational:
    if isinstance(number, bool):
        raise TypeError("numbers must be finite")
    if isinstance(number, str):
        if not _NUMBER.fullmatch(number):
            raise ValueError("invalid number")
        return Rational(number)
    if isinstance(number, float):
        if not isfinite(number):
            raise ValueError("numbers must be finite")
        return Rational(repr(number))
    return Integer(number)


def _to_base(n: int, base: int) -> str:
    alphabet = string.digits + string.ascii_lowercase
    sign = "-" if n < 0 else ""
    # SymPy returns [base, most significant digit, ..., least significant]
    return sign + "".join(alphabet[d] for d in places(abs(n), base)[1:])


def statistics(
    operation: str,
    numbers: list[float | str],
    digits: int | None = None,
    sample: bool = False,
) -> dict:
    values = [_exact(number) for number in numbers]
    total = sum(values, Integer(0))
    match operation:
        case "sum":
            return {"value": text(total, digits)}
        case "min":
            return {"value": text(min(values), digits)}
        case "max":
            return {"value": text(max(values), digits)}
        case "mean":
            return {"value": text(total / len(values), digits)}
        case "median":
            ordered = sorted(values)
            middle = len(ordered) // 2
            if len(ordered) % 2:
                return {"value": text(ordered[middle], digits)}
            return {
                "value": text(
                    (ordered[middle - 1] + ordered[middle]) / 2, digits
                )
            }
        case "mode":
            counts = Counter(values)
            best = max(counts.values())
            modes = sorted(
                value for value, count in counts.items() if count == best
            )
            return {
                "modes": [text(value, digits) for value in modes],
                "count": best,
            }
        case "count":
            return {"value": len(values)}
        case "variance" | "stdev":
            divisor = len(values) - 1 if sample else len(values)
            if divisor < 1:
                raise ValueError("sample variance needs at least two numbers")
            mean = total / len(values)
            spread = sum((value - mean) ** 2 for value in values) / divisor
            if operation == "stdev":
                spread = sqrt(spread)
            return {"value": text(spread, digits)}


def number_theory(
    operation: str,
    n: int | None = None,
    m: int | None = None,
    base: int | None = None,
    numeral: str | None = None,
) -> dict:
    if operation in ("to_base", "from_base") and base is None:
        raise ValueError(f"{operation} needs base")
    if operation == "from_base":
        if numeral is None:
            raise ValueError("from_base needs numeral")
        return {"result": str(int(numeral, base))}
    if n is None:
        raise ValueError(f"{operation} needs n")
    if n < 0 and operation != "to_base":
        raise ValueError("n must not be negative")
    if operation in ("gcd", "lcm", "divisor_sum") and m is None:
        raise ValueError(f"{operation} needs m")
    match operation:
        case "is_prime":
            result = isprime(n)
        case "nth_prime":
            result = int(prime(n))
        case "next_prime":
            result = int(nextprime(n))
        case "prev_prime":
            result = int(prevprime(n))
        case "prime_count":
            result = int(primepi(n))
        case "factorize":
            result = factorint(n)
        case "divisors":
            if n == 0:
                raise ValueError("zero has infinitely many divisors")
            result = divisors(n)
        case "divisor_sum":
            result = int(divisor_sigma(n, m))
        case "totient":
            result = int(totient(n))
        case "gcd":
            result = int(gcd(n, m))
        case "lcm":
            result = int(ilcm(n, m))
        case "is_square":
            result = isqrt(n) ** 2 == n
        case "perfect_power":
            result = perfect_power(n)
        case "to_base":
            return {"result": _to_base(n, base)}
    return {"result": render(result)}
