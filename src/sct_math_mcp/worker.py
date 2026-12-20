"""Run every tool call in a killable child with a wall deadline."""

import asyncio
import json
import sys
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from multiprocessing import get_context
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from weakref import WeakKeyDictionary

DEADLINE = 5.0
MEMORY = 768 * 1024 * 1024
REPLY_LIMIT = 64 * 1024

Worker = tuple[BaseProcess, Connection]
_worker: Worker | None = None
_queue: ThreadPoolExecutor = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="sct-math"
)
_locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    WeakKeyDictionary()
)


def _lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _locks[loop] = lock
    return lock


class Failure(Exception):
    """Message for the client; the server reports it as a tool error."""


class OutOfMemory(Failure):
    """The child must exit after this failure."""


def _implementations() -> dict[str, Callable]:
    from . import numeric, structures, symbolic

    return {
        "calculate": numeric.calculate,
        "statistics": numeric.statistics,
        "number_theory": numeric.number_theory,
        "rewrite": symbolic.rewrite,
        "inspect_expression": symbolic.inspect,
        "solve": symbolic.solve,
        "ode": symbolic.ode,
        "calculus": symbolic.calculus,
        "polynomial": symbolic.polynomial,
        "format_expression": symbolic.format_expression,
        "matrix": structures.matrix,
        "sets": structures.sets,
        "logic": structures.logic,
        "geometry": structures.geometry,
    }


def _message(exc: Exception) -> str:
    return " ".join(str(exc).split())[:300] or exc.__class__.__name__


def _dumps(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode()


def _evaluate(tools: dict[str, Callable], name: str, arguments: dict) -> tuple:
    try:
        payload = tools[name](**arguments)
        if len(_dumps(payload)) > REPLY_LIMIT:
            raise Failure("Reply exceeds 64 KiB; narrow the query")
        return "ok", payload
    except MemoryError:
        raise OutOfMemory("out of memory; simplify the request") from None
    except Failure:
        raise
    except Exception as exc:
        raise Failure(_message(exc)) from exc


def _serve(connection: Connection) -> None:
    """Child: answer calls until the parent closes the pipe."""
    sys.stdout = sys.stderr  # stdout carries the protocol in the parent
    try:
        import resource

        if sys.platform == "linux":
            hard = resource.getrlimit(resource.RLIMIT_AS)[1]
            cap = (
                MEMORY if hard == resource.RLIM_INFINITY else min(MEMORY, hard)
            )
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    except ImportError:
        pass
    tools = _implementations()
    while True:
        try:
            name, arguments = connection.recv()
        except EOFError:
            return
        try:
            reply = _evaluate(tools, name, arguments)
        except OutOfMemory as exc:
            connection.send(("error", str(exc)))
            return
        except Failure as exc:
            reply = ("error", str(exc))
        connection.send(reply)


def _start() -> Worker:
    context = get_context("spawn")
    parent, child = context.Pipe(duplex=True)
    process = context.Process(target=_serve, args=(child,), daemon=True)
    process.start()
    child.close()
    return process, parent


def _dispose(worker: Worker) -> None:
    _, connection = worker
    connection.close()
    with suppress(ValueError):  # another exchange may dispose of it first
        worker[0].join()
        worker[0].close()


def _exchange(worker: Worker, name: str, arguments: dict) -> dict:
    _, connection = worker
    try:
        connection.send((name, arguments))
        kind, payload = connection.recv()
    except (EOFError, OSError) as exc:
        _dispose(worker)
        # A failed send retains the pickler's exported BytesIO buffer in
        # its traceback. Do not keep that buffer alive in the retry future.
        raise exc.with_traceback(None) from None
    if kind == "error":
        raise Failure(payload)
    return payload


def _stop(worker: Worker) -> None:
    global _worker
    if _worker is worker:
        _worker = None
    with suppress(ValueError):  # the exchange may have disposed of it
        worker[0].kill()  # the exchange thread disposes the rest on EOF


async def call(name: str, arguments: dict) -> dict:
    """Send one call to the worker, restarting it once if it died."""
    global _worker
    async with _lock():
        for attempt in (1, 2):
            if _worker is None:
                _worker = _start()
            worker = _worker
            pending: Future = _queue.submit(_exchange, worker, name, arguments)
            try:
                result = await asyncio.wait_for(
                    asyncio.wrap_future(pending), DEADLINE
                )
                break
            except asyncio.CancelledError:
                if pending.running():
                    _stop(worker)
                raise
            except TimeoutError:  # an OSError subclass, so it must come first
                if pending.running():
                    _stop(worker)
                raise Failure(f"{name} exceeded {DEADLINE:g} s and was stopped")
            except EOFError, OSError:
                if _worker is worker:
                    _worker = None
                if attempt == 2:
                    raise Failure(
                        "math worker stopped; retry the call"
                    ) from None
        if len(_dumps(result)) > REPLY_LIMIT:
            raise Failure("Reply exceeds 64 KiB; narrow the query")
        return result


def close() -> None:
    """Stop the worker when the server transport ends."""
    global _worker
    worker, _worker = _worker, None
    if worker is not None:
        # Let an idle child see EOF and run its exit handlers. Bound shutdown
        # even if the child is still evaluating a request.
        process, connection = worker
        connection.close()
        with suppress(ProcessLookupError, ValueError):
            process.join(timeout=1)
            if process.is_alive():
                process.kill()
        _dispose(worker)
