"""Picklable top-level timeout worker for LiveBench AMPS_Hard on Windows (spawn).

LiveBench's built-in `run_with_timeout` defines a nested closure `wrapper` which
cannot be pickled under Windows multiprocessing's default `spawn` start method.
"""
from __future__ import annotations

from multiprocessing import Process, Queue
from typing import Any, Callable


def _amps_worker(func: Callable[..., Any], args: tuple[Any, ...], queue: Queue) -> None:  # type: ignore[type-arg]
    try:
        result = func(*args)
        queue.put(result)
    except Exception as exc:
        queue.put(exc)


def run_with_timeout(func: Callable[..., Any], args: tuple[Any, ...] = (), timeout: float = 8) -> Any:
    queue: Queue = Queue()  # type: ignore[type-arg]
    process = Process(target=_amps_worker, args=(func, args, queue))
    process.start()
    process.join(timeout)

    if process.is_alive():
        process.terminate()
        process.join(timeout=2.0)
        queue.close()
        queue.join_thread()
        raise TimeoutError("Operation timed out")

    try:
        try:
            result = queue.get(timeout=1.0)
        except Exception as exc:
            raise RuntimeError(f"AMPS_Hard worker exited (code={process.exitcode}) without returning a result") from exc
    finally:
        queue.close()
        queue.join_thread()
    if isinstance(result, Exception):
        raise result
    return result
