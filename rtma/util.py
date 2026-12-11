from __future__ import annotations

import asyncio
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypeVar

T = TypeVar("T")

_T0 = time.perf_counter()


def now_ms() -> float:
    """Monotonic process clock in milliseconds (high resolution)."""
    return (time.perf_counter() - _T0) * 1000.0


def hires_timer() -> None:
    """Windows rounds sleeps and wait timeouts up to its 15.6 ms timer tick by
    default, which adds jitter to every asyncio hop on the latency path. Ask
    for 1 ms (a no-op elsewhere)."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:  # pragma: no cover
            pass


def power_source() -> str:
    """'AC', 'battery' or 'unknown'. On battery a laptop throttles the CPU, so
    benchmark results record it."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _SPS(ctypes.Structure):
                _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("pct", ctypes.c_ubyte),
                            ("saver", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]

            s = _SPS()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
                return {0: "battery", 1: "AC"}.get(s.ac, "unknown")
        else:
            from pathlib import Path

            online = [p.read_text().strip() for p in Path("/sys/class/power_supply").glob("A*/online")]
            if online:
                return "AC" if "1" in online else "battery"
    except Exception:  # pragma: no cover
        pass
    return "unknown"


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s.%(msecs)03d %(levelname).1s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpcore", "uvicorn.access", "PIL", "phonemizer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class SerialExecutor:
    """A single worker thread. Jobs run strictly in submission order, which
    keeps stateful native engines (ASR streams, TTS voices) single-threaded
    while keeping the asyncio event loop free."""

    def __init__(self, name: str):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)

    async def run(self, fn: Callable[..., T], *args: Any) -> T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, fn, *args)

    def submit(self, fn: Callable[..., T], *args: Any):
        return self._pool.submit(fn, *args)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class Gate:
    """An async latch used to hold back speculative output until the end of
    the user's turn is confirmed. ``wait`` returns True when opened, False if
    the gate was discarded (speculation failed)."""

    def __init__(self, opened: bool = False):
        self._ev = asyncio.Event()
        self._ok = opened
        self.opened_at: float | None = now_ms() if opened else None
        if opened:
            self._ev.set()

    @property
    def is_open(self) -> bool:
        return self._ev.is_set() and self._ok

    def open(self) -> None:
        if not self._ev.is_set():
            self._ok = True
            self.opened_at = now_ms()
            self._ev.set()

    def discard(self) -> None:
        if not self._ev.is_set():
            self._ok = False
            self._ev.set()

    async def wait(self) -> bool:
        await self._ev.wait()
        return self._ok


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(values: list[float]) -> dict[str, float]:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": round(sum(vals) / len(vals), 1),
        "p50": round(percentile(vals, 50), 1),
        "p90": round(percentile(vals, 90), 1),
        "p95": round(percentile(vals, 95), 1),
        "min": round(min(vals), 1),
        "max": round(max(vals), 1),
    }
