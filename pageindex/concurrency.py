"""Client-side concurrency throttling for PageIndex's LLM calls.

PageIndex fans out LLM calls via `asyncio.gather` with no limit — one call per node in
`generate_summaries_for_structure`, recursive child processing in `process_large_node_recursively`,
and the TOC title/appearance checks. On rate-limited endpoints (OpenAI/Anthropic/NVIDIA NIM/Vertex
preview tiers) this instantly floods the API and triggers HTTP 429. This module bounds the number
of *concurrent* async LLM calls with a semaphore, applied INSIDE `llm_acompletion` so EVERY gather
site is throttled at the source (not just a hand-picked few).

The semaphore is keyed by the running event loop: PageIndex can be driven from multiple worker
threads (each with its own loop), and an `asyncio.Semaphore` is bound to the loop that created it,
so a single process-global semaphore would raise when reused across loops.
"""
import asyncio

_max_concurrent: int = 5
_sems: "dict[int, asyncio.Semaphore]" = {}


def set_max_concurrent(n: int) -> None:
    """Set the max number of concurrent async LLM calls. Call before building an index. Loops not
    yet seen pick up the new size on first use."""
    global _max_concurrent
    if n and int(n) > 0:
        _max_concurrent = int(n)
        _sems.clear()                       # next acquire per loop rebuilds at the new size


def get_max_concurrent() -> int:
    return _max_concurrent


def _sem_for_running_loop() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _sems.get(id(loop))
    if sem is None:                         # created before any await -> race-free within a loop
        sem = asyncio.Semaphore(_max_concurrent)
        _sems[id(loop)] = sem
    return sem


class concurrency_guard:
    """`async with` guard bounding concurrency to the per-loop semaphore. Held only for the
    in-flight API call, so it is released during backoff sleeps (other calls can proceed)."""

    async def __aenter__(self):
        self._sem = _sem_for_running_loop()
        await self._sem.acquire()
        return self

    async def __aexit__(self, *exc):
        self._sem.release()
        return False
