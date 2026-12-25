"""check-server --concurrency N: the same server with N clients asking at once.

One robot at a time can look healthy while two are not: a server that answers one request after
another makes the second wait for the first (openpi #1104), and one that mixes up its requests
hands a robot the actions meant for another, valid in shape and wrong (the failure openpi #1111
describes for a client shared between threads).

The clients go in rounds, as robots on one server do: in each round every client sends one
observation, the first at once and each next one STAGGER_MS later. Every client has its own
connection, because neither OpenPI's websocket nor GR00T's REQ socket numbers its requests, so one
connection carries one request at a time. A client shared by several threads is the caller's own
code and is not tested here."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from relia.checks.server_check import ServerError, _actions, connect, percentiles, shown_error

MAX_CLIENTS = 64
CONNECTIONS = {
    "http-json": "each request on its own HTTP connection; relia's JSON encoding is not timed "
    "here, unlike with one client",
    "openpi-ws": "one websocket per client: a connection carries one request at a time",
    "groot-zmq": "one REQ socket per client: a socket carries one request at a time, and GR00T's "
    "server answers one request after another",
}
GIVE_UP = 3  # failures in a row after which a client stops: each can cost a whole timeout


class _Client:
    """One connection, opened again after a failure (a websocket or REQ socket is then no use)."""

    def __init__(self, url: str, timeout: float) -> None:
        self.url, self.timeout, self.failed = url, timeout, 0
        self.pool = ThreadPoolExecutor(1)  # its own thread: a ZeroMQ socket must stay in one
        self.link = None

    def open(self) -> None:
        if self.link is None:
            self.link = connect(self.url, self.timeout)

    def ask(self, obs: bytes, at: float) -> tuple[float | None, np.ndarray | None, str | None]:
        """(milliseconds, actions, error) of one call sent at time AT. OBS is already
        encoded, so the time is the server's and the network's, not relia's."""
        if self.failed >= GIVE_UP:
            return None, None, "not sent: this client had failed several times in a row"
        try:
            self.open()
            time.sleep(max(0.0, at - time.perf_counter()))
            start = time.perf_counter()
            reply = self.link.infer(obs)
            ms = (time.perf_counter() - start) * 1000
            got = _actions(reply)
        except (ServerError, OSError) as exc:
            self.failed += 1
            self.close()
            return None, None, shown_error(self.url, exc)
        self.failed = 0
        return ms, got, None

    def close(self) -> None:
        if self.link is not None:
            self.link.close()
            self.link = None

    def stop(self) -> None:
        self.pool.submit(self.close).result()
        self.pool.shutdown()


def probe(
    url: str,
    sent: list[bytes],
    alone: list[np.ndarray],
    again: list[np.ndarray],
    clients: int,
    stagger_ms: float,
    timeout: float,
    deadline_ms: float | None,
    transport: str,
) -> dict:
    """len(SENT) rounds of CLIENTS overlapping calls with encoded observations. ALONE holds the
    reply to each observation when it was sent by itself, AGAIN the replies to the first of them
    sent by itself once more: a server that repeats itself there must also do so here. The report
    entry, with its problems under "problems"."""
    team = [_Client(url, timeout) for _ in range(clients)]
    calls = []  # (client, observation, ms, actions, error)
    try:
        for c in [c.pool.submit(c.open) for c in team]:  # connecting is not part of a call
            c.exception()  # a refused connection is tried again, and counted, by the first call
        for r in range(len(sent)):
            start = time.perf_counter() + 0.005  # every thread is waiting by then
            order = [(r + k) % len(sent) for k in range(clients)]  # another observation each
            jobs = [c.pool.submit(c.ask, sent[i], start + k * stagger_ms / 1000)
                    for k, (c, i) in enumerate(zip(team, order, strict=True))]  # fmt: skip
            calls += [(k, i, *j.result()) for k, (i, j) in enumerate(zip(order, jobs, strict=True))]
    finally:
        for c in team:
            c.stop()
    return judge(calls, alone, again, clients, stagger_ms, deadline_ms, transport)


def judge(calls, alone, again, clients, stagger_ms, deadline_ms, transport) -> dict:
    ok = [c for c in calls if c[4] is None]
    errors = [c[4] for c in calls if c[4] is not None]
    n, times = len(calls), [c[2] for c in ok]
    out = {
        "clients": clients, "stagger_ms": stagger_ms, "calls": n, "failed_calls": len(errors),
        "errors": sorted(set(errors))[:3], "connections": CONNECTIONS[transport],
        "latency_ms": percentiles(times) if times else None,
        "deadline_misses": None if deadline_ms is None else sum(t > deadline_ms for t in times),
        "per_client": [], "replies_checked": False, "mixed_up": 0, "changed": 0,
    }  # fmt: skip
    for k in range(clients):
        mine = [c[2] for c in ok if c[0] == k]
        out["per_client"].append({
            "client": k + 1, "answered": len(mine),
            "p95": percentiles(mine)["p95"] if mine else None,
            "deadline_misses": None if deadline_ms is None else sum(t > deadline_ms for t in mine),
        })  # fmt: skip
    problems = []
    if errors:
        problems.append(
            f"{len(errors)} of {n} calls failed with {clients} clients at once, though the server "
            f"answered every call from one: {errors[0]}"
        )
    if times and deadline_ms is not None and out["latency_ms"]["p95"] > deadline_ms:
        problems.append(
            f"with {clients} clients at once p95 is {out['latency_ms']['p95']:.1f} ms, over the "
            f"{deadline_ms:.1f} ms deadline ({out['deadline_misses']} of {len(times)} replies "
            "late): the server can't keep that many robots supplied"
        )
    shape = alone[0].shape
    odd = sorted({c[3].shape for c in ok} - {a.shape for a in alone})
    if odd:
        problems.append(
            f"with {clients} clients at once the action shape changes: "
            + ", ".join(str(list(s)) for s in odd) + f" instead of {list(shape)}"
        )  # fmt: skip
    if bad := sum(not np.all(np.isfinite(c[3])) for c in ok):
        problems.append(f"{bad} of {len(ok)} replies to overlapping calls have NaN or Inf actions")
    out.update(_replies(ok, alone, again))
    if out["mixed_up"]:
        problems.append(
            f"{out['mixed_up']} of {len(ok)} overlapping calls got the actions for another "
            "observation: a robot would play another robot's chunk, with no error"
        )
    if out["changed"]:
        problems.append(
            f"{out['changed']} of {len(ok)} overlapping calls got other actions than the same "
            "observation gets alone, from a server that repeats itself when asked one at a time: "
            "requests disturb each other"
        )
    return {**out, "problems": problems}


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    """Equal but for rounding."""
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=1e-3, atol=1e-4, equal_nan=True))


def _gap(a: np.ndarray, b: np.ndarray) -> float:
    """The largest difference between two replies; infinite between shapes or with NaN."""
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("inf")
    return float(np.abs(a - b).max())


def _replies(ok: list, alone: list, again: list) -> dict:
    """Whether each overlapping reply belongs to its own observation."""

    def skip(why: str) -> dict:
        return {"replies_checked": False, "replies_reason": why}

    if any(_same(a, b) for i, a in enumerate(alone) for b in alone[i + 1 :]):
        return skip("different observations got the same actions, so a mix-up would not show")
    if not all(_same(a, b) for a, b in zip(alone, again, strict=False)):
        # a policy that samples its actions never repeats itself: only an exact copy of a reply
        # given to another observation can be told from a fresh one
        seen: dict[bytes, int] = {}
        copies = 0
        for _, i, _, got, _ in ok:
            copies += seen.setdefault(got.tobytes(), i) != i
        return {**skip("the server gives the same observation different actions each time, as a "
                       "policy that samples does, so only exact copies were looked for"),
                "mixed_up": copies}  # fmt: skip
    # A server that batches overlapping requests may round them a little differently: a reply is
    # its own observation's while it is nearer to that one's than to where another's could begin.
    near = min(_gap(a, b) for i, a in enumerate(alone) for b in alone[i + 1 :]) / 2
    mixed = changed = 0
    for _, i, _, got, _ in ok:
        if _same(got, alone[i]) or _gap(got, alone[i]) < near:
            continue
        if any(_same(got, a) or _gap(got, a) < near for a in alone):
            mixed += 1
        else:
            changed += 1
    return {"replies_checked": True, "mixed_up": mixed, "changed": changed}
