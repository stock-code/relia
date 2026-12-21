"""check-server: probe a remote policy server before a session, without torch or lerobot.

Two protocols:
- http:// or https://: POST one observation as a JSON object; the reply is a JSON object with
  "actions" (or "action"), a list of numbers or of lists of numbers.
- ws:// or wss://: OpenPI's WebsocketPolicyServer (openpi-client's WebsocketClientPolicy): on
  connect the server sends its metadata, then each message is one msgpack observation and the
  reply is msgpack with "actions"; numpy arrays travel as {__ndarray__, data, dtype, shape}; a
  text frame is the server's traceback. Needs websockets and msgpack (the [server] extra).

What breaks a session silently: a round trip slower than the time the robot takes to play one
action chunk (openpi #1104: the arm stalls between chunks), NaN or Inf actions, an action shape
that changes between calls, and a server that returns the same actions whatever it sees.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
import urllib.error
import urllib.request

import numpy as np

SYNTHETIC = {"state": [0.0] * 6, "prompt": "relia check-server probe"}
INSTALL = 'pip install "relia-robotics[server]" (websockets and msgpack)'


class ServerError(Exception):
    """The server could not be probed: unreachable, timed out, an error reply, a bad answer."""


# ---- probes ---------------------------------------------------------------------------------


def _to_arrays(v):
    """JSON lists -> numpy arrays: whole numbers 0..255 in 3+ dims are an image (uint8), any
    other list of numbers float32; strings and dicts pass through."""
    if isinstance(v, dict):
        return {k: _to_arrays(x) for k, x in v.items()}
    if isinstance(v, list):
        try:
            a = np.asarray(v)
        except ValueError:
            return [_to_arrays(x) for x in v]
        if a.dtype.kind in "iu" and a.ndim >= 3 and a.size and a.min() >= 0 and a.max() <= 255:
            return a.astype(np.uint8)
        if a.dtype.kind in "iuf":
            return a.astype(np.float32)
        return [_to_arrays(x) for x in v]
    return v


def _perturb(v, rng):
    if isinstance(v, dict):
        return {k: _perturb(x, rng) for k, x in v.items()}
    if isinstance(v, np.ndarray) and v.dtype == np.uint8:
        return ((v.astype(np.int16) + int(rng.integers(1, 32))) % 256).astype(np.uint8)
    if isinstance(v, np.ndarray) and v.dtype.kind == "f":
        scale = np.maximum(1.0, np.abs(v)) * 0.05
        return (v + rng.uniform(-1, 1, v.shape) * scale).astype(v.dtype)
    return v


def _has_numbers(v) -> bool:
    if isinstance(v, dict):
        return any(_has_numbers(x) for x in v.values())
    return isinstance(v, np.ndarray) and v.size > 0


def probes(base: dict | None, count: int, seed: int = 0) -> list[dict]:
    """count observations: base (or a small synthetic one) with every numeric array nudged
    differently, so each probe is a distinct input. Deterministic for a seed."""
    rng = np.random.default_rng(seed)
    obs = _to_arrays(base if base is not None else SYNTHETIC)
    return [_perturb(obs, rng) for _ in range(count)]


# ---- transports -----------------------------------------------------------------------------


def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


class Http:
    name = "http-json"
    metadata = None

    def __init__(self, url: str, timeout: float):
        self.url, self.timeout = url, timeout

    def infer(self, obs: dict) -> dict:
        body = json.dumps(_jsonable(obs)).encode()
        req = urllib.request.Request(
            self.url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:300].decode(errors="replace").strip()
            raise ServerError(f"the server answered HTTP {exc.code}: {detail}") from None
        except TimeoutError:  # socket.timeout is TimeoutError since Python 3.10
            raise ServerError(f"timed out after {self.timeout:g} s") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ServerError(f"timed out after {self.timeout:g} s") from None
            raise ServerError(f"could not reach {self.url}: {exc.reason}") from None
        try:
            got = json.loads(raw)
        except ValueError:
            raise ServerError(f"the reply is not JSON: {raw[:120]!r}") from None
        if not isinstance(got, dict):
            raise ServerError("the reply is not a JSON object")
        return got

    def close(self) -> None:
        pass


def _ws_modules():
    try:
        import msgpack
        import websockets.sync.client as client
    except ImportError:
        return None
    return msgpack, client


def _pack_array(obj):
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "VOc":
            raise ValueError(f"unsupported dtype {obj.dtype}")
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str,
                b"shape": obj.shape}  # fmt: skip
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(obj) -> bytes:
    """msgpack with numpy arrays as openpi-client's msgpack_numpy packs them."""
    import msgpack

    return msgpack.packb(obj, default=_pack_array)


def unpackb(data: bytes):
    import msgpack

    return msgpack.unpackb(data, object_hook=_unpack_array)


class OpenPIWebsocket:
    name = "openpi-ws"

    def __init__(self, url: str, timeout: float):
        mods = _ws_modules()
        if mods is None:
            raise ServerError(f"a ws:// server needs websockets and msgpack: {INSTALL}")
        _, client = mods
        self.timeout = timeout
        self._stack = contextlib.ExitStack()
        try:
            self.ws = self._stack.enter_context(
                client.connect(url, compression=None, max_size=None, open_timeout=timeout)
            )
            self.metadata = self._recv("the server's metadata")
        except ServerError:
            raise
        except TimeoutError:
            raise ServerError(f"timed out after {timeout:g} s connecting to {url}") from None
        except OSError as exc:
            raise ServerError(f"could not reach {url}: {exc}") from None
        except Exception as exc:  # websockets' InvalidURI / InvalidHandshake / InvalidStatus
            raise ServerError(f"could not open a websocket to {url}: {exc}") from None

    def _recv(self, what: str):
        try:
            msg = self.ws.recv(timeout=self.timeout)
        except TimeoutError:
            raise ServerError(f"timed out after {self.timeout:g} s waiting for {what}") from None
        except Exception as exc:  # ConnectionClosed after the server's traceback
            raise ServerError(f"the connection closed waiting for {what}: {exc}") from None
        if isinstance(msg, str):
            raise ServerError(f"the server sent an error instead of {what}: {msg.strip()[-400:]}")
        try:
            return unpackb(msg)
        except Exception as exc:
            raise ServerError(f"{what} is not msgpack: {exc}") from None

    def infer(self, obs: dict) -> dict:
        try:
            self.ws.send(packb(obs))
        except Exception as exc:
            raise ServerError(f"could not send an observation: {exc}") from None
        got = self._recv("actions")
        if not isinstance(got, dict):
            raise ServerError("the reply is not a msgpack map")
        return got

    def close(self) -> None:
        try:
            self._stack.close()
        except Exception:  # closing a broken connection
            pass


def connect(url: str, timeout: float):
    if url.startswith(("http://", "https://")):
        return Http(url, timeout)
    if url.startswith(("ws://", "wss://")):
        return OpenPIWebsocket(url, timeout)
    raise ValueError(f"{url}: give an http://, https://, ws:// or wss:// URL")


# ---- the check ------------------------------------------------------------------------------


def _actions(reply: dict) -> np.ndarray:
    raw = reply.get("actions", reply.get("action"))
    if raw is None:
        keys = ", ".join(map(str, list(reply)[:8])) or "nothing"
        raise ServerError(f"the reply has no actions (keys: {keys})")
    try:
        a = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        raise ServerError("the actions are not numbers (or not a rectangular array)") from None
    if a.size == 0:
        raise ServerError("the actions are empty")
    return a


def percentiles(ms: list[float]) -> dict:
    a = np.asarray(ms)
    out = {f"p{q}": round(float(np.percentile(a, q)), 2) for q in (50, 95, 99)}
    return {**out, "max": round(float(a.max()), 2)}


def run(
    url: str,
    n: int = 10,
    warmup: int = 2,
    obs: dict | None = None,
    timeout: float = 10.0,
    deadline_ms: float | None = None,
    sensitivity: bool = True,
    transport=None,
) -> dict:
    """Probe the server: warmup calls not timed, then n timed calls with distinct inputs.
    Raises ServerError when it can't be probed; otherwise returns the report (verdict ok or
    failed, with problems)."""
    t = transport or connect(url, timeout)
    try:
        sent = probes(obs, warmup + n)
        for o in sent[:warmup]:
            _actions(t.infer(o))
        times, outs = [], []
        for o in sent[warmup:]:
            start = time.perf_counter()
            reply = t.infer(o)
            times.append((time.perf_counter() - start) * 1000)
            outs.append(_actions(reply))
    finally:
        t.close()
    lat = percentiles(times)
    problems = []
    if deadline_ms is not None and lat["p95"] > deadline_ms:
        problems.append(
            f"p95 round trip {lat['p95']:.1f} ms is over the {deadline_ms:.1f} ms deadline: the "
            "robot finishes a chunk before the next one arrives, so it stalls or stutters"
        )
    bad = sum(int(not np.all(np.isfinite(a))) for a in outs)
    if bad:
        problems.append(f"{bad} of {n} replies have NaN or Inf actions")
    shapes = sorted({a.shape for a in outs})
    if len(shapes) > 1:
        problems.append(
            "the action shape changes between calls: " + ", ".join(str(list(s)) for s in shapes)
        )
    distinct = len({(a.shape, a.tobytes()) for a in outs})
    varied = _has_numbers(sent[0]) and n >= 2
    if sensitivity and varied and distinct == 1:
        problems.append(
            f"the same actions came back for all {n} different observations: the policy is not "
            "reading its input (a frozen or placeholder server, or inputs it ignores). Use "
            "--no-sensitivity if that is expected"
        )
    return {
        "url": url, "transport": t.name, "server_metadata": _plain(t.metadata),
        "calls": n, "warmup": warmup, "latency_ms": lat, "deadline_ms": deadline_ms,
        "action_shape": list(shapes[0]) if len(shapes) == 1 else None,
        "distinct_outputs": distinct, "sensitivity_checked": bool(sensitivity and varied),
        "synthetic_probe": obs is None, "verdict": "failed" if problems else "ok",
        "problems": problems,
    }  # fmt: skip


def _plain(v):
    """Server metadata as JSON: bytes keys decoded, arrays as lists, NaN as None."""
    if v is None:
        return None
    if isinstance(v, dict):
        return {(k.decode() if isinstance(k, bytes) else str(k)): _plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray | np.generic):
        return _plain(v.tolist())
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


SCHEMES = ("http://", "https://", "ws://", "wss://")


def settings(url, n, warmup, fps, chunk_size, deadline_ms, timeout, obs_path, prefix=""):
    """Check the options of a server probe: (deadline in ms or None, observation or None).
    PREFIX names the flags (--n or --server-n). Bad options raise ValueError."""
    from pathlib import Path

    if not url.startswith(SCHEMES):
        raise ValueError(f"{url}: give an http://, https://, ws:// or wss:// URL")
    if n < 2:
        raise ValueError(f"--{prefix}n needs at least 2 timed calls")
    if warmup < 0:
        raise ValueError("--warmup must be 0 or more")
    if (fps is None) != (chunk_size is None):
        raise ValueError("--fps and --chunk-size go together: the deadline is chunk_size / fps")
    if deadline_ms is not None and fps is not None:
        raise ValueError("give either --deadline-ms or --fps with --chunk-size, not both")
    named = {"fps": fps, "chunk-size": chunk_size, "deadline-ms": deadline_ms,
             f"{prefix}timeout": timeout}  # fmt: skip
    for name, v in named.items():
        if v is not None and v <= 0:
            raise ValueError(f"--{name} must be above 0")
    deadline = chunk_size / fps * 1000 if fps is not None else deadline_ms
    if not obs_path:
        return deadline, None
    try:
        obs = json.loads(Path(obs_path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"--{prefix}obs {obs_path}: could not read a JSON observation: {exc}"
        ) from None
    if not isinstance(obs, dict):
        raise ValueError(f"--{prefix}obs {obs_path}: the observation must be a JSON object")
    return deadline, obs


def failure(url: str, exc: ServerError, obs, prefix: str = "") -> str:
    """Why the server could not be probed; with relia's synthetic observation, the hint to send
    a real one (a server that rejects it may accept its own inputs)."""
    hint = (
        "; relia sent its small synthetic observation: pass "
        f"--{prefix}obs FILE with one real observation for this policy"
        if obs is None and not str(exc).startswith(("could not reach", "a ws://"))
        else ""
    )
    return f"{url}: {exc}{hint}"


def lines(rep: dict, prefix: str = "") -> list[str]:
    lat = rep["latency_ms"]
    out = [
        f"check-server {rep['url']} ({rep['transport']}): {rep['calls']} timed calls after "
        f"{rep['warmup']} warm-up",
        f"latency: p50 {lat['p50']:.1f} ms, p95 {lat['p95']:.1f} ms, p99 {lat['p99']:.1f} ms, "
        f"max {lat['max']:.1f} ms (n={rep['calls']}; from {rep['calls']} calls the p95 and p99 "
        "are close to the slowest call)",
    ]
    if rep["deadline_ms"] is None:
        out.append("deadline: no deadline given (--fps and --chunk-size, or --deadline-ms)")
    else:
        ok = lat["p95"] <= rep["deadline_ms"]
        out.append(f"deadline: {rep['deadline_ms']:.1f} ms; p95 is {'within' if ok else 'over'} it")
    shape = rep["action_shape"]
    out.append(
        f"actions: shape {shape if shape is not None else 'changes'}, "
        f"{rep['distinct_outputs']} distinct outputs for {rep['calls']} different inputs"
        + ("" if rep["sensitivity_checked"] else " (input sensitivity not checked)")
    )
    if rep["synthetic_probe"]:
        out.append(
            f"probe: relia's small synthetic observation; pass --{prefix}obs FILE with one real "
            "observation to time the real input size"
        )
    out.append("Verdict: OK" if rep["verdict"] == "ok" else "Verdict: FAILED")
    out.extend(f"- {p}" for p in rep["problems"])
    return out
