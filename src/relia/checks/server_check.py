"""check-server: probe a remote policy server before a session, without torch or lerobot.

Three protocols:
- http:// or https://: POST one observation as a JSON object; the reply is a JSON object with
  "actions" (or "action"), a list of numbers or of lists of numbers.
- ws:// or wss://: OpenPI's WebsocketPolicyServer (openpi-client's WebsocketClientPolicy): on
  connect the server sends its metadata, then each message is one msgpack observation and the
  reply is msgpack with "actions"; numpy arrays travel as {__ndarray__, data, dtype, shape}; a
  text frame is the server's traceback. Needs websockets and msgpack (the [server] extra).
- zmq://host:port: Isaac-GR00T's PolicyServer (gr00t/policy/server_client.py): ZeroMQ REQ/REP on
  tcp://host:port, msgpack requests {"endpoint": "ping" | "get_modality_config" | "get_action",
  "data": {"observation", "options"}}; get_action replies (action dict of arrays, info), an
  error as {"error": ...}. Arrays travel in msgpack_numpy's layout {nd, type, kind, shape, data}
  or as {__ndarray_class__, as_npy}; object arrays would be unpickled, so they are refused
  unread, as GR00T's own client does. A server started with --api-token gets the token from
  RELIA_SERVER_TOKEN on every request. Needs pyzmq and msgpack (the [server] extra).

What breaks a session silently: a round trip slower than the time the robot takes to play one
action chunk (openpi #1104: the arm stalls between chunks), NaN or Inf actions, an action shape
that changes between calls, and a server that returns the same actions whatever it sees.

A list of consecutive observations also measures the jump from each chunk to the next. One
observation can't: replies to it all start at the same moment, so a healthy policy that moves
"jumps" back to the start of its chunk every time.
"""

from __future__ import annotations

import contextlib
import errno
import http.client
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from relia.core.cards import endpoint
from relia.core.install import install_hint

SYNTHETIC = {"state": [0.0] * 6, "prompt": "relia check-server probe"}
# A protected server's token, read from the environment only (never argv, never printed):
# GR00T's --api-token, OpenPI's api_key (Authorization: Api-Key), HTTP Authorization: Bearer.
TOKEN_ENV = "RELIA_SERVER_TOKEN"
SPAN_FLOOR = 0.05  # a constant dimension's span: this share of the widest one
STATS_MARGIN = 0.25  # how far past the training range, as a share of its span, still passes
STEP_FLOOR = 0.05  # chunk jumps: a joint's step counts as at least this share of the widest one's
REST_FLOOR = 0.002  # ... and this share of the joint's own largest action (an arm holding still)
ONE_OBS = "it needs a list of consecutive observations, one per chunk"


class ServerError(Exception):
    """The server could not be probed: unreachable, timed out, an error reply, a bad answer."""


class NoHorizon(ServerError):
    """--fps without --chunk-size, and the reply has no one chunk horizon to take."""


class NotUp(ServerError):
    """Nothing answers at the address yet: a server still loading looks like this, so --wait
    tries again. Any answer, even a refusal, is a plain ServerError: waiting can't change it."""


def _starting(exc: BaseException | str | None) -> bool:
    """True for what a port shows while its server is starting: refused, dropped (a container's
    port proxy accepts first), no route or no connection yet. Not a bad name or certificate."""
    return isinstance(exc, ConnectionError | TimeoutError | EOFError) or (
        isinstance(exc, OSError)
        and exc.errno in (errno.EHOSTUNREACH, errno.ENETUNREACH, errno.EHOSTDOWN)
    )


def _shown(url: str) -> str:
    """The URL for a message: no user, password or query (they can hold secrets)."""
    try:
        return endpoint(url)
    except ValueError:  # a port or host that can't be read
        return url.split("://")[0] + "://(not a valid URL)"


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


def probes(base: dict | list | None, count: int, seed: int = 0) -> list[dict]:
    """count observations: base (or a small synthetic one) with every numeric array nudged
    differently, so each probe is a distinct input. Deterministic for a seed. A list goes out in
    its order and unchanged, after the warm-up calls, which get its first observation."""
    if isinstance(base, list):
        real = [_to_arrays(o) for o in base]
        return [real[0]] * (count - len(real)) + real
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


def _token() -> str | None:
    """RELIA_SERVER_TOKEN, outer whitespace stripped. A control character inside it (a pasted
    newline) would make the HTTP library raise with the header, token and all, in the message:
    refused here, without printing it."""
    token = (os.environ.get(TOKEN_ENV) or "").strip()
    if any(ord(c) < 32 or ord(c) == 127 for c in token):
        raise ServerError(f"{TOKEN_ENV} holds a control character (a pasted newline?): fix it")
    return token or None


class _SameHostRedirects(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but the Authorization header goes only to the host it was meant for."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        old, to = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        if new is not None and (to.netloc, to.scheme) != (old.netloc, old.scheme):
            new.remove_header("Authorization")  # another host, or https down to http
        return new


def _auth_hint(token: str | None) -> str:
    """What to do about a server that refused relia's credentials."""
    if not token:
        return f" (the server wants a token: set {TOKEN_ENV} to it)"
    return f" ({TOKEN_ENV} does not match the token the server wants)"


def _redact(text: str, token: str | None) -> str:
    """A server may echo the credentials it got; the token is never printed."""
    return text.replace(token, "***") if token else text


class Http:
    """POST JSON; RELIA_SERVER_TOKEN, when set, goes as Authorization: Bearer <token>."""

    name = "http-json"
    metadata = None

    def __init__(self, url: str, timeout: float):
        self.url, self.timeout, self.token = url, timeout, _token()

    def pack(self, obs: dict) -> bytes:
        return json.dumps(_jsonable(obs)).encode()

    def infer(self, obs: dict | bytes) -> dict:
        body = obs if isinstance(obs, bytes) else self.pack(obs)
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            opener = urllib.request.build_opener(_SameHostRedirects)
            with opener.open(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as exc:  # redact first: a cut could split the token
            body = exc.read()[:4096].decode(errors="replace").strip()
            detail = _redact(body, self.token)[:300]
            hint = _auth_hint(self.token) if exc.code in (401, 403) else ""
            raise ServerError(f"the server answered HTTP {exc.code}: {detail}{hint}") from None
        except TimeoutError:  # socket.timeout is TimeoutError since Python 3.10
            raise ServerError(f"timed out after {self.timeout:g} s") from None
        except urllib.error.URLError as exc:  # before the request was sent
            if isinstance(exc.reason, TimeoutError):
                raise NotUp(f"timed out after {self.timeout:g} s") from None
            kind = NotUp if _starting(exc.reason) else ServerError
            raise kind(f"could not reach {self.url}: {exc.reason}") from None
        except ConnectionError as exc:  # accepted, then dropped without an answer
            raise NotUp(f"could not reach {self.url}: {exc}") from None
        except http.client.InvalidURL:
            raise ServerError(
                f"the URL's host or port can't be read (a password goes in {TOKEN_ENV}, not in "
                "the URL)"
            ) from None
        except http.client.HTTPException as exc:  # cut off in the reply, or no HTTP at all
            raise ServerError(
                f"the connection broke before the whole reply came ({type(exc).__name__})"
            ) from None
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
            raise ServerError(
                f"a ws:// server needs websockets and msgpack: {install_hint('server')}"
            )
        _, client = mods
        self.timeout = timeout
        self._stack = contextlib.ExitStack()
        token = _token()  # as openpi-client's api_key: Authorization: Api-Key <token>
        headers = {"Authorization": f"Api-Key {token}"} if token else None
        try:
            self.ws = self._stack.enter_context(
                client.connect(
                    url,
                    compression=None,
                    max_size=None,
                    open_timeout=timeout,
                    additional_headers=headers,
                )
            )
            self.metadata = self._recv("the server's metadata")
        except ServerError:
            raise
        except TimeoutError:
            raise NotUp(f"timed out after {timeout:g} s connecting to {url}") from None
        except OSError as exc:
            kind = NotUp if _starting(exc) else ServerError
            raise kind(f"could not reach {url}: {exc}") from None
        except Exception as exc:  # websockets' InvalidURI / InvalidHandshake / InvalidStatus
            if _starting(exc.__cause__):  # InvalidMessage: dropped before any HTTP answer
                raise NotUp(f"could not reach {url}: the connection was dropped") from None
            status = getattr(getattr(exc, "response", None), "status_code", None)
            hint = _auth_hint(token) if status in (401, 403) else ""
            msg = _redact(str(exc), token)
            raise ServerError(f"could not open a websocket to {url}: {msg}{hint}") from None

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

    def pack(self, obs: dict) -> bytes:
        return packb(obs)

    def infer(self, obs: dict | bytes) -> dict:
        try:
            self.ws.send(obs if isinstance(obs, bytes) else self.pack(obs))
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


def _zmq_modules():
    try:
        import msgpack
        import zmq
    except ImportError:
        return None
    return msgpack, zmq


def zmq_address(url: str) -> str:
    """zmq://host:port -> tcp://host:port, GR00T's socket address. ValueError otherwise."""
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        port = None
    if not (parts.hostname and port) or parts.path.strip("/") or parts.query:
        raise ValueError(f"{url}: write zmq://host:port (the GR00T server's --host and --port)")
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    return f"tcp://{host}:{port}"


def _refuse(what: str):
    raise ServerError(
        f"refused {what} from the server: decoding it would unpickle what the server sent, "
        "which can run code (GR00T's own client refuses it too)"
    )


def _groot_encode(obj):
    """msgpack_numpy's layout for numpy values, never pickle."""
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject or obj.dtype.kind == "V":
            raise TypeError(f"can't send a {obj.dtype} array")
        a = np.ascontiguousarray(obj)
        return {b"nd": True, b"type": a.dtype.str, b"kind": b"", b"shape": list(a.shape),
                b"data": a.tobytes()}  # fmt: skip
    if isinstance(obj, np.generic):
        return {b"nd": False, b"type": obj.dtype.str, b"data": obj.tobytes()}
    return obj


def _groot_decode(obj):
    """Arrays in msgpack_numpy's layout or as .npy bytes; anything that needs pickle refused."""
    if obj.get("__ndarray_class__", obj.get(b"__ndarray_class__")):
        payload = obj.get("as_npy", obj.get(b"as_npy"))
        if not isinstance(payload, bytes):
            raise ServerError("an array in the reply has no as_npy bytes")
        import io

        try:
            return np.load(io.BytesIO(payload), allow_pickle=False)
        except ValueError:
            _refuse("an object array (.npy)")
    if b"nd" in obj:
        kind, descr = obj.get(b"kind"), obj.get(b"type")
        if kind in (b"O", "O") or kind in (b"V", "V") or not isinstance(descr, str | bytes):
            _refuse("an object or structured array")
        dtype = np.dtype(descr.decode() if isinstance(descr, bytes) else descr)
        if dtype.hasobject:
            _refuse("an object array")
        try:
            if obj[b"nd"] is True:
                return np.ndarray(buffer=obj[b"data"], dtype=dtype, shape=obj[b"shape"])
            return np.frombuffer(obj[b"data"], dtype=dtype)[0]
        except (KeyError, TypeError, ValueError) as exc:
            raise ServerError(f"a malformed array in the reply: {exc}") from None
    return obj


def groot_packb(obj) -> bytes:
    import msgpack

    return msgpack.packb(obj, default=_groot_encode)


def groot_unpackb(data: bytes):
    import msgpack

    return msgpack.unpackb(data, object_hook=_groot_decode, raw=False)


class _NoReply(ServerError):
    pass


class GrootZmq:
    name = "groot-zmq"

    def __init__(self, url: str, timeout: float, ping_timeout: float | None = None):
        mods = _zmq_modules()
        if mods is None:
            raise ServerError(f"a zmq:// server needs pyzmq and msgpack: {install_hint('server')}")
        _, self.zmq = mods
        self.addr, self.timeout = zmq_address(url), timeout
        self.token = _token()
        self.ctx = self.zmq.Context()
        self.sock = self.ctx.socket(self.zmq.REQ)
        first = timeout if ping_timeout is None else ping_timeout
        ms, ping_ms = max(1, int(timeout * 1000)), max(1, int(first * 1000))
        for opt, v in ((self.zmq.LINGER, 0), (self.zmq.RCVTIMEO, ping_ms),
                       (self.zmq.SNDTIMEO, ping_ms)):  # fmt: skip
            self.sock.setsockopt(opt, v)
        try:
            self.sock.connect(self.addr)
            try:
                ping = self._call({"endpoint": "ping"}, "a reply to ping")
            except _NoReply:
                raise NotUp(
                    f"could not reach {self.addr}: no reply to ping within {first:.3g} s (is a "
                    "GR00T policy server running there?)"
                ) from None
            except ServerError as exc:
                raise ServerError(f"ping failed: {exc}") from None
            for opt in (self.zmq.RCVTIMEO, self.zmq.SNDTIMEO):
                self.sock.setsockopt(opt, ms)
            self.metadata = {"ping": ping}
            try:
                self.metadata["modality_config"] = self._call(
                    {"endpoint": "get_modality_config"}, "the modality config"
                )
            except _NoReply:
                raise
            except ServerError:  # optional: a policy without it answers an error
                pass
        except Exception:
            self.close()
            raise

    def _packed(self, request: dict) -> bytes:
        if self.token:  # as GR00T's PolicyClient: every request carries the server's --api-token
            request = {**request, "api_token": self.token}
        return groot_packb(request)

    def _call(self, request: dict | bytes, what: str):
        try:
            self.sock.send(request if isinstance(request, bytes) else self._packed(request))
            msg = self.sock.recv()
        except self.zmq.Again:
            raise _NoReply(f"timed out after {self.timeout:g} s waiting for {what}") from None
        except self.zmq.ZMQError as exc:
            raise ServerError(f"could not reach {self.addr}: {exc}") from None
        except TypeError as exc:
            raise ServerError(f"could not send the observation: {exc}") from None
        if msg == b"ERROR":
            raise ServerError(f"the server answered ERROR instead of {what}")
        try:
            got = groot_unpackb(msg)
        except ServerError:
            raise
        except Exception as exc:
            raise ServerError(f"{what} is not msgpack: {exc}") from None
        if isinstance(got, dict) and "error" in got:
            err = str(got["error"])[-400:]
            if "unauthorized" in err.lower():
                err += (
                    f" (the server was started with --api-token: set {TOKEN_ENV} to it)"
                    if not self.token
                    else f" ({TOKEN_ENV} does not match the server's --api-token)"
                )
            raise ServerError(f"server error: {err}")
        return got

    def pack(self, obs: dict) -> bytes:
        return self._packed(
            {"endpoint": "get_action", "data": {"observation": obs, "options": None}}
        )

    def infer(self, obs: dict | bytes) -> dict:
        try:
            body = obs if isinstance(obs, bytes) else self.pack(obs)
        except TypeError as exc:
            raise ServerError(f"could not send the observation: {exc}") from None
        reply = self._call(body, "actions")
        act = reply[0] if isinstance(reply, list | tuple) and reply else reply
        if not isinstance(act, dict) or not act:
            raise ServerError("the reply is not GR00T's (action dict, info)")
        try:
            parts = {str(k): np.asarray(v, dtype=np.float64) for k, v in act.items()}
        except (TypeError, ValueError):
            raise ServerError("the actions are not numbers (or not rectangular arrays)") from None
        self.metadata["action_keys"] = list(parts)
        lead = {a.shape[:-1] for a in parts.values() if a.ndim}
        if len(lead) != 1 or any(a.ndim == 0 for a in parts.values()):
            shapes = ", ".join(f"{k} {list(a.shape)}" for k, a in parts.items())
            raise ServerError(f"the action parts don't line up: {shapes}")
        return {"actions": np.concatenate(list(parts.values()), axis=-1)}

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.sock.close(linger=0)
        with contextlib.suppress(Exception):
            self.ctx.term()


def connect(url: str, timeout: float, ping_timeout: float | None = None):
    if url.startswith(("http://", "https://")):
        return Http(url, timeout)
    if url.startswith(("ws://", "wss://")):
        return OpenPIWebsocket(url, timeout)
    if url.startswith("zmq://"):
        return GrootZmq(url, timeout, ping_timeout)
    raise ValueError(f"{url}: give an http://, https://, ws://, wss:// or zmq:// URL")


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _http_up(url: str, timeout: float) -> None:
    """NotUp unless something answers HTTP at URL. A GET with no body: any status means up (405
    from a POST-only endpoint too), and so does a slow answer. An observation would not do: a
    server that refuses a big one before reading it breaks the send, which looks like not up."""
    try:
        urllib.request.build_opener(_NoRedirects).open(url, timeout=timeout).close()
    except urllib.error.HTTPError as exc:
        exc.close()
    except TimeoutError:  # connected, no answer yet: the calls that follow have their own say
        pass
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise NotUp(f"could not reach {url}: no connection within {timeout:g} s") from None
        kind = NotUp if _starting(exc.reason) else ServerError
        raise kind(f"could not reach {url}: {exc.reason}") from None
    except ConnectionError as exc:  # accepted, then dropped without an answer
        raise NotUp(f"could not reach {url}: {exc}") from None
    except (http.client.HTTPException, ValueError):  # an odd answer or URL: the calls say what
        pass


def connect_when_up(url: str, timeout: float, wait: float):
    """connect(), trying again for up to WAIT seconds while the server is not up (NotUp).
    Anything else fails at once."""
    begin, delay, told = time.monotonic(), 0.1, False
    while True:
        try:  # ZeroMQ connects to anything: only ping tells, so the wait bounds it
            left = begin + wait - time.monotonic()
            if url.startswith(("http://", "https://")):  # connect() opens nothing yet
                _http_up(url, timeout)
            return connect(url, timeout, ping_timeout=min(timeout, max(left, 0.1)))
        except NotUp as exc:
            waited = time.monotonic() - begin
            if wait - waited < 0.02:  # a timeout can fire a moment early: no sliver of a try
                raise NotUp(f"{exc}, after waiting {waited:.1f} s for it to start") from None
            if not told:  # a minute of silence looks like a hang
                print(f"relia: nothing at {_shown(url)} yet, waiting up to {wait:g} s for the "
                      "server to start", file=sys.stderr)  # fmt: skip
                told = True
            time.sleep(min(delay, wait - waited))
            delay = min(delay * 1.5, 1.0)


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
    obs: dict | list | None = None,
    timeout: float = 10.0,
    deadline_ms: float | None = None,
    sensitivity: bool = True,
    transport=None,
    bounds: dict | None = None,
    margin: float = STATS_MARGIN,
    wait: float = 0.0,
    fps: float | None = None,
    chunk_size: int | None = None,
    max_jump: float | None = None,
    clients: int = 1,
    stagger_ms: float = 0.0,
) -> dict:
    """Probe the server: warmup calls not timed, then n timed calls with distinct inputs. With
    WAIT, a server that is not up yet gets that many seconds to start (never timed). FPS with
    no DEADLINE_MS: the deadline is the reply's chunk horizon / fps (NoHorizon if it has none).
    A list OBS holds consecutive observations: one timed call each (N is not used), and the jumps
    between their chunks are measured; more than MAX_JUMP times the usual step fails.
    With CLIENTS above 1, that many then ask at once, STAGGER_MS apart (server_load).
    Raises ServerError when it can't be probed; otherwise returns the report (verdict ok or
    failed, with problems)."""
    if isinstance(obs, list):
        n = len(obs)
    t = transport or (connect_when_up(url, timeout, wait) if wait > 0 else connect(url, timeout))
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
        # does the server repeat itself? server_load needs to know, to match replies to requests
        again = [_actions(t.infer(o)) for o in sent[warmup:][:2]] if clients > 1 else []
    finally:
        t.close()
    lat = percentiles(times)
    shapes = sorted({a.shape for a in outs})
    played = chunk_size
    chunk_from = "given" if chunk_size is not None else None
    if fps is not None and deadline_ms is None and len(shapes) == 1:
        chunk_size, chunk_from = horizon(shapes[0]), "server reply"
        deadline_ms = chunk_size / fps * 1000
    problems = []
    if deadline_ms is not None and lat["p95"] > deadline_ms:
        problems.append(
            f"p95 round trip {lat['p95']:.1f} ms is over the {deadline_ms:.1f} ms deadline: the "
            "robot finishes a chunk before the next one arrives, so it stalls or stutters"
        )
    bad = sum(int(not np.all(np.isfinite(a))) for a in outs)
    if bad:
        problems.append(f"{bad} of {n} replies have NaN or Inf actions")
    if len(shapes) > 1:
        problems.append(
            "the action shape changes between calls: " + ", ".join(str(list(s)) for s in shapes)
        )
    distinct = len({(a.shape, a.tobytes()) for a in outs})
    varied = _has_numbers(sent[0]) and n >= 2
    if isinstance(obs, list):  # the same observation throughout: the same actions are right
        varied = varied and any(o != obs[0] for o in obs)
    if sensitivity and varied and distinct == 1:
        problems.append(
            f"the same actions came back for all {n} different observations: the policy is not "
            "reading its input (a frozen or placeholder server, or inputs it ignores). Use "
            "--no-sensitivity if that is expected"
        )
    if bounds and bounds.get("parts") and (t.metadata or {}).get("action_keys"):
        bounds = _by_keys(bounds, t.metadata["action_keys"])
    held = action_bounds(outs, bounds, margin, synthetic=obs is None) if bounds else None
    if held:
        problems.extend(held.pop("problems"))
    load = None
    if clients > 1:
        from relia.checks.server_load import probe

        # encoded once, up front: Python would do it for one client at a time, and a camera image
        # takes JSON longer than many servers take to answer
        packed = [t.pack(o) for o in sent[warmup:]]
        load = probe(url, packed, outs, again, clients, stagger_ms, timeout, deadline_ms, t.name)
        problems.extend(load.pop("problems"))
    if isinstance(obs, list):
        names = bounds["names"] if bounds else None
        jumps = {**chunk_jumps(outs, played, names), "limit": max_jump}
    else:
        jumps = {"checked": False, "reason": ONE_OBS, "limit": max_jump}
    if max_jump is not None:
        if jumps["checked"]:
            w = jumps["worst"]
            if w["ratio"] > max_jump:
                problems.append(
                    f"the actions jump between chunks: {w['name']} moves {w['jump_max']:.3g} from "
                    f"chunk {w['boundary']} to chunk {w['boundary'] + 1}, {w['ratio']:.1f}x its "
                    f"usual step inside a chunk ({w['usual_step']:.3g}); the limit is "
                    f"{max_jump:g}x"
                )
        elif not problems:  # a limit nothing was held to must not read as a pass
            raise ServerError(f"--max-boundary-jump could not be checked: {jumps['reason']}")
    return {
        "url": url, "transport": t.name, "server_metadata": _scrub(_plain(t.metadata)),
        "calls": n, "warmup": warmup, "latency_ms": lat, "deadline_ms": deadline_ms,
        "fps": fps, "chunk_size": chunk_size, "chunk_size_from": chunk_from,
        "action_shape": list(shapes[0]) if len(shapes) == 1 else None,
        "distinct_outputs": distinct, "sensitivity_checked": bool(sensitivity and varied),
        "synthetic_probe": obs is None, "verdict": "failed" if problems else "ok",
        "problems": problems, "chunk_jumps": jumps,
        **({"action_bounds": held} if held else {}),
        **({"concurrency": load} if load else {}),
    }  # fmt: skip


def chunk_jumps(outs: list, played: int | None = None, names: list | None = None) -> dict:
    """How far each action dimension moves from the last action played of one chunk to the first
    of the next, against its usual step inside a chunk. OUTS are replies to consecutive
    observations, PLAYED actions apart (default: the whole chunk). The usual step is the p95
    one, or STEP_FLOOR of the widest dimension's or REST_FLOOR of the dimension's own
    largest action if that is larger, so a joint that holds still doesn't fail on noise. `worst`
    is the dimension with the largest ratio, leaving out on/off ones (only two values, such as a
    binary gripper: a toggle is a whole-range step wherever it falls). Nothing to measure:
    checked False, with a reason."""

    def skip(why: str) -> dict:
        return {"checked": False, "reason": why}

    if len(outs) < 2:
        return skip("it needs at least two chunks")
    if len({a.shape for a in outs}) > 1:
        return skip("the action shape changes between calls")
    shape = outs[0].shape
    if len(shape) == 3 and shape[0] == 1:
        shape = shape[1:]
    if len(shape) == 1:
        return skip("the server sends one action per call, not a chunk")
    if len(shape) != 2:
        return skip(f"actions of shape {list(shape)} are not one chunk")
    m = min(shape[0], played or shape[0])
    if m < 2:
        return skip("the robot plays one action per call, not a chunk")
    a = np.stack([x.reshape(shape)[:m] for x in outs])
    if not np.all(np.isfinite(a)):
        return skip("the actions have NaN or Inf")
    dims = shape[1]
    steps = np.abs(np.diff(a, axis=1)).reshape(-1, dims)
    med, p95 = np.percentile(steps, 50, axis=0), np.percentile(steps, 95, axis=0)
    usual = np.maximum(p95, STEP_FLOOR * p95.max())
    usual = np.maximum(np.maximum(usual, REST_FLOOR * np.abs(a).max(axis=(0, 1))), 1e-6)
    jumps = np.abs(a[1:, 0] - a[:-1, -1])
    ratios = jumps.max(axis=0) / usual
    on_off = [len(np.unique(a[:, :, i])) == 2 for i in range(dims)]
    if all(on_off):
        return skip("every action dimension is on/off (only two values)")
    named = names is not None and len(names) == dims
    per = [
        {"index": i, "name": str(names[i]) if named else f"dimension {i}",
         "step_median": float(med[i]), "step_p95": float(p95[i]),
         "usual_step": float(usual[i]),
         "jump_max": float(jumps[:, i].max()), "ratio": round(float(ratios[i]), 2),
         "boundary": int(np.argmax(jumps[:, i])) + 1, "on_off": on_off[i]}
        for i in range(dims)
    ]  # fmt: skip
    worst = per[int(np.argmax(np.where(on_off, -1.0, ratios)))]
    return {"checked": True, "boundaries": len(outs) - 1, "played": int(m), "worst": worst,
            "per_dimension": per}  # fmt: skip


def jumps_text(j: dict) -> str:
    """The chunk-boundary line of the report (plain and Markdown say the same)."""
    w = j["worst"]
    off = [d["name"] for d in j["per_dimension"] if d["on_off"]]
    limit = "no limit set" if j["limit"] is None else f"the limit is {j['limit']:g}x"
    return (
        f"largest jump {w['ratio']:.1f}x the usual step, on {w['name']}: {w['jump_max']:.3g} from "
        f"chunk {w['boundary']} to chunk {w['boundary'] + 1}, against {w['usual_step']:.3g} inside "
        f"a chunk; {j['boundaries']} boundaries, {j['played']} actions played per chunk; {limit}"
        + (f"; on/off, not judged: {', '.join(off)}" if off else "")
    )


def horizon(shape: tuple) -> int:
    """The chunk horizon in a reply's action shape: (H, D) or (1, H, D). Anything else (one
    action, a batch of several, more axes) has no single horizon: NoHorizon."""
    if len(shape) == 2:
        return int(shape[0])
    if len(shape) == 3 and shape[0] == 1:
        return int(shape[1])
    raise NoHorizon(
        f"--fps without --chunk-size takes the chunk horizon from the reply, but its actions "
        f"have shape {list(shape)} (not [horizon, dim] or [1, horizon, dim]): pass --chunk-size "
        "N (the actions the robot plays per call) or --deadline-ms"
    )


def _by_keys(bounds: dict, keys: list) -> dict:
    """GR00T: the training range of the action parts the server sends, in its order (a model
    can predict a subset of the dataset's parts, in its own order). Unmatched keys: unchanged."""
    by = {p["key"]: p for p in bounds["parts"]}
    picked = []
    for k in map(str, keys):
        part = by.get(k) or by.get(k.removeprefix("action."))
        if part is None:
            return bounds
        picked.append(part)
    return {**bounds, "lo": [v for p in picked for v in p["lo"]],
            "hi": [v for p in picked for v in p["hi"]],
            "names": [v for p in picked for v in p["names"]]}  # fmt: skip


def action_bounds(outs: list, bounds: dict, margin: float, synthetic: bool = False) -> dict:
    """The replies held to the training action range: the width must match, and every action
    must sit within [lo - margin * span, hi + margin * span] per dimension. Never changes the
    actions. Returns the report entry, with its problems under "problems"."""
    lo, hi = np.asarray(bounds["lo"], float), np.asarray(bounds["hi"], float)
    names = bounds["names"]
    want = len(lo)
    widths = sorted({a.shape[-1] if a.ndim else 1 for a in outs})
    got = widths[0] if len(widths) == 1 else None
    entry = {"ok": True, "stats_format": bounds.get("format"), "names": names,
             "range_from": bounds.get("from"), "margin": margin, "expected_dim": want,
             "got_dim": got, "out_of_range": []}  # fmt: skip
    problems = []
    if got != want:
        entry["ok"] = False
        problems.append(
            f"the server sends {got if got is not None else 'a changing number of'} values per "
            f"action, but the training data's actions have {want}: the robot would get the wrong "
            "joints (a different embodiment, robot config or padding)"
        )
        return {**entry, "problems": problems}
    a = np.concatenate([x.reshape(-1, want) for x in outs])
    a = a[np.all(np.isfinite(a), axis=1)]  # NaN/Inf already fail on their own
    if not len(a):
        return {**entry, "problems": problems}
    # a dimension that never moved in training (span 0) gets a floor of 5% of the widest span,
    # so a policy's small noise there passes and a unit mix-up still fails
    widest = float(np.max(hi - lo)) if want else 0.0
    span = np.maximum(hi - lo, max(SPAN_FLOOR * widest, 1e-6))
    low, high = lo - margin * span, hi + margin * span
    amin, amax = a.min(axis=0), a.max(axis=0)
    excess = np.maximum((low - amin) / span, (amax - high) / span)
    bad = [int(i) for i in np.argsort(-excess) if excess[i] > 0]
    entry["out_of_range"] = [
        {"index": i, "name": names[i], "got_min": round(float(amin[i]), 4),
         "got_max": round(float(amax[i]), 4), "lo": float(lo[i]), "hi": float(hi[i])}
        for i in bad
    ]  # fmt: skip
    if bad:
        entry["ok"] = False
        w = entry["out_of_range"][0]
        more = len(bad) - 1
        more = f" (and {more} more dimension{'s' * (more > 1)})" if more else ""
        why = (
            "; relia sent its synthetic observation, so pass --obs with a real one before "
            "trusting this"
            if synthetic
            else ""
        )
        problems.append(
            f"actions far outside the training range: {w['name']} got {w['got_min']:g} to "
            f"{w['got_max']:g}, trained on {w['lo']:g} to {w['hi']:g}{more}. A missing "
            f"denormalization or a unit mix-up (degrees for radians) looks like this{why}"
        )
    return {**entry, "problems": problems}


def _scrub(v):
    """Server metadata with the token redacted wherever a server echoed it."""
    try:
        token = _token()
    except ServerError:
        return v
    if not token or v is None:
        return v
    return json.loads(_redact(json.dumps(v), json.dumps(token)[1:-1]))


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


SCHEMES = ("http://", "https://", "ws://", "wss://", "zmq://")


def settings(url, n, warmup, fps, chunk_size, deadline_ms, timeout, obs_path, prefix="", wait=0.0):
    """Check the options of a server probe: (deadline in ms or None, observation or None).
    PREFIX names the flags (--n or --server-n). Bad options raise ValueError."""
    from pathlib import Path

    if not url.startswith(SCHEMES):
        raise ValueError(f"{url}: give an http://, https://, ws://, wss:// or zmq:// URL")
    if url.startswith("zmq://"):
        zmq_address(url)
    if n < 2:
        raise ValueError(f"--{prefix}n needs at least 2 timed calls")
    if warmup < 0:
        raise ValueError("--warmup must be 0 or more")
    if not 0 <= wait < math.inf:
        raise ValueError(f"--{prefix}wait must be 0 or more seconds")
    if chunk_size is not None and fps is None:
        raise ValueError("--chunk-size needs --fps: the deadline is chunk_size / fps")
    if deadline_ms is not None and fps is not None:
        raise ValueError("give either --deadline-ms or --fps (with or without --chunk-size), "
                         "not both")  # fmt: skip
    named = {"fps": fps, "chunk-size": chunk_size, "deadline-ms": deadline_ms,
             f"{prefix}timeout": timeout}  # fmt: skip
    for name, v in named.items():
        if v is not None and v <= 0:
            raise ValueError(f"--{name} must be above 0")
    # --fps alone: run() takes the horizon from the reply, so no deadline yet
    deadline = chunk_size / fps * 1000 if chunk_size is not None else deadline_ms
    if not obs_path:
        return deadline, None
    try:
        obs = json.loads(Path(obs_path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"--{prefix}obs {obs_path}: could not read a JSON observation: {exc}"
        ) from None
    if isinstance(obs, list):
        if len(obs) < 2 or not all(isinstance(o, dict) for o in obs):
            raise ValueError(f"--{prefix}obs {obs_path}: a list must hold at least 2 observations, "
                             "each a JSON object")  # fmt: skip
    elif not isinstance(obs, dict):
        raise ValueError(f"--{prefix}obs {obs_path}: the observation must be a JSON object")
    return deadline, obs


def failure(url: str, exc: ServerError, obs, prefix: str = "") -> str:
    """Why the server could not be probed; with relia's synthetic observation, the hint to send
    a real one (a server that rejects it may accept its own inputs)."""
    hint = (
        "; relia sent its small synthetic observation: pass "
        f"--{prefix}obs FILE with one real observation for this policy"
        if obs is None
        and not isinstance(exc, NotUp | NoHorizon)
        and not str(exc).startswith(("could not reach", "a ws://", "a zmq://", "ping failed"))
        and TOKEN_ENV not in str(exc)
        else ""
    )
    return f"{_shown(url)}: {shown_error(url, exc)}{hint}"


def shown_error(url: str, exc: Exception) -> str:
    """An error's text without the token or anything secret in the URL: a server may echo both."""
    try:
        token = _token()
    except ServerError:
        token = None
    return _redact(str(exc).replace(url, _shown(url)), token)


def deadline_text(rep: dict) -> str:
    """The deadline line of the report (plain and Markdown say the same)."""
    if rep["deadline_ms"] is None:
        if rep.get("fps") is not None:
            return ("not checked: the chunk size could not be taken from the server's reply (its "
                    "shape changes); pass --chunk-size")  # fmt: skip
        return "no deadline given (--fps, with or without --chunk-size, or --deadline-ms)"
    ok = rep["latency_ms"]["p95"] <= rep["deadline_ms"]
    text = f"{rep['deadline_ms']:.1f} ms; p95 is {'within' if ok else 'over'} it"
    if rep.get("chunk_size_from") == "server reply":
        text += (f" ({rep['chunk_size']} actions per chunk, taken from the server's reply at "
                 f"{rep['fps']:g} fps: this assumes the robot plays the whole chunk; if it plays "
                 f"fewer, pass --chunk-size)")  # fmt: skip
    return text


def lines(rep: dict, prefix: str = "") -> list[str]:
    lat = rep["latency_ms"]
    out = [
        f"check-server {rep['url']} ({rep['transport']}): {rep['calls']} timed calls after "
        f"{rep['warmup']} warm-up",
        f"latency: p50 {lat['p50']:.1f} ms, p95 {lat['p95']:.1f} ms, p99 {lat['p99']:.1f} ms, "
        f"max {lat['max']:.1f} ms (n={rep['calls']}; from {rep['calls']} calls the p95 and p99 "
        "are close to the slowest call)",
    ]
    out.append("deadline: " + deadline_text(rep))  # --chunk-size in check-server and guard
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
    ab = rep.get("action_bounds")
    if ab:
        if ab["got_dim"] != ab["expected_dim"]:
            out.append(f"action range: {ab['got_dim']} values per action, the training data has "
                       f"{ab['expected_dim']}")  # fmt: skip
        else:
            n_out = len(ab["out_of_range"])
            out.append(
                f"action range: {ab['expected_dim']} dimensions held to the training "
                f"{ab['range_from']} plus {ab['margin']:g} of each span; "
                + (f"{n_out} outside" if n_out else "all inside")
            )
    jumps = rep.get("chunk_jumps")
    if jumps and jumps["checked"]:
        out.append("chunk boundaries: " + jumps_text(jumps))
    elif jumps and not rep["synthetic_probe"]:
        out.append(f"chunk boundaries: not checked, {jumps['reason']}")
    if load := rep.get("concurrency"):
        from relia.core.cards import load_text

        out.extend(load_text(load))
    out.append("Verdict: OK" if rep["verdict"] == "ok" else "Verdict: FAILED")
    out.extend(f"- {p}" for p in rep["problems"])
    return out
