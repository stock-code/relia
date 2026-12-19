"""A person checks the failure labels: watch the clip, confirm the rule's label or relabel it.

`relia review <run folder>` serves a local page (standard library only) with a stratified sample of
failures, a few per label, so every label's accuracy gets measured, not just the common one.
Verdicts append to `reviews.jsonl` next to the run's rows; the report turns them into rule
accuracy with an interval.
"""

from __future__ import annotations

import html
import json
import random
import re
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from relia.core import store
from relia.core.report import Rate, cell_name
from relia.core.taxonomy import labels as task_labels
from relia.core.taxonomy import rule_task
from relia.core.ui import page

REVIEWS = "reviews.jsonl"
MAX_BODY = 65536  # bytes in one POST /verdict; a verdict is a few hundred


def _key(d) -> tuple[str, float, int]:
    if isinstance(d, dict):
        return (*store.cell_key(d["axis"], d["severity"]), int(d["seed"]))
    return (*d.cell, int(d.seed))


def read_reviews(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / REVIEWS
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def queue(
    eps: list[store.Episode], reviews: list[dict], per_label: int = 5, seed: int = 0
) -> list[store.Episode]:
    """Unreviewed failures with clips, up to `per_label` per rule label, baseline first."""
    done = {_key(r) for r in reviews}
    by_label: dict[str, list[store.Episode]] = defaultdict(list)
    for e in eps:
        if not e.success and e.clip and _key(e) not in done:
            by_label[e.label_text].append(e)
    rng = random.Random(seed)
    out: list[store.Episode] = []
    for label in sorted(by_label):
        pool = by_label[label]
        rng.shuffle(pool)
        pool.sort(key=lambda e: e.axis != "baseline")  # stable: shuffled within each group
        out += pool[:per_label]
    return out


def latest(reviews: list[dict]) -> list[dict]:
    """One verdict per episode, the most recent: a person may click twice or change their mind."""
    out: dict = {}
    for i, r in enumerate(reviews):
        out[_key(r) if "seed" in r else i] = r
    return list(out.values())


def accuracy(reviews: list[dict], current: dict | None = None) -> dict[str, Rate]:
    """Share of reviewed failures where the person agrees with the rule's label, overall and per label.

    With `current` (episode key -> label under today's rules), agreement is checked against today's
    labels, so a rule change shows up in the number instead of leaving it stale.
    """
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in latest(reviews):
        rule = r["rule_label"]
        ok = r["verdict"] == "confirm"
        if current is not None and _key(r) in current:
            person = r["rule_label"] if ok else r.get("label", "")
            rule = current[_key(r)]
            ok = person == rule
        for key in ("all", rule):
            counts[key][0] += ok
            counts[key][1] += 1
    return {k: Rate(k_, n) for k, (k_, n) in counts.items()}


# --------------------------------------------------------------------------- page
CSS = """
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.item video{width:100%;border-radius:8px;background:#000;display:block}
.item .rule{font-weight:500;margin:12px 0 4px}
.item .row{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;align-items:center}
.item select,.item input{min-width:0;flex:1 1 140px}
.item.saved{opacity:.45}
.item .state{font-size:13px;color:var(--new)}
"""

SCRIPT = """
async function send(card, verdict) {
  const sel = card.querySelector('select'), note = card.querySelector('input');
  const body = {seed: +card.dataset.seed, axis: card.dataset.axis, severity: +card.dataset.severity,
    verdict, label: verdict === 'confirm' ? card.dataset.rule : sel.value, note: note.value};
  if (verdict === 'relabel' && sel.value === card.dataset.rule) { sel.focus(); return; }
  const r = await fetch('/verdict', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)});
  const j = await r.json();
  card.querySelector('.state').textContent = j.ok ? (verdict === 'confirm' ? 'Confirmed' : 'Relabelled') : j.error;
  if (j.ok) { card.classList.add('saved'); document.getElementById('done').textContent = j.reviewed;
    card.querySelectorAll('button,select,input').forEach(el => el.disabled = true); }
}
document.querySelectorAll('.item').forEach(card => {
  card.querySelector('.ok').onclick = () => send(card, 'confirm');
  card.querySelector('.re').onclick = () => send(card, 'relabel');
});
"""


def render(run_dir: Path, eps: list[store.Episode], reviews: list[dict], per_label: int) -> str:
    q = queue(eps, reviews, per_label)
    acc = accuracy(reviews)
    labels = task_labels(rule_task(eps[0])) if eps else []
    name = html.escape(eps[0].run) if eps else "run"
    head = (
        f"<h1>Review {name} failures</h1>"
        f'<p class="sub">Watch each clip. If the rule\'s label describes what happened, confirm it; '
        f"otherwise pick the right one. Reviewed so far: <b id=done>{len(latest(reviews))}</b>"
        + (f" · rules confirmed {acc['all'].text()}" if "all" in acc else "")
        + "</p>"
    )
    if not q:
        fails = [e for e in eps if not e.success]
        msg = "<p>Nothing left to review in this sample.</p>"
        if fails and not any(e.clip for e in fails):  # e.g. `relia demo` rows: no video to watch
            msg = (
                f"<p>This run has {len(fails)} failures but no clips, so there is nothing to "
                "watch. Review needs a video of each failure: <code>relia run</code> and "
                "<code>relia pick</code> save them with <code>--clips failures</code>.</p>"
            )
        return page(
            f"Review {name}",
            head + msg,
            width=1080,
            css=CSS,
        )
    cards = []
    for e in q:
        cond = cell_name(e.axis, e.severity)
        rule = e.label_text
        opts = "".join(
            f"<option{' selected' if lab == rule else ''}>{html.escape(lab)}</option>"
            for lab in [*labels, "other (describe in note)"]
        )
        cards.append(
            f'<section class="card item" data-seed="{e.seed}" data-axis="{html.escape(e.axis)}" '
            f'data-severity="{e.severity}" data-rule="{html.escape(rule)}">'
            f'<video src="/{html.escape(e.clip or "")}" controls muted loop playsinline preload="metadata"></video>'
            f'<p class="rule">{html.escape(rule)}</p>'
            f'<p class="meta">{html.escape(cond)} · seed {e.seed} · {e.steps} steps</p>'
            f'<div class="row"><button class="ok primary" type="button">Rule is right</button>'
            f'<span class="state" aria-live="polite"></span></div>'
            f'<div class="row"><select aria-label="Correct label">{opts}</select>'
            f'<button class="re" type="button">Relabel</button></div>'
            f'<div class="row"><input type="text" placeholder="Note (optional)" aria-label="Note"></div>'
            "</section>"
        )  # fmt: skip
    return page(
        f"Review {name}", head + f'<div class="grid">{"".join(cards)}</div>',
        width=1080, css=CSS, script=SCRIPT,
    )  # fmt: skip


# --------------------------------------------------------------------------- server
def run_dir_of(path) -> Path:
    """The run folder, given either it or its episodes.jsonl."""
    path = Path(path)
    return path.parent if path.is_file() else path


def make_server(run_dir: Path, port: int = 8800, per_label: int = 5) -> ThreadingHTTPServer:
    run_dir = run_dir_of(run_dir)
    eps = store.read(run_dir / "episodes.jsonl")  # rows don't change while reviewing
    index = {_key(e): e for e in eps}
    reviews = read_reviews(run_dir)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, ctype: str) -> None:
            """Stream a file, honouring a single `Range: bytes=a-b` so videos can seek."""
            size = path.stat().st_size
            start, end, code = 0, size - 1, 200
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
            if m and size and (m[1] or m[2]):
                if m[1]:
                    start, end = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
                else:  # suffix range: the last N bytes
                    start = max(0, size - int(m[2]))
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                code = 206
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(left, 1 << 16))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with lock:
                    body = render(run_dir, eps, list(reviews), per_label).encode()
                return self._send(200, body, "text/html; charset=utf-8")
            if self.path.startswith("/clips/"):
                clip = run_dir / "clips" / Path(self.path).name  # basename only: no path escapes
                if clip.is_file():
                    return self._send_file(clip, "video/mp4")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/verdict":
                return self._send(404, b"not found", "text/plain")
            port = self.server.server_address[1]
            origin = self.headers.get("Origin")
            if origin is not None and origin not in (
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
            ):  # another site in the same browser can't write verdicts
                return self._send(403, b"forbidden origin", "text/plain")
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = -1
            if length < 0:
                return self._send(400, b"Content-Length required", "text/plain")
            if length > MAX_BODY:
                return self._send(413, b"verdict too large", "text/plain")
            try:
                d = json.loads(self.rfile.read(length))
                ep = index[_key(d)]
                if d["verdict"] not in ("confirm", "relabel"):
                    raise ValueError("verdict must be confirm or relabel")
            except (KeyError, ValueError, TypeError) as exc:
                body = json.dumps({"ok": False, "error": f"not saved: {exc}"}).encode()
                return self._send(400, body, "application/json")
            record = {
                "axis": ep.axis, "severity": ep.severity, "seed": ep.seed,
                "rule_label": ep.label_text, "verdict": d["verdict"],
                "label": ep.label if d["verdict"] == "confirm" else str(d.get("label", "")),
                "note": str(d.get("note", ""))[:500], "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }  # fmt: skip
            with lock:
                with (run_dir / REVIEWS).open("a") as f:
                    f.write(json.dumps(record) + "\n")
                reviews.append(record)
                n = len(latest(reviews))
            self._send(200, json.dumps({"ok": True, "reviewed": n}).encode(), "application/json")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
