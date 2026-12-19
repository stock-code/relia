"""One look for relia pages.

Pages are local files or localhost apps and must work offline, so: system fonts, no web fonts,
no external assets. Direction: the site's light architectural look. A warm alabaster canvas,
white hairline cards, ink for curves and actions, colour only for verdicts, and the charts and
failure clips as the only rich things on a page. Signature: every rate carries its interval and
sample size in small mono ("70% · 64–76 · n=200").
"""

from __future__ import annotations

import html

CSS = """
:root{
  --bg:#f4f3ef;--card:#ffffff;--raised:#eceae4;--fg:#111111;--fg2:#525252;--mut:#6b6b6b;
  --line:rgba(17,17,17,.10);--line2:rgba(17,17,17,.18);
  --acc:#111111;--acc-ink:#ffffff;--gone:#c62828;--new:#0f7b3e;--warn:#a16207;
  --ramp:#b0aea7;
  --ease:cubic-bezier(.22,1,.36,1);
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;
  --mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;
  color-scheme:light;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/22px var(--sans);
  -webkit-font-smoothing:antialiased}
.page{margin:0 auto;padding:32px 24px 64px}
h1{font-size:28px;line-height:1.15;font-weight:600;letter-spacing:-.025em;margin:0 0 8px}
h2{font-size:17px;line-height:24px;font-weight:500;margin:32px 0 12px}
h3{font-size:17px;line-height:24px;font-weight:500;margin:0}
p{margin:0}
.sub{color:var(--fg2);max-width:40rem}
.foot{color:var(--mut);font-size:13px;line-height:20px;margin-top:32px}
.meta{font:12px/16px var(--mono);color:var(--mut);font-variant-numeric:tabular-nums}
.num{font-variant-numeric:tabular-nums}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px;
  margin-top:12px}
.card-head{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.note{color:var(--fg2);font-size:14px;line-height:20px;margin-top:4px}
.tag{font-size:13px;line-height:20px;font-weight:500;margin-bottom:4px}
button,input,select{font:inherit;font-size:14px;line-height:20px;color:var(--fg);
  background:var(--card);border:1px solid var(--line2);border-radius:8px;padding:6px 12px;
  transition:background-color .15s var(--ease),border-color .15s var(--ease),color .15s var(--ease)}
button{cursor:pointer}
button:hover{background:var(--raised)}
button:active{transform:scale(.98)}
button.primary{background:var(--acc);border-color:var(--acc);color:var(--acc-ink);border-radius:999px}
button.primary:hover{background:#2a2a2a}
button:disabled{opacity:.4;cursor:not-allowed;transform:none}
:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
input::placeholder{color:var(--mut)}
.err{color:var(--gone);font-size:13px;line-height:20px}
.mut{color:var(--mut)}
code{font:12px/16px var(--mono)}
"""


def page(title: str, body: str, *, width: int = 760, css: str = "", script: str = "") -> str:
    """A complete, self-contained HTML page in relia's look."""
    return (
        "<!doctype html><html lang=en><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{CSS}"
        f".page{{max-width:{width}px}}{css}</style></head>"
        f'<body><main class="page">{body}</main>'
        + (f"<script>{script}</script>" if script else "")
        + "</body></html>"
    )
