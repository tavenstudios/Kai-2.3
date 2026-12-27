"""Project scaffolds: real, runnable starter projects.

These are not mockups. Each template writes a complete, self-contained application
that KAIRO can launch, preview, test and then extend. When a capable model is
attached the agent writes bespoke code through fs_write instead; these templates
give the agent (and the sandbox) a verified floor to build on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Scaffold:
    files: dict[str, str]
    run_command: str = ""
    preview: bool = False
    entry: str = ""
    stack: str = ""
    notes: str = ""
    tests: str = ""


def _esc(s: str) -> str:
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


BASE_CSS = """
:root{--bg:#080a0d;--panel:#0f1319;--line:#1e252f;--text:#e6edf5;--muted:#8b98a9;
--accent:#5eead4;--accent2:#818cf8;--radius:14px}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1200px 600px at 20% -10%,#12203210,transparent),
var(--bg);color:var(--text);font:16px/1.6 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.wrap{max-width:960px;margin:0 auto;padding:clamp(20px,5vw,64px)}
h1{font-size:clamp(28px,6vw,52px);line-height:1.1;margin:0 0 12px;letter-spacing:-.02em}
.lede{color:var(--muted);font-size:clamp(15px,2.6vw,19px);max-width:60ch}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:20px;margin:20px 0}
button{background:linear-gradient(180deg,#1a2430,#141b24);color:var(--text);border:1px solid var(--line);
border-radius:10px;padding:10px 16px;font:inherit;cursor:pointer;transition:.15s}
button:hover{border-color:var(--accent);transform:translateY(-1px)}
input{background:#0b0f14;border:1px solid var(--line);border-radius:10px;color:var(--text);
padding:10px 12px;font:inherit;width:100%}
.row{display:flex;gap:10px;flex-wrap:wrap}
.pill{display:inline-block;font-size:12px;color:var(--accent);border:1px solid #1d3b38;
background:#0d1b19;border-radius:999px;padding:3px 10px;margin-bottom:16px}
ul#list{list-style:none;padding:0;margin:16px 0 0}
ul#list li{display:flex;justify-content:space-between;gap:12px;align-items:center;
padding:12px 14px;border:1px solid var(--line);border-radius:10px;margin-bottom:8px;background:#0b0f14}
.done span{opacity:.45;text-decoration:line-through}
footer{color:var(--muted);font-size:13px;margin-top:40px;border-top:1px solid var(--line);padding-top:16px}
code{background:#0b0f14;border:1px solid var(--line);padding:2px 6px;border-radius:6px;font-size:13px}
"""


def static_web(title: str, brief: str) -> Scaffold:
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(title)}</title><link rel="stylesheet" href="styles.css"></head>
<body><div class="wrap">
<span class="pill">Built by KAIRO 7.1</span>
<h1>{_esc(title)}</h1>
<p class="lede">{_esc(brief)}</p>

<div class="card">
  <h3 style="margin-top:0">Live task board</h3>
  <p class="lede" style="font-size:14px;margin-top:0">Fully functional: adds, completes, persists to
  localStorage. Reload the preview and your tasks survive.</p>
  <div class="row">
    <input id="task" placeholder="What needs doing?" aria-label="New task">
    <button id="add">Add</button>
  </div>
  <ul id="list"></ul>
  <p id="empty" class="lede" style="font-size:13px">No tasks yet.</p>
</div>

<div class="card">
  <h3 style="margin-top:0">Status</h3>
  <p class="lede" style="font-size:14px">This page is served from the project workspace by a live
  HTTP server managed by KAIRO. Edit <code>index.html</code> in the workspace and restart the
  preview to see changes.</p>
</div>
<footer>KAIRO 7.1 · Autonomous Intelligence System · Created by TAVEN STUDIOS</footer>
</div><script src="app.js"></script></body></html>
"""
    js = """const KEY='kairo.tasks';
let tasks = JSON.parse(localStorage.getItem(KEY) || '[]');
const list = document.getElementById('list');
const empty = document.getElementById('empty');
function save(){ localStorage.setItem(KEY, JSON.stringify(tasks)); }
function render(){
  list.innerHTML = '';
  empty.style.display = tasks.length ? 'none' : 'block';
  tasks.forEach((t, i) => {
    const li = document.createElement('li');
    if (t.done) li.className = 'done';
    const label = document.createElement('span');
    label.textContent = t.text;
    label.style.cursor = 'pointer';
    label.onclick = () => { tasks[i].done = !tasks[i].done; save(); render(); };
    const del = document.createElement('button');
    del.textContent = '✕';
    del.setAttribute('aria-label', 'Delete task');
    del.onclick = () => { tasks.splice(i,1); save(); render(); };
    li.append(label, del);
    list.append(li);
  });
}
document.getElementById('add').onclick = () => {
  const input = document.getElementById('task');
  const v = input.value.trim();
  if (!v) return;
  tasks.push({text: v, done: false, at: Date.now()});
  input.value = ''; save(); render();
};
document.getElementById('task').addEventListener('keydown', e => { if (e.key === 'Enter') document.getElementById('add').click(); });
render();
"""
    return Scaffold(
        files={"index.html": html, "styles.css": BASE_CSS, "app.js": js},
        run_command="python3 -m http.server",
        preview=True, entry="index.html", stack="static html/css/js (no build step)",
        notes="Static site served by Python's http.server; KAIRO assigns the port.",
        tests="python3 -c \"import pathlib,sys; t=pathlib.Path('index.html').read_text(); "
              "sys.exit(0 if 'Live task board' in t and pathlib.Path('app.js').exists() else 1)\"")


def fastapi_service(title: str, brief: str) -> Scaffold:
    app = f'''"""{title} — API service generated by KAIRO 7.1 (TAVEN STUDIOS)."""
from __future__ import annotations
import os, time
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="{title}", version="1.0.0")

class Item(BaseModel):
    name: str
    done: bool = False

_items: dict[int, Item] = {{}}
_next_id = 1

@app.get("/api/health")
def health() -> dict:
    return {{"status": "ok", "service": "{title}", "uptime": round(time.time() - START, 1)}}

START = time.time()

@app.get("/api/items")
def list_items() -> list[dict]:
    return [{{"id": i, **item.model_dump()}} for i, item in _items.items()]

@app.post("/api/items", status_code=201)
def create_item(item: Item) -> dict:
    global _next_id
    if not item.name.strip():
        raise HTTPException(422, "name must not be empty")
    _items[_next_id] = item
    out = {{"id": _next_id, **item.model_dump()}}
    _next_id += 1
    return out

@app.patch("/api/items/{{item_id}}")
def toggle(item_id: int) -> dict:
    if item_id not in _items:
        raise HTTPException(404, "no such item")
    _items[item_id].done = not _items[item_id].done
    return {{"id": item_id, **_items[item_id].model_dump()}}

@app.delete("/api/items/{{item_id}}", status_code=204)
def delete(item_id: int) -> None:
    if item_id not in _items:
        raise HTTPException(404, "no such item")
    _items.pop(item_id)

@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return open("index.html", encoding="utf-8").read()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
'''
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{_esc(title)}</title>
<link rel="stylesheet" href="/static/styles.css"></head><body><div class="wrap">
<span class="pill">FastAPI · live</span><h1>{_esc(title)}</h1>
<p class="lede">{_esc(brief)}</p>
<div class="card"><h3 style="margin-top:0">Items (persisted in process memory)</h3>
<div class="row"><input id="name" placeholder="New item"><button id="add">Create</button></div>
<ul id="list"></ul><p id="health" class="lede" style="font-size:13px"></p></div>
<footer>KAIRO 7.1 · TAVEN STUDIOS</footer></div>
<script>
const API='/api/items';
async function load(){{
  const r=await fetch(API); const items=await r.json();
  const ul=document.getElementById('list'); ul.innerHTML='';
  items.forEach(it=>{{
    const li=document.createElement('li'); li.className=it.done?'done':'';
    const s=document.createElement('span'); s.textContent=it.name; s.onclick=async()=>{{await fetch(API+'/'+it.id,{{method:'PATCH'}});load();}};
    const b=document.createElement('button'); b.textContent='✕'; b.onclick=async()=>{{await fetch(API+'/'+it.id,{{method:'DELETE'}});load();}};
    li.append(s,b); ul.append(li);
  }});
  const h=await (await fetch('/api/health')).json();
  document.getElementById('health').textContent='health: '+h.status+' · uptime '+h.uptime+'s';
}}
document.getElementById('add').onclick=async()=>{{
  const el=document.getElementById('name'); const name=el.value.trim(); if(!name) return;
  await fetch(API,{{method:'POST',headers:{{'content-type':'application/json'}},body:JSON.stringify({{name}})}});
  el.value=''; load();
}};
load();
</script></body></html>
"""
    test = '''import json
from fastapi.testclient import TestClient
from app import app

def test_health():
    c = TestClient(app)
    assert c.get("/api/health").json()["status"] == "ok"

def test_crud():
    c = TestClient(app)
    created = c.post("/api/items", json={"name": "write tests"}).json()
    assert created["id"] >= 1
    assert any(i["name"] == "write tests" for i in c.get("/api/items").json())
    assert c.patch(f"/api/items/{created['id']}").json()["done"] is True
    assert c.delete(f"/api/items/{created['id']}").status_code == 204

def test_rejects_blank():
    c = TestClient(app)
    assert c.post("/api/items", json={"name": "  "}).status_code == 422
'''
    return Scaffold(
        files={"app.py": app, "index.html": html, "static/styles.css": BASE_CSS,
               "conftest.py": "# Ensures the project root is importable when pytest runs.\n",
               "tests/test_api.py": test,
               "requirements.txt": "fastapi\npydantic\nhttpx\npytest\nuvicorn\n"},
        run_command="python -m uvicorn app:app",
        preview=True, entry="app.py", stack="python fastapi + vanilla js frontend",
        notes="KAIRO's own virtualenv provides fastapi/uvicorn, so this runs without installs.",
        tests="python -m pytest -q")


def python_cli(title: str, brief: str) -> Scaffold:
    main = f'''#!/usr/bin/env python3
"""{title}

{brief}

Generated by KAIRO 7.1 (TAVEN STUDIOS). Zero third-party dependencies.
"""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
from pathlib import Path

WORD = __import__("re").compile(r"[A-Za-z']+")

def top_words(text: str, n: int = 10) -> list[tuple[str, int]]:
    """Return the n most frequent words, ignoring very short tokens."""
    counts = Counter(w.lower() for w in WORD.findall(text) if len(w) > 2)
    return counts.most_common(n)

def summarize(path: Path, n: int = 10) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    words = WORD.findall(text)
    return {{
        "file": str(path),
        "characters": len(text),
        "words": len(words),
        "lines": text.count("\\n") + (1 if text else 0),
        "unique_words": len({{w.lower() for w in words}}),
        "top_words": top_words(text, n),
    }}

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="{title}")
    ap.add_argument("path", nargs="?", help="text file to analyse (omit for --demo)")
    ap.add_argument("-n", "--top", type=int, default=10)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args(argv)

    if args.demo:
        sample = Path("sample.txt")
        if not sample.exists():
            sample.write_text("KAIRO builds software. KAIRO tests software. "
                              "Built by TAVEN STUDIOS.\\n")
        args.path = str(sample)
    if not args.path:
        ap.print_help()
        return 2
    target = Path(args.path)
    if not target.exists():
        print(f"error: {{target}} not found", file=sys.stderr)
        return 1
    report = summarize(target, args.top)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{{report['file']}} — {{report['words']}} words, {{report['unique_words']}} unique, "
              f"{{report['lines']}} lines")
        for word, count in report["top_words"]:
            print(f"  {{count:5d}}  {{word}}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''
    selftest = '''"""Executable self-test: `python selftest.py` exits non-zero on failure."""
import sys
from pathlib import Path
from main import summarize, top_words

def main() -> int:
    Path("sample.txt").write_text("alpha beta beta gamma gamma gamma\\n")
    assert top_words("alpha beta beta gamma gamma gamma", 1)[0] == ("gamma", 3)
    report = summarize(Path("sample.txt"), 3)
    assert report["words"] == 6, report
    assert report["top_words"][0] == ("gamma", 3), report
    assert report["lines"] >= 1
    print("selftest: all assertions passed")
    return 0

if __name__ == "__main__":
    sys.exit(main())
'''
    return Scaffold(
        files={"main.py": main, "selftest.py": selftest,
               "README.md": f"# {title}\n\n{brief}\n\n## Run\n\n```bash\n"
                            f"python main.py --demo\npython main.py README.md -n 5\n```\n\n"
                            f"## Test\n\n```bash\npython selftest.py\n```\n"},
        run_command="python main.py --demo", preview=False, entry="main.py",
        stack="python 3 standard library only", notes="CLI; run it rather than preview it.",
        tests="python selftest.py")


def html5_game(title: str, brief: str) -> Scaffold:
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>{_esc(title)}</title><link rel="stylesheet" href="styles.css"></head>
<body><div class="wrap">
<span class="pill">Playable · HTML5 canvas</span>
<h1 style="font-size:clamp(22px,5vw,36px)">{_esc(title)}</h1>
<p class="lede" style="font-size:14px">{_esc(brief)}</p>
<div class="card" style="padding:12px">
<canvas id="game" width="720" height="420" aria-label="game"></canvas>
<div class="row" style="margin-top:10px;align-items:center">
<button id="restart">Restart</button>
<span id="hud" class="lede" style="font-size:14px;margin:0"></span>
</div>
<p class="lede" style="font-size:13px;margin-bottom:0">Arrow keys / WASD / drag to move.
Collect the teal nodes, avoid the red ones. Difficulty rises with score.</p>
</div></div><script src="game.js"></script></body></html>
"""
    js = """const cv = document.getElementById('game'), ctx = cv.getContext('2d');
const hud = document.getElementById('hud');
const W = cv.width, H = cv.height;
let player, orbs, score, lives, speed, running, target;

function reset(){
  player = {x: W/2, y: H-60, r: 11};
  orbs = [];
  score = 0; lives = 3; speed = 1.6; running = true; target = null;
  for (let i = 0; i < 6; i++) orbs.push(spawn());
  hud.textContent = '';
}
function spawn(){
  const bad = Math.random() < Math.min(0.15 + score * 0.012, 0.45);
  return {x: 30 + Math.random()*(W-60), y: -20 - Math.random()*200,
          r: bad ? 12 : 9, bad, vy: speed + Math.random()*1.4};
}
const keys = new Set();
addEventListener('keydown', e => { keys.add(e.key.toLowerCase()); if ([' ','arrowup','arrowdown','arrowleft','arrowright'].includes(e.key.toLowerCase())) e.preventDefault(); });
addEventListener('keyup', e => keys.delete(e.key.toLowerCase()));
cv.addEventListener('pointerdown', e => { const r = cv.getBoundingClientRect(); target = {x:(e.clientX-r.left)*(W/r.width), y:(e.clientY-r.top)*(H/r.height)}; });
cv.addEventListener('pointermove', e => { if (!target) return; const r = cv.getBoundingClientRect(); target = {x:(e.clientX-r.left)*(W/r.width), y:(e.clientY-r.top)*(H/r.height)}; });
cv.addEventListener('pointerup', () => target = null);
document.getElementById('restart').onclick = reset;

function step(){
  if (!running) return;
  const sp = 6;
  if (keys.has('arrowleft') || keys.has('a')) player.x -= sp;
  if (keys.has('arrowright') || keys.has('d')) player.x += sp;
  if (keys.has('arrowup') || keys.has('w')) player.y -= sp;
  if (keys.has('arrowdown') || keys.has('s')) player.y += sp;
  if (target){
    const dx = target.x - player.x, dy = target.y - player.y;
    const d = Math.hypot(dx, dy);
    if (d > 2){ player.x += dx/d * sp; player.y += dy/d * sp; }
  }
  player.x = Math.max(player.r, Math.min(W-player.r, player.x));
  player.y = Math.max(player.r, Math.min(H-player.r, player.y));

  for (const o of orbs){
    o.y += o.vy + score * 0.02;
    if (Math.hypot(o.x-player.x, o.y-player.y) < o.r + player.r){
      if (o.bad){ lives--; if (lives <= 0){ running = false; } }
      else { score++; speed = Math.min(1.6 + score*0.05, 7); }
      o.y = -30; o.x = 30 + Math.random()*(W-60);
      o.bad = Math.random() < Math.min(0.15 + score*0.012, 0.45);
      o.r = o.bad ? 12 : 9;
      o.vy = speed + Math.random()*1.4;
    }
    if (o.y > H + 30){ o.y = -30; o.x = 30 + Math.random()*(W-60); }
  }
}
function draw(){
  ctx.clearRect(0,0,W,H);
  const g = ctx.createLinearGradient(0,0,0,H);
  g.addColorStop(0,'#0b1016'); g.addColorStop(1,'#070a0e');
  ctx.fillStyle = g; ctx.fillRect(0,0,W,H);
  for (const o of orbs){
    ctx.beginPath(); ctx.arc(o.x,o.y,o.r,0,7);
    ctx.fillStyle = o.bad ? '#f87171' : '#5eead4';
    ctx.shadowColor = ctx.fillStyle; ctx.shadowBlur = 18; ctx.fill(); ctx.shadowBlur = 0;
  }
  ctx.beginPath(); ctx.arc(player.x,player.y,player.r,0,7);
  ctx.fillStyle = '#e6edf5'; ctx.shadowColor = '#818cf8'; ctx.shadowBlur = 22;
  ctx.fill(); ctx.shadowBlur = 0;
  ctx.fillStyle = '#8b98a9'; ctx.font = '14px ui-sans-serif,system-ui';
  ctx.fillText('score ' + score + '   lives ' + Math.max(0,lives), 14, 24);
  if (!running){
    ctx.fillStyle = 'rgba(4,7,10,.72)'; ctx.fillRect(0,0,W,H);
    ctx.fillStyle = '#e6edf5'; ctx.font = 'bold 32px ui-sans-serif,system-ui';
    ctx.textAlign = 'center';
    ctx.fillText('Score ' + score, W/2, H/2 - 6);
    ctx.font = '16px ui-sans-serif,system-ui'; ctx.fillStyle = '#8b98a9';
    ctx.fillText('press Restart to play again', W/2, H/2 + 26);
    ctx.textAlign = 'left';
  }
}
let last = 0;
function loop(t){
  if (t - last > 16){ step(); draw(); last = t; }
  requestAnimationFrame(loop);
}
reset(); requestAnimationFrame(loop);
"""
    return Scaffold(
        files={"index.html": html, "styles.css": BASE_CSS, "game.js": js},
        run_command="python3 -m http.server",
        preview=True, entry="index.html", stack="html5 canvas + vanilla js",
        notes="Playable: keyboard, pointer/touch and restart all functional.",
        tests="python3 -c \"import sys,pathlib; s=pathlib.Path('game.js').read_text(); "
              "sys.exit(0 if 'requestAnimationFrame' in s and 'reset()' in s else 1)\"")


def data_report(title: str, brief: str) -> Scaffold:
    gen = '''#!/usr/bin/env python3
"""Generates monthly_metrics.csv (deterministic synthetic data) for the report."""
import csv, math, random
from pathlib import Path

random.seed(7)
rows = []
base = 1200.0
for month in range(1, 13):
    base *= 1 + (0.02 + 0.03 * math.sin(month / 2) + random.uniform(-0.03, 0.05))
    rows.append({"month": f"2025-{month:02d}", "signups": int(base),
                 "active": int(base * random.uniform(0.42, 0.61)),
                 "churn": round(random.uniform(1.8, 5.4), 2)})
with Path("monthly_metrics.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["month", "signups", "active", "churn"])
    w.writeheader(); w.writerows(rows)
print(f"wrote {len(rows)} rows to monthly_metrics.csv")
'''

    analyze = '''#!/usr/bin/env python3
"""__TITLE__ — analysis + report generator (KAIRO 7.1).

__BRIEF__
"""
from __future__ import annotations
import csv, statistics
from pathlib import Path

TITLE = "__TITLE__"
BRIEF = "__BRIEF__"


def load(path: str = "monthly_metrics.csv") -> list[dict]:
    with open(path, newline="") as f:
        return [{"month": r["month"], "signups": int(r["signups"]),
                 "active": int(r["active"]), "churn": float(r["churn"])}
                for r in csv.DictReader(f)]


def analyse(rows: list[dict]) -> dict:
    signups = [r["signups"] for r in rows]
    growth = (signups[-1] - signups[0]) / signups[0] * 100
    return {
        "months": len(rows),
        "first": rows[0]["month"], "last": rows[-1]["month"],
        "signups_total": sum(signups),
        "signups_mean": round(statistics.mean(signups), 1),
        "growth_pct": round(growth, 1),
        "peak": max(rows, key=lambda r: r["signups"]),
        "worst_churn": max(rows, key=lambda r: r["churn"]),
        "churn_mean": round(statistics.mean([r["churn"] for r in rows]), 2),
        "conversion_pct": round(sum(r["active"] for r in rows) / sum(signups) * 100, 1),
    }


def bars(rows: list[dict], field: str, w: int = 520, h: int = 180) -> str:
    vals = [r[field] for r in rows]
    mx = max(vals) or 1
    bw = w / max(1, len(vals))
    rects = []
    for i, v in enumerate(vals):
        bh = (v / mx) * (h - 24)
        x = i * bw + 6
        y = h - 24 - bh
        rects.append(
            '<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="4" fill="url(#grad)">'
            '<title>%s: %s</title></rect>' % (x, y, max(1.0, bw - 12), bh, rows[i]["month"], v))
    labels = "".join(
        '<text x="%.1f" y="%d" font-size="10" fill="#8b98a9" text-anchor="middle">%s</text>'
        % (i * bw + bw / 2, h - 6, r["month"][5:]) for i, r in enumerate(rows))
    return ('<svg viewBox="0 0 %d %d" width="100%%" height="%d">'
            '<defs><linearGradient id="grad" x1="0" y1="0" x2="0" y2="1">'
            '<stop offset="0" stop-color="#5eead4"/><stop offset="1" stop-color="#1e4b47"/>'
            '</linearGradient></defs>%s%s</svg>') % (w, h, h, "".join(rects), labels)


def render(rows: list[dict], stats: dict) -> str:
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>' + TITLE + '</title><style>',
        'body{margin:0;background:#080a0d;color:#e6edf5;font:16px/1.6 ui-sans-serif,system-ui;',
        'padding:clamp(16px,4vw,48px)}.wrap{max-width:900px;margin:0 auto}',
        'h1{font-size:clamp(24px,5vw,40px);margin:0 0 8px}.lede{color:#8b98a9}',
        '.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;',
        'margin:24px 0}.stat{background:#0f1319;border:1px solid #1e252f;border-radius:14px;',
        'padding:16px}.stat b{display:block;font-size:26px;color:#5eead4}',
        '.card{background:#0f1319;border:1px solid #1e252f;border-radius:14px;padding:20px;',
        'margin:20px 0}footer{color:#8b98a9;font-size:13px;border-top:1px solid #1e252f;',
        'padding-top:14px;margin-top:28px}</style></head><body><div class="wrap">',
        '<h1>' + TITLE + '</h1><p class="lede">' + BRIEF + '</p>',
        '<p class="lede" style="font-size:13px">Generated by KAIRO 7.1 from monthly_metrics.csv '
        '— every figure below is computed from the dataset.</p><div class="grid">',
        '<div class="stat"><b>' + str(stats["growth_pct"]) + '%</b>signup growth over '
        + str(stats["months"]) + ' months</div>',
        '<div class="stat"><b>' + str(stats["signups_mean"]) + '</b>mean signups / month</div>',
        '<div class="stat"><b>' + str(stats["conversion_pct"]) + '%</b>active conversion</div>',
        '<div class="stat"><b>' + str(stats["churn_mean"]) + '%</b>mean churn</div></div>',
        '<div class="card"><h3 style="margin-top:0">Signups by month</h3>',
        bars(rows, "signups"),
        '</div><div class="card"><h3 style="margin-top:0">Churn by month</h3>',
        bars(rows, "churn"),
        '</div><div class="card"><h3 style="margin-top:0">Peak month</h3><p class="lede">',
        str(stats["peak"]["month"]) + ' with ' + str(stats["peak"]["signups"]) + ' signups. ',
        'Highest churn: ' + str(stats["worst_churn"]["month"]) + ' at ',
        str(stats["worst_churn"]["churn"]) + '%.</p></div>',
        '<footer>KAIRO 7.1 · TAVEN STUDIOS</footer></div></body></html>',
    ]
    return "".join(parts)


def main() -> None:
    rows = load()
    stats = analyse(rows)
    Path("report.html").write_text(render(rows, stats), encoding="utf-8")
    print("report.html written — %d months, growth %.1f%%" % (stats["months"], stats["growth_pct"]))
    assert stats["months"] >= 6, "dataset too small for a report"
    assert "signup growth" in Path("report.html").read_text(), "report missing key section"
    print("verification: report contains computed sections")


if __name__ == "__main__":
    main()
'''.replace("__TITLE__", title).replace("__BRIEF__", brief)

    return Scaffold(
        files={"analyze.py": analyze, "generate_data.py": gen,
               "README.md": "# " + title + "\n\n" + brief + "\n\n```bash\n"
                           "python generate_data.py\npython analyze.py\n```\n\n"
                           "Then open `report.html` in the KAIRO preview.\n"},
        run_command="python3 -m http.server",
        preview=True, entry="report.html", stack="python stdlib + svg report",
        notes="generate_data.py creates the dataset, analyze.py computes and writes report.html.",
        tests='python generate_data.py && python analyze.py',
    )


KINDS: dict[str, Callable[[str, str], Scaffold]] = {
    "static_web": static_web,
    "fastapi_service": fastapi_service,
    "python_cli": python_cli,
    "html5_game": html5_game,
    "data_report": data_report,
}

ALIASES = {
    "website": "static_web", "web": "static_web", "landing": "static_web",
    "site": "static_web", "html": "static_web",
    "api": "fastapi_service", "backend": "fastapi_service", "service": "fastapi_service",
    "fastapi": "fastapi_service", "webapp": "fastapi_service",
    "cli": "python_cli", "python": "python_cli", "script": "python_cli",
    "automation": "python_cli", "tool": "python_cli",
    "game": "html5_game", "game2d": "html5_game",
    "report": "data_report", "data": "data_report", "analysis": "data_report",
    "dashboard": "data_report",
}


def resolve_kind(kind: str) -> str:
    k = (kind or "").strip().lower().replace("-", "_").replace(" ", "_")
    if k in KINDS:
        return k
    if k in ALIASES:
        return ALIASES[k]
    for alias, target in ALIASES.items():
        if alias in k:
            return target
    return "static_web"


def build(kind: str, title: str, brief: str) -> tuple[str, Scaffold]:
    resolved = resolve_kind(kind)
    return resolved, KINDS[resolved](title, brief)
