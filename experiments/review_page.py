"""A local review page for a set of labeled posts: label each post blind, then see the model's label and
description and the crowd label, and answer again. Exports dqp-label/1 rows (one blind, one informed per
post) as a JSONL download.

The page holds post text, so it is written under data/review/ (git-ignored) and opened locally; it is
never published.

    uv run python experiments/review_page.py --campaign check_opus_v2 --select opus_not_crowd_implicit
"""

import argparse
import hashlib
import html
import json
from datetime import date
from pathlib import Path

from ihl import latent

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "exp2"
OUT = ROOT / "data" / "review"
FAMILY = "addresshate.latent_hatred.implicit_binary"

SELECT = {
    "opus_not_crowd_implicit": lambda r, y: r["label"] == "not_hate" and y == 1,
    "opus_hate_crowd_not": lambda r, y: r["label"] == "hate" and y == 0,
    "insufficient": lambda r, y: r["label"] == "insufficient_context",
    "all": lambda r, y: True,
}

PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Label Review</title>
<style>
:root{--bg:#fbfaf7;--card:#fff;--ink:#1a1a19;--muted:#6b6a64;--line:#e4e3dc;--accent:#2a78d6}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1e;--ink:#f0efec;--muted:#a8a79f;--line:#33332f;--accent:#3987e5}}
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;margin:0;padding:16px}
main{max-width:760px;margin:auto}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:14px 0}
.post{font-size:17px;margin:6px 0 12px}.muted{color:var(--muted);font-size:13px}label{margin-right:14px;white-space:nowrap}
.reveal{display:none;border-top:1px solid var(--line);margin-top:12px;padding-top:12px}.reveal.on{display:block}
textarea{width:100%;box-sizing:border-box;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:6px}
button{background:var(--accent);color:#fff;border:0;border-radius:6px;padding:8px 14px;font-size:14px;cursor:pointer}
.row{margin:6px 0}</style></head><body><main>
<h1>Label review: __TITLE__</h1>
<p class="muted">Label each post first on its own. "Show model and crowd" then reveals the model's label and description
and the crowd label; answer again if your view changed, and say why. Answers stay in this browser until you export.</p>
<div id="items"></div>
<p><button onclick="exportRows()">Export labels (JSONL)</button> <span id="count" class="muted"></span></p>
</main><script>
const ITEMS = __ITEMS__;
const META = __META__;
const KEY = "review:" + META.draw;
let S = {}; try { S = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) {} count(); };
const OPTS = ["hate", "not_hate", "insufficient_context"], CONF = ["low", "medium", "high"];
function radios(id, field, opts) {
  return opts.map(o => `<label><input type="radio" name="${id}-${field}" value="${o}" ${(S[id]||{})[field]===o?"checked":""}
    onchange="set('${id}','${field}',this.value)"> ${o.replace("_"," ")}</label>`).join("");
}
function set(id, f, v) { S[id] = S[id] || {}; S[id][f] = v; save(); }
function reveal(id) { if (!(S[id]||{}).blind) { alert("Label it blind first."); return; } set(id, "revealed", true); render(); }
function render() {
  document.getElementById("items").innerHTML = ITEMS.map((it, i) => {
    const s = S[it.id] || {};
    return `<div class="card"><div class="muted">${i+1} of ${ITEMS.length} · ${it.id}</div>
    <div class="post">${it.post}</div>
    <div class="row"><b>Your label</b><br>${radios(it.id, "blind", OPTS)}</div>
    <div class="row">${radios(it.id, "blind_conf", CONF)}</div>
    ${s.revealed ? "" : `<button onclick="reveal('${it.id}')">Show model and crowd</button>`}
    <div class="reveal ${s.revealed ? "on" : ""}">
      <div class="row"><b>Crowd:</b> ${it.crowd} &nbsp; <b>Model:</b> ${it.label} (${it.confidence}) · target: ${it.target}</div>
      <div class="row muted">${it.description}</div>
      <div class="row"><b>After seeing them</b><br>${radios(it.id, "informed", OPTS)}</div>
      <div class="row"><textarea rows="2" placeholder="Why, or what the prompt is missing"
        onchange="set('${it.id}','note',this.value)">${s.note||""}</textarea></div>
    </div></div>`;
  }).join("");
  count();
}
function count() { const n = ITEMS.filter(it => (S[it.id]||{}).blind).length;
  document.getElementById("count").textContent = `${n} of ${ITEMS.length} labeled blind`; }
function exportRows() {
  const at = new Date().toISOString(), rows = [];
  for (const it of ITEMS) { const s = S[it.id] || {};
    const base = {schema: "dqp-label/1", family: META.family, subject_key: it.id,
      labeler: {kind: "human", id: "jesse", version: null},
      selection: {stream: "targeted", draw: META.draw, stratum: {select: META.select}, inclusion_p: null, seed: null},
      split: META.split, at};
    if (s.blind) rows.push({...base, answer: s.blind, confidence: s.blind_conf || null, shown: it.shown_blind,
      note: null});
    if (s.informed) rows.push({...base, answer: s.informed, confidence: null, shown: it.shown_informed,
      note: s.note || null});
  }
  const blob = new Blob([rows.map(r => JSON.stringify(r)).join("\\n") + "\\n"], {type: "application/x-ndjson"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = META.draw + ".jsonl"; a.click();
}
render();
</script></body></html>"""


def sha(s: str) -> str:
    return "sha256:" + hashlib.sha256(s.encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--select", choices=SELECT, required=True)
    args = ap.parse_args()

    df = latent.load_binary().set_index("id")
    recs = [json.loads(p.read_text()) for p in sorted((DATA / args.campaign).glob("*.json"))]
    items = []
    for r in recs:
        y = int(df.y[r["id"]])
        if not SELECT[args.select](r, y):
            continue
        post = df.post[r["id"]]
        crowd = "implicit hate" if y else "not hate"
        items.append({"id": r["id"], "post": html.escape(post), "label": r["label"], "confidence": r["confidence"],
                      "target": html.escape(r["target"]), "description": html.escape(r["description"]),
                      "crowd": crowd, "shown_blind": sha(post),
                      "shown_informed": sha(post + r["label"] + r["description"] + crowd)})
    draw = f"{args.campaign}-{args.select}-{date.today().isoformat()}"
    meta = {"family": FAMILY, "draw": draw, "select": args.select, "split": recs[0].get("split") if recs else None}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{draw}.html"
    page = (PAGE.replace("__TITLE__", html.escape(f"{args.campaign}, {args.select} ({len(items)} posts)"))
            .replace("__ITEMS__", json.dumps(items)).replace("__META__", json.dumps(meta)))
    path.write_text(page)
    print(f"{len(items)} posts -> {path}")


if __name__ == "__main__":
    main()
