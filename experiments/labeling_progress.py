"""Render report/labeling-progress.md: the stages of the labeling campaign and where each stands.

Reads results/exp2/labeling_stages.json (label_stages.py), the campaign directories (graph counts, tokens), the
audits and the refits. Rewrites the generated part of the report between its markers; the prose above them is
written by hand. label_stages.py calls this after every step.

    uv run python experiments/labeling_progress.py
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import graph_local

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "exp2"
DOC = ROOT / "report" / "labeling-progress.md"
BEGIN, END = "<!-- progress:begin -->", "<!-- progress:end -->"


def count(source, campaign):
    d = ROOT / "data" / ("exp2" if source == "lh" else "mhs") / campaign
    return len(list(d.glob("*.json"))) if d.exists() else 0


def totals():
    out = {}
    for source, sub, prefix in (("lh", "exp2", "graph_v8_"), ("mhs", "mhs", "mhs_v8_")):
        ids = set()   # unique posts: two early MHS campaigns graphed 70 comments both
        for d in (ROOT / "data" / sub).glob(f"{prefix}*"):
            if d.is_dir() and not d.name.endswith("_packs"):
                ids |= {p.stem for p in d.glob("*.json")}
        out[source] = len(ids)
    return out


def main():
    st = json.loads((RES / "labeling_stages.json").read_text()) if (RES / "labeling_stages.json").exists() else {"plan": [], "rounds": []}
    tot = totals()
    lines = [BEGIN, "", f"*Rendered {datetime.now(UTC).strftime('%Y-%m-%d %H:%M')} UTC by experiments/labeling_progress.py. "
             f"Graphs of record: Latent Hatred {tot['lh']:,} (binary task 20,391 posts, plus 1,089 explicit), MHS {tot['mhs']:,} of 39,565 comments.*", ""]
    lines += ["### Stages", "", "| Stage | Population | Round size | Refit every | Rounds done | Graphed in stage | State |", "|---|---|---|---|---|---|---|"]
    for sp in st["plan"]:
        rows = [r for r in st["rounds"] if r["stage"] == sp["stage"]]
        done = [r for r in rows if r["state"] == "done"]
        graphed = sum(r.get("graphed", 0) for r in rows)
        state = "not started" if not rows else ("complete" if all(r["state"] in ("done", "empty") for r in rows) and
                                                 (sp["kind"] == "plain" or any(r["state"] == "empty" or r.get("allocation") == "all" or
                                                  (sp.get("cap") and graphed >= sp["cap"]) for r in rows)) else rows[-1]["state"])
        size = sp.get("round_size", "one campaign")
        lines.append(f"| {sp['stage']} | {sp['why']} | {size} | {sp.get('refit_every', '') or ''} | {len(done)} | {graphed:,} | {state} |")
    lines += ["", "### Rounds", "", "| Stage | Round | Pool when drawn | Allocation | Drawn | Graphed | Output tokens / post | Audit: predicted / actual over the pool | Refit: holdout wrong of 45 | Minutes | State |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in st["rounds"]:
        a = RES / f"{r['round']}_{r.get('source', '')}_audit.json"
        aud = ""
        if a.exists():
            j = json.load(a.open())["population_estimate"]
            aud = f"{j['predicted_wrong']:.2f} / {j['actual_wrong']:.2f}"
        tok = graph_local.usage(ROOT / "data" / ("exp2" if r.get("source") == "lh" else "mhs") / r["campaign"]).get("output_tokens_per_post") if r.get("campaign") else None
        hw = r.get("holdout_wrong_of_45")
        lines.append(f"| {r['stage']} | {r['round']} | {format(r['pool'], ',') if r.get('pool') is not None else ''} | {r.get('allocation', '')} | {r.get('drawn', '')} | {r.get('graphed', '')} | "
                     f"{'' if tok is None else f'{tok:.0f}'} | {aud} | {'' if hw is None else f'{hw:.2f}'} | {r.get('minutes_total', '')} | {r['state']} |")
    lines += ["", "What each round leaves behind, for dqp: `<round>_population.jsonl` (every candidate with its stratum, raw and audit-corrected "
              "predicted cost), `<round>_draw.json` (dqp-draw/1: the sample with inclusion probabilities), `<round>_predictions.parquet` (the predictions "
              "that drew it), the campaign's per-call records (what the model was shown, tokens, cost), `results/exp2/<round>_<source>_audit.json` "
              "(the predictor against the LLM's graphs by stratum and over the pool, with dqp's per-stratum agreement), and after a refit "
              "`graph_predict_model_<source>_<round>.json`, `dqp_calibration.json` and `audit_calibration.json`.", "", END]
    gen = "\n".join(lines)
    if DOC.exists() and BEGIN in DOC.read_text():
        t = DOC.read_text()
        t = t[: t.index(BEGIN)] + gen + t[t.index(END) + len(END):]
    else:
        t = (DOC.read_text().rstrip("\n") + "\n\n" if DOC.exists() else "") + gen + "\n"
    DOC.write_text(t)
    print(f"{len(st['rounds'])} steps -> {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
