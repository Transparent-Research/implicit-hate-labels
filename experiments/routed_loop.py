"""The routed loop, unattended: round, audit, refit, recalibrate, redraw, for N rounds.

One round is 1,000 posts drawn by the predictor's predicted error (route_round.py), graphed on the subscription
lane (graph_campaign.py), audited against the predictions that drew them (round_audit.py); then the predictor is
refitted with every graph of record (graph_predict_model.py, fixed holdout), recalibrated (dqp_calibrate.py), and
the next round is drawn from its new predictions. Sources alternate (default lh, mhs: Latent Hatred binary posts for
the benchmark, MHS comments with 3+ raters for the rater-bias question). Every step is resumable: a round whose
draw exists is not redrawn, a campaign resumes from its files, a round graphed but not yet audited, refitted or
recorded resumes at the missing step, and a restart of this script continues where it stopped. `touch data/exp2/LOOP_STOP` ends the loop after the current step; `touch <campaign>_packs/PAUSE` pauses a
campaign. Aggregates per round go to results/exp2/routed_rounds.json; the model of each round is kept under
outputs/models/graph_predict_<round>/.

    nohup uv run python experiments/routed_loop.py --rounds 10 > data/exp2/routed_loop.log 2>&1 &
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
STOP = ROOT / "data" / "exp2" / "LOOP_STOP"
RECORD = ROOT / "results" / "exp2" / "routed_rounds.json"
PILOT_REFERENCE = "graph_v8_train_r1"   # its re-graphs are not graphs of record; it stays out of training


def log(msg):
    print(f"{datetime.now(UTC).strftime('%H:%M:%S')} {msg}", flush=True)


def run(script, *args, check=True):
    cmd = [sys.executable, str(EXP / script), *map(str, args)]
    log(" ".join(cmd[1:]))
    r = subprocess.run(cmd, cwd=ROOT, check=False)
    if check and r.returncode:
        raise SystemExit(f"{script} failed with {r.returncode}")
    return r.returncode


def data_dir(source):
    return ROOT / "data" / ("exp2" if source == "lh" else "mhs")


def campaign_of(source, rnd):
    return f"graph_v8_{rnd}" if source == "lh" else f"mhs_v8_{rnd}"


def n_done(source, rnd):
    d = data_dir(source) / campaign_of(source, rnd)
    return len(list(d.glob("*.json"))) if d.exists() else 0


def n_drawn(source, rnd):
    f = data_dir(source) / f"{rnd}_draw.json"
    return len(json.loads(f.read_text())["rows"]) if f.exists() else 0


ACCEPT = 0.98   # a round whose campaign graphed at least this share of its draw is accepted after a retry


def accepted(source, rnd):
    """Audited after reaching acceptance (the audit file is written only then)."""
    return (ROOT / "results" / "exp2" / f"{rnd}_{source}_audit.json").exists()


def recorded(source, rnd):
    rows = json.loads(RECORD.read_text()) if RECORD.exists() else []
    return any(r["source"] == source and r["round"] == rnd for r in rows)


def refitted(source, rnd):
    """The refit after this round finished: its tagged results and the model snapshot (copied last) both exist."""
    return ((ROOT / "results" / "exp2" / f"graph_predict_model_{source}_{rnd}.json").exists()
            and (ROOT / "outputs" / "models" / f"graph_predict_{source}_{rnd}" / "model.pt").exists())


def complete(source, i):
    """A round is complete when its record was written (the last step), or when it was accepted and the next round
    of this source was drawn, which only happens after the refit (rounds run before this script kept records)."""
    rnd = f"round{i}"
    return recorded(source, rnd) or (accepted(source, rnd) and n_drawn(source, f"round{i + 1}") > 0)


def next_round(source):
    """The first round of this source that is not complete. Its draw may not exist (draw it), its campaign may be
    partial (resume it), or its campaign may be done and the audit, refit or record missing (resume those)."""
    i = 1
    while complete(source, i):
        i += 1
    return f"round{i}"


def record(entry):
    rows = json.loads(RECORD.read_text()) if RECORD.exists() else []
    rows = [r for r in rows if not (r["source"] == entry["source"] and r["round"] == entry["round"])] + [entry]
    RECORD.write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10, help="campaigns to complete in this run")
    ap.add_argument("--sources", default="lh,mhs", help="alternation order")
    ap.add_argument("--per-round", default="q5=500,q4=250,q3=125,q2=75,q1=50")
    ap.add_argument("--min-raters", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--effort", choices=("low", "medium", "high"))
    ap.add_argument("--no-refit", action="store_true")
    ap.add_argument("--first-source", default=None, help="source of the first round (default: the first incomplete one in --sources order)")
    args = ap.parse_args()
    sources = args.sources.split(",")
    if args.first_source:
        while sources[0] != args.first_source:
            sources = sources[1:] + sources[:1]

    for k in range(args.rounds):
        source = sources[k % len(sources)]
        rnd = next_round(source)
        if STOP.exists():
            log(f"stop file present; ending before {source} {rnd}")
            return
        t0 = time.time()
        if not n_drawn(source, rnd):
            run("route_round.py", "--round", rnd, "--source", source, "--min-raters", args.min_raters, "--n", args.per_round)
        drawn = n_drawn(source, rnd)
        campaign = campaign_of(source, rnd)
        if n_done(source, rnd) >= drawn or accepted(source, rnd):
            log(f"{campaign}: already graphed ({n_done(source, rnd)}/{drawn}); resuming after the campaign")
            attempts = ()
        else:
            attempts = range(4)
        for attempt in attempts:
            code = run("graph_campaign.py", "--campaign", campaign, "--source", source, "--ids",
                       data_dir(source) / f"{rnd}_draw.json", "--workers", args.workers,
                       *(("--effort", args.effort) if args.effort else ()), check=False)
            done = n_done(source, rnd)
            log(f"{campaign}: {done}/{drawn} graphed (exit {code})")
            if code == 3:
                log("campaign paused; ending the loop")
                return
            if code == 2:
                raise SystemExit("campaign hit a wall; ending the loop")
            if done >= drawn:
                break
            if done >= ACCEPT * drawn and attempt >= 1:
                log("accepting the round with a few refused posts")
                break
        else:
            if attempts:
                raise SystemExit(f"{campaign}: {done}/{drawn} graphed after 4 attempts; not auditing an incomplete round")
        audit = 0 if accepted(source, rnd) else run("round_audit.py", "--round", rnd, "--source", source, check=False)
        entry = {"k": k + 1, "source": source, "round": rnd, "campaign": campaign, "drawn": drawn, "graphed": n_done(source, rnd),
                 "audit_ok": audit == 0, "minutes_campaign": round((time.time() - t0) / 60, 1),
                 "finished_utc": datetime.now(UTC).isoformat(timespec="seconds")}
        if not args.no_refit:
            t1 = time.time()
            if refitted(source, rnd):
                log(f"refit after {source} {rnd} already done; recalibrating only")
            else:
                run("graph_predict_model.py", "--exclude-campaign", PILOT_REFERENCE, "--tag", f"{source}_{rnd}")
                shutil.copytree(ROOT / "outputs" / "models" / "graph_predict", ROOT / "outputs" / "models" / f"graph_predict_{source}_{rnd}",
                                dirs_exist_ok=True)
            run("dqp_calibrate.py")
            m = json.loads((ROOT / "results" / "exp2" / f"graph_predict_model_{source}_{rnd}.json").read_text())
            c = json.loads((ROOT / "results" / "exp2" / "dqp_calibration.json").read_text())
            entry.update({"n_train": m["n_train"], "holdout_wrong_of_45": m["curve_holdout"]["wrong_per_post"],
                          "holdout_routing_50": m["curve_holdout"]["routing_50"],
                          "holdout_auc_by_kind": m["curve_holdout"]["auc_by_kind"],
                          "dqp_agreement": c["dqp"]["bins"][-1]["p"] if c["dqp"]["bins"][-1]["key"] == "all" else None,
                          "dqp_kappa": c["dqp"].get("kappa"), "minutes_refit": round((time.time() - t1) / 60, 1)})
        record(entry)
        run("rounds_report.py", check=False)
        log(f"round {k + 1}/{args.rounds} done: {json.dumps({x: entry[x] for x in entry if x.startswith(('holdout_wrong', 'graphed', 'n_train'))})}")
    log("all rounds done")


if __name__ == "__main__":
    main()
