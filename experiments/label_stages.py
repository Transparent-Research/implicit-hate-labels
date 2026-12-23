"""Label everything, in stages, with the record dqp needs at every step.

A stage is a population (a source and, for MHS, a rater-count band) labeled to exhaustion or to a cap, in rounds
of a fixed size. Each round is one routed round as routed_loop.py runs it: dqp draw by predicted-error quintile
(route_round.py), the campaign on the subscription lane (graph_campaign.py), the audit of the predictor on the
drawn posts (round_audit.py), and, every `refit_every` rounds, the predictor refit (graph_predict_model.py) and
recalibration (dqp_calibrate.py). The last round of a stage draws whatever is left. A plain stage (no predictor
scores, such as the explicit-hate posts) is one campaign over a listed pool.

Every step leaves its record: <round>_population.jsonl (raw and audit-corrected predicted cost), <round>_draw.json
(dqp-draw/1, inclusion probabilities), the campaign's per-call records, results/exp2/<round>_<source>_audit.json,
graph_predict_model_<source>_<round>.json, dqp_calibration.json, and a line in results/exp2/routed_rounds.json.
This script adds results/exp2/labeling_stages.json (stage, round, state, counts, times) and renders
report/labeling-progress.md after every step (labeling_progress.py). Resumable: a restart continues at the first
unfinished step. `touch data/exp2/LOOP_STOP` ends the run after the current step.

    nohup uv run python experiments/label_stages.py > data/exp2/label_stages.log 2>&1 &
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import route_round
import routed_loop as rl

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
STAGES = ROOT / "results" / "exp2" / "labeling_stages.json"

# the plan of 2026-12-22: Latent Hatred to the end, then 15,000 MHS comments, richest-rated first; extended
# 2026-12-23 with a second stack of MHS that finishes the corpus
PLAN = [
    {"stage": "lh_rest", "kind": "routed", "source": "lh", "round_size": 2000, "refit_every": 1,
     "why": "every ungraphed post of the Latent Hatred binary task (9,166 at the start)"},
    {"stage": "lh_explicit", "kind": "plain", "source": "lh", "campaign": "graph_v8_explicit", "split": "explicit",
     "why": "the 1,089 explicit_hate posts the binary task leaves out, so the corpus is graphed in entirety"},
    {"stage": "mhs_3plus", "kind": "routed", "source": "mhs", "min_raters": 3, "max_raters": None, "round_size": 2000,
     "refit_every": 2, "why": "every ungraphed MHS comment with three or more raters (7,184 at the start)"},
    {"stage": "mhs_2", "kind": "routed", "source": "mhs", "min_raters": 2, "max_raters": 2, "round_size": 2000,
     "refit_every": 2, "cap": 7816, "why": "two-rater comments up to the 15,000 MHS total, least confident first"},
    # the second stack of 2026-12-23: the rest of MHS (about 13,100 comments), so every comment has a graph
    {"stage": "mhs_2_rest", "kind": "routed", "source": "mhs", "min_raters": 2, "max_raters": 2, "round_size": 2000,
     "refit_every": 2, "why": "the two-rater comments left after mhs_2 (3,452 at the start)"},
    {"stage": "mhs_1", "kind": "routed", "source": "mhs", "min_raters": 1, "max_raters": 1, "round_size": 2000,
     "refit_every": 2, "why": "every one-rater comment (9,696 at the start), which completes MHS"},
]


def log(msg):
    print(f"{datetime.now(UTC).strftime('%H:%M:%S')} {msg}", flush=True)


def load_stages():
    return json.loads(STAGES.read_text()) if STAGES.exists() else {"plan": PLAN, "rounds": []}


def save_stages(st):
    STAGES.write_text(json.dumps(st, indent=1))
    rl.run("labeling_progress.py", check=False)


def stage_rounds(st, stage):
    return [r for r in st["rounds"] if r["stage"] == stage]


def graphed_in_stage(st, stage):
    return sum(r.get("graphed", 0) for r in stage_rounds(st, stage) if r["state"] == "done")


def step(st, stage, rnd, **fields):
    """Upsert the record of one round of a stage."""
    for r in st["rounds"]:
        if r["stage"] == stage and r["round"] == rnd:
            r.update(fields)
            break
    else:
        st["rounds"].append({"stage": stage, "round": rnd, **fields})
    save_stages(st)


def routed_stage(sp, st, args):
    source, size = sp["source"], sp["round_size"]
    k_in_stage = len([r for r in stage_rounds(st, sp["stage"]) if r["state"] == "done"])
    while True:
        if rl.STOP.exists():
            log("stop file present; ending")
            return False
        rnd = rl.next_round(source)
        owner = next((r["stage"] for r in st["rounds"] if r.get("source") == source and r["round"] == rnd), sp["stage"])
        if owner != sp["stage"]:   # a later stage's round is pending: this stage was finished before it was drawn
            log(f"stage {sp['stage']} complete: pending {source} {rnd} belongs to {owner}")
            return True
        pool = route_round.population(source, sp.get("min_raters", 3), sp.get("max_raters"))
        left = len(pool)
        if sp.get("cap") is not None:
            left = min(left, sp["cap"] - graphed_in_stage(st, sp["stage"]))
        if left <= 0 and not rl.n_drawn(source, rnd):
            log(f"stage {sp['stage']} complete: nothing left to draw")
            return True
        if left < len(pool) and left <= size:   # the cap, not the pool, ends the stage: draw what the cap leaves
            n = route_round.allocation(left)
        else:
            n = "all" if left <= size else route_round.allocation(size)
        t0 = time.time()
        step(st, sp["stage"], rnd, source=source, state="drawing", started_utc=datetime.now(UTC).isoformat(timespec="seconds"))
        if not rl.n_drawn(source, rnd):
            # pool and allocation are the draw's record: written when the draw is made, never on a resume, when the
            # pool no longer holds this round's posts
            step(st, sp["stage"], rnd, pool=int(len(pool)), allocation=n, last=left <= size)
            extra = ["--max-raters", sp["max_raters"]] if sp.get("max_raters") is not None else []
            code = rl.run("route_round.py", "--round", rnd, "--source", source, "--min-raters", sp.get("min_raters", 3),
                          "--n", n, *extra, check=False)
            if code == route_round.EMPTY:
                step(st, sp["stage"], rnd, state="empty")
                log(f"stage {sp['stage']} complete: population empty")
                return True
            if code:
                raise SystemExit(f"route_round failed with {code}")
        drawn = rl.n_drawn(source, rnd)
        campaign = rl.campaign_of(source, rnd)
        step(st, sp["stage"], rnd, state="graphing", drawn=drawn, campaign=campaign)
        if rl.n_done(source, rnd) < drawn and not rl.accepted(source, rnd):
            for attempt in range(4):
                code = rl.run("graph_campaign.py", "--campaign", campaign, "--source", source, "--ids",
                              rl.data_dir(source) / f"{rnd}_draw.json", "--workers", args.workers,
                              *(("--effort", args.effort) if args.effort else ()), check=False)
                done = rl.n_done(source, rnd)
                log(f"{campaign}: {done}/{drawn} graphed (exit {code})")
                step(st, sp["stage"], rnd, graphed=done, campaign_exit=code)
                if code == 3:
                    log("campaign paused; ending")
                    return False
                if code == 2:
                    raise SystemExit("campaign hit a wall; ending")
                if done >= drawn or (done >= rl.ACCEPT * drawn and attempt >= 1):
                    break
            else:
                raise SystemExit(f"{campaign}: {done}/{drawn} graphed after 4 attempts")
        step(st, sp["stage"], rnd, state="auditing", graphed=rl.n_done(source, rnd),
             minutes_campaign=round((time.time() - t0) / 60, 1))
        audit = 0 if rl.accepted(source, rnd) else rl.run("round_audit.py", "--round", rnd, "--source", source, check=False)
        entry = {"k": len(st["rounds"]), "stage": sp["stage"], "source": source, "round": rnd, "campaign": campaign, "drawn": drawn,
                 "graphed": rl.n_done(source, rnd), "audit_ok": audit == 0, "minutes_campaign": round((time.time() - t0) / 60, 1),
                 "finished_utc": datetime.now(UTC).isoformat(timespec="seconds")}
        k_in_stage += 1
        last = next((r for r in stage_rounds(st, sp["stage"]) if r["round"] == rnd), {}).get("last", left <= size)
        refit = sp["refit_every"] and (k_in_stage % sp["refit_every"] == 0 or last)
        if refit:
            step(st, sp["stage"], rnd, state="refitting")
            t1 = time.time()
            if not rl.refitted(source, rnd):
                rl.run("graph_predict_model.py", "--exclude-campaign", rl.PILOT_REFERENCE, "--tag", f"{source}_{rnd}")
                shutil.copytree(ROOT / "outputs" / "models" / "graph_predict", ROOT / "outputs" / "models" / f"graph_predict_{source}_{rnd}",
                                dirs_exist_ok=True)
            rl.run("dqp_calibrate.py")
            rl.run("audit_calibration.py", check=False)
            m = json.loads((ROOT / "results" / "exp2" / f"graph_predict_model_{source}_{rnd}.json").read_text())
            c = json.loads((ROOT / "results" / "exp2" / "dqp_calibration.json").read_text())
            entry.update({"n_train": m["n_train"], "holdout_wrong_of_45": m["curve_holdout"]["wrong_per_post"],
                          "holdout_routing_50": m["curve_holdout"]["routing_50"], "holdout_auc_by_kind": m["curve_holdout"]["auc_by_kind"],
                          "holdout_by_domain": m.get("curve_holdout_by_domain"),
                          "dqp_agreement": c["dqp"]["bins"][-1]["p"] if c["dqp"]["bins"][-1]["key"] == "all" else None,
                          "dqp_kappa": c["dqp"].get("kappa"), "minutes_refit": round((time.time() - t1) / 60, 1)})
        rl.record(entry)
        rl.run("rounds_report.py", check=False)
        step(st, sp["stage"], rnd, state="done", refit=bool(refit), finished_utc=entry["finished_utc"],
             minutes_total=round((time.time() - t0) / 60, 1), holdout_wrong_of_45=entry.get("holdout_wrong_of_45"))
        log(f"{sp['stage']} {rnd} done: {entry['graphed']} graphed" + (f", holdout {entry['holdout_wrong_of_45']:.2f}" if refit else ""))


def plain_stage(sp, st, args):
    campaign, source = sp["campaign"], sp["source"]
    d = rl.data_dir(source) / campaign
    if sp["split"] != "explicit":
        raise SystemExit(f"plain stage {sp['stage']}: only the explicit split has a known pool size")
    pool = len(__import__("ihl.latent", fromlist=["x"]).load_explicit())
    if d.exists() and pool and len(list(d.glob("*.json"))) >= rl.ACCEPT * pool:
        log(f"stage {sp['stage']} already graphed")
        return True
    if rl.STOP.exists():
        return False
    t0 = time.time()
    step(st, sp["stage"], "all", source=source, state="graphing", pool=pool, campaign=campaign,
         started_utc=datetime.now(UTC).isoformat(timespec="seconds"))
    for attempt in range(4):
        code = rl.run("graph_campaign.py", "--campaign", campaign, "--source", source, "--split", sp["split"],
                      "--workers", args.workers, *(("--effort", args.effort) if args.effort else ()), check=False)
        done = len(list(d.glob("*.json")))
        log(f"{campaign}: {done}/{pool} graphed (exit {code})")
        step(st, sp["stage"], "all", graphed=done, campaign_exit=code)
        if code == 3:
            return False
        if code == 2:
            raise SystemExit("campaign hit a wall; ending")
        if done >= pool or (done >= rl.ACCEPT * pool and attempt >= 1):
            break
    else:
        raise SystemExit(f"{campaign}: {done}/{pool} graphed after 4 attempts")
    step(st, sp["stage"], "all", state="done", finished_utc=datetime.now(UTC).isoformat(timespec="seconds"),
         minutes_total=round((time.time() - t0) / 60, 1))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--effort", choices=("low", "medium", "high"))
    ap.add_argument("--stages", default=None, help="comma-separated stage names to run (default: the whole plan)")
    args = ap.parse_args()
    st = load_stages()
    st["plan"] = PLAN
    save_stages(st)
    for sp in PLAN:
        if args.stages and sp["stage"] not in args.stages.split(","):
            continue
        log(f"=== stage {sp['stage']}: {sp['why']}")
        ok = routed_stage(sp, st, args) if sp["kind"] == "routed" else plain_stage(sp, st, args)
        if not ok:
            return
    log("all stages done")


if __name__ == "__main__":
    main()
