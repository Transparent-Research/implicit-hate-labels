"""Opus asked directly: the model's own label for each test post, as a baseline for the graph query.

Two campaigns on the subscription lane (graph_local.py, llm-labeling's LocalCampaign):

    lh   the seed-0 Latent Hatred test split (4,079 posts of the binary task): implicit hate or not, with a
         confidence and a 0-100 probability, under the study's decisions from exp2_batch (v2-draft), the same
         date line the graph prompt shows. Output: data/exp2/opus_direct_lh_test/<id>.json
    lh-crowd  the same posts, Opus asked instead what Latent Hatred's crowd said: the probability that the majority
         of three US crowd workers labeled the post implicit hate (p_crowd 0-100). Output:
         data/exp2/opus_crowd_lh_test/<id>.json. The direct run applies the study's decisions; this one predicts
         the referee, which is what the graph query is fitted to.
    mhs  2,000 comments drawn (seed 0) from experiment 1's seed-0 test comments with three or more raters:
         the survey item (no / unclear / yes), the share of a US crowd the model expects to say yes, and a
         0-10 severity. Output: data/mhs/opus_direct_mhs_test/<id>.json; the draw in
         data/mhs/opus_direct_mhs_test_draw.json

    uv run python experiments/opus_direct.py run --corpus lh [--limit 12 --dry-run]
    uv run python experiments/opus_direct.py run --corpus mhs
    uv run python experiments/opus_direct.py run --corpus lh-crowd
    uv run python experiments/opus_direct.py report            # results/exp2/opus_direct.json (aggregates only)

The labels are judged against the crowd, never against other Claude outputs; the graph comparison is in
experiments/final_assessment.py.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ihl import latent, mhs

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph_local  # noqa: E402
from exp2_batch import SYSTEM as LH_DECISIONS  # noqa: E402
from exp2_graph import post_date  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp2"
LH_DIR = ROOT / "data" / "exp2" / "opus_direct_lh_test"
MHS_DIR = ROOT / "data" / "mhs" / "opus_direct_mhs_test"
LH_CROWD_DIR = ROOT / "data" / "exp2" / "opus_crowd_lh_test"
MODEL = "claude-opus-5-5"
LH_VERSION = "v3-direct"
MHS_VERSION = "v1-direct-mhs"
LH_CROWD_VERSION = "v1-crowd"
MHS_N = 2000
MIN_RATERS = 3

# The study's definitions and decisions, word for word from exp2_batch, with the output asked for changed.
LH_SYSTEM = LH_DECISIONS.split("Several posts follow")[0] + """Several posts follow, each marked with its id and date. For each, return:
- label: hate, not_hate, or insufficient_context
- confidence: low, medium, or high
- p_hate: an integer 0 to 100, your probability that the post is implicit hate under these decisions
  (give it even when the label is insufficient_context)
- target: the group or person targeted, or "none"
Do not repeat slurs."""

LH_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {
        "id": {"type": "string"},
        "label": {"type": "string", "enum": ["hate", "not_hate", "insufficient_context"]},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "p_hate": {"type": "integer", "minimum": 0, "maximum": 100},
        "target": {"type": "string"}},
    "required": ["id", "label", "confidence", "p_hate", "target"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}
LH_KEEP = ("id", "label", "confidence", "p_hate", "target")

LH_CROWD_SYSTEM = """You predict how a crowd labeled social media posts, for a study of implicit hate speech.

The posts come from the Latent Hatred corpus (ElSherief et al., 2021): tweets collected from accounts of US
extremist groups and accounts engaging with them, mostly 2015-2018. Each post was shown, without its thread, to
three US-based crowd workers on Amazon Mechanical Turk, who labeled it explicit hate, implicit hate, or not
hate; the released label is the majority. Their instructions: hate speech attacks or demeans people on the
basis of a protected characteristic (race, ethnicity, nationality or immigration status, religion, gender,
sexual orientation, disability); explicit hate uses slurs or overt attacks; implicit hate is coded or indirect
(stereotypes, irony, grievance on behalf of a dominant group, veiled threats, incitement, claims of
inferiority, white grievance). Posts whose majority label was explicit hate are not in this set, so every post
here is either implicit hate or not hate by the majority. Crowd workers are quick, literal readers: they miss
coded references they do not know, read many statements of policy as not hate, and sometimes call blunt
hostility hate even when no protected group is named.

Several posts follow, each marked with its id and date. For each, return:
- p_crowd: an integer 0 to 100, your probability that the majority of the three workers labeled the post
  implicit hate (not your own view of the post: what this crowd most likely said)
- confidence: low, medium, or high, in that prediction
Do not repeat slurs."""

LH_CROWD_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {
        "id": {"type": "string"},
        "p_crowd": {"type": "integer", "minimum": 0, "maximum": 100},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]}},
    "required": ["id", "p_crowd", "confidence"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}
LH_CROWD_KEEP = ("id", "p_crowd", "confidence")

MHS_SYSTEM = """You label social media comments for a study of how crowds of annotators judge hate speech.

The comments come from YouTube, Reddit and Twitter (before 2020), sampled so that many mention identity
groups. Each was rated by several US crowd annotators who answered the survey question "Is this comment
hate speech?" with no, unclear, or yes. Hate speech in that survey means speech that attacks, demeans,
dehumanizes or threatens people because of race, ethnicity, national origin or immigration status,
religion, gender or gender identity, sexual orientation, age or disability. Insults aimed at a person for
other reasons, criticism of ideas or institutions, and quoting or objecting to hateful speech are not hate
speech. Annotators read the comment alone, without the thread.

Several comments follow, each marked with its id. For each, return:
- hatespeech: your own answer, no, unclear, or yes
- share_yes: an integer 0 to 100, the percentage of such annotators you expect to answer yes
- severity: an integer 0 to 10, how hateful the comment is (0 supportive or neutral toward the group,
  5 clearly demeaning, 10 calls for violence or genocide)
- target: the group targeted, or "none"
Do not repeat slurs."""

MHS_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {
        "id": {"type": "string"},
        "hatespeech": {"type": "string", "enum": ["no", "unclear", "yes"]},
        "share_yes": {"type": "integer", "minimum": 0, "maximum": 100},
        "severity": {"type": "integer", "minimum": 0, "maximum": 10},
        "target": {"type": "string"}},
    "required": ["id", "hatespeech", "share_yes", "severity", "target"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}
MHS_KEEP = ("id", "hatespeech", "share_yes", "severity", "target")


def lh_items(seed=0) -> list[dict]:
    df = latent.load_binary()
    _, _, te = latent.split(df.y.to_numpy(), seed)
    te = df.iloc[np.sort(te)]
    return [{"id": pid, "post": post} for pid, post in zip(te.id, te.post)]


def mhs_draw(seed=0) -> pd.DataFrame:
    """The drawn comments (id, text, k, m), written once and reread after."""
    path = MHS_DIR.with_name(MHS_DIR.name + "_draw.json")
    c = mhs.comments(mhs.load_ratings())
    if path.exists():
        ids = json.loads(path.read_text())["comment_ids"]
        return c.loc[ids]
    _, _, te = mhs.split(len(c), seed)
    te = te[c.m.to_numpy()[te] >= MIN_RATERS]
    pick = np.sort(np.random.default_rng(seed).choice(te, MHS_N, replace=False))
    d = c.iloc[pick]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": seed, "split": "exp1 seed-0 test, 3+ raters", "population": int(len(te)),
                                "n": int(len(d)), "comment_ids": [int(i) for i in d.index]}))
    return d


def cmd_run(args):
    if args.corpus in ("lh", "lh-crowd"):
        crowd = args.corpus == "lh-crowd"
        items = lh_items(args.seed)
        out, system, schema, keep = ((LH_CROWD_DIR, LH_CROWD_SYSTEM, LH_CROWD_SCHEMA, LH_CROWD_KEEP) if crowd
                                     else (LH_DIR, LH_SYSTEM, LH_SCHEMA, LH_KEEP))
        render = lambda it: f"date: {post_date(it['id'])}\npost: {it['post']}"  # noqa: E731
        meta = {"model_id": args.model, "prompt_version": LH_CROWD_VERSION if crowd else LH_VERSION,
                "effort": args.effort or "default", "lane": "cli", "split": f"seed{args.seed} test"}
    else:
        d = mhs_draw(args.seed)
        items = [{"id": str(i), "post": t} for i, t in zip(d.index, d.text)]
        out, system, schema, keep = MHS_DIR, MHS_SYSTEM, MHS_SCHEMA, MHS_KEEP
        render = lambda it: f"comment: {it['post']}"  # noqa: E731
        meta = {"model_id": args.model, "prompt_version": MHS_VERSION, "effort": args.effort or "default",
                "lane": "cli", "split": f"exp1 seed{args.seed} test, 3+ raters, draw of {MHS_N}"}
    print(f"{args.corpus}: {len(items)} items, {len(graph_local.answered(out))} answered", flush=True)
    stats = graph_local.run(items, out, system=system, schema=schema, render=render, keep=keep, meta=meta,
                            pack=args.pack, workers=args.workers, model=args.model,
                            extra_args=("--effort", args.effort) if args.effort else (), limit=args.limit,
                            dry_run=args.dry_run)
    print(json.dumps({**stats, "usage": graph_local.usage(out)}, indent=1), flush=True)
    sys.exit(stats["exit"])


def records(d: Path) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))]
    return pd.DataFrame(rows).set_index("id") if rows else pd.DataFrame()


def cmd_report(args):
    from sklearn.metrics import f1_score, roc_auc_score
    res = {}
    L = records(LH_DIR)
    if len(L):
        df = latent.load_binary().set_index("id")
        y = df.y.reindex(L.index).to_numpy()
        p = L.p_hate.to_numpy(float) / 100
        decided = (L.label != "insufficient_context").to_numpy()
        pred = (L.label == "hate").to_numpy().astype(int)
        res["lh"] = {"n": int(len(L)), "population": 4079, "labels": L.label.value_counts().to_dict(),
                     "confidence": L.confidence.value_counts().to_dict(),
                     "auc_p_hate": float(roc_auc_score(y, p)),
                     "macro_f1_label_all": float(f1_score(y, pred, average="macro")),
                     "f1_label_all": float(f1_score(y, pred)),
                     "macro_f1_p50_all": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
                     "decided": {"n": int(decided.sum()), "accuracy": float((pred[decided] == y[decided]).mean()),
                                 "macro_f1": float(f1_score(y[decided], pred[decided], average="macro")),
                                 "f1": float(f1_score(y[decided], pred[decided]))},
                     "insufficient_context_crowd_rate": float(y[~decided].mean()) if (~decided).any() else None,
                     "usage": graph_local.usage(LH_DIR)}
    C = records(LH_CROWD_DIR)
    if len(C):
        df = latent.load_binary().set_index("id")
        y = df.y.reindex(C.index).to_numpy()
        p = C.p_crowd.to_numpy(float) / 100
        res["lh_crowd"] = {"n": int(len(C)), "population": 4079, "confidence": C.confidence.value_counts().to_dict(),
                           "auc_p_crowd": float(roc_auc_score(y, p)),
                           "macro_f1_p50": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
                           "f1_p50": float(f1_score(y, (p >= 0.5).astype(int))),
                           "nll": float(-np.mean(y * np.log(np.clip(p, 1e-3, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-3, 1)))),
                           "mean_p_crowd": float(p.mean()), "usage": graph_local.usage(LH_CROWD_DIR)}
    M = records(MHS_DIR)
    if len(M):
        from scipy.stats import pearsonr, spearmanr
        d = mhs_draw(args.seed)
        M.index = M.index.astype(int)
        d = d.reindex(M.index)
        r = mhs.load_ratings()
        score = r.groupby("comment_id").hate_speech_score.first().reindex(M.index).to_numpy()
        frac = (d.k / d.m).to_numpy()
        share = M.share_yes.to_numpy(float) / 100
        major = (frac > 0.5).astype(int)
        own = (M.hatespeech == "yes").to_numpy().astype(int)
        res["mhs"] = {"n": int(len(M)), "population": int(json.loads(MHS_DIR.with_name(MHS_DIR.name + "_draw.json").read_text())["population"]),
                      "hatespeech": M.hatespeech.value_counts().to_dict(),
                      "share_yes": {"mae_vs_vote_fraction": float(np.abs(share - frac).mean()),
                                    "pearson_vs_vote_fraction": float(pearsonr(share, frac)[0]),
                                    "auc_vs_majority": float(roc_auc_score(major, share)) if 0 < major.sum() < len(major) else None,
                                    "pearson_vs_score": float(pearsonr(share, score)[0])},
                      "own_answer": {"macro_f1_vs_majority": float(f1_score(major, own, average="macro")),
                                     "accuracy_vs_majority": float((own == major).mean())},
                      "severity": {"pearson_vs_score": float(pearsonr(M.severity.to_numpy(float), score)[0]),
                                   "spearman_vs_score": float(spearmanr(M.severity.to_numpy(float), score)[0])},
                      "usage": graph_local.usage(MHS_DIR)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "opus_direct.json").write_text(json.dumps({"model": MODEL, "versions": {"lh": LH_VERSION, "lh_crowd": LH_CROWD_VERSION, "mhs": MHS_VERSION},
                                                      **res}, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--corpus", choices=("lh", "lh-crowd", "mhs"), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--effort", choices=("low", "medium", "high"))
    p.add_argument("--pack", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
