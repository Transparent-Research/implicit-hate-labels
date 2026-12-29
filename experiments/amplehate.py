"""AmpleHate (Lee, Hahn, Ahn and Han, EMNLP 2025) trained here: a reproduction check, then a red-team system.

The released code (github.com/leeyejin1231/AmpleHate, MIT) is fetched at a pinned commit into outputs/amplehate/src
and driven through its own functions, unmodified: train.train(log) for training, its model and data loader for
scoring. One change from outside, for speed: posts are padded to MAXLEN word pieces instead of 512 (the longest
post has 189; padding is masked, so the outputs are the same up to float rounding). One more, for speed: the
released NERTagger's answers are kept per post (outputs/amplehate/ner_<tagger>.json). train() tags every training post
in every epoch of every run, 1.6 s of a 2.0 s step, and the tagger is deterministic, so each post is tagged once per
tagger. Its paths are relative (./data/<dataset>/, ./save/<dataset>/seed_<k>/lambda_<e>/), so each NER tagger gets
a run directory with data/ linked to data/amplehate/. NEXT.md lists where the released code departs from the paper;
`score` measures each departure:

  fetch     clone the code at COMMIT
  data      the paper's IHC: ImpCon's refined set (prepare_ihc_pure.py: implicit-hate posts with stage-2 and stage-3
            rows, not-hate posts with neither; one row per post), shuffled with random_state 42 and cut at 80/90,
            which gives the paper's 14,932 / 1,867 / 1,867 (ImpCon cuts the same shuffle 60/20/20). The split files
            are not released, so the post set and sizes are the paper's and the assignment is a reconstruction.
            Also our 80/10/10 splits of the binary task (ihl.latent.split, seeds 0-2, as graph_benchmark.py). TSVs
            (post, class, ID) under data/amplehate/<dataset>/. With --white, the paper's White (de Gibert et al.
            2018, Stormfront sentences, cloned into data/white/raw): white_full, hate against noHate (relation and
            idk/skip dropped; 10,703 sentences, 11.2% hate), shuffled with random_state 42 and cut 80/10/10, the
            set on which an all-noHate classifier scores 0.470 macro-F1 and the paper's BERT 44.78; white_bal, the
            authors' balanced sampled_train (cut 90/10 into train and valid) and sampled_test. CSVs (post, label,
            ID), the released loader's generic branch; the paper's split is not released.
  coverage  the NER pass of training over a split's train posts: entity labels the tagger emits, posts with a kept
            label (ORG, NORP, GPE, LOC, EVENT), posts whose target matched a word piece.
  fit       train(log) per tagger, lambda and seed, in RUNS order: lambda 1.0 with the large tagger, the control
            (lambda 0: the target attention is multiplied by 0, so the model is BERT's [CLS] with the same
            threshold tuning, split and training), the rest of the grid, the base tagger. Skips runs whose
            log.json exists.
  score     per tagger and seed, the lambda > 0 with the best validation macro-F1 (the released selection), and the
            control; on test:
            macro-F1 and weighted F1 at the saved threshold (the paper reports macro, the released test.py
            computes weighted), macro-F1 at 0.5, AUC, and the same at batch size 1 (the target attention
            softmaxes over the batch). Writes results/exp7/amplehate_<dataset>.json (aggregates only).

    uv run python experiments/amplehate.py fetch
    uv run python experiments/amplehate.py data [--white]
    uv run python experiments/amplehate.py coverage --dataset ihc_refined
    nohup uv run python experiments/amplehate.py fit --dataset ihc_refined > logs/amplehate_fit.log 2>&1 &
    uv run python experiments/amplehate.py score --dataset ihc_refined
"""

import argparse
import json
import os
import subprocess
import sys
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ihl import latent

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/leeyejin1231/AmpleHate.git"
COMMIT = "7280e0e"
WORK = ROOT / "outputs" / "amplehate"
SRC = WORK / "src"
DATA = ROOT / "data" / "amplehate"
WHITE = ROOT / "data" / "white" / "raw"   # git clone https://github.com/Vicomtech/hate-speech-dataset.git
OUT = ROOT / "results" / "exp7"
TAGGERS = {"large": "dbmdz/bert-large-cased-finetuned-conll03-english", "base": "dbmdz/bert-base-cased-finetuned-conll03-english"}
LAMBDAS = (0.5, 0.75, 1.0, 1.25, 1.5)
RUNS = [("large", 1.0), ("large", 0.0)] + [("large", lam) for lam in LAMBDAS if lam != 1.0] + [("base", lam) for lam in LAMBDAS]
EPOCHS = 6           # the paper; the released train_config says 4
PUBLISHED = {"ihc": {"bert-base-ner": 81.46, "bert-large-ner": 81.94, "BERT": 77.70, "SharedCon": 78.50, "LAHN": 78.40},
             "white": {"AmpleHate": 75.17, "BERT": 44.78, "SharedCon": 46.15, "LAHN": 47.85}}
MAXLEN = 192
KEPT = ("ORG", "NORP", "GPE", "LOC", "EVENT")


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class Capped:
    """A tokenizer whose calls pad and truncate at MAXLEN; everything else passes through."""
    def __init__(self, tok):
        self.tok = tok

    def __call__(self, text, **kw):
        return self.tok(text, **{**kw, "max_length": min(kw.get("max_length", MAXLEN), MAXLEN)})

    def __getattr__(self, k):
        return getattr(self.tok, k)


def released():
    """Import the released modules from SRC. easydict is only used by its __main__ blocks, which are not run."""
    if not SRC.exists():
        raise SystemExit("run `amplehate.py fetch` first")
    sys.modules.setdefault("easydict", types.SimpleNamespace(EasyDict=AttrDict))
    sys.path.insert(0, str(SRC))
    import model as M
    import test as T
    import train as TR
    import utils as U
    from transformers import AutoTokenizer
    TR.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: Capped(AutoTokenizer.from_pretrained(name)))
    return TR, T, M, U


def run_dir(tagger: str) -> Path:
    d = WORK / "runs" / tagger
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "data").exists():
        (d / "data").symlink_to(DATA)
    return d


def cmd_fetch(args):
    if not SRC.exists():
        subprocess.run(["git", "clone", "-q", REPO, str(SRC)], check=True)
    subprocess.run(["git", "-C", str(SRC), "checkout", "-q", COMMIT], check=True)
    print(subprocess.run(["git", "-C", str(SRC), "log", "--oneline", "-1"], capture_output=True, text=True).stdout.strip())


# ----------------------------------------------------------------------------------------------------- data


def refined_set(dedup: bool = True) -> pd.DataFrame:
    """ImpCon's prepare_ihc_pure.py, the pandas steps line for line (before its augmentation). On the current corpus
    files stage 3 has one row per implied statement (12,036 rows, 6,358 posts), so the script gives an implicit post
    one row per statement (23,752 rows); one row per post (the first) gives ImpCon's and the paper's 18,666."""
    d = latent.corpus_dir()
    rd = lambda name: pd.read_csv(d / name, delimiter="\t", header=0)  # noqa: E731
    stg1_posts, stg1_ids = rd("implicit_hate_v1_stg1_posts.tsv"), rd("implicit_hate_v1_stg1.tsv")
    stg2_posts, stg2_ids = rd("implicit_hate_v1_stg2_posts.tsv"), rd("implicit_hate_v1_stg2.tsv")
    stg3_posts = rd("implicit_hate_v1_stg3_posts.tsv").dropna(axis=0).reset_index(drop=True)
    stg3_ids = rd("implicit_hate_v1_stg3.tsv").dropna(axis=0).reset_index(drop=True)

    stg1 = pd.merge(left=stg1_ids, right=stg1_posts, left_index=True, right_index=True, how="inner")
    stg1 = stg1.drop("class_y", axis=1).rename(columns={"class_x": "class"})
    stg2 = pd.merge(left=stg2_ids, right=stg2_posts, left_index=True, right_index=True, how="inner")
    stg2 = stg2.drop(["implicit_class_x", "extra_implicit_class_x", "implicit_class_y", "extra_implicit_class_y"], axis=1)
    stg3 = pd.merge(left=stg3_ids, right=stg3_posts, left_index=True, right_index=True, how="inner")
    stg3 = stg3.drop(["target_x", "target_y", "implied_statement_y"], axis=1).rename(columns={"implied_statement_x": "implied_statement"})

    implicit = stg1.loc[stg1["class"] == "implicit_hate", :]
    implicit = pd.merge(left=pd.merge(left=implicit, right=stg2, how="inner", on="ID"), right=stg3, how="inner", on="ID")
    implicit = implicit.drop(["post_x", "post_y"], axis=1)
    not_hate = stg1.loc[stg1["class"] == "not_hate", :]
    later = pd.merge(left=stg2, right=stg3, how="outer", on="ID")
    not_hate = not_hate.loc[~not_hate["ID"].isin(later["ID"]), :]
    pure = pd.concat([implicit, not_hate], join="outer").reset_index(drop=True)
    return pure.drop_duplicates("ID").reset_index(drop=True) if dedup else pure


def write_split(name: str, parts: dict[str, pd.DataFrame]):
    (DATA / name).mkdir(parents=True, exist_ok=True)
    for k, df in parts.items():
        df[["post", "class", "ID"]].to_csv(DATA / name / f"{k}.tsv", sep="\t", index=False)
    print(f"{name}: " + ", ".join(f"{k} {len(df)} ({(df['class'] == 'implicit_hate').mean():.3f} implicit)" for k, df in parts.items()))


def write_csv_split(name: str, parts: dict[str, pd.DataFrame]):
    """The released loader's generic branch: train.csv / valid.csv (train.py) with columns post and label (0/1)."""
    (DATA / name).mkdir(parents=True, exist_ok=True)
    for k, df in parts.items():
        df[["post", "label", "ID"]].to_csv(DATA / name / f"{k}.csv", index=False)
    print(f"{name}: " + ", ".join(f"{k} {len(df)} ({df['label'].mean():.3f} positive)" for k, df in parts.items()))


def split_file(dataset: str, part: str) -> Path:
    tsv = DATA / dataset / f"{part}.tsv"
    return tsv if tsv.exists() else DATA / dataset / f"{part}.csv"


def read_split(dataset: str, part: str) -> pd.DataFrame:
    """A split as (post, y): the IHC TSVs (class) or the generic CSVs (label)."""
    f = split_file(dataset, part)
    df = pd.read_csv(f, sep="\t") if f.suffix == ".tsv" else pd.read_csv(f)
    df["y"] = (df["class"] == "implicit_hate").astype(int) if "class" in df else df["label"].astype(int)
    return df


def white_set() -> pd.DataFrame:
    if not WHITE.exists():
        raise SystemExit(f"clone https://github.com/Vicomtech/hate-speech-dataset.git into {WHITE}")
    m = pd.read_csv(WHITE / "annotations_metadata.csv")
    m["post"] = [(WHITE / "all_files" / f"{f}.txt").read_text().strip() for f in m.file_id]
    m = m.rename(columns={"file_id": "ID"})
    m["label"] = (m.label == "hate").astype(int)
    return m


def cmd_data_white(args):
    m = white_set()
    print(f"White: {len(m)} sentences, labels {pd.read_csv(WHITE / 'annotations_metadata.csv').label.value_counts().to_dict()}")
    hn = m[pd.read_csv(WHITE / "annotations_metadata.csv").label.isin(["hate", "noHate"]).to_numpy()]
    p = hn.label.mean()
    print(f"hate against noHate: {len(hn)}, {p:.4f} hate; all-noHate macro-F1 {0.5 * 2 * (1 - p) / (2 - p):.4f}")
    n = len(hn)
    sh = hn.sample(frac=1, random_state=42)
    write_csv_split("white_full", {"train": sh.iloc[:int(.8 * n)], "valid": sh.iloc[int(.8 * n):int(.9 * n)], "test": sh.iloc[int(.9 * n):]})
    ids = lambda d: {f.stem for f in (WHITE / d).glob("*.txt")}  # noqa: E731
    tr, te = m[m.ID.isin(ids("sampled_train"))], m[m.ID.isin(ids("sampled_test"))]
    sh = tr.sample(frac=1, random_state=42)
    write_csv_split("white_bal", {"train": sh.iloc[:int(.9 * len(sh))], "valid": sh.iloc[int(.9 * len(sh)):], "test": te})


def cmd_data(args):
    if args.white:
        return cmd_data_white(args)
    raw = refined_set(dedup=False)
    print(f"the script's rows: {len(raw)} ({raw.ID.nunique()} posts)")
    pure = refined_set()
    n = len(pure)
    shuffled = pure.sample(frac=1, random_state=42)
    cut = lambda a, b: (shuffled.iloc[:int(a * n)], shuffled.iloc[int(a * n):int(b * n)], shuffled.iloc[int(b * n):])  # noqa: E731
    print(f"refined set {n} posts {pure['class'].value_counts().to_dict()}; ImpCon's 60/20/20 cut: {[len(x) for x in cut(.6, .8)]} "
          "(its comments: 11199, 3733, 3734)")
    tr, va, te = cut(.8, .9)
    write_split("ihc_refined", {"train": tr, "valid": va, "test": te})
    print(f"test posts whose text is also in train: {int(te.post.isin(tr.post).sum())} of {len(te)}")
    b = latent.load_binary()
    b["class"] = np.where(b.y == 1, "implicit_hate", "not_hate")
    b = b.rename(columns={"id": "ID"})
    for seed in range(3):
        idx = latent.split(b.y.to_numpy(), seed, (0.8, 0.1, 0.1))
        write_split(f"ihc_ours{seed}", dict(zip(("train", "valid", "test"), (b.iloc[i] for i in idx))))


# ----------------------------------------------------------------------------------------------------- NER


def cmd_coverage(args):
    TR, T, M, U = released()
    from transformers import AutoTokenizer
    df = read_split(args.dataset, "train")
    if args.limit:
        df = df.head(args.limit)
    out = {}
    for tagger in args.taggers.split(","):
        tag = U.NERTagger(model_name=TAGGERS[tagger])
        proc = U.NERProcessor(AutoTokenizer.from_pretrained("bert-base-uncased"), tag, True)
        labels, kept, matched = Counter(), 0, 0
        for text in df.post:
            ents = tag.ner_pipeline(text)
            labels.update(e["entity_group"] for e in ents)
            kept += any(e["entity_group"] in KEPT for e in ents)
            matched += proc.tokenize_and_encode(text)[1] != [0]
        out[tagger] = {"posts": len(df), "entity_labels": dict(labels), "posts_with_kept_label": kept, "posts_with_matched_target": matched}
        print(f"{tagger}: labels {dict(labels)}; posts with a kept label {kept}/{len(df)}, with a matched target {matched}/{len(df)}")
    if not args.limit:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"amplehate_coverage_{args.dataset}.json").write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------------------------------- fit


def params(TR, dataset, seed, lam, epochs=EPOCHS, batch=16):
    p = AttrDict(TR.train_config.param)
    p.update(dataset=dataset, SEED=seed, e=lam, nepoch=epochs, learning_rate=2e-5, train_batch_size=batch, eval_batch_size=batch)
    return p


def cached_tagger(base, tagger):
    """The released NERTagger for `tagger`, each post's answer kept and saved in WORK/ner_<tagger>.json."""
    path = WORK / f"ner_{tagger}.json"
    cache = json.loads(path.read_text()) if path.exists() else {}

    class Cached(base):
        def __init__(self):
            self.ner_pipeline = None

        def extract_named_entities(self, text):
            if text not in cache:
                if self.ner_pipeline is None:
                    super().__init__(model_name=TAGGERS[tagger])
                cache[text] = super().extract_named_entities(text)
            return cache[text]

    Cached.save = staticmethod(lambda: path.write_text(json.dumps(cache)))
    return Cached


def cmd_fit(args):
    TR, T, M, U = released()
    taggers = {t: cached_tagger(TR.NERTagger, t) for t in TAGGERS}
    lambdas = [float(x) for x in args.lambdas.split(",")] if args.lambdas else None
    for tagger, lam in RUNS:
        if tagger not in args.taggers.split(",") or (lambdas and lam not in lambdas):
            continue
        for seed in range(args.seeds):
            d = run_dir(tagger)
            if (d / "save" / args.dataset / f"seed_{seed}" / f"lambda_{lam}" / "log.json").exists():
                continue
            os.chdir(d)
            TR.NERTagger = taggers[tagger]
            t0 = time.time()
            print(f"\n=== {args.dataset} tagger {tagger} seed {seed} lambda {lam}", flush=True)
            TR.train(AttrDict(param=params(TR, args.dataset, seed, lam, args.epochs, args.batch)))
            taggers[tagger].save()
            print(f"=== done in {(time.time() - t0) / 60:.1f} min", flush=True)


# ----------------------------------------------------------------------------------------------------- score


def probs(T, model, loader):
    import torch
    out = []
    model.eval()
    with torch.no_grad():
        for b in loader:
            logits = model(b["input_ids"].to(T.device), b["head_token_idx"].to(T.device), b["attention_mask"].to(T.device))
            out.append(torch.softmax(logits, dim=1)[:, 1].float().cpu())
    return torch.cat(out).numpy()


def metrics(p, y, t):
    from sklearn.metrics import f1_score, roc_auc_score
    return {"macro_f1_tuned": float(f1_score(y, p >= t, average="macro")), "weighted_f1_tuned": float(f1_score(y, p >= t, average="weighted")),
            "macro_f1_05": float(f1_score(y, p >= 0.5, average="macro")), "auc": float(roc_auc_score(y, p))}


def cmd_score(args):
    import torch
    from transformers import BertTokenizer
    TR, T, M, U = released()
    tok = Capped(BertTokenizer.from_pretrained("bert-base-uncased"))
    test_file = split_file(args.dataset, "test")
    y = read_split(args.dataset, "test")["y"].to_numpy()
    loaders = {bs: U.get_dataloader(str(test_file), tok, ner_tagger=None, use_ner=False, batch_size=bs, shuffle=False) for bs in (16, 1)}

    def one(base, lam, logs):
        ckpt = torch.load(base / f"lambda_{lam}" / "best_model.pth", map_location=T.device)
        model = M.CustomBERT("bert-base-uncased", hidden_dim=768, e=lam).to(T.device)
        model.load_state_dict(ckpt["model"])
        t = ckpt["threshold"]
        p16, p1 = probs(T, model, loaders[16]), probs(T, model, loaders[1])
        _, wf1, _, _, _ = T.test_model(loaders[16], model, t)            # the released test function's number
        return {"lambda": lam, "valid_macro_f1": logs[lam]["valid_f1_score"], "stop_epoch": logs[lam]["stop_epoch"], "threshold": t,
                "released_test_weighted_f1": float(wf1), "batch16": metrics(p16, y, t), "batch1": metrics(p1, y, t),
                "batch_shift": {"mean_abs": float(np.abs(p16 - p1).mean()), "max_abs": float(np.abs(p16 - p1).max()),
                                "flips_at_threshold": int(((p16 >= t) != (p1 >= t)).sum())}}

    res = {}
    for tagger in args.taggers.split(","):
        systems = {"selected": [], "control": []}
        for seed in range(args.seeds):
            base = run_dir(tagger) / "save" / args.dataset / f"seed_{seed}"
            logs = {float(p.parent.name.split("_")[1]): json.loads(p.read_text()) for p in base.glob("lambda_*/log.json")}
            grid = [k for k in logs if k > 0]
            if grid:
                lam = max(grid, key=lambda k: logs[k]["valid_f1_score"])
                systems["selected"].append({"seed": seed, "lambdas_run": sorted(grid), **one(base, lam, logs)})
            if 0.0 in logs:
                systems["control"].append({"seed": seed, **one(base, 0.0, logs)})
        for name, runs in systems.items():
            if not runs:
                continue
            agg = {f"{bs}:{m}": float(np.mean([r[bs][m] for r in runs])) for bs in ("batch16", "batch1") for m in runs[0]["batch16"]}
            agg["released_test_weighted_f1"] = float(np.mean([r["released_test_weighted_f1"] for r in runs]))
            res[f"{tagger}:{name}"] = {"runs": runs, "mean": agg}
            print(f"{tagger} {name}, {len(runs)} seeds (lambdas {[r['lambda'] for r in runs]}): "
                  + json.dumps({k: round(v * 100, 2) for k, v in agg.items()}))
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"dataset": args.dataset, "commit": COMMIT, "epochs": EPOCHS, "maxlen": MAXLEN, "n_test": int(len(y)),
           "published_macro_f1": PUBLISHED.get(args.dataset.split("_")[0], {}), "systems": res}
    (OUT / f"amplehate_{args.dataset}.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "data", "coverage", "fit", "score"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", default="ihc_refined")
        p.add_argument("--taggers", default="large,base")
        p.add_argument("--seeds", type=int, default=3)
        p.add_argument("--lambdas", default="")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--epochs", type=int, default=EPOCHS)
        p.add_argument("--batch", type=int, default=16, help="smoke tests only: the paper trains at 16")
        p.add_argument("--white", action="store_true", help="data: build the White splits instead of IHC")
    args = ap.parse_args()
    {"fetch": cmd_fetch, "data": cmd_data, "coverage": cmd_coverage, "fit": cmd_fit, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
