"""Review log: how labels came to be, one JSON line per event in data/review/process_log.jsonl (git-ignored:
events hold post text and model output). A dqp-label/1 row says what a reviewer concluded; this log keeps
the rest: what the model showed, the reviewer's words, how the two differ, the rule that followed, the
prompt change it caused, and whether a later run fixed it. The schema (dqp-review/1) is a proposal for
data-quality-pipeline, so it reuses dqp-label/1 field names: family, subject_key, shown, selection, split,
and `by` shaped like a labeler.

Event kinds:
  shown           model output put in front of the reviewer (campaign, prompt_version, content as shown)
  reading         the reviewer's answer in their own words, verbatim; a closed answer, if any, goes in a
                  dqp-label/1 row instead
  comparison      how the reading differs from the model's graph; `axes` from AXES
  decision        a rule decided or proposed; `decision_id` matches the task card
  prompt_version  a new prompt version; `changes` and the decision ids behind them
  run             a labeling batch (campaign, split, n, cost)
  verify          whether a later version fixed a comparison; `outcome` fixed, partial, unchanged, regressed
"""

import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "data" / "review" / "process_log.jsonl"
FAMILY = "addresshate.latent_hatred.graph"

KINDS = ("shown", "reading", "comparison", "decision", "prompt_version", "run", "verify")
AXES = (
    "agrees",
    "deniability_higher_than_reviewer",  # model rates an edge more deniable than the reviewer
    "deniability_lower_than_reviewer",
    "missed_edge",  # reviewer reads an edge the graph lacks
    "extra_edge",  # graph has an edge the reviewer does not read
    "misparse",  # wrong subject or structure
    "severity_conflated",  # severity uncertainty recorded as deniability
    "referent_guess_as_evidence",  # edge built on a guess in the context notes
    "target_typing",  # target_type disputed
    "missing_dimension",  # reviewer weighs something the graph has no field for
    "severity_range_narrow",  # harm range stops short of a pathway the reviewer reads
    "insufficient_context",  # reviewer says the post cannot be judged alone
    "ranking_error",  # the case should not have been selected
)

JESSE = {"kind": "human", "id": "jesse", "version": None}
ASSISTANT = {"kind": "model", "id": "claude-opus-5-5", "version": "review-session"}


def append(kind: str, *, by: dict, path: Path = LOG, at: str | None = None, **fields) -> dict:
    """Append one event; `by` is a dqp labeler ({kind, id, version}): the reviewer, the labeling model, or
    the session that compared them."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    for a in fields.get("axes", ()):
        if a not in AXES:
            raise ValueError(f"unknown axis {a!r}")
    ev = {"schema": "dqp-review/1", "family": FAMILY, "kind": kind, "by": by,
          "at": at or datetime.now(UTC).isoformat(timespec="seconds"), **fields}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    return ev


def read(path: Path = LOG) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []
