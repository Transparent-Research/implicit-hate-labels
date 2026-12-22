"""Subscription lane for graph campaigns: llm-labeling's `LocalCampaign` over `claude -p`, packed.

Replaces cli_lane.py, which was a hand copy of the bookend `LocalCampaign` exists to replace. One call
carries `pack` posts. The campaign's unit is the pack: its resume key is a hash of the members (group_key),
its record (under <campaign>_packs/) keeps the whole response, the call's accounting (`_call`: tokens,
cost, duration, which are per call, not per post) and what each member was shown (`_shown`). From each
pack record the members are fanned out as one JSON per post under the campaign directory, with the same
fields as the Batch lane (exp2_graph.KEEP plus the campaign's metadata) and `_pack` pointing back, so the
two lanes stay interchangeable downstream. Done-ness is per post: a re-run packs only posts without a file.

Slim mode is forced for the children: our system prompt replaces Claude Code's, no tools, no MCP servers,
no auto-memory, no saved session, and the children run from an empty directory so no project file reaches
the model. Session limits hold the pool until the reset; spend and auth walls stop it;
`touch <campaign>_packs/PAUSE` or SIGTERM pauses it without losing in-flight calls.

    import graph_local
    stats = graph_local.run(items, out_dir, system=SYSTEM, schema=SCHEMA, render=render, keep=KEEP, meta=meta)
"""

import json
import os
import tempfile
from pathlib import Path

from claude_labeling.local import LocalCampaign, group_key

MODEL = "claude-opus-5-5"
CHILD_ARGS = ("--no-session-persistence", "--disable-slash-commands")


def answered(out_dir: Path) -> set[str]:
    return {p.stem for p in out_dir.glob("*.json")}


def run(items: list[dict], out_dir: Path, *, system: str, schema: dict, render, keep: tuple, meta: dict,
        pack: int = 6, workers: int = 4, model: str = MODEL, extra_args: tuple = (), timeout: int = 900,
        limit: int = 0, dry_run: bool = False, finish=None) -> dict:
    """items: dicts with "id"; render(item) -> the text shown for it; meta: a dict for every post, or
    item -> dict; finish(parsed, item) -> the record to store in place of the parsed `keep` fields (patch
    mode rebuilds a full graph from the draft and the model's changes). Returns counts and
    LocalCampaign.run's exit code (0 clean, 1 some packs failed, 2 wall, 3 paused)."""
    os.environ["CLAUDE_LABELING_SLIM"] = "1"
    out_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = out_dir.with_name(out_dir.name + "_packs")
    meta_for = meta if callable(meta) else (lambda it: meta)
    done = answered(out_dir)
    todo = [it for it in items if str(it["id"]) not in done]
    if limit:
        todo = todo[:limit]
    pool = [(group_key([it["id"] for it in todo[i:i + pack]]), todo[i:i + pack]) for i in range(0, len(todo), pack)]
    stats = {"items": len(items), "todo": len(todo), "calls": len(pool), "written": 0}

    camp = LocalCampaign(
        name=out_dir.name, out_dir=packs_dir, schema=schema, model=model, system=system,
        key_fn=lambda it: it[0], required=("items",), garble_check=None, allowed_tools="",
        timeout=timeout, cost_per_item=0.0, record_cost=True, extra_args=tuple(CHILD_ARGS) + tuple(extra_args),
        shown_fn=lambda it: [render(m) for m in it[1]],
        # Done-ness is per post (above), not by content: a pack record lists every member it was shown,
        # including one that came back malformed, so the content skip would hide that member for good.
        allow_reask=True, max_consecutive_failures=10)

    def work(item):
        key, members = item
        lookup = {str(m["id"]): m for m in members}
        prompt = "\n\n".join(f"### ITEM id={m['id']}\n{render(m)}" for m in members)

        def shape(obj, _item):
            got = 0
            for parsed in obj.get("items", []):
                pid = str(parsed.get("id"))
                if pid in lookup and all(k in parsed for k in keep) and not (out_dir / f"{pid}.json").exists():
                    body = finish(parsed, lookup[pid]) if finish else {k: parsed[k] for k in keep}
                    rec = {**body, **meta_for(lookup[pid]), "_pack": key}
                    tmp = out_dir / f"{pid}.json.{os.getpid()}.tmp"
                    tmp.write_text(json.dumps(rec))
                    os.replace(tmp, out_dir / f"{pid}.json")
                    got += 1
            stats["written"] += got
            if not got:
                raise ValueError("no member of the pack came back with every field")
            return {**obj, "members": list(lookup), "written": got}

        return camp.label(item, prompt, shape=shape)

    cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="graph_local_") as empty:
        os.chdir(empty)
        try:
            stats["exit"] = camp.run(pool, work, concurrency=workers, dry_run=dry_run, verb="packs", strict_exit=True)
        finally:
            os.chdir(cwd)
    return stats


def usage(out_dir: Path) -> dict:
    """Tokens and notional cost per post over a campaign's pack records."""
    packs = list(out_dir.with_name(out_dir.name + "_packs").glob("*.json"))
    tot = {"packs": 0, "posts": 0, "output_tokens": 0, "thinking_tokens": 0, "input_tokens": 0,
           "cache_read_tokens": 0, "cost_usd_notional": 0.0, "seconds": 0.0}
    for p in packs:
        d = json.loads(p.read_text())
        call = d.get("_call") or {}
        mu = next(iter((call.get("modelUsage") or {}).values()), {})
        tot["packs"] += 1
        tot["posts"] += d.get("written", 0)
        tot["output_tokens"] += mu.get("outputTokens", 0)
        tot["thinking_tokens"] += mu.get("thinkingTokens", 0)
        tot["input_tokens"] += mu.get("inputTokens", 0) + mu.get("cacheCreationInputTokens", 0)
        tot["cache_read_tokens"] += mu.get("cacheReadInputTokens", 0)
        tot["cost_usd_notional"] += call.get("total_cost_usd") or 0.0
        tot["seconds"] += (call.get("duration_ms") or 0) / 1000
    if tot["posts"]:
        tot["output_tokens_per_post"] = tot["output_tokens"] / tot["posts"]
        tot["cost_usd_notional_per_1000"] = 1000 * tot["cost_usd_notional"] / tot["posts"]
    return tot
