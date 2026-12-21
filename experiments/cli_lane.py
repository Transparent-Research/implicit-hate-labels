"""Subscription lane: the batch lane's requests sent through `claude -p` instead of the Batch API.

Same system prompt, schema, item blocks and output files as exp2_batch.make_job (one JSON per item under
the campaign directory, `lane: "cli"` in its metadata), so the two lanes are interchangeable downstream.
Each call packs `pack` items; calls run `workers` at a time. Restartable: items with an output file are
skipped. Calls run from an empty directory with no tools, MCP servers, skills or saved session, so only
the system prompt and the items reach the model.
"""

import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from exp2_batch import MODEL


def call(system: str, schema: dict, user: str, model: str = MODEL, effort: str | None = None,
         timeout: int = 900) -> dict:
    cmd = ["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
           "--no-session-persistence", "--output-format", "json", "--system-prompt", system,
           "--json-schema", json.dumps(schema)]
    if effort:
        cmd += ["--effort", effort]
    with tempfile.TemporaryDirectory() as cwd:
        r = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False)
    out = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
    if r.returncode or out.get("is_error") or "structured_output" not in out:
        raise RuntimeError(f"claude -p failed ({r.returncode}): {(out.get('result') or r.stderr)[:300]}")
    return out


def run(items: list[dict], out_dir: Path, *, system: str, schema: dict, render, keep: tuple, meta: dict,
        pack: int = 6, workers: int = 4, effort: str | None = None, log=print) -> dict:
    """items: dicts with "id"; render(item) -> the text shown for it. Returns counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [it for it in items if not (out_dir / f"{it['id']}.json").exists()]
    groups = [todo[i:i + pack] for i in range(0, len(todo), pack)]
    lookup = {it["id"]: it for it in todo}
    stats = {"items": len(items), "todo": len(todo), "written": 0, "failed_calls": 0, "cost_usd_notional": 0.0}
    log(f"{len(items)} items, {len(todo)} to do in {len(groups)} calls")

    def one(group):
        user = "\n\n".join(f"### ITEM id={it['id']}\n{render(it)}" for it in group)
        return call(system, schema, user, effort=effort)

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one, g): g for g in groups}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                out = f.result()
            except Exception as e:  # noqa: BLE001 - a failed call leaves its items for the next run
                stats["failed_calls"] += 1
                log(f"  call failed: {e}")
                continue
            stats["cost_usd_notional"] += out.get("total_cost_usd", 0.0)
            for parsed in out["structured_output"].get("items", []):
                if parsed.get("id") in lookup and all(k in parsed for k in keep):
                    (out_dir / f"{parsed['id']}.json").write_text(
                        json.dumps({**{k: parsed[k] for k in keep}, **meta}))
                    stats["written"] += 1
            if n % 10 == 0 or n == len(groups):
                log(f"  {n}/{len(groups)} calls, {stats['written']} written, {time.time() - t0:.0f}s")
    return stats
