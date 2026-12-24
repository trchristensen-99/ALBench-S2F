"""What an evoloop search of this kind actually cost us, read from the runs' own artefacts.

The handoff quotes a per-design dollar and GPU figure to size a collaborator's search. Those
numbers have to come from runs that happened, not from the estimator: `evoloop plan`'s
estimate is documented as right to within about a factor of two, and the two dry runs in
`evosearch/runs` were stub-backend and spent nothing, so neither is evidence.

Usage: python ev210_cost_summary.py RUN_DIR [RUN_DIR ...]
  where RUN_DIR holds status.json and models.jsonl (e.g. evo_cc24/runs/main).
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path


def jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def minutes(rec) -> float | None:
    """Our adapter reports `train_minutes` under diagnostics, and evoloop nests a run record
    several levels deep. Search for the key rather than assuming a path, so this keeps working
    when the record layout changes."""
    if isinstance(rec, dict):
        if isinstance(rec.get("train_minutes"), (int, float)):
            return float(rec["train_minutes"])
        for v in rec.values():
            found = minutes(v)
            if found is not None:
                return found
    elif isinstance(rec, list):
        for v in rec:
            found = minutes(v)
            if found is not None:
                return found
    return None


print(
    f"{'run':<14} {'evals':>6} {'calls':>6} {'$':>8} {'$/design':>9} {'median min':>11} {'ended'}"
)
for arg in sys.argv[1:]:
    d = Path(arg)
    try:
        s = json.loads((d / "status.json").read_text())
    except OSError as exc:
        print(f"{d.name:<14} unreadable: {exc}")
        continue
    spent = float(s.get("budget", {}).get("spent") or 0)
    agents = s.get("agents", {})
    dollars = float(agents.get("dollars") or 0)
    per = dollars / spent if spent else float("nan")
    records = jsonl(d / "runs.jsonl") + jsonl(d / "models.jsonl")
    mins = [m for m in (minutes(r) for r in records) if m is not None]
    med = f"{st.median(mins):.1f}" if mins else "-"
    ended = (s.get("ended") or "")[:60]
    print(
        f"{d.parts[-3]:<14} {spent:>6.0f} {agents.get('calls', 0):>6} {dollars:>8.2f} "
        f"{per:>9.3f} {med:>11} {ended}"
    )
    if agents.get("blocked"):
        print(f"{'':<14} BLOCKED: {agents['blocked'][:110]}")
