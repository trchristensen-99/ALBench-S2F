"""Fill the arm-specific fields of a copied k562 brief, so `evoloop brief --confirm` asks nothing.

WHY A SCRIPT AND NOT --answer. Two of these are lists or prose, which --answer cannot carry,
and one of them -- the parameter ceiling -- is the field that decides whether the two searches
are even looking in the same space. The packaged brief carries `parameters <= 4000000`,
measured advice for a search that wants light students. The loop this arm is compared against
runs `--max_params 40000000`. If one search may propose 40M-parameter designs and the other
may not, a difference in the best score found is a difference in the SPACE, not in the search,
and the whole arm answers the wrong question. So the ceiling is matched here, on purpose, and
the lighter-students argument is left to a separate run that varies only that.

Usage: ev223_patch_brief.py <brief.yaml> <pool> <D> <evaluations> <model>
"""

from __future__ import annotations

import sys

import yaml

path, pool, D, evals, model = sys.argv[1:6]
b = yaml.safe_load(open(path))

b["objective"]["constraints"] = ["parameters <= 40000000"]
b["budget"]["evaluations"] = int(evals)
b["budget"]["model_dollars"] = 25
b["budget"]["wall_clock_hours"] = None
b["agents"]["backend"] = "claude_code"
b["agents"]["default_model"] = model
b["compute"]["scheduler"] = "slurm"
b["compute"]["gpus"] = 8
b["data"]["name"] = (
    "Gosai 2024 human MPRA, 200 bp inserts, oracle_v3 ensemble labels in TWO conditions "
    "(column 0 K562, column 1 HepG2); corpus %s at D=%s -- the same pool and size the "
    "ALBench AutoResearch loop is searching, so only the search differs" % (pool, D)
)
b["depositor"]["name"] = "Christen Taylor"
b["depositor"]["institution"] = "Cold Spring Harbor Laboratory"

with open(path, "w") as fh:
    yaml.safe_dump(b, fh, sort_keys=False, default_flow_style=False, width=100)
print(
    "patched %s: evaluations=%s model=%s constraints=%s"
    % (path, evals, model, b["objective"]["constraints"])
)
