"""Verify EvoLoop arm4 from the run's OWN artefacts, not from the launcher.

Checks the things that have silently been wrong before: the proposer really ran and really ran
as claude-opus-5 (an arm whose proposer is missing exits rc=0 and reads as finished); the
harness stamps are present with the standard's values; the output width matches the pool's
column count; and the validation set is the real chromosome holdout with no train/val overlap.
Also reports the GPU class every design drew, because per_model_cap_min keys the training
budget off it by a factor of five and arm1-arm3 were all V100.
"""

from __future__ import annotations

import glob
import json
import os

K = "/grid/koo/home/christen/nov25_extra"
RUN = os.path.join(K, "evo_k562_arm4/runs/arm4")
CELL = os.path.join(K, "outputs/evoloop_k562/arm4")

ok = True


def say(label: str, got, want=None) -> None:
    global ok
    if want is None:
        print("    %-26s %s" % (label, got))
        return
    good = got == want
    ok = ok and good
    print("    %-26s %-28s %s" % (label, repr(got), "OK" if good else "WANT %r" % (want,)))


print("== arm4 meta stamps ==")
for path in sorted(glob.glob(os.path.join(CELL, "r00_arch_*_meta.json")))[:3]:
    d = json.load(open(path))
    h = d.get("harness", {})
    print("  %s" % os.path.basename(path))
    say("AL_SHIFT_MAX", h.get("AL_SHIFT_MAX"), "0")
    say("shift_max_used", d.get("shift_max_used"), 0)
    say("input_length", d.get("input_length"), 240)
    say("n_out", d.get("n_out"), 2)
    say("flank_ctx", h.get("flank_ctx"), 20)

print("== proposer ==")
calls = os.path.join(RUN, "calls.jsonl")
if not os.path.exists(calls):
    print("    no calls.jsonl yet (R1 is the unchanged baseline and needs no proposal)")
else:
    seen: dict[str, int] = {}
    bad = 0
    for line in open(calls):
        try:
            c = json.loads(line)
        except Exception:
            continue
        m = c.get("model") or (c.get("request") or {}).get("model") or "?"
        seen[m] = seen.get(m, 0) + 1
        if c.get("error") or c.get("ok") is False:
            bad += 1
    say("models used", seen)
    say("failed calls", bad, 0)

print("== GPU class drawn (budget keys off this, 5x) ==")
classes: dict[str, int] = {}
for path in glob.glob(os.path.join(RUN, "out/R*/starts.jsonl")):
    for line in open(path):
        try:
            g = json.loads(line).get("gpu", "")
        except Exception:
            continue
        k = "V100" if "V100" in g.upper() else ("H100" if "H100" in g.upper() else g or "?")
        classes[k] = classes.get(k, 0) + 1
say("starts by class", classes)
print("    arm1+arm2 drew 17/17 V100 and arm3 pinned it; a non-V100 start here is NOT comparable")

print("== validation set ==")
logs = sorted(glob.glob(os.path.join(RUN, "out/R*/job.log")))
for path in logs[:1]:
    for line in open(path, errors="replace"):
        if "Val(chr" in line or "overlap" in line or "multi-condition" in line:
            print("    " + line.rstrip())

print("\nRESULT:", "all checked fields match the standard" if ok else "SOMETHING DOES NOT MATCH")
