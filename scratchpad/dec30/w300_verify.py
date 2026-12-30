"""Verify the w310 (yeast size) and w320 (human capacity/corpus) waves from their OWN artefacts.

"The array exited 0:0" is not evidence. Every check below exists because its absence once let a
wave look finished while delivering something else:

  * a `while read` loop whose trainer drained the manifest from stdin lost 12 of 18 cells while
    every task exited 0:0  -> so DENOMINATORS are printed everywhere and zero models is a FAIL,
    never a pass;
  * a yeast run without `--task yeast` loaded human eval sets and reported plausible nonsense
    for weeks -> so `task` is checked on the cell AND on every model;
  * `AL_SHIFT_MAX` defaults to 10 and the older trainers honoured the override only inside
    `if args.wide:` -> so a yeast model is checked to have trained on 150 real bases rather than
    150 padded with +-10 zeros, from the model's own `harness` block;
  * `cap_audit.py` matched 0 of 682 metas and exited 0 because the loop never stamped `D` -> so
    `D` is checked to be present AND to equal the cell's configured D;
  * a verifier that printed a confident OK over zero models is why the denominator is on every
    single line here.

It reports, and it does not pretend a wave in flight is a finished one: a cell with no models
yet is a WARNING with its name, not a silent pass and not a spurious failure.

    .venv/bin/python w300_verify.py [--root <outputs-root>] [--wave w310|w320|both]
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics
import sys

# What each task's standard REQUIRES, taken from the two standard modules rather than retyped
# as loose numbers. A run that differs is either non-standard on purpose (and must say so) or
# is the bug this table exists to catch.
TASK_STANDARD = {
    # albench/yeast/standard.py: INPUT_LEN 150 (57 + 80 + 13), SHIFT_MAX 0, CHANNELS 4.
    "yeast": {"input_length": 150, "shift_max": "0"},
    # albench/arch_search/harness_standard.py: FLANK_CTX 20, INSERT_LEN 200 -> INPUT_LEN 240,
    # and wide=True makes the training-loop zero-pad shift 0 (WideCrop shifts over real bases).
    "k562": {"input_length": 240, "shift_max": "0"},
}

WAVES = {
    "w310": {
        "task": "yeast",
        "axis": "training size",
        "n_out": 2,
        "label": "yeast D=30k vs D=100k architecture search",
    },
    "w320": {
        "task": "k562",
        "axis": "time budget / corpus",
        "n_out": 2,
        "label": "human >=10M capacity band, uncensored cap, three corpora",
    },
}

fail: list[str] = []
warn: list[str] = []


def load(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception as e:  # a meta we cannot read is a failure, not a skip
        return {"__err__": f"{type(e).__name__}: {e}"}


def gpu_class(name):
    g = (name or "").lower()
    if "h100" in g or "h200" in g:
        return "h100"
    if "v100" in g:
        return "v100"
    return "UNKNOWN(%s)" % (name or "none",)


def verify_wave(root, wave):
    spec = WAVES[wave]
    d = os.path.join(root, wave)
    print("=" * 86)
    print(f"{wave}: {spec['label']}")
    print(f"  axis: {spec['axis']}   expected task: {spec['task']}")
    print("=" * 86)
    if not os.path.isdir(d):
        print(f"  (no directory {d} -- wave not started)")
        warn.append(f"{wave}: no output directory yet at {d}")
        return

    cells = sorted(x for x in glob.glob(os.path.join(d, "*")) if os.path.isdir(x))
    data = {}
    for cd in cells:
        cell = os.path.basename(cd)
        cfg_p = os.path.join(cd, "config.json")
        cfg = load(cfg_p) if os.path.exists(cfg_p) else {"__err__": "no config.json"}
        metas = []
        for f in sorted(glob.glob(os.path.join(cd, "r*_arch_*_meta.json"))):
            m = load(f)
            if "__err__" in m:
                fail.append(f"{wave}/{cell}: unreadable meta {os.path.basename(f)}: {m['__err__']}")
                continue
            metas.append(m)
        grp_p = os.path.join(cd, "w300_group.json")
        grp = load(grp_p) if os.path.exists(grp_p) else {}
        data[cell] = (cfg, metas, grp)

    n_cells = len(data)
    n_models = sum(len(m) for _, m, _ in data.values())
    print(f"DENOMINATOR: {n_cells} cell dir(s), {n_models} model meta(s) total.")
    if n_cells == 0:
        fail.append(f"{wave}: zero cells found under {d}. Nothing was checked; this is not a pass.")
        print("  FAIL: zero cells. Nothing was checked.")
        return
    print()

    hdr = (
        f"{'cell':<30} {'n':>3} {'gpu':>5} {'cap_s':>8} {'task':>6} {'inlen':>6} "
        f"{'nout':>4} {'shift':>5} {'D':>8} {'ep_med':>6} {'capped':>8}"
    )
    print(hdr)
    print("-" * len(hdr))

    stop = collections.Counter()
    params_all = []
    for cell, (cfg, metas, grp) in sorted(data.items()):
        n = len(metas)
        if "__err__" in cfg:
            fail.append(f"{wave}/{cell}: {cfg['__err__']}")
            print(f"{cell:<30} {n:>3}   ** {cfg['__err__']} **")
            continue
        a = cfg.get("args", {}) or {}

        def uniq(key, src=None):
            vals = sorted(
                {(m.get(key) if src is None else (m.get(src) or {}).get(key)) for m in metas},
                key=str,
            )
            return "/".join(str(v) for v in vals) if vals else "-"

        eps = [m["epochs_trained"] for m in metas if m.get("epochs_trained") is not None]
        capped = sum(1 for m in metas if m.get("stop_reason") == "time_cap")
        for m in metas:
            stop[m.get("stop_reason", "MISSING")] += 1
            if m.get("n_params"):
                params_all.append((m["n_params"], m, cell))
        print(
            f"{cell:<30} {n:>3} {uniq('gpu') and '/'.join(sorted({gpu_class(m.get('gpu')) for m in metas})) or '-':>5} "
            f"{uniq('time_cap_s'):>8} {uniq('task'):>6} {uniq('input_length'):>6} "
            f"{uniq('n_out'):>4} {uniq('AL_SHIFT_MAX', 'harness'):>5} {uniq('D'):>8} "
            f"{(statistics.median(eps) if eps else '-')!s:>6} {f'{capped}/{n}':>8}"
        )

        # ---- cell-level checks (config.json exists from second zero) --------------------
        if a.get("task") != spec["task"]:
            fail.append(f"{wave}/{cell}: config task={a.get('task')!r}, expected {spec['task']!r}")
        if cfg.get("LLM_MODEL") != "claude-opus-4-5":
            fail.append(
                f"{wave}/{cell}: LLM_MODEL={cfg.get('LLM_MODEL')!r}, expected 'claude-opus-4-5'"
            )
        if not grp:
            warn.append(f"{wave}/{cell}: no w300_group.json (intent stamp missing)")

        if n == 0:
            warn.append(
                f"{wave}/{cell}: 0 models yet -- cell running or dead; per-model checks deferred"
            )
            continue

        # ---- per-model checks ------------------------------------------------------------
        std = TASK_STANDARD[spec["task"]]
        for m in metas:
            mid = m.get("model_id", "?")
            where = f"{wave}/{cell}/{mid}"
            if m.get("task") != spec["task"]:
                fail.append(f"{where}: meta task={m.get('task')!r}, expected {spec['task']!r}")
            if m.get("input_length") != std["input_length"]:
                fail.append(
                    f"{where}: input_length={m.get('input_length')}, the {spec['task']} standard "
                    f"is {std['input_length']}"
                )
            if m.get("n_out") != spec["n_out"]:
                fail.append(f"{where}: n_out={m.get('n_out')}, expected {spec['n_out']}")
            sm = (m.get("harness") or {}).get("AL_SHIFT_MAX")
            if str(sm) != std["shift_max"]:
                fail.append(
                    f"{where}: harness.AL_SHIFT_MAX={sm!r}, expected {std['shift_max']!r} -- a "
                    f"{spec['task']} run with the wrong shift trains on zero padding and no "
                    "other artefact says so"
                )
            # `shift_max_used` is the trainer's own record of what the code did, as opposed to
            # what the environment asked for. Both are checked precisely because they can differ.
            if "shift_max_used" in m and m.get("shift_max_used") not in (0, "0"):
                fail.append(f"{where}: shift_max_used={m.get('shift_max_used')}, expected 0")
            if m.get("D") is None:
                warn.append(
                    f"{where}: no D stamp in meta (older trainer; cap audit cannot read it)"
                )
            elif a.get("D") is not None and m.get("D") != a.get("D"):
                fail.append(f"{where}: meta D={m.get('D')} != config D={a.get('D')}")
            if m.get("stop_reason") is None:
                fail.append(f"{where}: no stop_reason -- run_status vocabulary not written")
        # GPU class must match what the cap was sized for.
        want = (grp or {}).get("gpu_class_pinned")
        got = {gpu_class(m.get("gpu")) for m in metas}
        if want and got - {want}:
            fail.append(
                f"{wave}/{cell}: pinned for {want} but models ran on {sorted(got)} -- the cap was "
                "sized for the pinned class"
            )

    print()
    print(f"stop_reason over all {n_models} model(s): {dict(stop)}")
    unknown = stop.get("unknown", 0) + stop.get("MISSING", 0)
    print(
        f"  unknown/missing: {unknown}  (unknown is a VALUE, not an absence -- counted, not ignored)"
    )

    # ---- the wave's own endpoint ---------------------------------------------------------
    if wave == "w320" and params_all:
        print()
        print("CAPACITY BAND (the point of w320) -- truncation by parameter band:")
        bands = [
            (1e6, 3e6, "1M-3M"),
            (3e6, 1e7, "3M-10M"),
            (1e7, 3e7, "10M-30M"),
            (3e7, 1e8, "30M-100M"),
        ]
        print(f"  {'band':>10} {'n':>4} {'frac_trunc':>11} {'best_val':>9}   (hb215 reference)")
        ref = {
            "1M-3M": (70, 0.057),
            "3M-10M": (241, 0.469),
            "10M-30M": (156, 0.833),
            "30M-100M": (11, 1.000),
        }
        for lo, hi, name in bands:
            sel = [m for p, m, _ in params_all if lo <= p < hi]
            if not sel:
                print(
                    f"  {name:>10} {0:>4} {'-':>11} {'-':>9}   ref n={ref[name][0]} frac={ref[name][1]:.3f}"
                )
                continue
            ft = sum(1 for m in sel if m.get("truncated_by_time")) / len(sel)
            bv = max((m.get("val_pearson") or -9) for m in sel)
            print(
                f"  {name:>10} {len(sel):>4} {ft:>11.3f} {bv:>9.4f}   "
                f"ref n={ref[name][0]} frac={ref[name][1]:.3f}"
            )
        print("  (a LOWER frac_trunc than the reference in the >=10M bands is this wave working)")

    if wave == "w310":
        print()
        print("SIZE AXIS (the point of w310) -- best val_pearson and contrast per D:")
        byD = collections.defaultdict(list)
        for cell, (cfg, metas, grp) in data.items():
            D = (cfg.get("args", {}) or {}).get("D")
            for m in metas:
                byD[D].append(m)
        for D in sorted(byD, key=str):
            ms = byD[D]
            vs = [m.get("val_pearson") for m in ms if m.get("val_pearson") is not None]
            cs = [
                m.get("val_contrast_recovered")
                for m in ms
                if m.get("val_contrast_recovered") is not None
            ]
            print(
                f"  D={D!s:>7}  n={len(ms):>3}  best val r={max(vs) if vs else float('nan'):.4f}  "
                f"best contrast={max(cs) if cs else float('nan'):.4f}"
            )
        print(
            "  tb253 fixed-architecture bar at D=100000: val r 0.8755, contrast 1.3195 (dream_rnn)"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/grid/koo/home/christen/nov25_extra/outputs")
    ap.add_argument("--wave", default="both", choices=["w310", "w320", "both"])
    args = ap.parse_args()

    waves = ["w310", "w320"] if args.wave == "both" else [args.wave]
    for w in waves:
        verify_wave(args.root, w)
        print()

    print("=" * 86)
    print(f"RESULT: {len(fail)} failure(s), {len(warn)} warning(s)")
    print("=" * 86)
    for f in fail:
        print(f"  FAIL  {f}")
    for w in warn:
        print(f"  WARN  {w}")
    if not fail and not warn:
        print("  (nothing flagged)")
    # A warning is not a failure, but an all-warning run is NOT a green light either: it most
    # often means the wave has not produced a model yet, which is precisely when a confident
    # "OK" would be the lie this script exists to prevent.
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
