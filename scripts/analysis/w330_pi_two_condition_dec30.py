"""w330: the comparison the user's deployment setting actually asks for -- ONE sequence, TWO
conditions, and the DIFFERENCE between them -- on rows both sides can be scored on.

w330_pi_compare established the ground: the PI's students run on OUR 31,435 chr7/chr13 rows,
because their predict() takes 400-bp centred codes and albench stores 300 real plasmid bases
per side. That script scored K562 alone, because K562 is the only condition with a MEASURED
label on these rows (`true_label`). This one adds the two-condition picture, and is explicit
about which target each number is against:

  K562   measured (`true_label`) AND oracle_v3 (`k562_label`)
  HepG2  oracle_v3 only (`hepg2_label`) -- there is no measured HepG2 on these rows, so the
         HepG2 and contrast numbers are agreement with an ORACLE, not with an experiment, and
         are labelled that way everywhere below.
  diff   K562 - HepG2, the quantity the library is actually being built to predict, scored
         against the oracle difference (`diff_label`) and reported with var(diff) beside it so
         a high r on a nearly-constant quantity cannot be mistaken for skill.

Our models are restricted to the ONE validation row-set that ea213 pools over, so "our best"
here means the same population the standing recommendation was chosen from, not a mixture of
two row-sets that cannot be ranked together.
"""

from __future__ import annotations

import glob
import importlib
import json
import os
import sys

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"
PI = "/grid/koo/home/shared/gosai_evoloop_models"
REPO = f"{K}/w300/repo"
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def main() -> None:
    sys.path.insert(0, REPO)
    from albench.arch_search.plasmid_flank import DOWNSTREAM_FULL, UPSTREAM_FULL

    ev = np.load(f"{K}/eval_multicell/genomic_oracle.multicell.npz", allow_pickle=True)
    seqs = [str(s) for s in ev["sequences"]]
    y_k562_meas = np.asarray(ev["true_label"], np.float64)
    y_k562_orac = np.asarray(ev["k562_label"], np.float64)
    y_hep_orac = np.asarray(ev["hepg2_label"], np.float64)
    y_diff_orac = np.asarray(ev["diff_label"], np.float64)
    print(f"rows={len(seqs):,}")
    print(
        f"targets: K562 measured sd={y_k562_meas.std():.3f} | K562 oracle sd={y_k562_orac.std():.3f} "
        f"| HepG2 oracle sd={y_hep_orac.std():.3f} | diff oracle sd={y_diff_orac.std():.3f} "
        f"var={y_diff_orac.var():.3f}"
    )
    print(
        f"check: diff_label vs (k562_label - hepg2_label) r={pear(y_diff_orac, y_k562_orac - y_hep_orac):.6f}"
    )
    print(f"ceiling: oracle K562 vs measured K562 r={pear(y_k562_orac, y_k562_meas):.4f}")

    F = 100
    lut = np.zeros(256, np.uint8)
    for ch, v in CODE.items():
        lut[ord(ch)] = v
    x = np.zeros((len(seqs), 2 * F + 200), np.uint8)
    x[:] = lut[
        np.frombuffer((UPSTREAM_FULL[-F:] + "A" * 200 + DOWNSTREAM_FULL[:F]).encode(), np.uint8)
    ]
    for i, s in enumerate(seqs):
        x[i, F : F + 200] = lut[np.frombuffer(((s + "A" * 200)[:200]).encode(), np.uint8)]

    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xg = torch.from_numpy(x).to(dev)
    pi = {}
    for name in ("C58", "C60", "C62"):
        folder = f"{PI}/students/{name}"
        for mod in ("train", "model"):
            sys.modules.pop(mod, None)
        for p in (folder, folder + "/adapter"):
            while p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)
        try:
            tr = importlib.import_module("train")
            net = tr.build_model(n_outputs=3).to(dev)
            net.load_state_dict(torch.load(f"{folder}/model.pt", map_location=dev))
            net.eval()
            pi[name] = np.asarray(tr.predict(net, xg), np.float64)
            del net
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print(f"  [{name}] FAILED {type(e).__name__}: {str(e)[:150]}")
        finally:
            if folder in sys.path:
                sys.path.remove(folder)

    print()
    print("=" * 104)
    print("THE PI'S STUDENTS ON OUR ROWS -- two conditions and their difference")
    print("=" * 104)
    hdr = (
        f"{'model':34s} {'K562 meas':>10s} {'K562 orac':>10s} {'HepG2 orac':>11s} "
        f"{'DIFF orac':>10s} {'pred var(diff)':>15s}"
    )
    print(hdr)

    def row(name, k, h):
        d = k - h
        print(
            f"{name:34s} {pear(k, y_k562_meas):>10.4f} {pear(k, y_k562_orac):>10.4f} "
            f"{pear(h, y_hep_orac):>11.4f} {pear(d, y_diff_orac):>10.4f} {d.var():>15.4f}"
        )

    for n, p in pi.items():
        row(f"PI student {n}", p[:, 0], p[:, 1])
    if pi:
        mk = np.mean([p[:, 0] for p in pi.values()], 0)
        mh = np.mean([p[:, 1] for p in pi.values()], 0)
        row("PI 3-student equal-weight mean", mk, mh)

    print()
    print("=" * 104)
    print("OURS -- restricted to the single validation row-set ea213 pools over")
    print("=" * 104)
    groups: dict = {}
    for d in sorted(glob.glob(f"{K}/outputs/ar195/*_d300000")) + [
        f"{K}/outputs/cx181",
        f"{K}/outputs/c1_top8_tuned",
        f"{K}/outputs/evoloop_k562/arm1",
        f"{K}/outputs/evoloop_k562/arm2",
        f"{K}/outputs/evoloop_k562/arm3",
    ]:
        lp = f"{d}/labels.npz"
        if not os.path.exists(lp):
            continue
        L = np.load(lp)
        vl = L["val_labels"]
        vl = vl[:, 0] if vl.ndim > 1 else vl
        groups.setdefault((len(vl), round(float(np.sum(vl, dtype=np.float64)), 4)), []).append(d)
    main_key = max(groups, key=lambda k: len(groups[k]))
    kept = groups[main_key]
    print(f"  validation row-sets found: {len(groups)}; kept the one shared by {len(kept)} cells")
    for k, v in groups.items():
        if k != main_key:
            print(f"    DROPPED (different val rows) {k}: {[os.path.basename(x) for x in v]}")

    cands = []
    for d in kept:
        L = np.load(f"{d}/labels.npz")
        yv = L["val_labels"]
        yv2 = np.asarray(yv, np.float64)
        yv1 = yv2[:, 0] if yv2.ndim > 1 else yv2
        for mp in sorted(glob.glob(f"{d}/*_meta.json")):
            npzp = mp[: -len("_meta.json")] + ".npz"
            if not os.path.exists(npzp):
                continue
            try:
                m = json.load(open(mp))
                z = np.load(npzp)
            except Exception:  # noqa: BLE001
                continue
            if "test_pred" not in z.files or "val_pred" not in z.files:
                continue
            tp, vp = np.asarray(z["test_pred"], np.float64), np.asarray(z["val_pred"], np.float64)
            if tp.shape[0] != len(seqs) or vp.shape[0] != yv1.shape[0]:
                continue
            if not np.isfinite(tp).all():
                continue
            col = int(m.get("test_scored_column", 0) or 0)
            cands.append(
                dict(
                    name=f"{os.path.basename(d)}:{m.get('model_id', '?')}",
                    tp=tp,
                    ncol=tp.shape[1] if tp.ndim > 1 else 1,
                    col=col,
                    params=int(m.get("n_params", 0) or 0),
                    stop=str(m.get("stop_reason", "unknown")),
                    val_r=pear(vp[:, col] if vp.ndim > 1 else vp, yv1),
                )
            )
    two = [c for c in cands if c["ncol"] >= 2]
    print(f"  models on these rows: {len(cands)}; of which TWO-CONDITION (n_out>=2): {len(two)}")
    two.sort(key=lambda c: -c["val_r"])
    print()
    print(hdr)
    for c in two[:8]:
        row(f"{c['name'][:34]}", c["tp"][:, 0], c["tp"][:, 1])
    for k in (2, 3, 5, 10):
        if len(two) >= k:
            mk = np.mean([c["tp"][:, 0] for c in two[:k]], 0)
            mh = np.mean([c["tp"][:, 1] for c in two[:k]], 0)
            row(f"ours: equal-weight mean of top {k}", mk, mh)

    print()
    print("READ THIS BESIDE THE NUMBERS:")
    print("  * K562 meas is the only column scored against an EXPERIMENT. HepG2 and DIFF are")
    print("    scored against oracle_v3, which is a model; a student trained on oracle_v3")
    print("    labels is being scored against its own teacher there and is flattered,")
    print("    while the PI's students never saw oracle_v3 at all.")
    print("  * The PI's models saw 668,946 real measured rows; ours saw 300,000 oracle rows.")
    print("  * 400-bp vs 240-bp input; each model runs in its own native window.")


if __name__ == "__main__":
    main()
