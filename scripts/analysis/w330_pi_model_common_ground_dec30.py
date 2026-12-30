"""w330: put our students beside the PI's EvoLoop/Cameo students on common ground.

Four mismatches make the README headline and ours incomparable as printed. Two of the four can
be removed by measurement rather than assumption, and this removes exactly those two:

  TARGET  their headline is the MEAN over K562, HepG2 and SK-N-SH; ours is K562 alone.
          REMOVED: their own result.json/metrics.json carry pearson_K562 separately, so the
          K562 column is read directly instead of inferred from the mean.
  ROWS    their test set is a different row-set from our 31,435-row chr7/chr13 genomic test
          set, and /grid/koo/home/koo/gosai_search/data/p100 is not readable by this account,
          so the two cannot be intersected.
          REMOVED THE OTHER WAY: their models are RUN on OUR rows. Their predict() takes
          uint8 (N,400) codes with the insert centred, and albench's plasmid_flank stores 300
          real bases on each side, so the 400-bp window their network expects can be built
          from our 200-bp inserts exactly as they build it.

The other two are properties of the models, not of the scoring, and are printed beside every
number rather than corrected away:

  TRAIN   theirs 668,946 REAL measured rows of this assay; ours 300,000 oracle_v3-labelled
          sequences that have never seen a measured label.
  INPUT   theirs 400 bp, ours 240 bp. Each model runs in its own native window.

Nothing here bridges the oracle and measured label scales: that offset is 0.0418 +/- 0.0017
and flat across 0.88-0.96, so a constant correction would be a fabricated number.

The flank is itself checked rather than assumed. If albench's stored plasmid flank were not
the plasmid their models were trained in, their r on our rows would collapse; a value close to
the 0.9155-0.9164 their own result.json reports on their own rows is what says the window was
rebuilt correctly, and that number is printed as the check it is.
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
    if ok.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def main() -> None:
    sys.path.insert(0, REPO)
    from albench.arch_search.plasmid_flank import DOWNSTREAM_FULL, UPSTREAM_FULL

    print("=" * 98)
    print("1. OUR TEST ROWS, AND THE 400-BP WINDOW THEIR NETWORK EXPECTS")
    print("=" * 98)
    ev = np.load(f"{K}/eval_multicell/genomic_oracle.multicell.npz", allow_pickle=True)
    seqs = [str(s) for s in ev["sequences"]]
    lab = np.load(f"{K}/outputs/ar195/cp_motif_core_w2x4_n2_d300000/labels.npz")
    y_meas = np.asarray(lab["test_true"], np.float64)
    y_orac = np.asarray(lab["test_oracle"], np.float64)
    print(f"  our genomic test rows: {len(seqs):,}   insert length {len(seqs[0])}")
    print(f"  labels.npz test_true n={len(y_meas):,}  test_oracle n={len(y_orac):,}")
    if len(seqs) != len(y_meas):
        print("  !! eval asset and labels.npz disagree on n -- STOPPING")
        return
    # alignment proof: the eval asset's own oracle column must BE labels.npz's test_oracle
    ev_or = np.asarray(ev["k562_label"], np.float64)
    ev_tr = np.asarray(ev["true_label"], np.float64)
    align = pear(ev_or, y_orac)
    align_m = pear(ev_tr, y_meas)
    print(f"  row alignment check: eval-asset k562_label vs labels.npz test_oracle r={align:.8f}")
    print(f"  row alignment check: eval-asset true_label vs labels.npz test_true   r={align_m:.8f}")
    if max(align, align_m) < 0.9999:
        print("  !! the two arrays are not the same rows in the same order -- STOPPING")
        return
    print(f"  HepG2 is also on these rows (hepg2_label), so the two-condition target exists here")

    F = 100
    assert len(UPSTREAM_FULL) >= F and len(DOWNSTREAM_FULL) >= F
    up, dn = UPSTREAM_FULL[-F:], DOWNSTREAM_FULL[:F]
    print(f"  plasmid flank available: {len(UPSTREAM_FULL)} up / {len(DOWNSTREAM_FULL)} down")
    print(f"  building {F} + 200 + {F} = {2 * F + 200} bp, insert centred, codes A0 C1 G2 T3")
    bad = sum(1 for s in seqs if len(s) != 200)
    print(f"  inserts that are not 200 bp: {bad} of {len(seqs):,}")
    x = np.zeros((len(seqs), 2 * F + 200), dtype=np.uint8)
    lut = np.zeros(256, np.uint8)
    for ch, v in CODE.items():
        lut[ord(ch)] = v
    row = np.frombuffer((up + "A" * 200 + dn).encode(), dtype=np.uint8)
    x[:] = lut[row]
    for i, s in enumerate(seqs):
        s = (s + "A" * 200)[:200]
        x[i, F : F + 200] = lut[np.frombuffer(s.encode(), dtype=np.uint8)]

    print()
    print("=" * 98)
    print("2. THE PI'S STUDENTS, RUN ON OUR ROWS")
    print("=" * 98)
    print("  teachers are NOT run: their predict() needs a label inverse rebuilt from")
    print("  /grid/koo/home/koo/gosai_search/data/p100/train.npz, which this account cannot")
    print("  read. Their published K562 numbers are quoted below instead, never recomputed.")
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xg = torch.from_numpy(x).to(dev)
    pi_pred = {}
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
            cells = getattr(tr, "CELLS", None)
            net = tr.build_model(n_outputs=3).to(dev)
            net.load_state_dict(torch.load(f"{folder}/model.pt", map_location=dev))
            net.eval()
            p = np.asarray(tr.predict(net, xg), np.float64)
            pi_pred[name] = p
            print(f"  [{name}] CELLS={cells}  pred {p.shape}")
            del net
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print(f"  [{name}] FAILED: {type(e).__name__}: {str(e)[:200]}")
        finally:
            sys.path.remove(folder)

    print()
    print("  THEIR PUBLISHED NUMBERS (their rows, their training set), K562 column alone:")
    for kind, names in (
        ("students", ("C58", "C60", "C62")),
        ("teachers", ("C224", "C232", "C244", "C282", "C303")),
    ):
        for n in names:
            f = f"{PI}/{kind}/{n}/" + ("result.json" if kind == "students" else "metrics.json")
            if not os.path.exists(f):
                continue
            d = json.load(open(f))
            t = d["scores"]["test"] if "scores" in d else d["test"]
            info = d.get("info", d)
            print(
                f"    {kind[:7]:8s} {n}  K562={t['pearson_K562']:.4f}  "
                f"3-cell mean={t['pearson_mean']:.4f}  params={info.get('n_params', 0):,}  "
                f"train_rows={info.get('train_rows', 0):,}"
            )

    print()
    print(f"  ON OUR {len(seqs):,} ROWS, K562 column, against OUR MEASURED K562 label:")
    for name, p in pi_pred.items():
        rm = pear(p[:, 0], y_meas)
        ro = pear(p[:, 0], y_orac)
        print(f"    students {name}  measured r={rm:.4f}   (vs our oracle_v3 label r={ro:.4f})")
    if pi_pred:
        ens = np.mean([p[:, 0] for p in pi_pred.values()], axis=0)
        print(
            f"    equal-weight mean of their 3 students: measured r={pear(ens, y_meas):.4f}  "
            f"(vs oracle r={pear(ens, y_orac):.4f})"
        )
        print()
        print("    SANITY: if these are far below their published 0.9155-0.9164, the 400-bp")
        print("    window was rebuilt wrongly and nothing above may be compared.")

    print()
    print("=" * 98)
    print("3. OUR MODELS, SAME ROWS, SAME MEASURED TARGET")
    print("=" * 98)
    cands = []
    for d in sorted(glob.glob(f"{K}/outputs/ar195/*_d300000")) + [
        f"{K}/outputs/cx181",
        f"{K}/outputs/c1_top8_tuned",
    ]:
        lp = f"{d}/labels.npz"
        if not os.path.exists(lp):
            continue
        Ld = np.load(lp)
        if len(Ld["test_true"]) != len(y_meas) or not np.allclose(
            Ld["test_true"], y_meas, atol=1e-5
        ):
            continue  # a different test row-set: skipped, never bridged
        yv = np.asarray(Ld["val_labels"], np.float64)
        yv = yv[:, 0] if yv.ndim > 1 else yv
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
            col = int(m.get("test_scored_column", 0) or 0)
            tp, vp = z["test_pred"], z["val_pred"]
            tp = tp[:, col] if tp.ndim > 1 else tp
            vp = vp[:, col] if vp.ndim > 1 else vp
            if len(tp) != len(y_meas) or len(vp) != len(yv) or not np.isfinite(tp).all():
                continue
            cands.append(
                dict(
                    name=f"{os.path.basename(d)}:{m.get('model_id', '?')}",
                    tp=np.asarray(tp, np.float64),
                    params=int(m.get("n_params", 0) or 0),
                    stop=str(m.get("stop_reason", "unknown")),
                    val_r=pear(vp, yv),
                )
            )
    print(f"  our models sharing this exact test row-set: {len(cands)}")
    cands.sort(key=lambda c: -c["val_r"])
    print()
    print(f"  {'model':56s} {'params':>11s} {'stop':11s} {'measured K562 r':>16s}")
    for c in cands[:8]:
        print(
            f"  {c['name'][:56]:56s} {c['params']:>11,} {c['stop'][:11]:11s} "
            f"{pear(c['tp'], y_meas):>16.4f}"
        )
    for k in (2, 3, 5, 10):
        if len(cands) >= k:
            e = np.mean([c["tp"] for c in cands[:k]], axis=0)
            tot = sum(c["params"] for c in cands[:k])
            print(
                f"  equal-weight mean of our top {k:>2d} by val r "
                f"({tot / 1e6:>5.1f}M params total): measured K562 r={pear(e, y_meas):.4f}"
            )

    print()
    print(f"  reference on the same rows: oracle_v3 vs measured K562 r={pear(y_orac, y_meas):.4f}")
    print("  (this is the ceiling any oracle-trained student is aiming at, and it is not 1.0)")

    print()
    print("=" * 98)
    print("4. WHAT IS STILL NOT CONTROLLED")
    print("=" * 98)
    print("  * TRAINING SET: 668,946 real measured rows vs our 300,000 oracle_v3 rows. Their")
    print("    models have seen measured labels of this assay; ours never have.")
    print("  * INPUT WINDOW: 400 bp vs 240 bp, a property of each model.")
    print("  * Their teachers could not be run on our rows (unreadable label inverse); their")
    print("    published K562 numbers are on THEIR rows and are quoted, not recomputed.")
    print("  * No oracle->measured offset is applied anywhere above.")


if __name__ == "__main__":
    main()
