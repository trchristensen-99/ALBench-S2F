"""What can this study actually resolve, given the noise we have measured?

Every corpus comparison in the programme is a difference between two numbers that each carry
noise, and we now have the noise measured rather than assumed. This turns the registered
report's "how do we set up the statistical tests" question into arithmetic: for each endpoint,
how big a difference can n independent runs detect, and how many runs does a difference we
care about require.

The constants are measured, not nominal, and they differ by two orders of magnitude between
endpoints -- which is the whole point. A design powered for the OOD endpoint is wasteful for
genomic, and one powered for genomic is hopeless for OOD.

Two things this makes explicit and the programme has been treating loosely:

  REPLICATE UNIT   a replicate is an independently GENERATED pool, not a re-seeded training
                   run on the same pool. Pool-to-pool sd is roughly twice seed-to-seed sd on
                   OOD, so counting training seeds as replicates overstates power about 2x.

  ARCHITECTURE     when a comparison uses architectures from a search, the search's own
                   repeat spread (0.030 on genomic) enters the error term and dominates
                   everything else. Any arm that varies architecture needs the search
                   repeated, not just the training.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# Measured, with where each came from. sd is of a single observation at that unit.
NOISE = {
    "ood @60k": (0.0200, "pool-to-pool, Stage B block B4"),
    "ood @300k": (0.0100, "pool-to-pool, cm137 (range 0.003-0.017)"),
    "genomic": (0.0010, "pool-to-pool, Stage B"),
    "random_32k": (0.0010, "pool-to-pool, Stage B"),
    "sub_high": (0.0010, "pool-to-pool, Stage B"),
    "seed only (OOD)": (0.0105, "re-seeded training, same pool"),
    "search repeat (genomic)": (0.0300, "ac136 reliability, same search repeated"),
}

# Effects we have actually seen, as the differences a design must be able to resolve.
EFFECTS = {
    "best vs worst reservoir (OOD)": 0.176,
    "best vs worst composition (genomic, 300k)": 0.0060,
    "acquisition rule swing (OOD)": 0.048,
    "composition ranking gap, adjacent pair": 0.0100,
    "menu vs tuned LegNet @100k": 0.0266,
    "pessimism gain (oracle activity)": 0.570,
}

Z80, Z95 = 0.84, 1.96  # 80% power, two-sided 0.05


def mdd(sd: float, n: int) -> float:
    """Smallest difference n-vs-n detects at 80% power. Two groups, so the 2 is not optional."""
    return (Z95 + Z80) * sd * math.sqrt(2.0 / n)


def n_for(sd: float, delta: float) -> int:
    if delta <= 0:
        return 10**9
    return max(2, math.ceil(2.0 * ((Z95 + Z80) * sd / delta) ** 2))


def main() -> int:
    print("Minimum detectable difference, n independent pools per arm, 80% power / p<0.05\n")
    ns = (2, 3, 5, 10, 20)
    print(f"{'endpoint':<26}{'sd':>8}" + "".join(f"{f'n={n}':>9}" for n in ns))
    for name, (sd, _) in NOISE.items():
        print(f"{name:<26}{sd:>8.4f}" + "".join(f"{mdd(sd, n):>9.4f}" for n in ns))

    print("\n\nPools per arm needed for effects we have measured:\n")
    print(f"{'effect':<44}{'size':>8}{'OOD@300k':>10}{'genomic':>9}{'search':>8}")
    for name, d in EFFECTS.items():
        print(
            f"{name:<44}{d:>8.4f}"
            f"{n_for(NOISE['ood @300k'][0], d):>10}"
            f"{n_for(NOISE['genomic'][0], d):>9}"
            f"{n_for(NOISE['search repeat (genomic)'][0], d):>8}"
        )

    print("\n\nWhat this says about the design:\n")
    g = NOISE["genomic"][0]
    o = NOISE["ood @300k"][0]
    s = NOISE["search repeat (genomic)"][0]
    print(f"  * genomic resolves {mdd(g, 3):.4f} at n=3 -- finer than the 0.0060 that separates")
    print("    the best composition from the worst, so genomic CAN rank corpora with 3 pools.")
    print("    It was dropped as an endpoint for spanning a small range, not for being noisy;")
    print("    those are different objections and only the first one holds.")
    print(f"  * OOD resolves only {mdd(o, 3):.4f} at n=3 and {mdd(o, 10):.4f} at n=10, so the")
    print(f"    0.0100 gap between adjacent compositions needs n={n_for(o, 0.0100)} pools.")
    print("    OOD is the endpoint the allocation decision rests on and the one we can least")
    print("    afford to run thin.")
    print(f"  * a search repeat costs {s:.4f}, so an architecture-varying arm needs")
    print(
        f"    n={n_for(s, 0.0266)} repeated SEARCHES to resolve the {0.0266:.4f} menu-vs-LegNet gap."
    )
    print("    Repeating the training instead of the search does not reduce this term at all.")
    print("  * the pessimism gain (+0.570) is ~57x the OOD sd: a single pool proves it.")
    print("    Not every question needs replication; this one is already settled.")

    print("\n\nA concrete allocation, if the OOD endpoint is the deliverable:\n")
    for k, d in (
        ("resolve 0.02 (reservoir-class differences)", 0.02),
        ("resolve 0.01 (adjacent compositions)", 0.01),
        ("resolve 0.005 (fine ranking)", 0.005),
    ):
        n = n_for(o, d)
        print(f"  {k:<44} n={n:>3} pools/arm  ({n * 8} pools over 8 arms)")

    out = {
        "noise": {k: v[0] for k, v in NOISE.items()},
        "mdd": {k: {f"n{n}": mdd(v[0], n) for n in ns} for k, v in NOISE.items()},
        "n_required": {
            k: {
                "ood_300k": n_for(NOISE["ood @300k"][0], d),
                "genomic": n_for(NOISE["genomic"][0], d),
                "search": n_for(NOISE["search repeat (genomic)"][0], d),
            }
            for k, d in EFFECTS.items()
        },
    }
    p = Path.home() / "Downloads/albench_evidence_dec10/99_raw/power.json"
    if p.parent.is_dir():
        p.write_text(json.dumps(out, indent=1))
        print(f"\n-> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
