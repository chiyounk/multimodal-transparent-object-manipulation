"""
Read-out of the left-out cells on T1 of the frozen benchmark (results/hard_scenario/bench_v2/README.md, section 13, "The
left-out cells on T1"), from the episodes.json files of the final evaluations (no new runs):

  python policy/readout_v2_leaveout.py > results/hard_scenario/v2/readout_leaveout.txt

Plain rgbdt, `cue` and the one network trained on the 400 demos of V2b_place without cells 4 to 9 (in which one sensor
alone shows the glass and the other two are blind at once), seeds 42, 43 and 44, evaluated on j_cells11 and
k_cells11_heldout: 1320 episodes per run, 720 in the cells left out and 600 in the cells of the training set.
  1. `cue` against the one network;
  2. `cue` and the one network each against plain rgbdt;
  3. what leaving the cells out costs: each of the three against its run on the 700 demos, on the same episodes.
Each over the episodes of the cells left out, over those of the cells of the training set, and per cell. Runs are
paired by seed on the same episodes and pooled; two-sided sign test on the episodes only one of the two solves;
"above" and "below" mean p < 0.05. Success of a group of cells is the macro average over its cells. Cell 9 is the
benchmark's open cell on T1: it is among the cells left out, in their totals, and is given apart.

"With two sensors blind at once for the first time, `cue` is above the one network" holds when `cue` is above the
one network over the episodes of the cells left out. A run without a finished evaluation of every seed is named and
what needs it is left out.
"""
from pathlib import Path

import click

from policy.readout_v2_full import P, cells_of, fmt, load, pooled, rate

LEVEL, SETS = "V2b_place", ("j_cells11", "k_cells11_heldout")
LEFT, KEPT, OPEN = (4, 5, 6, 7, 8, 9), (0, 1, 2, 3, 10), 9
TAGS = {"plain rgbdt": "imagenet", "`cue`": "hcg2_cue", "one network": "hcg2_cue_early"}


def versus(name_a, A, name_b, B):
    for what, cs in (("cells left out", LEFT), ("cells of the training set", KEPT)):
        a, b, p = pooled(A, B, cs)
        word = "not separated" if p >= P else ("above" if a > b else "below")
        up = [c for c in cs if (lambda x: x[2] < P and x[0] > x[1])(pooled(A, B, (c,)))]
        dn = [c for c in cs if (lambda x: x[2] < P and x[0] < x[1])(pooled(A, B, (c,)))]
        print(f"- {what}: {name_a} {rate(A, cs):.3f} against {name_b} {rate(B, cs):.3f}; only the first succeeds in {a} "
              f"episodes, only the second in {b}, p = {fmt(p)}: **{word}**; cells above: {up or 'none'}, below: {dn or 'none'}")
    a, b, p = pooled(A, B, LEFT)
    return p < P and a > b


@click.command()
@click.option("--root", default="results/hard_scenario/v2")
@click.option("--seeds", default="42,43,44", help="for testing the script on the seeds that exist")
@click.option("--suffix", default="_s{seed}", help="what a run folder ends in after its tag (for testing: '')")
@click.option("--sub", default="rgbdt_400demos_nosingle_{tag}", help="stem of the runs on the subset (for testing)")
@click.option("--full", default="rgbdt_700demos_{tag}", help="stem of the runs on the 700 demos")
def main(root, seeds, suffix, sub, full):
    root, seeds = Path(root), [int(s) for s in seeds.split(",")]

    def get(stem):
        out = {k: [load(root / f"{LEVEL}_{stem.format(tag=t)}{suffix.format(seed=s)}", SETS) for s in seeds]
               for k, t in TAGS.items()}
        return ({k: v for k, v in out.items() if all(x is not None for x in v)},
                [k for k, v in out.items() if any(x is None for x in v)])

    S, miss_s = get(sub)
    F, miss_f = get(full)
    print(f"# The left-out cells on T1: {LEVEL}, 400 demos without cells {LEFT[0]} to {LEFT[-1]}, seeds {seeds}, test sets "
          f"{', '.join(SETS)}\n")
    if miss_s:
        print(f"Runs on the 400 demos without a finished evaluation of every seed, left out: {miss_s}\n")
    if miss_f:
        print(f"Runs on the 700 demos without a finished evaluation of every seed (item 3 is left out for them): {miss_f}\n")
    if not S:
        return
    keys = set(next(iter(S.values()))[0])
    assert all(set(r) == keys for rs in list(S.values()) + list(F.values()) for r in rs), "the runs do not hold the same episodes"
    cs = cells_of(next(iter(S.values())))
    assert set(cs) == set(LEFT) | set(KEPT), cs
    n_left = sum(e["cell"] in LEFT for e in next(iter(S.values()))[0].values())
    print(f"Episodes per run: {len(keys)}, {n_left} in the cells left out and {len(keys) - n_left} in the cells of the "
          f"training set. Cell {OPEN} is the open cell of T1.\n")

    print("## Success\n")
    print("| run | demos | cells left out | left out without cell 9 | cell 9 | cells of the training set | "
          + " | ".join(f"cell {c}" for c in cs) + " |")
    print("|---|---|---|---|---|---|" + "---|" * len(cs))
    for demos, runs in ((400, S), (700, F)):
        for k, rs in runs.items():
            print(f"| {k} | {demos} | {rate(rs, LEFT):.3f} | {rate(rs, [c for c in LEFT if c != OPEN]):.3f} | "
                  f"{rate(rs, [OPEN]):.3f} | {rate(rs, KEPT):.3f} | " + " | ".join(f"{rate(rs, [c]):.3f}" for c in cs) + " |")
    print("\n| run | demos | " + " | ".join(f"seed {s}: left out" for s in seeds) + " | "
          + " | ".join(f"seed {s}: training set" for s in seeds) + " |")
    print("|---|---|" + "---|" * (2 * len(seeds)))
    for k, rs in S.items():
        print(f"| {k} | 400 | " + " | ".join(f"{rate([r], LEFT):.3f}" for r in rs) + " | "
              + " | ".join(f"{rate([r], KEPT):.3f}" for r in rs) + " |")

    print("\n## 1. `cue` against the one network (both trained on the 400 demos)\n")
    if "`cue`" in S and "one network" in S:
        holds = versus("`cue`", S["`cue`"], "the one network", S["one network"])
        print(f"\n\"With two sensors blind at once for the first time, `cue` is above the one network\": "
              f"**{'holds' if holds else 'does not hold'}**.")
    else:
        print("Left out: a run is missing.")

    print("\n## 2. Against plain rgbdt (all trained on the 400 demos)\n")
    for k in ("`cue`", "one network"):
        if k in S and "plain rgbdt" in S:
            print(f"{k}:")
            versus(k, S[k], "plain rgbdt", S["plain rgbdt"])
            print()

    print("## 3. What leaving the cells out costs: trained on the 400 demos against trained on the 700\n")
    for k in TAGS:
        if k in S and k in F:
            print(f"{k}:")
            versus(f"{k} on 400", S[k], f"{k} on 700", F[k])
            print()


if __name__ == "__main__":
    main()
