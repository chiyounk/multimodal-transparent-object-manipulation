"""
The four hindsight cues of T3 in the evaluation env, without a policy: the cues the env computes at reset
(policy/glass_gym_env.py, the path a policy is evaluated through) against the two glasses and the two coasters of the
scene, in the order of the scripted teacher's plan (the glass nearer to the gripper first). policy/check_cue_env.py
does this for one glass.

  python policy/check_cue_env_two.py [--stem data/hcue/V2b_two_700] [--level V2b_two] [--test_set j_pairs12] [-n 360]
                                     [--save FILE.npz]

Both designs are read in one pass: the grasp cues of the method (<stem>_g1, _g2), of the one network (<stem>_g1_early,
_g2_early) and the two release cues they share (<stem>_r1, _r2). Reported per group of pair-cells: a grasp cue within
1.5 cm and within 5 cm of its own glass; with 5 cm, both at their own glass, both at the same glass, the two swapped;
the release cues at their own coaster and at the other one.

The positions, the plan and the cells are read from the simulator for this report only.
"""
import argparse

import numpy as np

from policy.glass_gym_env import GlassPickGymEnv
from policy.hindsight_cue import CUE_DIM

GROUPS = {"the same sensors show both (0-3, 10)": (0, 1, 2, 3, 10), "different sensors show them (4-9)": (4, 5, 6, 7, 8, 9),
          "the first fully, the second faintly (11)": (11,), "all": tuple(range(12))}
CUES = ("g1", "g2", "g1_early", "g2_early", "r1", "r2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="data/hcue/V2b_two_700")
    ap.add_argument("--level", default="V2b_two")
    ap.add_argument("--test_set", default="j_pairs12")
    ap.add_argument("-n", type=int, default=360)
    ap.add_argument("--start_seed", type=int, default=100000)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    img = dict(shape=[3, 96, 96], type="rgb")
    meta = dict(rgb=img, depth=img, thermal=img, joints=dict(shape=[7], type="low_dim"),
                hcue=dict(shape=[len(CUES) * CUE_DIM], type="low_dim", ckpt=[f"{a.stem}_{c}/cue.pt" for c in CUES]))
    env = GlassPickGymEnv(meta, level=a.level, test_set_name=a.test_set)
    env.set_split("test")
    cell, cue, glass, coaster = [], [], [], []
    for s in range(a.start_seed, a.start_seed + a.n):
        env.seed(s)
        o = env.reset()
        e = env._env
        cell.append(env.episode_record["cell"])
        cue.append(np.asarray(o["hcue"], np.float64).reshape(len(CUES), CUE_DIM))
        glass.append([e.data.body(name).xpos[:2].copy() for name, _ in e.plan_two])        # in the order of the plan
        coaster.append([np.asarray(e.place_xy2[i], np.float64) for _, i in e.plan_two])
    env.close()
    cell, cue, glass, coaster = np.array(cell), np.array(cue), np.array(glass), np.array(coaster)
    if a.save:
        np.savez(a.save, seed=np.arange(a.start_seed, a.start_seed + a.n), cell=cell, cue=cue, glass=glass, coaster=coaster, cues=CUES)
    d = lambda c, tgt, j: 100 * np.linalg.norm(cue[:, CUES.index(c), :2] - tgt[:, j], axis=1)     # cue c against target j
    print(f"# {a.stem} on {a.test_set} of {a.level}, {a.n} episodes: the cues at reset\n")
    print("## Grasp cues\n\n| design | scenes | n | first: within 1.5 / 5 cm | second: within 1.5 / 5 cm | both within 1.5 cm | "
          "5 cm: both at their own glass | both at the same glass | swapped |\n|---|---|---|---|---|---|---|---|---|")
    for design, (c1, c2) in (("a map and a gate per sensor", ("g1", "g2")), ("one network", ("g1_early", "g2_early"))):
        e11, e22, e12, e21 = d(c1, glass, 0), d(c2, glass, 1), d(c1, glass, 1), d(c2, glass, 0)
        for g, cs in GROUPS.items():
            m = np.isin(cell, cs)
            own = (e11 < 5) & (e22 < 5)
            same = ((e11 < 5) & (e21 < 5) & ~(e22 < 5)) | ((e12 < 5) & (e22 < 5) & ~(e11 < 5))
            swap = (e12 < 5) & (e21 < 5) & ~(e11 < 5) & ~(e22 < 5)
            print(f"| {design} | {g} | {m.sum()} | {(e11[m] < 1.5).mean():.2f} / {(e11[m] < 5).mean():.2f} | "
                  f"{(e22[m] < 1.5).mean():.2f} / {(e22[m] < 5).mean():.2f} | {((e11 < 1.5) & (e22 < 1.5))[m].mean():.2f} | "
                  f"{own[m].mean():.2f} | {same[m].mean():.2f} | {swap[m].mean():.2f} |")
    print("\n## Release cues (shared by both designs; against the centre of the coaster, 5 cm)\n\n| scenes | first: at its own "
          "coaster / at the other | second: at its own / at the other | both at their own | both at the same coaster |\n|---|---|---|---|---|")
    r11, r22, r12, r21 = d("r1", coaster, 0), d("r2", coaster, 1), d("r1", coaster, 1), d("r2", coaster, 0)
    for g, cs in GROUPS.items():
        m = np.isin(cell, cs)
        same = ((r11 < 5) & (r21 < 5) & ~(r22 < 5)) | ((r12 < 5) & (r22 < 5) & ~(r11 < 5))
        print(f"| {g} | {(r11[m] < 5).mean():.2f} / {((r12 < 5) & ~(r11 < 5))[m].mean():.2f} | {(r22[m] < 5).mean():.2f} / "
              f"{((r21 < 5) & ~(r22 < 5))[m].mean():.2f} | {((r11 < 5) & (r22 < 5))[m].mean():.2f} | {same[m].mean():.2f} |")


if __name__ == "__main__":
    main()
