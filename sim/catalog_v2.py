"""
Pictures of the frozen benchmark (results/hard_scenario/bench_v2/README.md, section 13) for a reader who wants to look
at it scene by scene. No policy and no result is involved; nothing here is read by a run.

  python sim/catalog_v2.py [--out data/catalog_v2] [--examples 3] [--tasks V2b_place V2b_align V2b_two]

Written to --out:
  index.json                       every picture with its seed, glass, cell, sensor states and the image positions of
                                   the glass and of the place target (fractions of the image width and height)
  <level>/train_c<cell>_<k>.jpg    the scene of a training demo of that cell as the renderer draws it (320x240)
  <level>/train_c<cell>_<k>.png    the three images the policy gets at the first step, side by side (3 x 96x96:
                                   colour, depth, thermal); depth: a pixel without a reading is red (in the
                                   small image a pixel that is mostly without one: below 60 of 255 levels)
  <level>/<test set>_<k>.jpg/.png  the same for scenes of the test sets
  <level>/film_<i>.jpg             frames of one training demo of the scripted teacher
  <level>_cells.png                one row per cell: the scene and the three policy images, the glass circled

The training scenes are those of the demo set: a scene is made again from the demo's seed and its colour image is
compared with the first frame that the demo set holds (printed as "max difference"; the sensor noise of the colour
image in the dark cells aside it is 0).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import zarr
from matplotlib import colormaps
from PIL import Image, ImageDraw

sys.path.insert(0, "sim")
from config import _load_yaml  # noqa: E402
from env import BACKGROUNDS, GRASP_HEIGHT, LIGHTING_NAMES, MAT_HALF, TABLE_TOP, GlassPickEnv  # noqa: E402
from teacher import ScriptedTeacher  # noqa: E402
from testsets import manifest, test_set  # noqa: E402

DEMOS = {"V2b_place": 700, "V2b_align": 630, "V2b_two": 700}
TEST_SETS = {"V2b_place": [("k_cells11_heldout", 6), ("l_cells15_new", 15), ("u_cells11_unseen", 6)],
             "V2b_align": [("k_cells11_heldout", 6), ("l_cells15_new", 15), ("u_cells11_unseen", 4)],
             "V2b_two": [("k_pairs12_heldout", 6)]}
NOGLASS = {"V2b_place": "w_noglass", "V2b_align": "w_noglass", "V2b_two": "w_noglass_pairs"}
HOLE = 60        # depth levels (of 255 over 2 m) below anything in the scenes (70 and more): pixels without a reading
STATE = ("shows", "blind", "faint")
INFERNO = (255 * colormaps["inferno"](np.arange(256))[:, :3]).astype(np.uint8)


def project(env, p):
    """World point -> (x, y) in the camera image as fractions of its width and height."""
    s, d = env.sensors, env.data
    pc = d.cam_xmat[s.cam_id].reshape(3, 3).T @ (np.asarray(p, float) - d.cam_xpos[s.cam_id])
    h, w = s.r.height, s.r.width
    return [round(float((w / 2 + s.focal * pc[0] / -pc[2]) / w), 4), round(float((h / 2 - s.focal * pc[1] / -pc[2]) / h), 4)]


def marks(env):
    """Image positions of the glasses (at their grasp height) and of the place targets; for task "align" also the two
    ends of the long side of the glass and of the mat."""
    d, out = env.data, {}
    out["glass_px"] = [project(env, d.body(n).xpos + [0, 0, GRASP_HEIGHT[n]]) for n in env.glasses()]
    if env.two:
        out["target_px"] = [project(env, env.coaster_top(i)) for i in range(2)]
    elif env.place:
        out["target_px"] = [project(env, env.place_position())]
    if env.align:
        c, a = d.body(env.obj).xpos, env.object_yaw()
        e = 0.06 * np.array([np.cos(a), np.sin(a), 0])
        out["glass_axis"] = [project(env, c + e), project(env, c - e)]
        t = np.array([*env.place_xy, TABLE_TOP])
        e = MAT_HALF[0] * np.array([np.cos(env.place_yaw), np.sin(env.place_yaw), 0])
        out["target_axis"] = [project(env, t + e), project(env, t - e)]
    return out


def big_view(env):
    """The colour image of the scene before it is made small for the policy (240x320)."""
    scene = dict(env.sensor_scene, rng=np.random.default_rng(0))
    return env.sensors.render(env.data, env.temps, env.emis, env.t_env, np.random.default_rng(0), scene)[0]


def strip(obs):
    """The three policy images side by side: colour, depth (no reading = red), thermal (inferno)."""
    d = obs["depth"][..., 0]
    g = np.clip((d.astype(float) - 70) / 130, 0, 1)
    depth = np.repeat((255 * g).astype(np.uint8)[..., None], 3, -1)
    depth[d < HOLE] = (214, 39, 40)
    return np.concatenate([obs["rgb"], depth, INFERNO[obs["thermal"][..., 0]]], 1)


def record(env, obs, seed, flags, out, stem):
    info = env.episode_info
    Image.fromarray(big_view(env)).save(out / f"{stem}.jpg", quality=92, subsampling=0)
    Image.fromarray(strip(obs)).save(out / f"{stem}.png", optimize=True)
    r = dict(file=f"{out.name}/{stem}", seed=int(seed), glass=env.obj, cell=int(info["cell"]), flags=[int(f) for f in flags],
             background=BACKGROUNDS[info["background"]], lighting=LIGHTING_NAMES[info["lighting"]],
             n_distractors=int(info.get("n_distractors", 0)), thermal_gap=round(float(info["thermal_gap"]), 2), **marks(env))
    if env.two:
        r["glass2"] = env.obj2
    if env.align:
        r["glass_yaw"], r["target_yaw"] = round(float(np.degrees(env.obj_yaw)), 1), round(float(np.degrees(env.place_yaw)), 1)
    return r


def training_scenes(level, n_examples, out):
    """n_examples demos per cell (other glasses where there are), made again from their seeds."""
    z = zarr.open(f"results/data/sim_demos_{level}_{DEMOS[level]}.zarr", "r")
    cell, obj, seeds = z["meta/ep_cell"][:], z["meta/ep_object"][:], z["meta/ep_seed"][:]
    starts = np.concatenate([[0], z["meta/episode_ends"][:-1]])
    cells = _load_yaml(manifest()["levels"][level])["cells"]
    env, rows, worst = GlassPickEnv(config=manifest()["levels"][level]), [], 0
    for c, spec in enumerate(cells):
        idx, picked = np.flatnonzero(cell == c), []
        for i in idx:                       # one demo per glass shape first
            if obj[i] not in [obj[j] for j in picked]:
                picked.append(i)
        picked = (picked + [i for i in idx if i not in picked])[:n_examples]
        ex = []
        for k, i in enumerate(picked):
            obs = env.reset(int(seeds[i]))
            diff = int(np.abs(obs["rgb"].astype(int) - z["data/rgb"][starts[i]].astype(int)).max())
            assert int(env.episode_info["cell"]) == c and (obs["depth"] == z["data/depth"][starts[i]]).all(), (level, c, i)
            worst = max(worst, diff if spec[1] != 1 else 0)
            ex.append(record(env, obs, seeds[i], spec[1:], out, f"train_c{c}_{k}"))
        rows.append(dict(cell=c, weight=int(spec[0]), flags=[int(f) for f in spec[1:]], n_demos=int(len(idx)), examples=ex))
    env.close()
    print(f"{level}: {len(cells)} cells, demos per cell {[r['n_demos'] for r in rows]}; colour image against the demo set, "
          f"max difference {worst} (cells with the colour image dark left out: their noise is drawn anew)", flush=True)
    return rows


def test_scenes(level, name, n, out, source=None):
    """n scenes of a test set; for the sets of new combinations one scene per combination."""
    cfg, seeds, names = test_set(source or level, name, n=400)
    env, rows, seen = GlassPickEnv(config=cfg), [], set()
    distinct = len(cfg.cells) >= n          # scenes of n different cells where the set has that many
    for seed in seeds:
        obs = env.reset(seed, obj=names[seed % len(names)])
        c = int(env.episode_info["cell"])
        if distinct and c in seen:
            continue
        seen.add(c)
        rows.append(record(env, obs, seed, cfg.cells[c][1:], out, f"{name}_{len(rows)}"))
        if len(rows) == n:
            break
    env.close()
    rows.sort(key=lambda r: r["cell"])
    print(f"{level} / {name}: {len(rows)} scenes", flush=True)
    return rows


def film(level, out, n_frames):
    """Frames of the teacher's demo of the first training seed in cell 0 (every sensor shows the glass)."""
    z = zarr.open(f"results/data/sim_demos_{level}_{DEMOS[level]}.zarr", "r")
    seed = int(z["meta/ep_seed"][np.flatnonzero(z["meta/ep_cell"][:] == 0)[0]])
    probe = GlassPickEnv(config=manifest()["levels"][level])
    two = probe.two
    probe.close()
    env = GlassPickEnv(max_steps=480 if two else 240, config=manifest()["levels"][level])
    env.reset(seed)
    teacher, frames = ScriptedTeacher(), [big_view(env)]
    teacher.reset(env, np.random.default_rng(seed))
    while not teacher.done():
        env.step(teacher.act())
        frames.append(big_view(env))
    ok = bool(env.success())
    env.close()
    pick = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
    for i, f in enumerate(pick):
        Image.fromarray(frames[f]).save(out / f"film_{i}.jpg", quality=90, subsampling=0)
    print(f"{level}: film of seed {seed}, {len(frames) - 1} steps, success {ok}", flush=True)
    return dict(seed=seed, steps=len(frames) - 1, success=ok, frames=[dict(file=f"{out.name}/film_{i}", step=int(f)) for i, f in enumerate(pick)])


def sheet(level, rows, out):
    """One row per cell: the scene and the three policy images (2x), the glasses circled, the place targets squared."""
    W, H, S, L = 256, 192, 2, 118
    img = Image.new("RGB", (L + W + 3 * 96 * S + 12, len(rows) * (H + 6) - 6), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for r, row in enumerate(rows):
        e, y = row["examples"][0], r * (H + 6)
        f = row["flags"]
        text = [f"cell {row['cell']}", f"{row['n_demos']} demos", ""]
        for g in range(len(f) // 3):
            text += ([f"glass {g + 1}:"] if len(f) > 3 else []) + [f"{n} {STATE[s]}" for n, s in zip(("colour", "depth", "thermal"), f[3 * g:3 * g + 3])]
        draw.multiline_text((4, y + 4), "\n".join(text), fill=(0, 0, 0), spacing=3)
        img.paste(Image.open(out / (e["file"].split("/")[1] + ".jpg")).resize((W, H), Image.BILINEAR), (L, y))
        st = Image.open(out / (e["file"].split("/")[1] + ".png")).resize((3 * 96 * S, 96 * S), Image.NEAREST)
        boxes = [(L, y, W, H)]
        for k in range(3):
            x = L + W + 4 + k * (96 * S + 4)
            img.paste(st.crop((k * 96 * S, 0, (k + 1) * 96 * S, 96 * S)), (x, y))
            boxes.append((x, y, 96 * S, 96 * S))
        for x0, y0, w, h in boxes:
            for j, (u, v) in enumerate(e["glass_px"]):
                draw.ellipse([x0 + u * w - 9, y0 + v * h - 9, x0 + u * w + 9, y0 + v * h + 9], outline=((0, 229, 255), (255, 64, 255))[j])
            for u, v in e.get("target_px", []):
                draw.rectangle([x0 + u * w - 7, y0 + v * h - 7, x0 + u * w + 7, y0 + v * h + 7], outline=(255, 214, 0))
    img.save(out.parent / f"{level}_cells.png", optimize=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/catalog_v2")
    p.add_argument("--examples", type=int, default=3)
    p.add_argument("--tasks", nargs="+", default=list(DEMOS))
    args = p.parse_args()
    root, index = Path(args.out), {}
    for level in args.tasks:
        out = root / level
        out.mkdir(parents=True, exist_ok=True)
        rows = training_scenes(level, args.examples, out)
        sheet(level, rows, out)
        tests = {name: test_scenes(level, name, n, out) for name, n in TEST_SETS[level]}
        tests[NOGLASS[level]] = test_scenes(level, NOGLASS[level], 2, out, source=level + "_noglass")
        index[level] = dict(n_demos=DEMOS[level], cells=rows, test_sets=tests, film=film(level, out, 8 if level == "V2b_two" else 6))
        (root / "index.json").write_text(json.dumps(index, indent=1))
    print("saved", root / "index.json")


if __name__ == "__main__":
    main()
