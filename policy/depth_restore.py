"""
Depth restoration for transparent objects, then the plain policy: a reference that is trained with ground truth of
the simulator (results/hard_scenario/bench_v2/README.md, section 15 B). The family of ClearGrasp (Sajjan et al., ICRA
2020) and TransCG (Fang et al., RA-L 2022): a network restores the depth that the sensor does not measure on glass,
and a learned module downstream works on the restored depth. Here the network is a direct regression from the colour
image and the raw depth image to the depth image (as DFNet of TransCG), and the module downstream is the benchmark's
plain policy.

  python policy/depth_restore.py truth DEMOS.zarr --level V2b_place --out data/dr/V2b_place_700 [--workers 4]
      runs the scripted teacher again on the demos' seeds and records, for every frame, the simulator's depth with
      the glass as a surface (in the encoding of the observation: 8 bits over 2 m, 96 x 96) and the pixels of the
      glass; the frames are compared with the stored demos (colour and depth, every frame).
  python policy/depth_restore.py fit DEMOS.zarr --out data/dr/V2b_place_700 [--epochs 15] [--folds 4]
      fits the network: it predicts a mask of the glass (cross-entropy to the glass's true pixels) and a correction
      of the depth (L1 to the true depth on the glass's true pixels); the restored depth is the raw depth plus the
      correction where the network's own mask is on. --folds fits out of fold give the restored depth of every
      training frame (train_depth.npy), a fit on all demos is the one used at evaluation (restore.pt); report.txt has
      the depth error on the glass's pixels per cell and off the glass, raw and restored, out of fold. --only_fold F
      fits one fold and writes its report only.
  python policy/depth_restore.py zarr DEMOS.zarr --out data/dr/V2b_place_700 --dst DEMOS_dr.zarr
      a demo set that is DEMOS with its depth replaced by the restored depth out of fold (the other arrays are links).

Training a policy on it: the plain policy on DEMOS_dr.zarr with the observation encoder RestoreDepthObsEncoder
(policy.obs_encoder._target_=policy.depth_restore.RestoreDepthObsEncoder +policy.obs_encoder.restore_ckpt=<restore.pt>).
In training the encoder passes the depth of the demo set on (it is restored already, out of fold); in evaluation mode
(the rollouts during training, policy/eval.py) it restores the raw depth of the env with the fit on all demos. The
validation loss and the action error on training samples that Diffusion Policy logs are computed in evaluation mode on
demo samples, whose depth is then restored a second time: they are not read.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder

MM_PER_LEVEL = 2000.0 / 255       # the observation's depth: 8 bits over 2 m


# ------------------------------------------------------------------------------------------------------- the network
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU())


class RestoreNet(nn.Module):
    """colour (3) and raw depth (1), both in [0, 1] -> the depth image in [0, 1] and the logit of "this pixel is glass".
    The depth is the raw depth plus a correction where the gate is on: the network's own mask of the glass (logit > 0),
    or the gate that is given (in the fit: the true pixels of the glass, so that the correction is learned on them)."""
    def __init__(self, base=32):
        super().__init__()
        c = [base, 2 * base, 4 * base, 8 * base]
        self.down = nn.ModuleList([block(4, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])])
        self.up = nn.ModuleList([block(c[3] + c[2], c[2]), block(c[2] + c[1], c[1]), block(c[1] + c[0], c[0])])
        self.out = nn.Conv2d(c[0], 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.out.bias.data[1] = -5.0          # the glass is a few pixels in thousands

    def forward(self, rgb, depth, gate=None):
        x, skips = torch.cat([rgb, depth], 1), []
        for i, b in enumerate(self.down):
            x = b(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for b, s in zip(self.up, skips[-2::-1]):
            x = b(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        delta, logit = self.out(x).split(1, 1)
        gate = (logit > 0).to(depth.dtype) if gate is None else gate
        return depth + gate * delta, logit


def restore(net, rgb, depth):
    """The restored depth as the policy gets it: clipped and rounded to the 8 bits of the observation."""
    return torch.round(net(rgb, depth)[0].clamp(0, 1) * 255) / 255


class RestoreDepthObsEncoder(MultiImageObsEncoder):
    """The plain observation encoder with the depth restoration in front of it in evaluation mode (see the module text)."""
    def __init__(self, shape_meta, rgb_model, restore_ckpt=None, **kwargs):
        super().__init__(shape_meta, rgb_model, **kwargs)
        assert "rgb" in shape_meta["obs"] and "depth" in shape_meta["obs"], "the restoration needs colour and depth"
        self.restore_net = RestoreNet()
        if restore_ckpt is not None and os.path.exists(restore_ckpt):      # else: the weights come with the checkpoint
            self.restore_net.load_state_dict(torch.load(restore_ckpt, map_location="cpu", weights_only=False)["net"])
        self.restore_net.requires_grad_(False)

    def forward(self, obs_dict):
        if not self.training:      # images arrive in [-1, 1] (the image normalizer); depth has three equal channels
            rgb, depth = (obs_dict["rgb"] + 1) / 2, (obs_dict["depth"][:, :1] + 1) / 2
            out = restore(self.restore_net, rgb, depth)
            obs_dict = dict(obs_dict, depth=(2 * out - 1).expand(-1, 3, -1, -1))
        return super().forward(obs_dict)


# ------------------------------------------------------------------------------------------- ground truth of the demos
def _init(level):
    global ENV, TEACHER, RESIZE
    sys.path.insert(0, "sim")
    from env import GlassPickEnv, _resize
    from teacher import ScriptedTeacher
    from testsets import manifest
    ENV, TEACHER, RESIZE = GlassPickEnv(config=manifest()["levels"][level], split="train"), ScriptedTeacher(), _resize


def _truth(env):
    """The simulator's depth with the glass as a surface, encoded as the observation is, and the glass's pixels."""
    s = env.sensors
    r = s.r
    r.enable_depth_rendering()
    r.update_scene(env.data, camera=s.camera, scene_option=s.show_all)
    depth = r.render().copy()
    r.disable_depth_rendering()
    r.enable_segmentation_rendering()
    r.update_scene(env.data, camera=s.camera, scene_option=s.show_all)
    seg = r.render()[..., 0].copy()
    r.disable_segmentation_rendering()
    d8 = (255 * np.clip(depth, 0, 2.0) / 2.0).astype(np.uint8)
    glass = (255 * np.isin(seg, env.glass_geoms[env.obj])).astype(np.uint8)
    return RESIZE(d8)[..., None], (RESIZE(glass) > 127)[..., None]


def _episode(seed):
    """As sim/collect_demos.py run_episode, with the ground truth of every recorded frame."""
    env, teacher = ENV, TEACHER
    obs = env.reset(int(seed), obj=None)
    teacher.reset(env, np.random.default_rng(int(seed)))
    rgb, depth, true, glass = [], [], [], []
    while not teacher.done():
        action = teacher.act()
        rgb.append(obs["rgb"])
        depth.append(obs["depth"])
        t, g = _truth(env)
        true.append(t)
        glass.append(g)
        obs, _ = env.step(action)
    return int(seed), bool(env.success()), np.stack(rgb), np.stack(depth), np.stack(true), np.stack(glass)


def cmd_truth(a):
    import multiprocessing as mp
    import zarr
    z = zarr.open(a.demos, "r")
    seeds, ends = z["meta/ep_seed"][:], z["meta/episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    n = int(ends[-1])
    true, glass = np.zeros((n, 96, 96, 1), np.uint8), np.zeros((n, 96, 96, 1), bool)
    bad = []
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.level,)) as pool:
        for k, (seed, ok, rgb, depth, t, g) in enumerate(pool.imap(_episode, seeds, chunksize=1)):
            s, e = int(starts[k]), int(ends[k])
            same = (ok and len(rgb) == e - s and np.array_equal(rgb, z["data/rgb"][s:e])
                    and np.array_equal(depth, z["data/depth"][s:e]))
            if not same:
                bad.append(seed)
                continue
            true[s:e], glass[s:e] = t, g
            if (k + 1) % 100 == 0:
                print(f"{k + 1} of {len(seeds)} demos", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    msg = (f"{a.demos}: {len(seeds)} demos, {n} frames; the teacher run again gives the stored colour and depth frames "
           f"in {len(seeds) - len(bad)} demos" + (f"; NOT in the demos of seeds {bad}" if bad else ""))
    print(msg, flush=True)
    assert not bad, "the demos are not reproduced: no ground truth is written"
    np.savez_compressed(out / "truth.npz", depth_true=true, glass=glass)
    (out / "truth.txt").write_text(msg + "\n")


# ------------------------------------------------------------------------------------------------------------ the fit
def _load(a):
    import zarr
    z = zarr.open(a.demos, "r")
    t = np.load(Path(a.out) / "truth.npz")
    ends = z["meta/episode_ends"][:]
    assert len(t["depth_true"]) == ends[-1], "the ground truth is not that of this demo set"
    x = dict(rgb=torch.from_numpy(z["data/rgb"][:]).permute(0, 3, 1, 2).contiguous(),
             depth=torch.from_numpy(z["data/depth"][:]).permute(0, 3, 1, 2).contiguous(),
             true=torch.from_numpy(t["depth_true"]).permute(0, 3, 1, 2).contiguous(),
             glass=torch.from_numpy(t["glass"]).permute(0, 3, 1, 2).contiguous())
    ep = np.repeat(np.arange(len(ends)), np.diff(np.r_[0, ends]))
    cells = z["meta/ep_cell"][:] if "ep_cell" in z["meta"] else np.zeros(len(ends), int)
    return x, ep, ends, cells


def _fit(x, idx, a, device, seed):
    torch.manual_seed(seed)
    net = RestoreNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    steps = a.epochs * (len(idx) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1), pct_start=0.05)
    idx = torch.as_tensor(idx)
    for epoch in range(a.epochs):
        perm = idx[torch.randperm(len(idx))]
        tot = 0.0
        for i in range(len(idx) // a.batch):
            b = perm[i * a.batch:(i + 1) * a.batch]
            rgb, depth, true = (x[k][b].to(device).float() / 255 for k in ("rgb", "depth", "true"))
            glass = x["glass"][b].to(device).float()
            dx, dy = (int(v) for v in torch.randint(-6, 7, (2,)))            # the same shift for all four images
            rgb, depth, true, glass = (torch.roll(v, (dy, dx), (2, 3)) for v in (rgb, depth, true, glass))
            pred, logit = net(rgb, depth, gate=glass)          # the correction is learned on the glass's true pixels
            loss = (((pred - true).abs() * glass).sum() / glass.sum().clamp(min=1)
                    + F.binary_cross_entropy_with_logits(logit, glass))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        print(f"  epoch {epoch}: loss {tot / max(len(idx) // a.batch, 1):.5f}", flush=True)
    return net.eval()


@torch.no_grad()
def _apply(net, x, idx, device, batch=1024):
    """The restored depth (8 bits) of the frames idx, and the network's mask of the glass."""
    out = torch.zeros((len(idx), 1, 96, 96), dtype=torch.uint8)
    mask = torch.zeros((len(idx), 1, 96, 96), dtype=torch.bool)
    for i in range(0, len(idx), batch):
        b = torch.as_tensor(idx[i:i + batch])
        pred, logit = net(x["rgb"][b].to(device).float() / 255, x["depth"][b].to(device).float() / 255)
        out[i:i + batch] = torch.round(pred.clamp(0, 1) * 255).to(torch.uint8).cpu()
        mask[i:i + batch] = (logit > 0).cpu()
    return out, mask


def cmd_fit(a):
    device = torch.device(a.device)
    out = Path(a.out)
    x, ep, ends, cells = _load(a)
    n_ep = len(ends)
    fold = np.random.default_rng(0).permutation(n_ep) % a.folds
    restored = torch.zeros_like(x["depth"])
    mask = torch.zeros_like(x["glass"])
    done = np.zeros(len(ep), bool)
    for f in (range(a.folds) if a.only_fold is None else [a.only_fold]):
        print(f"fold {f}", flush=True)
        net = _fit(x, np.flatnonzero(fold[ep] != f), a, device, seed=f)
        held = np.flatnonzero(fold[ep] == f)
        restored[held], mask[held] = _apply(net, x, held, device)
        done[held] = True
    if a.only_fold is None:
        np.save(out / "train_depth.npy", restored.permute(0, 2, 3, 1).numpy())
        print("all demos", flush=True)
        net = _fit(x, np.arange(len(ep)), a, device, seed=a.folds)
        torch.save(dict(net=net.state_dict(), args=dict(epochs=a.epochs, batch=a.batch, lr=a.lr, form="gated",
                                                        folds=a.folds, demos=str(a.demos))), out / "restore.pt")

    # report: the depth error on the glass's pixels, raw and restored out of fold, in mm
    g = x["glass"].float()
    n_g = g.sum((1, 2, 3)).clamp(min=1)
    d_raw, d_res = (x["depth"].float() - x["true"].float()).abs(), (restored.float() - x["true"].float()).abs()
    e_raw = (d_raw * g).sum((1, 2, 3)) / n_g * MM_PER_LEVEL
    e_res = (d_res * g).sum((1, 2, 3)) / n_g * MM_PER_LEVEL
    off = (1 - g)
    n_off = off.sum((1, 2, 3))
    e_off = (d_res * off).sum((1, 2, 3)) / n_off * MM_PER_LEVEL
    x_raw = ((d_raw == 0).float() * off).sum((1, 2, 3)) / n_off        # share of the pixels off the glass that are exact
    x_res = ((d_res == 0).float() * off).sum((1, 2, 3)) / n_off
    on = mask.float()
    cover = (on * g).sum((1, 2, 3)) / n_g                              # share of the glass's pixels with the mask on
    e_on = (d_res * g * on).sum((1, 2, 3)) / (g * on).sum((1, 2, 3)).clamp(min=1) * MM_PER_LEVEL
    has_on = ((g * on).sum((1, 2, 3)) > 0).numpy()
    extra = (on * off).sum((1, 2, 3))                                  # pixels off the glass with the mask on, per frame
    has = (g.sum((1, 2, 3)) > 0).numpy() & done
    first = np.zeros(len(ep), bool)
    first[np.r_[0, ends[:-1]]] = True
    fc = cells[ep]
    which = f"{a.folds} folds" if a.only_fold is None else f"fold {a.only_fold} of {a.folds} only"
    lines = [f"depth restoration on {a.demos}: {n_ep} demos, {len(ep)} frames, {which}, out of fold; the correction "
             f"is applied where the network's mask of the glass is on, {a.epochs} epochs",
             "mean absolute depth error on the glass's pixels in mm (one step of the observation's depth is "
             f"{MM_PER_LEVEL:.1f} mm), over the frames that show glass pixels; off the glass: the mean error in mm and "
             "the share of pixels whose depth step is exactly the true one, raw / restored", "",
             "| cell | glass, first frames: raw / restored | glass, all frames: raw / restored | off the glass, restored: mm | "
             "off the glass, exact: raw / restored | glass pixels with the mask on | error where the mask is on, mm | "
             "pixels off the glass with the mask on, per frame |", "|---|---|---|---|---|---|---|---|"]
    for c in [*sorted(set(cells.tolist())), None]:
        m = has & (np.ones(len(ep), bool) if c is None else fc == c)
        mf = m & first
        lines.append(f"| {'all' if c is None else c} | {e_raw[mf].mean():.1f} / {e_res[mf].mean():.1f} | "
                     f"{e_raw[m].mean():.1f} / {e_res[m].mean():.1f} | {e_off[m].mean():.2f} | "
                     f"{x_raw[m].mean():.3f} / {x_res[m].mean():.3f} | {cover[m].mean():.3f} | "
                     f"{e_on[m & has_on].mean():.1f} | {extra[m].mean():.2f} |")
    name = "report.txt" if a.only_fold is None else f"report_fold{a.only_fold}_gated_e{a.epochs}.txt"
    (out / name).write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


# ------------------------------------------------------------------------------------- the demos with restored depth
def cmd_zarr(a):
    import zarr
    src, dst = Path(a.demos).resolve(), Path(a.dst)
    restored = np.load(Path(a.out) / "train_depth.npy")
    z = zarr.open(str(src), "r")
    assert restored.shape == z["data/depth"].shape, (restored.shape, z["data/depth"].shape)
    assert not dst.exists(), f"{dst} exists"
    (dst / "data").mkdir(parents=True)
    for name in (".zgroup", "data/.zgroup"):
        (dst / name).write_text((src / name).read_text())
    os.symlink(src / "meta", dst / "meta")
    for k in z["data"].array_keys():
        if k != "depth":
            os.symlink(src / "data" / k, dst / "data" / k)
    d = z["data/depth"]
    zarr.open(str(dst), "a")["data"].array("depth", restored, chunks=d.chunks, dtype=d.dtype, compressor=d.compressor)
    print(f"{dst}: depth restored out of fold ({restored.shape}), the other arrays are links to {src}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("truth", "fit", "zarr"))
    ap.add_argument("demos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", default="V2b_place")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--only_fold", type=int, default=None, help="fit this fold only and report it (nothing else is written)")
    ap.add_argument("--dst", default=None)
    ap.add_argument("-d", "--device", default="cuda:0")
    args = ap.parse_args()
    {"truth": cmd_truth, "fit": cmd_fit, "zarr": cmd_zarr}[args.cmd](args)
