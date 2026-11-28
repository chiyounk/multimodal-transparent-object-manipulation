"""
Fits the router of policy consensus (policy/consensus_policy.py) on a demo set, with the experts frozen: the denoising
loss of the composed noise prediction, gradients to the router only.

Run from the repo root with the PYTHONPATH that policy/train.sh uses:
  python policy/train_consensus.py -c RGB_CKPT -c DEPTH_CKPT -c THERMAL_CKPT --zarr DEMOS.zarr -o OUT_DIR
      [--epochs 30] [--batch 64] [--lr 1e-4] [--seed 42]

OUT_DIR/router.pt holds the router after the last epoch (the state that is evaluated; nothing is selected) and the
experts' checkpoint paths; OUT_DIR/router_log.json the loss on the training and the validation samples and the mean
weights per epoch. --max_steps N stops every epoch after N batches (start tests).
"""
import json
import pathlib

import click
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from diffusion_policy.common.pytorch_util import dict_apply

from policy.consensus_policy import ConsensusPolicy, Router, load_experts

OmegaConf.register_new_resolver("eval", eval, replace=True)


def all_sensor_dataset(cfgs, zarr):
    """The demo dataset of the first expert's config with the observation keys of all experts (the configs in the
    checkpoints are resolved, so the dataset has its own copy of the observation keys)."""
    ds = cfgs[0].task.dataset
    OmegaConf.set_struct(ds, False)
    for other in cfgs[1:]:
        for key, attr in other.task.dataset.shape_meta.obs.items():
            if key in ds.shape_meta.obs:
                assert ds.shape_meta.obs[key] == attr, f"experts disagree on observation '{key}'"
            else:
                ds.shape_meta.obs[key] = attr
    ds.zarr_path = zarr
    return hydra.utils.instantiate(ds)


@click.command()
@click.option("-c", "--checkpoint", "checkpoints", multiple=True, required=True, help="one per expert (repeat)")
@click.option("--zarr", required=True)
@click.option("-o", "--output_dir", required=True)
@click.option("--epochs", type=int, default=30, show_default=True)
@click.option("--batch", type=int, default=64, show_default=True)
@click.option("--lr", type=float, default=1e-4, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--workers", type=int, default=4, show_default=True)
@click.option("--max_steps", type=int, default=None, help="batches per epoch (start tests)")
@click.option("-d", "--device", default="cuda:0", show_default=True)
def main(checkpoints, zarr, output_dir, epochs, batch, lr, seed, workers, max_steps, device):
    out = pathlib.Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    members, obs_keys, cfgs = load_experts(checkpoints, out)
    dataset = all_sensor_dataset(cfgs, zarr)
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0)
    val_loader = DataLoader(dataset.get_validation_dataset(), batch_size=batch, shuffle=False, num_workers=workers)
    policy = ConsensusPolicy(members, obs_keys).to(device).eval()         # the experts stay in eval mode throughout
    with torch.no_grad():
        first = dict_apply(next(iter(val_loader)), lambda x: x.to(device))
        in_dim = sum(c.shape[1] for c in policy.embeddings(first["obs"]))
    policy.router = Router(in_dim, len(members)).to(device)
    opt = torch.optim.AdamW(policy.router.parameters(), lr=lr)
    print(f"{len(members)} experts, keys {obs_keys}; router input {in_dim}; {len(dataset)} training samples, "
          f"{len(val_loader.dataset)} validation samples", flush=True)

    def run(dl, train):
        policy.router.train(train)
        losses, ws = [], []
        for i, b in enumerate(dl):
            if max_steps is not None and i >= max_steps:
                break
            b = dict_apply(b, lambda x: x.to(device, non_blocking=True))
            with torch.set_grad_enabled(train):
                loss, w = policy.compute_loss(b)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            losses.append(float(loss))
            ws.append(w.mean(0).cpu().numpy())
        return float(np.mean(losses)), np.mean(ws, 0).round(4).tolist()

    log = []
    for epoch in range(epochs):
        tl, tw = run(loader, True)
        torch.manual_seed(seed + 1000)         # the same noise and timesteps for the validation samples in every epoch
        vl, vw = run(val_loader, False)
        torch.manual_seed(seed + 1 + epoch)
        log.append(dict(epoch=epoch, train_loss=tl, val_loss=vl, train_w=tw, val_w=vw))
        print(json.dumps(log[-1]), flush=True)
    torch.save(dict(router=policy.router.state_dict(), in_dim=in_dim, n=len(members),
                    checkpoints=[str(c) for c in checkpoints], obs_keys=obs_keys,
                    args=dict(zarr=zarr, epochs=epochs, batch=batch, lr=lr, seed=seed)), out / "router.pt")
    (out / "router_log.json").write_text(json.dumps(log, indent=1))
    print(f"saved {out / 'router.pt'}", flush=True)


if __name__ == "__main__":
    main()
