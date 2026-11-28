"""
Evaluates policy consensus (policy/consensus_policy.py) in the sim: the experts' checkpoints composed with the weights
of a fitted router, or with fixed equal weights. Same outputs as policy/eval.py.

Run from the repo root with the PYTHONPATH that policy/train.sh uses:
  python policy/eval_consensus.py --router RUN/router.pt -o OUT --level V2b_place --test_set j_cells11 [...]
  python policy/eval_consensus.py -c RGB_CKPT -c DEPTH_CKPT -c THERMAL_CKPT --equal -o OUT --level V2b_place ...
With --router the experts are those the router was fitted with (their paths are in router.pt). Each test set goes to
OUT/<test set>/ with eval_log.json and episodes.json; --save_w adds the weights of every decision to episodes.json.
The env renders the union of the experts' observation keys; every expert gets the keys it was trained on.
"""
import json
import pathlib

import click
import hydra
import torch
from omegaconf import OmegaConf

from policy.consensus_policy import ConsensusPolicy, Router, load_experts
from policy.eval import attach_w_trace

OmegaConf.register_new_resolver("eval", eval, replace=True)


@click.command()
@click.option("-c", "--checkpoint", "checkpoints", multiple=True, help="one per expert (repeat); with --equal")
@click.option("--router", "router_path", default=None, help="router.pt of policy/train_consensus.py")
@click.option("--equal", is_flag=True, help="fixed equal weights, no router")
@click.option("-o", "--output_dir", required=True)
@click.option("--n_test", type=int, default=50, show_default=True)
@click.option("--test_start_seed", type=int, default=100000, show_default=True)
@click.option("--n_envs", type=int, default=None, help="sim envs run in parallel (default: all)")
@click.option("-d", "--device", default="cuda:0", show_default=True)
@click.option("--level", required=True)
@click.option("--test_set", "test_sets", multiple=True, required=True)
@click.option("--save_w", is_flag=True)
def main(checkpoints, router_path, equal, output_dir, n_test, test_start_seed, n_envs, device, level, test_sets, save_w):
    assert (router_path is None) == equal, "give --router, or the experts with --equal"
    state = torch.load(router_path, map_location="cpu", weights_only=False) if router_path else None
    checkpoints = state["checkpoints"] if state else list(checkpoints)
    assert len(checkpoints) >= 2, "give the experts' checkpoints"
    members, obs_keys, cfgs = load_experts(checkpoints, output_dir)
    router = None
    if state:
        assert state["obs_keys"] == obs_keys
        router = Router(state["in_dim"], state["n"])
        router.load_state_dict(state["router"])
    policy = ConsensusPolicy(members, obs_keys, router).to(torch.device(device)).eval()

    runner_cfg = cfgs[0].task.env_runner          # the env of the first expert with the keys of all of them
    OmegaConf.set_struct(runner_cfg, False)
    env_obs = runner_cfg.shape_meta.obs
    for other in cfgs[1:]:
        for key, attr in other.task.shape_meta.obs.items():
            if key in env_obs:
                assert env_obs[key] == attr, f"experts disagree on observation '{key}'"
            else:
                env_obs[key] = attr
    runner_cfg.n_train, runner_cfg.n_train_vis = 0, 0
    runner_cfg.n_test, runner_cfg.n_test_vis = n_test, 0
    runner_cfg.test_start_seed = test_start_seed
    runner_cfg.n_envs = min(n_envs, n_test) if n_envs else None
    runner_cfg.level = level

    for name in test_sets:
        out = pathlib.Path(output_dir) / name
        out.mkdir(parents=True, exist_ok=True)
        runner_cfg.test_set = name
        runner = hydra.utils.instantiate(runner_cfg, output_dir=str(out))
        if save_w:
            policy.w_trace = []
        log = runner.run(policy)
        runner.env.close()
        records = runner.last_records
        if save_w:
            records = attach_w_trace(records, policy.w_trace, runner.n_envs)
            policy.w_trace = None
        result = {"checkpoints": [str(c) for c in checkpoints], "router": str(router_path) if router_path else None,
                  "weights": "router" if router_path else "equal", "obs_keys": obs_keys, "level": level,
                  "test_set": name, "n_test": n_test, "test_start_seed": test_start_seed,
                  **{k: float(v) for k, v in sorted(log.items())}}
        (out / "eval_log.json").write_text(json.dumps(result, indent=2))
        (out / "episodes.json").write_text(json.dumps(records, indent=1))
        print(f"saved {out / 'eval_log.json'}", flush=True)


if __name__ == "__main__":
    main()
