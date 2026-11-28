"""
Policy consensus (Multi-Modal Policy Consensus: Chen et al., arXiv 2509.23468), a baseline from the literature
(results/hard_scenario/bench_v2/README.md, section 15).

One Diffusion Policy per sensor, each trained on its own (the experts; here the plain single-sensor policies colour,
depth and thermal, each with the joint angles). At every denoising step the experts predict the noise of the same
noisy action sequence and the predictions are added with weights that sum to one,

    eps = sum_i w_i(s) eps_i(x_t, t, obs_i),        w(s) = softmax(R(e_1, ..., e_N)),

where e_i is expert i's own conditioning embedding of the current observation (its encoder output: image features and
joints) and R is the router. The composition is that of policy/compose_policy.py; the router makes the weights a
function of the observation.

What the paper does not give is chosen here and said in the README: one expert per sensor (the paper has two
sub-policies per modality); the router is a network with two hidden layers whose last layer starts at zero (equal
weights), trained with the experts frozen on the denoising loss of the composed prediction (policy/train_consensus.py).
router=None gives fixed equal weights (the paper's ablation).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion_policy.common.pytorch_util import dict_apply

from policy.compose_policy import ComposedPolicy


class Router(nn.Module):
    def __init__(self, in_dim, n, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, conds):
        """conds: the experts' embeddings, each (B, D_i) -> weights (B, N), positive, summing to one."""
        return torch.softmax(self.net(torch.cat(conds, -1)), -1)


class ConsensusPolicy(ComposedPolicy):
    def __init__(self, members, obs_keys, router=None):
        n = len(members)
        super().__init__(members, [1.0 / n] * n, obs_keys)
        self.router = router
        for m in self.members:
            m.requires_grad_(False)

    def embeddings(self, obs_dict):
        """Every expert's conditioning embedding of the observation, (B, D_i) each."""
        To, conds = self.members[0].n_obs_steps, []
        for m, keys in zip(self.members, self.obs_keys):
            nobs = m.normalizer.normalize({k: obs_dict[k] for k in keys})
            B = next(iter(nobs.values())).shape[0]
            this_nobs = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
            conds.append(m.obs_encoder(this_nobs).reshape(B, -1))
        return conds

    def consensus_weights(self, conds):
        if self.router is None:
            return conds[0].new_full((len(conds[0]), len(conds)), 1.0 / len(conds))
        return self.router(conds)

    def compute_loss(self, batch):
        """The denoising loss of the composed prediction on a batch of demo samples; gradients reach the router only."""
        first = self.members[0]
        with torch.no_grad():
            conds = self.embeddings(batch["obs"])
            x = first.normalizer["action"].normalize(batch["action"])
            noise = torch.randn_like(x)
            t = torch.randint(0, first.noise_scheduler.config.num_train_timesteps, (len(x),), device=x.device).long()
            noisy = first.noise_scheduler.add_noise(x, noise, t)
            eps = torch.stack([m.model(noisy, t, local_cond=None, global_cond=c) for m, c in zip(self.members, conds)], 1)
        assert first.noise_scheduler.config.prediction_type == "epsilon"
        w = self.consensus_weights(conds)                                   # (B, N)
        return F.mse_loss((w[:, :, None, None] * eps).sum(1), noise), w.detach()

    @torch.no_grad()
    def predict_action(self, obs_dict):
        first = self.members[0]
        To, T, Da = first.n_obs_steps, first.horizon, first.action_dim
        conds = self.embeddings(obs_dict)
        w = self.consensus_weights(conds)                                   # (B, N): once per decision
        if self.w_trace is not None:
            if not self.w_trace:
                self.w_trace.append([])
            self.w_trace[-1].append({"w": w.cpu().numpy(), "cue": None})
        B = len(w)
        scheduler = first.noise_scheduler
        trajectory = torch.randn(size=(B, T, Da), dtype=self.dtype, device=self.device)
        scheduler.set_timesteps(first.num_inference_steps)
        for t in scheduler.timesteps:
            eps = sum(w[:, i, None, None] * m.model(trajectory, t, local_cond=None, global_cond=c)
                      for i, (m, c) in enumerate(zip(self.members, conds)))
            trajectory = scheduler.step(eps, t, trajectory, **first.kwargs).prev_sample
        action_pred = first.normalizer["action"].unnormalize(trajectory[..., :Da])
        start = To - 1
        return {"action": action_pred[:, start:start + first.n_action_steps], "action_pred": action_pred}


def load_experts(checkpoints, output_dir="."):
    """The EMA policies of the experts' checkpoints, the observation keys of each, and their configs."""
    import dill
    import hydra
    members, obs_keys, cfgs = [], [], []
    for ckpt in checkpoints:
        payload = torch.load(open(ckpt, "rb"), pickle_module=dill, weights_only=False, map_location="cpu")
        cfg = payload["cfg"]
        workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(output_dir))
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        policy = workspace.ema_model if "ema_model" in payload["state_dicts"] else workspace.model
        members.append(policy.eval())
        obs_keys.append(list(cfg.task.shape_meta.obs.keys()))
        cfgs.append(cfg)
    return members, obs_keys, cfgs
