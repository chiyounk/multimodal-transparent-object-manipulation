"""
Stage-guided dynamic fusion (MS-Bot: Feng et al., "Play to the Score", CoRL 2024) as its official code has it
(github.com/GeWu-Lab/MS-Bot, models/model_pour.py, models/backbone.py, train_pour.py, dataloader.py), on the place task
of T1 with the four stages of policy/msbot_place.py. A baseline from the literature, put in front of Diffusion Policy.
policy/msbot_encoder.py and policy/msbot_place.py (the version written from the paper's text, run on L0_vis in the
first version) are not changed; this file replaces them for the runs of T1 (results/hard_scenario/bench_v2/README.md,
section "MS-Bot as its official code has it").

Where the first version differed from the official code, and what is done here as the official code does:
  * the gate reads the state token detached (`self.gate(state_token.detach())`): the gate loss trains the gate only,
    not the state tokenizer or the image encoders (the first version let it reach them);
  * the stage-injected query is beta z_state + (1 - beta) g @ stage_tokens (the first version divided the second term
    by the number of stages);
  * the gate loss is lambda * mean over the batch and the stages of g * w (`torch.mean(score * score_weight)`), i.e.
    lambda / S times the first version's sum over the stages; lambda 5 as the official pouring script;
  * the soft constraint near a stage change frees only the two stages of the change (the official dataloader zeroes
    w for the old and the new stage from gamma frames before the change to 5 after it, and constrains the others);
  * no gate loss and no stage injection during the warm-up; the gate is a single linear layer, the state tokenizer a
    single linear layer, every sensor's feature is projected to 128 before it is a token, the cross-attention has
    dimension 128, 8 heads, no bias in its query, key and value maps, a projection after it, and random attention
    blur (the scores replaced by uniform ones for a sample with probability 0.25 in training).

What still differs from the official code, because the benchmark fixes it for every policy or the setup lacks it:
  * the action head is the denoiser of Diffusion Policy conditioned on [fused token ; joints] (the official head is an
    MLP over discrete actions), and training follows the benchmark's protocol (epochs, optimizer, schedule);
  * the state token reads the joint values of the two observation steps where the official code runs an LSTM over
    the action history (the policies of the benchmark observe two steps and no past actions), and there is no weight
    prompt (the official pouring task's target weight);
  * the stages are those of the place task (policy/msbot_place.py: reach, grasp, carry, release), by a rule on the
    demonstrated actions as the official code's are; the official window of the soft constraint (15 frames before a
    change, 5 from it, in demos of 5 Hz whose shortest stage is about 60 frames) is scaled to the shortest stage here
    (grasp, 8 frames at 10 Hz): 2 frames before a change and 1 from it;
  * the official code sets the stage tokens after the warm-up epoch from one pass over the training set in eval mode;
    here they are the mean state token of every stage over the last quarter of the warm-up's training forwards (over
    all of the warm-up for a stage that the last quarter does not have).

The stage reaches the loss as the observation key `stage` (shape 2: the frame's stage, and the bit mask of the stages
the soft constraint frees at that frame), written by GlassPlaceStageOfficialDataset from the actions; the encoder never
reads it, and at evaluation it is zero.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy

from policy.glass_dataset import GlassImageDataset
from policy.msbot_encoder import JOINTS_KEY, STAGE_KEY
from policy.msbot_place import STAGES_PLACE, stage_labels_place


def stage_labels_place_official(action, ends, before=2, after=1):
    """action (frames, 7) of the demos, ends (episodes,) -> (frames, 2) float32: the stage of every frame (index into
    STAGES_PLACE, by stage_labels_place) and the bit mask of the stages whose gate score is not constrained at that
    frame besides its own: for a change into stage s at frame i (from stage r), the frames i - before .. i + after - 1
    of its episode free r and s (the official dataloader's rule)."""
    st = stage_labels_place(action, ends)[:, 0].astype(int)
    free = np.zeros(len(st), np.int64)
    for s, t in zip(np.r_[0, np.asarray(ends)[:-1]], np.asarray(ends)):
        for i in range(s + 1, t):
            if st[i] != st[i - 1]:
                free[max(i - before, s):min(i + after, t)] |= (1 << st[i]) | (1 << st[i - 1])
    return np.stack([st, free], 1).astype(np.float32)


def stage_weights(stage, n_stages):
    """stage (B, 2) as written above -> w (B, S): 0 for the frame's own stage and the freed stages, 1 otherwise."""
    label, free = stage[:, 0].long(), stage[:, 1].round().long()
    bits = (free[:, None] >> torch.arange(n_stages, device=stage.device)) & 1
    return ((1 - F.one_hot(label, n_stages)) * (1 - bits)).float()


class GlassPlaceStageOfficialDataset(GlassImageDataset):
    """GlassImageDataset whose `stage` key holds stage_labels_place_official (same shape as the pick rule's key)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert STAGE_KEY in self.obs_meta, "the task must list the `stage` key (glass_pick_stage_place_official)"
        old = np.asarray(self.replay_buffer[STAGE_KEY])
        new = stage_labels_place_official(np.asarray(self.replay_buffer["action"]),
                                          np.asarray(self.replay_buffer.episode_ends[:]))
        assert new.shape == old.shape and new.dtype == old.dtype, (new.shape, old.shape, new.dtype, old.dtype)
        self.replay_buffer.root["data"][STAGE_KEY] = new


class StageFusionOfficialObsEncoder(MultiImageObsEncoder):
    def __init__(self, shape_meta, rgb_model, resize_shape=None, crop_shape=None, random_crop=True,
                 use_group_norm=False, share_rgb_model=False, imagenet_norm=False, n_obs_steps=2, num_heads=8,
                 dim=128, beta=0.5, blur_p=0.25, warmup_steps=1124, n_stages=len(STAGES_PLACE)):
        assert not share_rgb_model, "one encoder per sensor, as the baselines"
        super().__init__(shape_meta, rgb_model, resize_shape=resize_shape, crop_shape=crop_shape,
                         random_crop=random_crop, use_group_norm=use_group_norm, share_rgb_model=False,
                         imagenet_norm=imagenet_norm)
        assert STAGE_KEY in self.low_dim_keys and JOINTS_KEY in self.low_dim_keys, self.low_dim_keys
        assert dim % num_heads == 0
        self.d, self.heads, self.t, self.s = int(dim), int(num_heads), int(n_obs_steps), int(n_stages)
        self.beta, self.blur_p, self.warmup_steps = float(beta), float(blur_p), int(warmup_steps)
        self.jd = self.key_shape_map[JOINTS_KEY][0]
        m = len(self.rgb_keys)
        self.proj = nn.ModuleDict({k: nn.Linear(self._feature_dim(k), self.d) for k in self.rgb_keys})
        self.state_tokenizer = nn.Linear(m * self.d + self.t * self.jd, self.d)
        self.gate = nn.Linear(self.d, self.s)
        self.stage_tokens = nn.Parameter(torch.zeros(self.s, self.d))
        self.wq = nn.Linear(self.d, self.d, bias=False)
        self.wkv = nn.Linear(self.d, 2 * self.d, bias=False)
        self.out = nn.Linear(self.d, self.d)
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))      # training forwards so far (warm-up)
        self.register_buffer("warm_sum", torch.zeros(2, self.s, self.d))      # [all of the warm-up, its last quarter]
        self.register_buffer("warm_n", torch.zeros(2, self.s))
        self.labels = None            # (B,) stage of the batch's frames, set by the policy for a training forward
        self.last_gate = self.last_scores = None
        self.last_warm = True

    @torch.no_grad()
    def _feature_dim(self, key):
        c, h, w = self.key_shape_map[key]
        model = self.key_model_map[key]
        was = model.training
        model.eval()
        d = model(self.key_transform_map[key](torch.zeros(1, c, h, w))).shape[-1]
        model.train(was)
        return d

    def output_shape(self):
        return (self.d + self.jd,)

    def forward(self, obs_dict):
        feats = []
        for key in self.rgb_keys:
            img = obs_dict[key]
            assert img.shape[1:] == self.key_shape_map[key], (key, img.shape)
            feats.append(self.proj[key](self.key_model_map[key](self.key_transform_map[key](img))))
        tok = torch.stack(feats, 1)                                  # (N, sensors, d), N = B x To
        n, m, d = tok.shape
        assert n % self.t == 0, (n, self.t)
        b = n // self.t
        x = tok.reshape(b, self.t, m, d)                             # (B, To, sensors, d)
        joints = obs_dict[JOINTS_KEY]
        z_state = self.state_tokenizer(torch.cat([x[:, -1].flatten(1), joints.reshape(b, -1)], 1))   # (B, d)
        warm = self.training and int(self.steps) < self.warmup_steps
        g = F.softmax(self.gate(z_state.detach()), -1)               # (B, S); the gate reads the state detached
        z = z_state if warm else self.beta * z_state + (1 - self.beta) * (g @ self.stage_tokens)

        kv = x.reshape(b, self.t * m, d)                             # every sensor's token of every observation step
        h, dh = self.heads, d // self.heads
        q = self.wq(z).view(b, h, 1, dh)
        k, v = self.wkv(kv).view(b, -1, 2, h, dh).permute(2, 0, 3, 1, 4)        # (B, H, tokens, dh) each
        scores = F.softmax(q @ k.transpose(-1, -2) / math.sqrt(dh), -1)            # (B, H, 1, tokens)
        if self.training and self.blur_p > 0:                        # random attention blur
            blur = torch.rand(b, device=kv.device) < self.blur_p
            scores = torch.where(blur[:, None, None, None], torch.full_like(scores, 1.0 / scores.shape[-1]), scores)
        fused = self.out((scores @ v).transpose(1, 2).reshape(b, d))  # (B, d)

        if self.training and torch.is_grad_enabled() and self.labels is not None:
            with torch.no_grad():
                if warm:                                             # the mean state token of every stage
                    one = F.one_hot(self.labels, self.s).to(z_state.dtype)
                    part = one.t() @ z_state.detach()
                    self.warm_sum[0] += part
                    self.warm_n[0] += one.sum(0)
                    if int(self.steps) >= self.warmup_steps - self.warmup_steps // 4:
                        self.warm_sum[1] += part
                        self.warm_n[1] += one.sum(0)
                self.steps += 1
                if int(self.steps) == self.warmup_steps:
                    for i in (0, 1):                                 # the last quarter where it has the stage
                        seen = self.warm_n[i] > 0
                        self.stage_tokens.data[seen] = (self.warm_sum[i][seen]
                                                        / self.warm_n[i][seen, None]).to(self.stage_tokens.dtype)
        self.last_warm = warm
        self.last_gate, self.last_scores = g, scores.mean(1)[:, 0].detach()
        return torch.cat([fused.repeat_interleave(self.t, 0), joints], dim=-1)


class StageFusionOfficialDiffusionPolicy(DiffusionUnetImagePolicy):
    def __init__(self, *args, gate_weight=5.0, **kwargs):
        super().__init__(*args, **kwargs)
        assert isinstance(self.obs_encoder, StageFusionOfficialObsEncoder)
        self.gate_weight = float(gate_weight)
        self.last_gate_loss = None    # of the last batch, for logging

    def compute_loss(self, batch):
        stage = batch["obs"][STAGE_KEY][:, self.n_obs_steps - 1]      # (B, 2): the current frame's stage and freed stages
        enc = self.obs_encoder
        enc.labels = stage[:, 0].long()
        try:
            loss = super().compute_loss(batch)        # the encoder runs once in there, on the observation steps
        finally:
            enc.labels = None
        if enc.last_warm:                             # the official warm-up: the policy loss alone
            self.last_gate_loss = torch.zeros((), device=loss.device)
            return loss
        g = enc.last_gate
        gate = (stage_weights(stage, g.shape[1]) * g).mean()
        self.last_gate_loss = gate.detach()
        return loss + self.gate_weight * gate
