"""
The stage-guided fusion baseline (policy/msbot_encoder.py; Feng et al., CoRL 2024, MS-Bot) on a place task: the same
encoder and loss with four stages in place of three. Nothing of policy/msbot_encoder.py is changed, and the pick
levels keep its rule (reach, grasp, lift).

Why a second rule. The rule of the pick levels ends with "lift": everything after the grasp is one stage. On a place
task that stage would hold the lift, the transport, the lowering, the opening of the gripper and the retreat (in the
first demo of V2b_place 43 frames to the grasp, 8 of the grasp and 63 after it). The 700 demos of V2b_place all have
one structure in their actions: gripper commanded open and the arm's target moving (32 to 46 frames), commanded closed
with the target still (8), closed with the target moving (39 to 73), commanded open with the target still (6), open
with the target moving (12). The stages here follow the gripper command and the first motion after the close, as the
rule of the pick levels does:

    reach    the gripper is commanded open and has not been closed yet
    grasp    commanded closed and the arm's target has not moved since
    carry    from the first step after the close whose arm target differs from the one before (lift, transport and
             lowering), while the gripper stays commanded closed
    release  from the first step after the close at which the gripper is commanded open again (opening and retreat)

Up to the re-opening the labels are those of stage_labels of policy/msbot_encoder.py; on demos in which the gripper
never re-opens the two rules are equal. The lowering is not a stage of its own: the actions are joint targets, and a
rule on them does not tell the lowering from the transport without the arm's kinematics. This choice is ours (the
paper's stages are those of its own tasks) and is fixed before any run with it.

Parts: stage_labels_place (the rule), GlassPlaceStageDataset (the dataset of policy/glass_dataset.py with the `stage`
key written by this rule), StageFusionPlaceObsEncoder (the encoder with four stage tokens and a gate over four
stages). The policy class is StageFusionDiffusionPolicy of policy/msbot_encoder.py, unchanged.
"""
import numpy as np
import torch
import torch.nn as nn

from policy.glass_dataset import GlassImageDataset
from policy.msbot_encoder import STAGE_KEY, StageFusionObsEncoder

STAGES_PLACE = ("reach", "grasp", "carry", "release")


def stage_labels_place(action, ends, gamma=1):
    """action (frames, 7) of the demos, ends (episodes,) -> (frames, 2) float32: the stage of every frame (index into
    STAGES_PLACE) and whether a stage change is within gamma steps."""
    action, out = np.asarray(action), np.zeros((len(action), 2), np.float32)
    for s, t in zip(np.r_[0, ends[:-1]], ends):
        a, st = action[s:t], np.zeros(t - s, int)
        closed = a[:, 6] > 0.4
        if closed.any():
            i = int(np.argmax(closed))
            st[i:] = 1
            moved = np.flatnonzero(np.linalg.norm(np.diff(a[i:, :6], axis=0), axis=1) > 1e-4)
            if len(moved):
                st[i + moved[0] + 1:] = 2
            opened = np.flatnonzero(~closed[i:])
            if len(opened):
                st[i + opened[0]:] = 3
        near = np.zeros(t - s, bool)
        for k in range(1, gamma + 1):
            change = st[k:] != st[:-k]
            near[k:] |= change
            near[:-k] |= change
        out[s:t, 0], out[s:t, 1] = st, near
    return out


class GlassPlaceStageDataset(GlassImageDataset):
    """GlassImageDataset whose `stage` key holds the stages of a place task. The parent writes the key with the rule of
    the pick levels and builds its samplers on the replay buffer; the samplers read the buffer when a sequence is
    drawn, so the key is replaced here, with the same shape."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert STAGE_KEY in self.obs_meta, "the task must list the `stage` key (glass_pick_stage_place)"
        old = np.asarray(self.replay_buffer[STAGE_KEY])
        new = stage_labels_place(np.asarray(self.replay_buffer["action"]),
                                 np.asarray(self.replay_buffer.episode_ends[:]))
        assert new.shape == old.shape and new.dtype == old.dtype, (new.shape, old.shape, new.dtype, old.dtype)
        self.replay_buffer.root["data"][STAGE_KEY] = new


class StageFusionPlaceObsEncoder(StageFusionObsEncoder):
    """StageFusionObsEncoder with the four stages of a place task: the gate's output, the stage tokens and the sums of
    the warm-up have four entries. Everything else is the parent's."""

    def __init__(self, *args, gate_hidden=256, **kwargs):
        super().__init__(*args, gate_hidden=gate_hidden, **kwargs)
        s, d = len(STAGES_PLACE), self.d
        self.gate = nn.Sequential(nn.Linear(d, gate_hidden), nn.Mish(), nn.Linear(gate_hidden, s))
        self.stage_tokens = nn.Parameter(torch.zeros(s, d))
        self.register_buffer("warm_sum", torch.zeros(s, d))
        self.register_buffer("warm_n", torch.zeros(s))
