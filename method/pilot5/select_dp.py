"""Fixed-budget source-only planner (81 frames; 4-frame grid)."""

import itertools
import numpy as np


def features(images, dino):
    import torch
    from PIL import Image
    from torch.nn.functional import normalize
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    from torchvision.transforms.functional import pil_to_tensor
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(str(dino), use_fast=False)
    model = AutoModel.from_pretrained(str(dino)).eval().cuda()
    embeddings = []
    for i in range(0, len(images), 8):
        batch = processor(images[i : i + 8], return_tensors="pt").to("cuda")
        cls = model(**batch).last_hidden_state[:, 0]
        embeddings.append(normalize(cls.float(), dim=-1).cpu().numpy())
    weights = Raft_Large_Weights.DEFAULT
    flow_model = raft_large(weights=weights).eval().cuda()
    small = torch.stack(
        [pil_to_tensor(im.resize((416, 240), Image.Resampling.BILINEAR)) for im in images]
    )
    motion = []
    for i in range(0, 80, 4):
        left, right = weights.transforms()(small[i : i + 4], small[i + 1 : i + 5])
        flow = flow_model(left.cuda(), right.cuda())[-1] * 2
        motion.extend(flow.norm(dim=1).mean((1, 2)).cpu().tolist())
    return np.concatenate(embeddings), np.array(motion)


def choose(embedding, motion):
    if (
        len(embedding) != 81
        or motion.shape != (80,)
        or not np.isfinite(embedding).all()
        or not np.isfinite(motion).all()
    ):
        raise ValueError("Invalid source features")
    e = embedding.astype(np.float64)
    dist = np.clip(1 - e @ e.T, 0, 2)
    flow = np.r_[0.0, motion.cumsum()]
    grid = range(0, 81, 4)
    costs = {}
    for a, b in itertools.combinations(grid, 2):
        view = np.minimum(dist[a : b + 1, a], dist[a : b + 1, b]).max()
        move = (flow[b] - flow[a]) / flow[-1] if flow[-1] else 0.0
        costs[a, b] = 0.5 * (view + move)
    states = {0: (0.0, [0])}
    for _ in range(4):
        next_states = {}
        for b in grid:
            choices = [
                (max(score, costs[a, b]), path + [b])
                for a, (score, path) in states.items()
                if a < b
            ]
            if choices:
                next_states[b] = min(choices)
        states = next_states
    return states[80][1]
