"""Shared source encoding and flow aggregation from the FlowDirector editor."""
import itertools

import cv2
import torch


def load_video_frames(vae, device, video_path, size=(832, 480), frame_limit=None, echo_resize=False, first_frame_only=False, grayscale=False, first_frame_path=None):
    """Read a contiguous source clip and encode it to C × T × H × W."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    frames = []
    read_limit = 1 if first_frame_only else frame_limit
    while read_limit is None or len(frames) < read_limit:
        ret, frame = cap.read()
        if not ret:
            break
        if first_frame_path is not None and not frames:
            frame = cv2.imread(str(first_frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                cap.release()
                raise ValueError(f"Cannot read style anchor: {first_frame_path}")
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if grayscale:
            frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        if echo_resize:
            # Match get_vace_data: bicubic on uint8 RGB with antialiasing.
            frame = torch.from_numpy(frame).permute(2, 0, 1)
            if frame.shape[1:] != (size[1], size[0]):
                frame = torch.nn.functional.interpolate(
                    frame.unsqueeze(0), size=(size[1], size[0]), mode="bicubic",
                    align_corners=False, antialias=True,
                )[0]
        else:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            frame = torch.from_numpy(frame).permute(2, 0, 1)
        frame = frame.float() / 127.5 - 1.0
        frames.append(frame)

    cap.release()
    if read_limit is not None and len(frames) != read_limit:
        raise ValueError(f"Expected {read_limit} frames from {video_path}, read {len(frames)}")
    if not frames:
        raise ValueError(f"No frames found in video: {video_path}")

    # Stack frames into a single tensor
    frames_tensor = torch.stack(frames).permute(1, 0, 2, 3).to(device)
    if first_frame_only:
        # Native I2V: pad in pixel space before the nonlinear VAE encoder.
        C, _, H, W = frames_tensor.shape
        future = frames_tensor.new_zeros((C, frame_limit - 1, H, W))
        frames_tensor = torch.cat([frames_tensor, future], dim=1)
    return vae.video_encode(frames_tensor)


def aggregate_edit_flows(v_list, worse_avg, omega):
    v_list = torch.stack(v_list, dim=0)
    V_delta_better = v_list.mean(dim=0)

    v_trend = []
    for worse_set in itertools.combinations(v_list, worse_avg):
        v_worse = torch.zeros_like(V_delta_better)
        for worse in worse_set:
            v_worse += worse
        v_worse = v_worse / worse_avg
        v_trend.append(V_delta_better - v_worse)
    v_trend = torch.stack(v_trend, dim=0)
    v_trend = v_trend.mean(dim=0)

    V_delta_final = V_delta_better + (omega - 1) * v_trend
    return V_delta_final


def keyword_indices(tokenizer, prompt, phrase):
    tokens = tokenizer(prompt, add_special_tokens=False).input_ids
    words = tokenizer(phrase, add_special_tokens=False).input_ids
    if words:
        for start in range(len(tokens) - len(words) + 1):
            if tokens[start:start + len(words)] == words:
                return list(range(start, start + len(words)))
    raise ValueError(f"Cannot locate {phrase!r} in {prompt!r}")


def keyword_mask(query, key, indices, latent_shape, patch_size):
    # Follow FlowDirector block-18 cross attention, bounding the temporary logits.
    # Wan pads the text context before cross attention and passes no length mask.
    import math
    import torch.nn.functional as F
    q = query[0].transpose(0, 1)
    k = key[0].permute(1, 2, 0)
    scores = []
    for chunk in q.split(256, dim=1):
        logits = (chunk @ k) * (1 / math.sqrt(q.size(-1)))
        weights = logits.softmax(dim=-1).mean(dim=0)
        scores.append(weights[:, indices].mean(dim=-1))
    grid = tuple(side // stride for side, stride in zip(latent_shape, patch_size))
    field = torch.cat(scores).reshape(1, 1, *grid).float()
    field = F.interpolate(field, size=latent_shape, mode="nearest")[0]
    field = field / field.max().clamp_min(1e-12)
    smoothed = F.avg_pool2d(field[0, :, None], 11, stride=1, padding=5)[:, 0]
    return smoothed > field.mean()


def soften_keyword_mask(mask, decay=0.25):
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    frames = mask.cpu().numpy()
    distances = np.stack([distance_transform_edt(~frame) for frame in frames])
    return torch.as_tensor(np.exp(-decay * distances), device=mask.device, dtype=torch.float32)
