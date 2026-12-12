"""Move the edited first frame with the source clip's backward optical flow."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def motion_reference(vae, device, source_path, first_frame_path, size, frame_num):
    def read_frame(cap):
        ok, image = cap.read()
        if not ok:
            raise ValueError("Motion guide input ended before the requested frame")
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    width, height = size
    source = cv2.VideoCapture(str(source_path))
    first = cv2.VideoCapture(str(first_frame_path))
    try:
        styled = read_frame(first)
        previous = cv2.cvtColor(read_frame(source), cv2.COLOR_BGR2GRAY)
        grid = np.stack(np.meshgrid(np.arange(width), np.arange(height)), axis=-1).astype(np.float32)
        coords = grid.copy()
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        frames = [styled]
        for _ in range(1, frame_num):
            current = cv2.cvtColor(read_frame(source), cv2.COLOR_BGR2GRAY)
            backward = flow.calc(current, previous, None)
            coords = cv2.remap(coords, grid + backward, None, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            frames.append(cv2.remap(styled, coords, None, cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE))
            previous = current
    finally:
        first.release()
        source.release()
    rgb = np.stack(frames)[..., ::-1].copy()
    pixels = torch.from_numpy(rgb).permute(3, 0, 1, 2).to(device, torch.float32)
    return vae.video_encode(pixels.div_(127.5).sub_(1)).float()


def guide_velocity(velocity, latent, reference, sigma, strength):
    # Wan predicts x0 = latent - sigma * velocity. Pull only coarse spatial
    # features toward the moving reference, preserving the first latent frame.
    clean = latent - sigma * velocity
    delta = F.avg_pool2d(reference - clean, 5, stride=1, padding=2, count_include_pad=False)
    delta[:, 0] = 0
    return velocity - (strength / sigma) * delta
