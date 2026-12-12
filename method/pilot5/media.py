import subprocess

import numpy as np
from PIL import Image


def read_frames(path, length, size):
    data = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    return np.frombuffer(data, np.uint8).reshape(length, size[1], size[0], 3)


def join(previous, current):
    delta = (previous[-1].astype("float32") - current[0]) @ np.array(
        [0.2126, 0.7152, 0.0722], np.float32
    )
    blocks = delta.reshape(10, 48, 13, 64).transpose(0, 2, 1, 3).reshape(10, 13, -1)
    lower, upper = np.quantile(blocks, [0.1, 0.9], axis=2, keepdims=True)
    mean = np.clip(blocks, lower, upper).mean(2).astype("float32")
    offset = np.asarray(Image.fromarray(mean).resize((832, 480), Image.Resampling.BILINEAR))
    tail = current[1:].copy()
    for j in range(min(8, len(tail))):
        tail[j] = np.rint(np.clip(tail[j] + offset[:, :, None] * ((8 - j) / 9), 0, 255))
    return np.concatenate([previous, tail])


def comparison(source, paths, dest):
    """Source repeated at left so both rows share a synchronized reference."""
    from PIL import ImageDraw
    from stitch import encode

    videos = [read_frames(p, 81, (832, 480)) for p in paths.values()]
    labels = ["Source", *paths.keys()]

    def panels():
        for i in range(81):
            with Image.open(source / f"{i:02}.png") as image:
                images = [image.convert("RGB"), *[Image.fromarray(v[i]) for v in videos]]
            panel = Image.new("RGB", (1872, 784), "white")
            draw = ImageDraw.Draw(panel)
            for pos, idx in enumerate([0, 1, 2, 0, 3, 4]):
                x = (pos % 3) * 624
                y = (pos // 3) * 392
                panel.paste(images[idx].resize((624, 360), Image.Resampling.LANCZOS), (x, y + 32))
                draw.text((x + 10, y + 9), f"{labels[idx]}   F{i:02}", fill="black")
            yield np.asarray(panel)

    encode(dest, panels(), 81)
