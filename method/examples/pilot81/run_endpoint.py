"""Run the two fixed Anime prototype plans with the existing NoLoRA environment."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_plan(folder):
    plan = json.loads((folder / "plan.json").read_text())
    spec = plan["spec"]
    cursor = 0
    assert (spec["seed"], spec["frames"], spec["fps"], spec["adapter"]) == (42, 81, 16, None)
    for row in plan["segments"]:
        a, b = row["start"], row["end"]
        assert min(a, b) == cursor and a != b and a % 4 == b % 4 == 0
        cursor = max(a, b)
        for i in (a, b):
            p = folder / f"ref{i:02}.png"
            assert digest(p) == plan["anchors"][str(i)]
            with Image.open(p) as im:
                assert list(im.size) == spec["size"]
    assert cursor == spec["frames"] - 1
    return plan


def read_frames(path, length, size):
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path),
                                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(data, np.uint8).reshape(length, size[1], size[0], 3)


def join(previous, current):
    delta = (previous[-1].astype("float32") - current[0]) @ np.array([.2126,.7152,.0722], np.float32)
    blocks = delta.reshape(10, 48, 13, 64).transpose(0,2,1,3).reshape(10,13,-1)
    lower, upper = np.quantile(blocks, [.1,.9], axis=2, keepdims=True)
    mean = np.clip(blocks, lower, upper).mean(2).astype("float32")
    offset = np.asarray(Image.fromarray(mean).resize((832,480), Image.Resampling.BILINEAR))
    tail = current[1:].copy()
    for j in range(min(8,len(tail))):
        tail[j] = np.rint(np.clip(tail[j] + offset[:,:,None] * ((8-j)/9),0,255))
    return np.concatenate([previous,tail])


def run(folder, plan, model):
    import torch
    from wan.utils.utils import cache_video
    from stitch import encode
    s = plan["spec"]
    assert model.config.sample_steps == s["steps"] == 40
    key = digest(folder / "plan.json")[:16]
    output = folder / "renders" / key
    output.mkdir(parents=True, exist_ok=True)
    assembled = None
    for row in plan["segments"]:
        a,b = row["start"], row["end"]
        length = abs(a-b)
        part = output / f"F{a:02}-F{b:02}.mp4"
        if not part.exists():
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                work = Path(tmp)
                for i,slot in [(a,0),(b,length)]:
                    (work / f"ref_f{slot:02}.png").symlink_to(folder / f"ref{i:02}.png")
                model.reference_dir = work
                model.endpoint_source = "ref"
                model.reference_frames = (0,length)
                clip = model.generate(row["prompt"], None, tuple(s["size"]), length+1, s["seed"],
                                      first_frame_only=True, init_video=None, reuse_text=True)
                assert clip.shape == (3,length+1,480,832) and torch.isfinite(clip).all()
                new = work / "video.mp4"
                assert cache_video(clip[None],save_file=str(new),fps=s["fps"])
                del clip
                read_frames(new,length+1,s["size"])
                os.replace(new,part)
        frames = read_frames(part,length+1,s["size"])
        if a>b:
            frames = frames[::-1]
        assembled = frames if assembled is None else join(assembled,frames)
    if len(plan["segments"]) == 1 and a<b:
        # Preserve the exact encoded single-segment pixels.
        import shutil
        shutil.copyfile(part,output / "video.mp4")
    else:
        encode(output / "video.mp4",assembled,81)
    read_frames(output / "video.mp4",81,s["size"])
    print(output / "video.mp4",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/root/NoLoRA"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("cases",nargs="*",default=["cows","dance-twirl"])
    args = parser.parse_args()
    plans = [(ROOT / name,checked_plan(ROOT / name)) for name in args.cases]
    if args.check:
        print([(p.name,[(r["start"],r["end"]) for r in plan["segments"]]) for p,plan in plans])
    else:
        sys.path.insert(0,str(args.repo.resolve()))
        from endpoint import EndpointVideo
        model = EndpointVideo(Path(plans[0][1]["spec"]["model"]),0,preload_experts=False)
        for folder,plan in plans:
            run(folder,plan,model)
