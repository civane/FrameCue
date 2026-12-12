"""Prepare an 81-frame DAVIS source, then freeze independent selections and interval prompts."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

METHODS = ("Uniform-5", "MLLM-Direct-5", "Manual-5", "DP-5")
STYLE = (
    "Render the entire scene in manga-inspired anime style with ink outlines and flat cel shading."
)


def save(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(f.name, path)


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def five(points):
    if (
        not isinstance(points, list)
        or len(points) != 5
        or any(type(i) != int for i in points)
        or sorted(set(points)) != points
        or points[0] != 0
        or points[-1] != 80
        or any(i % 4 for i in points)
    ):
        raise ValueError(
            f"Need five increasing frame IDs on the 4-frame grid including 0 and 80: {points}"
        )
    return points


def prepare(case, davis, start):
    paths = [davis / "JPEGImages/480p" / case.name / f"{start+i:05}.jpg" for i in range(81)]
    raw = [sha(path) for path in paths]
    source = case / "source"
    if source.exists():
        info = load(source / "manifest.json")
        if raw != info["raw"] or any(
            sha(source / f"{i:02}.png") != h for i, h in enumerate(info["frames"])
        ):
            raise ValueError(f"Source changed: {source}")
        return
    case.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=case) as tmp:
        stage = Path(tmp) / "source"
        stage.mkdir()
        grid = Image.new("RGB", (5 * 300, 5 * 194), "white")
        for i, path in enumerate(paths):
            with Image.open(path) as img:
                frame = ImageOps.fit(
                    img.convert("RGB"), (832, 480), method=Image.Resampling.LANCZOS
                )
            frame.save(stage / f"{i:02}.png")
            if i % 4 == 0:
                col, row = (i // 4) % 5, (i // 4) // 5
                grid.paste(frame.resize((300, 173)), (col * 300, row * 194 + 21))
                ImageDraw.Draw(grid).text((col * 300 + 4, row * 194 + 3), f"F{i:02}", fill="black")
        grid.save(stage / "candidates.jpg", quality=94)
        save(
            stage / "manifest.json",
            dict(start=start, raw=raw, frames=[sha(stage / f"{i:02}.png") for i in range(81)]),
        )
        stage.rename(source)


def plan(case, dino):
    import torch
    from select_dp import features, choose

    src = case / "source"
    manifest = load(src / "manifest.json")
    manual = five(load(case / "manual.json"))
    direct = five(load(case / "mllm.json"))
    dp_path = case / "dp.json"
    source_hash = sha(src / "manifest.json")
    if any(sha(src / f"{i:02}.png") != h for i, h in enumerate(manifest["frames"])):
        raise ValueError("Source frame checksum mismatch")
    if dp_path.exists():
        cache = load(dp_path)
        if (cache["source"], cache["dino"]) != (source_hash, dino):
            raise ValueError("DP cache belongs to another source or DINO model")
        dp = five(cache["frames"])
    else:
        imgs = []
        for i in range(81):
            with Image.open(src / f"{i:02}.png") as im:
                imgs.append(im.convert("RGB"))
        with torch.inference_mode():
            dp = choose(*features(imgs, dino))
        save(dp_path, dict(source=source_hash, dino=dino, frames=dp))
    plans = dict(zip(METHODS, [[0, 20, 40, 60, 80], direct, manual, dp]))
    save(case / "selection.json", dict(source=source_hash, methods=plans))
    (case / "anchors").mkdir(exist_ok=True)
    path = case / "motion.json"
    prompts = load(path) if path.exists() else {}
    for points in plans.values():
        for a, b in zip(points, points[1:]):
            prompts.setdefault(f"{a}-{b}", "")
    save(path, prompts)
    print(case.name, plans, "Required Anime frames:", sorted(set().union(*plans.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["source", "plan"])
    p.add_argument("--cases", nargs="+", default=["camel", "breakdance"])
    p.add_argument("--root", type=Path, default=Path("outputs/pilot5"))
    p.add_argument("--davis", type=Path, default=Path("data/DAVIS"))
    p.add_argument("--dino", default="facebook/dinov2-base")
    p.add_argument("--start", type=int, default=0)
    p.add_argument(
        "--download", action="store_true", help="Fetch required frames from the official DAVIS ZIP"
    )
    p.add_argument(
        "--archive",
        type=Path,
        help="Use a local DAVIS-2017-trainval-480p.zip instead of downloading",
    )
    args = p.parse_args()
    if args.download or args.archive:
        if args.action != "source":
            p.error("--download and --archive are for source preparation")
        from davis import fetch

        fetch(args.davis, args.cases, args.start, args.archive)
    for name in args.cases:
        if args.action == "source":
            prepare(args.root / name, args.davis, args.start)
        else:
            plan(args.root / name, args.dino)
