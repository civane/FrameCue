"""Run one paired five-anchor strategy per GPU and stitch each completed comparison."""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image
from prepare import METHODS, STYLE, five, load, save, sha

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def key(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:24]


def jobs(case, seed):
    source = case / "source"
    m = load(case / "selection.json")
    if m["source"] != sha(source / "manifest.json") or set(m["methods"]) != set(METHODS):
        raise ValueError(f"Invalid source or method set: {case}")
    source_frames = load(source / "manifest.json")["frames"]
    if len(source_frames) != 81:
        raise ValueError(f"Expected 81 original frames: {source}")
    for i, h in enumerate(source_frames):
        if sha(source / f"{i:02}.png") != h:
            raise ValueError(f"Modified source {case} F{i}")
    prompts = load(case / "motion.json")
    plans = {name: five(m["methods"][name]) for name in METHODS}
    expected = {
        "Uniform-5": [0, 20, 40, 60, 80],
        "MLLM-Direct-5": load(case / "mllm.json"),
        "Manual-5": load(case / "manual.json"),
        "DP-5": load(case / "dp.json")["frames"],
    }
    if plans != expected:
        raise ValueError(f"Selections changed; rerun prepare.py plan for {case.name}")
    hashes = {}
    for i in set().union(*plans.values()):
        path = case / "anchors" / f"{i:02}.png"
        with Image.open(path) as im:
            im.load()
            if im.size != (832, 480):
                raise ValueError(f"Expected 832x480: {path}")
        hashes[i] = sha(path)
    batch = {}
    for method, points in plans.items():
        parts = []
        for a, b in zip(points, points[1:]):
            text = prompts[f"{a}-{b}"].strip()
            if not text:
                raise ValueError(f"Missing segment action: {case} F{a}–F{b}")
            parts.append(
                dict(start=a, end=b, prompt=text + " " + STYLE, first=hashes[a], last=hashes[b])
            )
        batch[method] = dict(
            method=method,
            case=case.name,
            source=m["source"],
            seed=seed,
            steps=40,
            cfg=5,
            size=[832, 480],
            fps=16,
            adapter=None,
            segments=parts,
        )
    return batch


def render(case, spec, checkpoint, cache_tag, model):
    from media import read_frames, join
    from stitch import encode
    from endpoint import EndpointVideo
    from wan.utils.utils import cache_video
    import torch

    spec = dict(spec, runtime=cache_tag)
    target = case / "runs" / str(spec["seed"]) / spec["method"] / key(spec)
    assembled = None
    for seg in spec["segments"]:
        a, b = seg["start"], seg["end"]
        cfg = dict(seed=spec["seed"], runtime=cache_tag, segment=seg)
        cache = case / "segment-cache" / key(cfg)
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / "video.mp4"
        with (cache / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                if model is None:
                    model = EndpointVideo(checkpoint, 0, preload_experts=False)
                with tempfile.TemporaryDirectory(dir=cache) as temp:
                    work = Path(temp)
                    for i, slot, h in [(a, 0, seg["first"]), (b, b - a, seg["last"])]:
                        ref = case / "anchors" / f"{i:02}.png"
                        if sha(ref) != h:
                            raise ValueError(f"Anchor changed during run: {ref}")
                        (work / f"ref_f{slot:02}.png").symlink_to(ref)
                    model.reference_dir = work
                    model.reference_frames = (0, b - a)
                    model.endpoint_source = "ref"
                    video = model.generate(
                        seg["prompt"],
                        None,
                        (832, 480),
                        b - a + 1,
                        spec["seed"],
                        first_frame_only=True,
                    )
                    if video.shape != (3, b - a + 1, 480, 832) or not torch.isfinite(video).all():
                        raise ValueError(f"Invalid generated video: {seg}")
                    tmp = work / "video.mp4"
                    if not cache_video(video[None], save_file=str(tmp), fps=16):
                        raise RuntimeError(f"Cannot encode {tmp}")
                    del video
                    read_frames(tmp, b - a + 1, (832, 480))
                    save(cache / "record.json", dict(spec=cfg, sha256=sha(tmp)))
                    tmp.replace(path)
            record = load(cache / "record.json")
            if record["spec"] != cfg or record["sha256"] != sha(path):
                raise ValueError(f"Cache mismatch: {path}")
            part = read_frames(path, b - a + 1, (832, 480))
        assembled = part if assembled is None else join(assembled, part)
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as temp:
        path = Path(temp) / "video.mp4"
        encode(path, assembled, 81)
        save(target / "run.json", dict(spec=spec, sha256=sha(path)))
        path.replace(target / "video.mp4")
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["preflight", "check", "run", "worker"])
    p.add_argument("--root", type=Path, default=Path("outputs/pilot5"))
    p.add_argument("--cases", nargs="+", default=["camel", "breakdance"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=Path, default=REPO / "weights/Wan2.2-I2V-A14B")
    p.add_argument("--method", choices=METHODS)
    args = p.parse_args()
    root = args.root.resolve()
    ckpt = args.checkpoint.resolve()
    if args.action in ("preflight", "run"):
        from download_weights import validate_checkpoint
        from endpoint import EndpointVideo
        import torch

        validate_checkpoint(ckpt)
        if torch.cuda.device_count() < 4:
            raise ValueError("Expose four assigned GPUs using CUDA_VISIBLE_DEVICES")
        for i in range(4):
            free, total = torch.cuda.mem_get_info(i)
            print(
                f"cuda:{i} {torch.cuda.get_device_name(i)}: {free/2**30:.1f}/{total/2**30:.1f} GiB free"
            )
        subprocess.run(["ffprobe", "-version"], stdout=subprocess.DEVNULL, check=True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=s=16x16",
                "-frames:v",
                "1",
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-f",
                "null",
                "-",
            ],
            check=True,
        )
        if args.action == "preflight":
            return
    cases = [root / c for c in args.cases]
    batches = [jobs(c, args.seed) for c in cases]
    print(
        f'{len(cases)*4} videos; {sum(len({key(s) for plan in batch.values() for s in plan["segments"]}) for batch in batches)} distinct segments',
        flush=True,
    )
    if args.action == "check":
        return
    if args.action == "worker" and not args.method:
        raise ValueError("worker needs --method")
    runtime = dict(
        checkpoint=str(ckpt),
        code=key(
            [
                (path.name, sha(path))
                for path in [
                    Path(__file__),
                    REPO / "endpoint.py",
                    REPO / "wan/echostyle.py",
                    REPO / "wan/wan22_edit.py",
                    REPO / "wan/modules/wan22/attention.py",
                    REPO / "wan/modules/wan22/model.py",
                    REPO / "stitch.py",
                    Path(__file__).with_name("media.py"),
                ]
            ]
        ),
    )
    if args.action == "worker":
        model = None
        for case, batch in zip(cases, batches):
            model = render(case, batch[args.method], ckpt, runtime, model)
        return
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = devices.split(",")[:4] if devices else ["0", "1", "2", "3"]
    if len(devices) != 4 or len(set(devices)) != 4:
        raise ValueError("Expected four distinct visible devices")

    def worker(pair):
        gpu, method = pair
        log = root / f"{method}.log"
        with log.open("a") as stream:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    __file__,
                    "worker",
                    "--method",
                    method,
                    "--root",
                    str(root),
                    "--cases",
                    *args.cases,
                    "--seed",
                    str(args.seed),
                    "--checkpoint",
                    str(ckpt),
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )

    from media import comparison

    with (root / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, zip(devices, METHODS)))
        for case, batch in zip(cases, batches):
            paths = {}
            for method, spec in batch.items():
                folder = case / "runs" / str(args.seed) / method / key(dict(spec, runtime=runtime))
                video = folder / "video.mp4"
                if load(folder / "run.json")["sha256"] != sha(video):
                    raise ValueError(f"Invalid result {video}")
                paths[method] = video
            dst = case / "runs" / str(args.seed) / "comparison.mp4"
            with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
                tmp = Path(temp) / "comparison.mp4"
                comparison(case / "source", paths, tmp)
                tmp.replace(dst)
            print(dst, flush=True)


if __name__ == "__main__":
    main()
