"""Fetch and check the native Wan2.2-I2V-A14B checkpoint shared with EchoStyle."""
import argparse
import hashlib
import json
from pathlib import Path

REPO = "Wan-AI/Wan2.2-I2V-A14B"
REVISION = "206a9ee1b7bfaaf8f7e4d81335650533490646a3"
DEFAULT = Path(__file__).resolve().parent / "weights/Wan2.2-I2V-A14B"
ECHO_REPO = "youchun/echostyle"
ECHO_REVISION = "5097b83e25793cf56035b0083df608562f0a4455"
ECHO_DEFAULT = DEFAULT.parent / "EchoStyle"
ECHO_FILES = {"high_noise_model": "echostyle_high.pth", "low_noise_model": "echostyle_low.pth"}
ECHO_SHA256 = {
    "echostyle_high.pth": "3efc143839cce3ebab82bdc241c5f56828bcd705b2d27714c1669fdff58dc6a4",
    "echostyle_low.pth": "2c7d9b7908cad70f33273c7e9b91245d329199e0fad07aed7bdd08e479610401",
}
EXPERTS = ("high_noise_model", "low_noise_model")
INDEX = "diffusion_pytorch_model.safetensors.index.json"
COMMON = ("Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth")
PATTERNS = [*COMMON, "google/umt5-xxl/*"] + [
    f"{expert}/{name}" for expert in EXPERTS
    for name in ("config.json", INDEX, "diffusion_pytorch_model-*.safetensors")
]


def validate_checkpoint(root):
    files = [root / name for name in COMMON]
    files += [root / "google/umt5-xxl" / name for name in
              ("tokenizer_config.json", "spiece.model")]
    for expert in EXPERTS:
        directory = root / expert
        config = json.loads((directory / "config.json").read_text())
        if (config.get("model_type"), config.get("in_dim"), config.get("dim"),
            config.get("num_layers")) != ("i2v", 36, 5120, 40):
            raise ValueError(f"Unexpected Wan2.2 I2V A14B configuration: {directory}")
        shards = set(json.loads((directory / INDEX).read_text())["weight_map"].values())
        if not shards:
            raise ValueError(f"Empty model index: {directory}")
        files.extend(directory / name for name in shards)
    for path in files:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty checkpoint file: {path}")


def valid_adapter(path):
    if not path.is_file() or path.stat().st_size != 1246610330:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == ECHO_SHA256[path.name]


def download_adapters(directory):
    from huggingface_hub import hf_hub_download
    for filename in ECHO_FILES.values():
        path = directory / filename
        if valid_adapter(path):
            print(f"Already verified: {path}", flush=True)
            continue
        hf_hub_download(ECHO_REPO, filename=filename, revision=ECHO_REVISION,
                        local_dir=directory, force_download=path.exists())
        if not valid_adapter(path):
            raise ValueError(f"EchoStyle adapter failed verification: {path}")
        print(f"Verified: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--echostyle-only", action="store_true", help="Fetch only the two EchoStyle LoRA files.")
    mode.add_argument("--echostyle", action="store_true", help="Also fetch the official dual LoRA.")
    parser.add_argument("--lora-dir", type=Path, default=ECHO_DEFAULT)
    args = parser.parse_args()
    if args.echostyle_only:
        download_adapters(args.lora_dir)
        return
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REVISION, local_dir=args.dest, allow_patterns=PATTERNS)
    validate_checkpoint(args.dest)
    if args.echostyle:
        download_adapters(args.lora_dir)
    print(f"{REPO}@{REVISION}: both experts, text encoder, tokenizer and VAE in {args.dest}")


if __name__ == "__main__":
    main()
