"""Export the first 41 video frames as a numbered six-column contact sheet."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="Output PNG or JPEG")
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        parser.error("Use a .png or .jpg output")
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 19)
    except OSError:
        font = ImageFont.load_default()
    with tempfile.TemporaryDirectory() as temp:
        # Preserve one image per decoded frame, including variable-rate inputs.
        # Older FFmpeg builds expose only the global -vsync option.
        help_text = subprocess.check_output(["ffmpeg", "-hide_banner", "-h", "full"])
        sync = ["-fps_mode", "passthrough"] if b"\n-fps_mode" in help_text else ["-vsync", "0"]
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(args.video),
            "-map", "0:v:0", "-vf", "scale=400:-1", *sync,
            "-frames:v", "41", "-start_number", "0", str(Path(temp) / "%02d.png"),
        ], check=True)
        frames = sorted(Path(temp).glob("*.png"))
        if len(frames) != 41:
            parser.error(f"Expected 41 frames, decoded {len(frames)}")
        with Image.open(frames[0]) as first:
            width, height = first.size
        gap, label_height = 4, 30
        row_height = height + label_height + gap
        sheet = Image.new("RGB", (6 * (width + gap) - gap, 7 * row_height - gap), "white")
        draw = ImageDraw.Draw(sheet)
        for index, path in enumerate(frames):
            x, y = (index % 6) * (width + gap), (index // 6) * row_height
            with Image.open(path) as frame:
                sheet.paste(frame, (x, y + label_height))
            draw.text((x + 4, y + 3), f"F{index:02d}", font=font, fill="black")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(args.output, quality=95)


if __name__ == "__main__":
    main()
