"""Fetch selected original frames from the DAVIS 2017 semi-supervised TrainVal 480p ZIP."""

import io
import os
import re
import tempfile
import time
import zipfile
import zlib
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

OFFICIAL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"


def byte_range(url, span):
    for attempt in range(3):
        try:
            request = Request(
                url, headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"}
            )
            with urlopen(request, timeout=90) as response:
                bounds = re.fullmatch(
                    r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
                )
                if response.status != 206 or not bounds:
                    raise ValueError(
                        "Server does not support byte ranges. Download the ZIP and use --archive."
                    )
                start, end, size = map(int, bounds.groups())
                data = response.read()
                if len(data) != end - start + 1:
                    raise OSError("Truncated DAVIS byte range")
                return start, data, size
        except (URLError, TimeoutError, OSError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


class RemoteZipReader:
    """Seekable reader for zipfile; amortize adjacent JPEG reads in 2 MiB blocks."""

    def __init__(self, url):
        self.url = url
        self.first, self.block, self.size = byte_range(url, "-65536")
        self.pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise OSError("Negative ZIP offset")
        self.pos = base + offset
        return self.pos

    def read(self, size=-1):
        stop = self.size if size < 0 else min(self.size, self.pos + size)
        if self.pos >= stop:
            return b""
        if self.pos < self.first or stop > self.first + len(self.block):
            end = min(self.size, max(stop, self.pos + (2 << 20))) - 1
            start, data, total = byte_range(self.url, f"{self.pos}-{end}")
            if start != self.pos or total != self.size or len(data) != end - start + 1:
                raise OSError("Incorrect byte range returned for DAVIS ZIP")
            self.first, self.block = start, data
        result = self.block[self.pos - self.first : stop - self.first]
        self.pos = stop
        return result


def fetch(davis, cases, start=0, archive=None):
    """Install only the 81 frames per case required by prepare.py."""
    if start < 0 or any(not re.fullmatch(r"[\w-]+", name) for name in cases):
        raise ValueError("Expected a nonnegative start and DAVIS sequence names")
    with zipfile.ZipFile(archive or RemoteZipReader(OFFICIAL)) as zf:
        entries = []
        for name in cases:
            for i in range(start, start + 81):
                rel = Path("JPEGImages", "480p", name, f"{i:05}.jpg")
                try:
                    info = zf.getinfo("DAVIS/" + rel.as_posix())
                except KeyError as error:
                    raise ValueError(f"Missing {rel} in DAVIS TrainVal 480p") from error
                entries.append((info, davis / rel))
        reused = 0
        for info, path in sorted(entries, key=lambda pair: pair[0].header_offset):
            if path.exists():
                if (
                    path.stat().st_size == info.file_size
                    and zlib.crc32(path.read_bytes()) == info.CRC
                ):
                    reused += 1
                    continue
                raise ValueError(
                    f"Local file differs from the official ZIP: {path}. Move it aside and retry."
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            data = zf.read(info)  # zipfile verifies the member CRC before publication
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                try:
                    temp.write(data)
                    temp.close()
                    os.replace(temp.name, path)
                finally:
                    Path(temp.name).unlink(missing_ok=True)
        print(
            f"DAVIS: {len(entries)-reused} frames fetched, {reused} verified locally in {davis}",
            flush=True,
        )
