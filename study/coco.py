"""COCO captions with the Karpathy split.

The index (image ids, file names, captions) is a public parquet copy of Karpathy's split file; the images come
from the COCO server.  ``train`` is Karpathy's train plus restval (113,287 images), ``val`` and ``test`` are 5,000
images each.
"""
from __future__ import annotations

import hashlib
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from . import revision

REPO = "yerevann/coco-karpathy"
PARTS = {"train": ("train", "restval"), "val": ("validation",), "test": ("test",)}
_FILENAME = re.compile(r"^COCO_(train|val)2014_\d{12}\.jpg$")
_FOLDERS = {"train2014", "val2014"}
MAX_IMAGE_BYTES = 30 * 2 ** 20


@dataclass(frozen=True)
class Image:
    cocoid: int
    folder: str          # 'train2014' or 'val2014'
    filename: str
    captions: tuple[str, ...]

    @property
    def relpath(self) -> str:
        return os.path.join(self.folder, self.filename)

    @property
    def url(self) -> str:
        # The COCO bucket through the S3 endpoint, which has a valid certificate (the bucket's own host name does not).
        return f"https://s3.amazonaws.com/images.cocodataset.org/{self.folder}/{self.filename}"


def clean_caption(text: str) -> str:
    """One line, single spaces, no surrounding space."""
    return " ".join(text.split())


def load_split(name: str, limit: int | None = None) -> list[Image]:
    """Images of a split, sorted by COCO id.  ``limit`` keeps the first ``limit`` after sorting."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    if name not in PARTS:
        raise ValueError(f"unknown split {name!r}; expected one of {sorted(PARTS)}")
    rows: list[Image] = []
    for part in PARTS[name]:
        path = hf_hub_download(REPO, f"data/{part}-00000-of-00001.parquet", repo_type="dataset", revision=revision(REPO))
        table = pq.read_table(path, columns=["filepath", "filename", "sentences", "cocoid"]).to_pylist()
        for r in table:
            # The index is downloaded data: accept only the two known folders and the COCO file-name pattern,
            # so a row can never point outside the image directory.
            if r["filepath"] not in _FOLDERS or not _FILENAME.match(r["filename"]):
                raise ValueError(f"unexpected image path in the index: {r['filepath']!r} / {r['filename']!r}")
            captions = tuple(c for c in (clean_caption(s) for s in r["sentences"]) if c)
            if not captions:
                raise ValueError(f"image {r['cocoid']} has no caption")
            rows.append(Image(int(r["cocoid"]), r["filepath"], r["filename"], captions))
    rows.sort(key=lambda im: im.cocoid)
    if len({im.cocoid for im in rows}) != len(rows):
        raise ValueError(f"duplicate image ids in split {name}")
    return rows[:limit] if limit is not None else rows


def fetch_images(images: list[Image], root: str, workers: int = 16) -> int:
    """Download the images that are not yet under ``root``.  Returns how many were downloaded.

    For small runs only; for the whole dataset unpack the official archives under ``root`` instead.
    """
    def one(im: Image) -> int:
        dest = os.path.join(root, im.relpath)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            return 0
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with urllib.request.urlopen(im.url, timeout=60) as resp:  # noqa: S310 (fixed https host)
            data = resp.read(MAX_IMAGE_BYTES + 1)
            etag = (resp.headers.get("ETag") or "").strip('"')
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError(f"{im.filename}: larger than {MAX_IMAGE_BYTES} bytes")
        # For a single-part object the storage service's ETag is the MD5 of the content: a transfer check.
        if re.fullmatch(r"[0-9a-f]{32}", etag) and hashlib.md5(data, usedforsecurity=False).hexdigest() != etag:
            raise ValueError(f"{im.filename}: content does not match the server's checksum")
        tmp = dest + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)
        return 1

    with ThreadPoolExecutor(workers) as pool:
        return sum(pool.map(one, images))
