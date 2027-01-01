#!/usr/bin/env python3
"""Download and verify the 5 large (>100 MB) files from GitHub Release v1.0."""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

RELEASE_BASE_URL = "https://github.com/zhou-xuan2025/code-and-data/releases/download/v1.0"

LARGE_FILES = [
    (
        "Records/work/ref_onion.pt",
        "ref_onion.pt",
        "bb59be83c411c920e784319d92c15f7c8448459a6dbd9c8c6f6a3b283eecc02c",
    ),
    (
        "Records/work/ref_msdi.pt",
        "ref_msdi.pt",
        "6e2e4ae85bc5ef325a926d830eb280aa3806ce90bdc70b61208bfde9a933cf12",
    ),
    (
        "Records/round3/cache/content.pt",
        "content.pt",
        "2e70d295c2130325689744eb07206e4112b5998ebc09c34c388f01adf7c189d3",
    ),
    (
        "Records/round4/package/blocks.pt",
        "blocks.pt",
        "28321bfe5812fde0f3b60c90a29ad16fec2439317fa373c6e1decc34cc3133b8",
    ),
    (
        "Records/round3/package/onion/pair_inputs.pt",
        "pair_inputs.pt",
        "6c83932336d53986ba32c0c78d7fd48e94d9fa63bf420995b131cb143ffcdf4e",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)


def main() -> int:
    root = Path(__file__).resolve().parent
    for rel_path, asset_name, expected_sha in LARGE_FILES:
        dest = root / rel_path
        if dest.exists() and sha256_file(dest) == expected_sha:
            print(f"[OK] Already present and verified: {rel_path}")
            continue
        url = f"{RELEASE_BASE_URL}/{asset_name}"
        print(f"[Downloading] {url} -> {rel_path}")
        download_file(url, dest)
        actual_sha = sha256_file(dest)
        if actual_sha != expected_sha:
            print(f"[ERROR] SHA-256 mismatch for {rel_path}: got {actual_sha}, expected {expected_sha}")
            return 1
        print(f"[Verified] {rel_path}")
    print("All large files downloaded and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
