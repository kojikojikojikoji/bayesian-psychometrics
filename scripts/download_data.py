"""Download the IPIP Big-Five data used by notebooks 03 and 05.

Usage:
    python scripts/download_data.py

The zip from the Open-Source Psychometrics Project lands in
``$DATA_DIR/raw/BIG5/`` (default ``./data/raw/BIG5/``; override ``DATA_DIR``
in a ``.env`` file) and is extracted to ``data.csv`` plus the codebook.
Existing files are kept, so the script is idempotent. The data page states
no explicit license; the data is therefore never committed to this
repository (see README, Data and licenses).
"""

from __future__ import annotations

import io
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent

BIG5_URLS = [
    "http://openpsychometrics.org/_rawdata/BIG5.zip",
    "https://openpsychometrics.org/_rawdata/BIG5.zip",
]


def data_dir() -> Path:
    """Resolve DATA_DIR from .env, defaulting to ./data at the repo root."""
    load_dotenv(REPO_ROOT / ".env")
    configured = os.environ.get("DATA_DIR", "./data")
    path = Path(configured)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def fetch(url: str, retries: int = 3, timeout: int = 120) -> bytes:
    """Download a URL with retries and exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "psychmet-download-script"}
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            last_error = err
            wait = 2**attempt
            print(f"  attempt {attempt + 1}/{retries} failed ({err}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(
        f"could not download {url} after {retries} attempts: {last_error}."
        " Check your network connection and whether the URL is still alive."
    )


def download_big5(raw_dir: Path) -> Path:
    """Download and extract BIG5.zip; returns the path to data.csv."""
    target_dir = raw_dir / "BIG5"
    target = target_dir / "data.csv"
    if target.exists():
        print(f"BIG5: {target} already exists, skipping")
        return target
    errors = []
    payload = None
    for url in BIG5_URLS:
        print(f"BIG5: trying {url}")
        try:
            payload = fetch(url)
            break
        except RuntimeError as err:
            errors.append(str(err))
    if payload is None:
        raise RuntimeError("all candidate URLs failed:\n" + "\n".join(errors))
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for member in archive.namelist():
            name = Path(member).name
            if not name or member.endswith("/"):
                continue
            (target_dir / name).write_bytes(archive.read(member))
            print(f"  extracted {name}")
    if not target.exists():
        raise RuntimeError(f"BIG5.zip did not contain data.csv (see {target_dir})")
    size_mb = target.stat().st_size / 1e6
    print(f"  saved {target.name}: {size_mb:.1f} MB")
    return target


def main() -> int:
    """Entry point; also called directly from the notebooks."""
    raw_dir = data_dir() / "raw"
    try:
        download_big5(raw_dir)
    except RuntimeError as err:
        print(f"download failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
