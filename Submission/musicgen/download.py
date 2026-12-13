"""Download and unpack the MAESTRO v3.0.0 MIDI-only archive.

Dataset: https://magenta.tensorflow.org/datasets/maestro
Licence: CC BY-NC-SA 4.0 (non-commercial, share-alike).
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

from . import config

ZIP_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"
CSV_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.csv"
EXPECTED_MIDI_FILES = 1276


def _download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")

    def hook(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            pct = min(100, 100 * blocks * block_size / total)
            sys.stdout.write(f"\r  {pct:5.1f}%")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    print()
    tmp.replace(dest)


def download(force: bool = False) -> None:
    zip_path = config.DATA_DIR / "maestro-v3.0.0-midi.zip"
    csv_path = config.META_CSV
    if force:
        zip_path.unlink(missing_ok=True)
        csv_path.unlink(missing_ok=True)

    _download(ZIP_URL, zip_path)
    _download(CSV_URL, csv_path)

    if not config.RAW_DIR.exists() or len(list(config.RAW_DIR.rglob("*.midi"))) < 10:
        print("extracting...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(config.DATA_DIR)
    n = len(list(config.RAW_DIR.rglob("*.midi")))
    print(f"MAESTRO MIDI files available: {n}")
    if n != EXPECTED_MIDI_FILES:
        print(f"warning: expected {EXPECTED_MIDI_FILES} files, found {n}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    download(force=args.force)


if __name__ == "__main__":
    main()
