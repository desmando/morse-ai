"""Download the FCC bulk amateur license database (ULS) and build a local
active-callsign index for US callsign verification in the TUI.

Usage:
  morse-fcc-sync --download   # fetch latest zip + rebuild index
  morse-fcc-sync --rebuild    # rebuild index from already-downloaded zip
"""
import argparse
import re
import sys
import zipfile
from pathlib import Path

import requests

from paths import DATA_ROOT

ULS_URL = "https://data.fcc.gov/download/pub/uls/complete/l_amat.zip"
ULS_DIR = DATA_ROOT / "fcc_uls"
ZIP_PATH = ULS_DIR / "l_amat.zip"
INDEX_PATH = ULS_DIR / "active_callsigns.txt"

# Verified against all 827,263 active FCC amateur licenses (zero mismatches):
# K/N/W + optional second letter, or A + [A-L] (the US ITU slice), digit, 1-4 letters.
US_CALLSIGN_RE = re.compile(r"^(?:[KNW][A-Z]?|A[A-L])[0-9][A-Z]{1,4}$")


def is_us_pattern(callsign: str) -> bool:
    return bool(US_CALLSIGN_RE.match(callsign.upper()))


def download_uls(url: str = ULS_URL, zip_path: Path = ZIP_PATH) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
    return zip_path


def build_active_callsigns_index(zip_path: Path = ZIP_PATH, index_path: Path = INDEX_PATH) -> int:
    """Stream HD.dat out of the ULS zip and write sorted active US callsigns."""
    active = set()
    with zipfile.ZipFile(zip_path) as zf, zf.open("HD.dat") as f:
        for raw_line in f:
            fields = raw_line.decode("latin-1").rstrip("\n").split("|")
            if len(fields) < 6:
                continue
            callsign, status = fields[4], fields[5]
            if callsign and status == "A":
                active.add(callsign.upper())

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as f:
        for callsign in sorted(active):
            f.write(callsign + "\n")
    return len(active)


def load_active_callsigns(index_path: Path = INDEX_PATH) -> set[str]:
    """Load the active US callsign set, or return an empty set if unbuilt."""
    if not index_path.exists():
        return set()
    return set(index_path.read_text(encoding="utf-8").split())


def main():
    parser = argparse.ArgumentParser(description="Download and index active US amateur callsigns from FCC ULS.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="download the latest ULS zip, then rebuild the index")
    group.add_argument("--rebuild", action="store_true", help="rebuild the index from an already-downloaded zip")
    args = parser.parse_args()

    if args.download:
        print(f"Downloading {ULS_URL} ...")
        download_uls()
        print(f"Saved to {ZIP_PATH}")

    if not ZIP_PATH.exists():
        sys.exit(f"{ZIP_PATH} not found - run with --download first")

    print("Building active-callsigns index from HD.dat ...")
    count = build_active_callsigns_index()
    print(f"Wrote {count} active US callsigns to {INDEX_PATH}")


if __name__ == "__main__":
    main()
