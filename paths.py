"""Shared path configuration.

Bulk generated/downloaded data (audio clips, manifests, synthetic corpora, logs)
is kept outside the repo tree so large regenerable artifacts aren't synced with
source code. Override the location with the MORSE_AI_DATA environment variable.
"""
import os
import sys
from pathlib import Path


def default_data_root() -> Path:
    env = os.environ.get("MORSE_AI_DATA")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return Path(r"C:\morse-ai-data")
    return Path.home() / "morse-ai-data"


DATA_ROOT = default_data_root()
