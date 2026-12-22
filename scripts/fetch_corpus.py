#!/usr/bin/env python3
"""Download the python/peps tarball and extract the PEP sources into data/peps."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragevallab import config  # noqa: E402
from ragevallab.corpus import fetch_corpus  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if data/peps exists")
    args = parser.parse_args()
    fetch_corpus(config.DATA_DIR, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
