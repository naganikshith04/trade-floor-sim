"""Download CaSiNo (CC BY 4.0) from one commit and record its SHA-256.

Usage: python scripts/fetch_casino.py --commit <40-character commit id>
Pick the commit yourself from https://github.com/kushalchawla/CaSiNo and commit the lock file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/kushalchawla/CaSiNo"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--path", default="data/casino.json", help="path inside the repository")
    parser.add_argument("--out", default="data/casino.json")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        parser.error("--commit must be a full 40-character commit id")
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", args.path) or ".." in args.path:
        parser.error("--path contains unexpected characters")
    with urllib.request.urlopen(f"{BASE}/{args.commit}/{args.path}", timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    out = Path(args.out)
    lock = out.with_suffix(".lock.json")
    if lock.is_file():
        old = json.loads(lock.read_text(encoding="utf-8"))
        if old["commit"] == args.commit and old["sha256"] != digest:
            print("Download does not match the recorded SHA-256.", file=sys.stderr)
            return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    lock.write_text(
        json.dumps({"commit": args.commit, "path": args.path, "sha256": digest}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"saved {out} sha256={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
