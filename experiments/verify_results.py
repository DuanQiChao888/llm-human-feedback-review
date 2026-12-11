"""Verify a fresh analytical run against the hashes measured on the Linux container."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--receipt", type=Path, default=ROOT / "results" / "reproduction.json")
    args = parser.parse_args()
    expected = json.loads(args.receipt.read_text(encoding="utf-8"))["result_sha256"]
    for name, target in expected.items():
        path = args.results / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != target:
            raise SystemExit(f"SHA-256 verification failed: {name}")
    print(f"Verified {len(expected)} analytical files against the independent Linux run.")


if __name__ == "__main__":
    main()
