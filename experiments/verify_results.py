"""Check released result files against their recorded SHA-256 digests."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(directory, receipt):
    record = json.loads(receipt.read_text(encoding="utf-8"))
    hashes = {}
    for field in ("sha256", "result_sha256", "gpu_artifact_sha256"):
        for name, digest in record.get(field, {}).items():
            if name in hashes and hashes[name] != digest:
                raise SystemExit(f"Conflicting SHA-256 values for {name} in {receipt}")
            hashes[name] = digest
    if not hashes:
        raise SystemExit(f"No result file digests in {receipt}")
    for name, digest in hashes.items():
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"SHA-256 verification failed: {path}")
    return len(hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--receipt", type=Path, help="receipt for the specified result directory")
    mode.add_argument("--all", action="store_true", help="scan all reproduction.json files under --results")
    args = parser.parse_args()
    if args.all:
        receipts = sorted(args.results.rglob("reproduction.json"))
        if not receipts:
            parser.error(f"No reproduction.json files under {args.results}")
        for receipt in receipts:
            count = verify(receipt.parent, receipt)
            print(f"{receipt.relative_to(args.results)}: {count} files verified")
    else:
        receipt = args.receipt or args.results / "reproduction.json"
        print(f"Verified {verify(args.results, receipt)} files against {receipt.name}.")


if __name__ == "__main__":
    main()
