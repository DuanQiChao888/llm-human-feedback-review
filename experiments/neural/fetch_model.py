"""Download and verify only the files needed for the frozen public reward model."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download
from run_gpu import MANIFEST, verify_model


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--model-dir",type=Path,required=True)
    parsed=args.parse_args()
    snapshot_download(repo_id=MANIFEST["repo"],revision=MANIFEST["revision"],
                      allow_patterns=list(MANIFEST["sha256"]),local_dir=parsed.model_dir)
    verify_model(parsed.model_dir)
    print(f"Verified {len(MANIFEST['sha256'])} model files.")


if __name__=="__main__":
    main()
