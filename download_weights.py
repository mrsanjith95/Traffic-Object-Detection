"""
download_weights.py
===================
Utility script to verify local YOLOv8 model checkpoints, guide file placement,
or optionally download a checkpoint from a user-supplied URL.
"""

import sys
import os
import argparse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
V1_DIR = PROJECT_ROOT / "models" / "traffic_yolov8n" / "weights"
V2_DIR = PROJECT_ROOT / "models" / "traffic_yolov8n_v2" / "weights"

V1_FILE = V1_DIR / "best.pt"
V2_FILE = V2_DIR / "best.pt"


def reporthook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100.0, downloaded * 100.0 / total_size)
        sys.stdout.write(f"\rDownloading: {percent:.1f}% ({downloaded / (1024*1024):.2f} MB / {total_size / (1024*1024):.2f} MB)")
        sys.stdout.flush()
    else:
        sys.stdout.write(f"\rDownloading: {downloaded / (1024*1024):.2f} MB")
        sys.stdout.flush()


def download_from_url(url: str, dest_path: Path):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching model checkpoint from: {url}")
    print(f"Destination: {dest_path}")
    try:
        urllib.request.urlretrieve(url, str(dest_path), reporthook=reporthook)
        print("\nDownload completed successfully!")
    except Exception as e:
        print(f"\nDownload failed: {e}")
        if dest_path.exists():
            dest_path.unlink()
        sys.exit(1)


def verify_checkpoints():
    print("==================================================")
    print("  TRAFFIC CLASSIFIER - MODEL CHECKPOINT VERIFIER")
    print("==================================================")

    v1_exists = V1_FILE.exists()
    v2_exists = V2_FILE.exists()

    if v2_exists:
        size_mb = V2_FILE.stat().st_size / (1024 * 1024)
        print(f"[FOUND] V2 Best Model:\n  {V2_FILE} ({size_mb:.2f} MB)")
    else:
        print(f"[MISSING] V2 Model Weights:\n  Expected path: {V2_FILE}")

    if v1_exists:
        size_mb = V1_FILE.stat().st_size / (1024 * 1024)
        print(f"[FOUND] V1 Best Model:\n  {V1_FILE} ({size_mb:.2f} MB)")
    else:
        print(f"[MISSING] V1 Model Weights:\n  Expected path: {V1_FILE}")

    print("--------------------------------------------------")
    if not v1_exists and not v2_exists:
        print("Note: Binary model weights (*.pt) are excluded from git tracking.")
        print("To run inference with custom trained weights:")
        print("1. Download 'best.pt' from your project's GitHub Releases page or cloud storage.")
        print(f"2. Place the file at: {V2_FILE}")
        print("3. Alternatively, run: python download_weights.py --url <DIRECT_DOWNLOAD_URL>")
        print("4. If no custom weights are found, the dashboard falls back to base 'yolov8n.pt'.")
    else:
        print("Status: Local checkpoint(s) present and ready for inference.")
    print("==================================================\n")


def main():
    parser = argparse.ArgumentParser(description="Verify or download model checkpoints.")
    parser.add_argument("--url", type=str, default=None, help="Direct download URL for model checkpoint")
    parser.add_argument("--dest", type=str, default=None, help="Target file path (defaults to models/traffic_yolov8n_v2/weights/best.pt)")
    args = parser.parse_args()

    if args.url:
        target = Path(args.dest) if args.dest else V2_FILE
        download_from_url(args.url, target)
        verify_checkpoints()
    else:
        verify_checkpoints()


if __name__ == "__main__":
    main()
