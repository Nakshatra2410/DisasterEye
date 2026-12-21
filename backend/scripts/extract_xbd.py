"""Safe SHA1 verification and archive extraction script for the xBD dataset."""

from __future__ import annotations

import argparse
import hashlib
import os
import tarfile
from pathlib import Path

EXPECTED_SHA1: dict[str, str] = {
    "train_images_labels_targets.tar": "b37a4ef4ee9c909e2b19d046e49d42ee3965714b",
    "test_images_labels_targets.tar": "86ed3dba2f8d16ceceb75d451005054fefa9616f",
    "hold_images_labels_targets.tar": "fe7f162f0895bfaff134cab3abc23872f38d17da",
}


def compute_sha1(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA1 digest of a file using buffered streaming reads."""
    sha1 = hashlib.sha1()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            sha1.update(chunk)
    return sha1.hexdigest()


def safe_extract_tar(archive_path: Path, dest_dir: Path) -> int:
    """Extract a .tar or .tgz archive into dest_dir while preventing path traversal."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    mode = "r:*"
    extracted_count = 0

    with tarfile.open(archive_path, mode) as tar:
        members = tar.getmembers()
        for member in members:
            target_path = (dest_dir / member.name).resolve()
            if not str(target_path).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe archive path detected: {member.name}")
        # Extract all verified members; Python 3.12+ supports filter="data"
        tar.extractall(path=dest_dir, filter="data")
        extracted_count = sum(1 for m in members if m.isfile())

    return extracted_count


def resolve_default_dirs() -> tuple[Path, Path]:
    """Read RAW_DATA_DIR and EXTRACTED_DATA_DIR from env or defaults."""
    raw_dir = Path(os.getenv("RAW_DATA_DIR", r"D:\DisasterEye_Data\raw"))
    extracted_dir = Path(os.getenv("EXTRACTED_DATA_DIR", r"D:\DisasterEye_Data\extracted"))
    return raw_dir, extracted_dir


def main() -> None:
    default_raw, default_extracted = resolve_default_dirs()
    parser = argparse.ArgumentParser(description="Verify and extract xBD dataset archives.")
    parser.add_argument("--raw-dir", type=Path, default=default_raw, help="Directory with downloaded .tar/.tgz files")
    parser.add_argument("--out-dir", type=Path, default=default_extracted, help="Target directory for extracted data")
    parser.add_argument("--skip-hash", action="store_true", help="Skip SHA1 checksum verification")
    parser.add_argument("--force", action="store_true", help="Re-extract even if target folder already has files")
    args = parser.parse_args()

    if not args.raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {args.raw_dir}")

    archives = sorted(p for p in args.raw_dir.iterdir() if p.is_file() and p.name.endswith((".tar", ".tgz", ".tar.gz")))
    if not archives:
        raise FileNotFoundError(f"No .tar or .tgz archives found in {args.raw_dir}")

    print(f"Raw dir      : {args.raw_dir}")
    print(f"Extracted dir: {args.out_dir}")
    print("-" * 60)

    for archive in archives:
        print(f"\n[Archive] {archive.name} ({archive.stat().st_size / (1024**3):.2f} GiB)")
        if not args.skip_hash and archive.name in EXPECTED_SHA1:
            print("  Computing SHA1 checksum...")
            actual_sha1 = compute_sha1(archive)
            expected_sha1 = EXPECTED_SHA1[archive.name]
            if actual_sha1.lower() != expected_sha1.lower():
                raise ValueError(
                    f"SHA1 mismatch for {archive.name}! Expected {expected_sha1}, got {actual_sha1}"
                )
            print(f"  SHA1 OK: {actual_sha1}")
        elif not args.skip_hash:
            actual_sha1 = compute_sha1(archive)
            print(f"  SHA1 (no reference table entry): {actual_sha1}")

        # Geotransforms extracts into geotransforms/ subfolder to keep root tidy
        if "geotransform" in archive.name.lower():
            target_subdir = args.out_dir / "geotransforms"
        else:
            target_subdir = args.out_dir

        marker_name = f".extracted_{archive.name}.ok"
        marker_path = args.out_dir / marker_name
        if marker_path.exists() and not args.force:
            print(f"  Already extracted (marker found: {marker_path.name}). Use --force to re-extract.")
            continue

        print(f"  Extracting to {target_subdir} ...")
        count = safe_extract_tar(archive, target_subdir)
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(f"extracted_files={count}\n", encoding="utf-8")
        print(f"  Extracted {count} files.")

    print("\nExtraction complete. Top-level folders in extracted directory:")
    for item in sorted(args.out_dir.iterdir()):
        if item.is_dir():
            print(f"  - {item.name}/")


if __name__ == "__main__":
    main()
