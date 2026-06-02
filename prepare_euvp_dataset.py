import argparse
import os
import shutil
from pathlib import Path


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def image_files(path):
    return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def reset_dir(path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def link_pair(src_input, src_gt, dst_input, dst_gt, prefix):
    count = 0
    gt_by_name = {p.name: p for p in image_files(src_gt)}
    for input_path in image_files(src_input):
        gt_path = gt_by_name.get(input_path.name)
        if gt_path is None:
            continue

        name = f"{prefix}_{input_path.name}"
        os.symlink(input_path.resolve(), dst_input / name)
        os.symlink(gt_path.resolve(), dst_gt / name)
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--euvp_root",
        default="../EUVP_Dataset-main/EUVP Dataset",
        help="Path to the EUVP Dataset directory.",
    )
    parser.add_argument(
        "--out_dir",
        default="data/euvp",
        help="Output directory with CA-Net-compatible input/GT/test_input/test_GT folders.",
    )
    args = parser.parse_args()

    euvp_root = Path(args.euvp_root).resolve()
    if (euvp_root / "EUVP Dataset").is_dir():
        euvp_root = euvp_root / "EUVP Dataset"
    out_dir = Path(args.out_dir).resolve()

    train_input = out_dir / "input"
    train_gt = out_dir / "GT"
    test_input = out_dir / "test_input"
    test_gt = out_dir / "test_GT"
    for path in (train_input, train_gt, test_input, test_gt):
        reset_dir(path)

    paired_root = euvp_root / "EUVP_Paired"
    train_sets = [
        ("dark", paired_root / "underwater_dark" / "trainA", paired_root / "underwater_dark" / "trainB"),
        ("imagenet", paired_root / "underwater_imagenet" / "trainA", paired_root / "underwater_imagenet" / "trainB"),
        (
            "scenes",
            paired_root / "underwater_scenes(true)" / "trainA",
            paired_root / "underwater_scenes(true)" / "trainB",
        ),
    ]

    train_count = 0
    for prefix, src_input, src_gt in train_sets:
        train_count += link_pair(src_input, src_gt, train_input, train_gt, prefix)

    test_count = link_pair(
        euvp_root / "test_samples" / "Inp",
        euvp_root / "test_samples" / "GTr",
        test_input,
        test_gt,
        "test",
    )

    print(f"Prepared EUVP training pairs: {train_count}")
    print(f"Prepared EUVP test pairs: {test_count}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
