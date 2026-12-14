import argparse
from pathlib import Path

import torch
import torchvision


def main() -> None:
    parser = argparse.ArgumentParser(description="Check runtime environment for VG Faster R-CNN")
    parser.add_argument(
        "--kaggle-input",
        default="/kaggle/input",
        help="Optional Kaggle input directory to inspect",
    )
    args = parser.parse_args()

    print("Python environment ready")
    print(f"torch: {torch.__version__}, torchvision: {torchvision.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.get_device_name(0)}, VRAM GiB: {props.total_memory / 1024**3:.2f}")

    kaggle_root = Path(args.kaggle_input)
    if kaggle_root.exists():
        print(f"Detected {kaggle_root}:")
        for child in sorted(kaggle_root.iterdir()):
            print(f"  - {child}")


if __name__ == "__main__":
    main()
