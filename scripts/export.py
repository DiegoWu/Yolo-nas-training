"""Export a fine-tuned YOLO-NAS checkpoint to ONNX.

Usage:
    python scripts/export.py \
        --weights outputs/basketball-v1/basketball-v1/ckpt_best.pth \
        --model   yolo_nas_s \
        --classes data/Basketball-detection-1/data.yaml \
        --output  outputs/basketball-v1/yolo_nas_s.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from yolonas_project.config import SUPPORTED_MODELS, load_dataset_classes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="Path to a .pth checkpoint.")
    p.add_argument("--model", default="yolo_nas_s", choices=sorted(SUPPORTED_MODELS),
                   help="Model class (must match the one used for training).")
    p.add_argument("--classes", required=True,
                   help="Path to the dataset's data.yaml (for num_classes).")
    p.add_argument("--output", required=True, help="Where to write the .onnx file.")
    p.add_argument("--input-size", type=int, default=640)
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not Path(args.weights).is_file():
        print(f"Checkpoint not found: {args.weights}", file=sys.stderr)
        return 2

    dataset_dir = Path(args.classes).parent
    classes = load_dataset_classes(dataset_dir)

    from super_gradients.training import models

    model = models.get(
        args.model,
        num_classes=len(classes),
        checkpoint_path=args.weights,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        model.export(
            str(output_path),
            input_image_shape=(args.input_size, args.input_size),
        )
    except TypeError:
        model.export(str(output_path))

    print(f"ONNX export complete: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
