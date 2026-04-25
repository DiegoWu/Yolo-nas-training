"""Run a fine-tuned YOLO-NAS checkpoint on an image.

Usage:
    python scripts/predict.py \
        --weights outputs/basketball-v1/basketball-v1/ckpt_best.pth \
        --model   yolo_nas_s \
        --classes data/Basketball-detection-1/data.yaml \
        --image   path/to/image.jpg \
        --output  prediction.jpg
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
    p.add_argument("--weights", required=True, help="Path to a fine-tuned .pth checkpoint.")
    p.add_argument("--image", required=True, help="Path or URL to an input image.")
    p.add_argument("--model", default="yolo_nas_s", choices=sorted(SUPPORTED_MODELS),
                   help="Model class (must match the one used for training).")
    p.add_argument("--classes", required=True,
                   help="Path to the dataset's data.yaml (for num_classes + names).")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--output", default="prediction.jpg",
                   help="Where to write the annotated image.")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    dataset_dir = Path(args.classes).parent
    classes = load_dataset_classes(dataset_dir)

    from super_gradients.training import models

    model = models.get(
        args.model,
        num_classes=len(classes),
        checkpoint_path=args.weights,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    predictions = model.predict(args.image, conf=args.threshold)
    predictions.save(str(out_path))

    try:
        n = len(predictions.prediction.bboxes_xyxy)
    except AttributeError:
        n = "?"
    print(f"Detected {n} objects. Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
