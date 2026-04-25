"""Fine-tune a YOLO-NAS model on a YOLO-format dataset.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml \
        --dataset-dir data/my-dataset --epochs 20 --batch-size 8

Any CLI flag overrides the value loaded from the YAML config.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from yolonas_project.config import TrainConfig, load_dataset_classes


def configure_runtime(device: str | None) -> None:
    """Set env vars and sanity-check the requested device."""
    if device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch

            if not torch.backends.mps.is_available():
                print(
                    "WARNING: device='mps' requested but MPS is not available.",
                    file=sys.stderr,
                )
            else:
                print(
                    "NOTE: super-gradients has partial MPS coverage; some ops "
                    "may fall back to CPU.",
                    file=sys.stderr,
                )
        except ImportError:
            pass
    elif device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                print(
                    "WARNING: device='cuda' requested but no CUDA GPU is visible. "
                    "Training will fail. Switch device to 'cpu' on this machine.",
                    file=sys.stderr,
                )
        except ImportError:
            pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, default="configs/default.yaml",
                   help="Path to a YAML training config.")
    p.add_argument("--dataset-dir", type=str, default=None,
                   help="Override config.dataset_dir.")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Override config.output_dir.")
    p.add_argument("--experiment-name", type=str, default=None,
                   help="Override config.experiment_name.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--input-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", type=str, default=None, choices=[None, "cuda", "cpu", "mps"])
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a ckpt_*.pth to resume from.")
    p.add_argument("--pretrain-weights", type=str, default=None,
                   help="Path to a local .pth to initialize the model.")
    return p.parse_args()


def apply_overrides(cfg: TrainConfig, args: argparse.Namespace) -> None:
    overrides = {
        "dataset_dir": args.dataset_dir,
        "output_dir": args.output_dir,
        "experiment_name": args.experiment_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "input_size": args.input_size,
        "lr": args.lr,
        "device": args.device,
        "resume": args.resume,
    }

    for key, value in overrides.items():
        if value is not None:
            cfg.raw[key] = value

    if args.pretrain_weights is not None:
        cfg.pretrain_weights = args.pretrain_weights
    if args.dataset_dir is not None:
        cfg.dataset_dir = args.dataset_dir
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.experiment_name is not None:
        cfg.experiment_name = args.experiment_name


def validate_dataset(dataset_dir: Path) -> None:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    if not (dataset_dir / "data.yaml").is_file():
        raise FileNotFoundError(
            f"Missing {dataset_dir/'data.yaml'}. Export your dataset in YOLOv8 "
            "format (see scripts/download_dataset.py)."
        )
    for split in ("train", "valid"):
        for sub in ("images", "labels"):
            d = dataset_dir / split / sub
            if not d.is_dir():
                raise FileNotFoundError(f"Missing split directory: {d}")


def build_dataloaders(cfg: TrainConfig, classes: list[str]):
    from super_gradients.training.dataloaders.dataloaders import (
        coco_detection_yolo_format_train,
        coco_detection_yolo_format_val,
    )

    input_size = int(cfg.raw.get("input_size", 640))
    dataloader_params = {
        "batch_size": int(cfg.raw.get("batch_size", 8)),
        "num_workers": int(cfg.raw.get("num_workers", 2)),
    }

    train_data = coco_detection_yolo_format_train(
        dataset_params={
            "data_dir": cfg.dataset_dir,
            "images_dir": "train/images",
            "labels_dir": "train/labels",
            "classes": classes,
            "input_dim": (input_size, input_size),
        },
        dataloader_params=dataloader_params,
    )
    val_data = coco_detection_yolo_format_val(
        dataset_params={
            "data_dir": cfg.dataset_dir,
            "images_dir": "valid/images",
            "labels_dir": "valid/labels",
            "classes": classes,
            "input_dim": (input_size, input_size),
        },
        dataloader_params=dataloader_params,
    )
    return train_data, val_data


def build_training_params(cfg: TrainConfig, num_classes: int) -> dict:
    from super_gradients.training.losses import PPYoloELoss
    from super_gradients.training.metrics import DetectionMetrics_050
    from super_gradients.training.models.detection_models.pp_yolo_e import (
        PPYoloEPostPredictionCallback,
    )

    params: dict = {
        "silent_mode": bool(cfg.raw.get("silent_mode", False)),
        "average_best_models": True,
        "warmup_mode": "linear_epoch_step",
        "warmup_initial_lr": float(cfg.raw.get("warmup_initial_lr", 1e-6)),
        "lr_warmup_epochs": int(cfg.raw.get("lr_warmup_epochs", 3)),
        "initial_lr": float(cfg.raw.get("lr", 5e-4)),
        "lr_mode": "cosine",
        "cosine_final_lr_ratio": float(cfg.raw.get("cosine_final_lr_ratio", 0.1)),
        "optimizer": "Adam",
        "optimizer_params": {
            "weight_decay": float(cfg.raw.get("weight_decay", 1e-4)),
        },
        "zero_weight_decay_on_bias_and_bn": True,
        "ema": bool(cfg.raw.get("ema", True)),
        "ema_params": {
            "decay": float(cfg.raw.get("ema_decay", 0.9)),
            "decay_type": "threshold",
        },
        "max_epochs": int(cfg.raw.get("epochs", 20)),
        "mixed_precision": bool(cfg.raw.get("mixed_precision", False)),
        "loss": PPYoloELoss(
            use_static_assigner=False,
            num_classes=num_classes,
            reg_max=16,
        ),
        "valid_metrics_list": [
            DetectionMetrics_050(
                score_thres=0.1,
                top_k_predictions=300,
                num_cls=num_classes,
                normalize_targets=True,
                post_prediction_callback=PPYoloEPostPredictionCallback(
                    score_threshold=0.01,
                    nms_top_k=1000,
                    max_predictions=300,
                    nms_threshold=0.7,
                ),
            ),
        ],
        "metric_to_watch": "mAP@0.50",
    }

    resume = cfg.raw.get("resume")
    if resume:
        params["resume_path"] = str(resume)
        params["resume"] = True

    return params


def main() -> int:
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"Config not found: {config_path}", file=sys.stderr)
        return 2

    cfg = TrainConfig.from_yaml(config_path)
    apply_overrides(cfg, args)

    dataset_dir = Path(cfg.dataset_dir)
    output_dir = Path(cfg.output_dir)
    validate_dataset(dataset_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "resolved_config.json").write_text(
        json.dumps(cfg.raw, indent=2, default=str), encoding="utf-8"
    )

    device = cfg.raw.get("device")
    configure_runtime(device)

    classes = load_dataset_classes(dataset_dir)
    print(f"Model:         {cfg.model}")
    print(f"Dataset:       {dataset_dir}")
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Output dir:    {output_dir}")
    print(f"Experiment:    {cfg.experiment_name}")
    print(f"Device:        {device or '(library default)'}")
    print(f"Pretrained:    {cfg.pretrain_weights or '(COCO weights)'}")

    from super_gradients.training import Trainer, models

    model_kwargs = {"num_classes": len(classes)}
    if cfg.pretrain_weights:
        model_kwargs["checkpoint_path"] = cfg.pretrain_weights
    else:
        model_kwargs["pretrained_weights"] = "coco"

    model = models.get(cfg.model, **model_kwargs)

    train_data, val_data = build_dataloaders(cfg, classes)
    training_params = build_training_params(cfg, num_classes=len(classes))

    trainer = Trainer(
        experiment_name=cfg.experiment_name,
        ckpt_root_dir=str(output_dir),
    )
    trainer.train(
        model=model,
        training_params=training_params,
        train_loader=train_data,
        valid_loader=val_data,
    )

    run_dir = output_dir / cfg.experiment_name
    print("\nTraining complete.")
    print(f"Checkpoints written to: {run_dir}")
    print("  - ckpt_latest.pth        (latest)")
    print("  - ckpt_best.pth          (use this for inference/export)")
    print("  - average_model.pth      (EMA / averaged, if enabled)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
