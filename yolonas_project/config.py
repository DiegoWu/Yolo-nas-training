"""Load YAML training configs and resolve the YOLO-NAS model name."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


SUPPORTED_MODELS = {
    "yolo_nas_s",
    "yolo_nas_m",
    "yolo_nas_l",
}


_REQUIRED_FIELDS = ("model", "dataset_dir", "output_dir", "experiment_name")


@dataclass
class TrainConfig:
    """Parsed training configuration."""

    model: str
    dataset_dir: str
    output_dir: str
    experiment_name: str
    pretrain_weights: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        for required in _REQUIRED_FIELDS:
            if not data.get(required):
                raise ValueError(
                    f"Config {path} is missing required field: {required!r}"
                )

        model_name = data["model"]
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model {model_name!r}. "
                f"Choose one of: {sorted(SUPPORTED_MODELS)}"
            )

        return cls(
            model=model_name,
            dataset_dir=data["dataset_dir"],
            output_dir=data["output_dir"],
            experiment_name=data["experiment_name"],
            pretrain_weights=data.get("pretrain_weights"),
            raw=data,
        )


def load_dataset_classes(dataset_dir: str | Path) -> list[str]:
    """Read class names from a Roboflow/YOLOv8 ``data.yaml`` file.

    Supports both the plain list form (``names: [a, b, c]``) and the
    Ultralytics dict form (``names: {0: a, 1: b}``).
    """
    data_yaml = Path(dataset_dir) / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Missing {data_yaml}. Export your dataset in YOLOv8 format "
            "(e.g. with scripts/download_dataset.py)."
        )

    with data_yaml.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    names = data.get("names")
    if names is None:
        raise ValueError(f"{data_yaml} does not contain a 'names' field.")

    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=int)]
    if isinstance(names, list):
        return list(names)
    raise ValueError(
        f"Unsupported type for 'names' in {data_yaml}: {type(names).__name__}"
    )
