# YOLO-NAS Fine-Tuning Project

A minimal scaffold for fine-tuning
[YOLO-NAS](https://github.com/Deci-AI/super-gradients) object detection
models (`yolo_nas_s` / `yolo_nas_m` / `yolo_nas_l`) on your own
YOLO-format dataset, with two execution targets:

1. **Local Apple Silicon Mac (M4)** — smoke tests / iteration (CPU; MPS has
   limited support in `super-gradients`).
2. **UW–Madison CHTC cluster** (`ap2002.chtc.wisc.edu`) — serious training
   via HTCondor + a Docker image on Docker Hub.

## Project layout

```
.
├── configs/
│   ├── default.yaml              # Mac defaults (yolo_nas_s, cpu, small batch)
│   └── chtc.yaml                 # CUDA defaults (yolo_nas_m, batch 16)
├── data/                         # Datasets live here (gitignored)
├── outputs/                      # Mac training artifacts (gitignored)
├── runs/                         # CHTC training artifacts (gitignored)
├── yolonas_project/
│   ├── __init__.py
│   └── config.py                 # YAML loader + dataset helpers
├── scripts/
│   ├── train.py                  # Fine-tune on a YOLO-format dataset
│   ├── predict.py                # Run a trained checkpoint on an image
│   ├── export.py                 # Export to ONNX
│   ├── download_dataset.py       # Pull a dataset from Roboflow Universe (YOLOv8)
│   └── download_basketball.sh    # Convenience wrapper for the default dataset
├── docker/
│   └── Dockerfile                # PyTorch-CUDA + super-gradients
├── chtc/
│   ├── README.md                 # HTCondor + Docker workflow
│   ├── train.sh
│   └── train.sub
├── requirements.txt
└── README.md
```

## 1. Install

YOLO-NAS (`super-gradients`) is tested on **Python 3.10 / 3.11**.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On **Apple Silicon**, `super-gradients` trains on CPU by default. Some
kernels don't have MPS coverage, so CPU is the safe choice for smoke tests.
Use CHTC / Colab / any NVIDIA box for real training.

## 2. Get a dataset

The default config targets the same dataset as the sister `rf-detr`
project —
[basketball-detection-srfkd (v1)](https://universe.roboflow.com/basketball-6vyfz/basketball-detection-srfkd) —
but exported in **YOLOv8** format (that's what YOLO-NAS expects).

```bash
pip install roboflow
export ROBOFLOW_API_KEY=<your key>     # https://app.roboflow.com/settings/api

./scripts/download_basketball.sh
# or: VERSION=2 ./scripts/download_basketball.sh
```

That writes:

```
data/Basketball-detection-1/
├── data.yaml                    # paths + class names
├── train/
│   ├── images/
│   └── labels/                  # one .txt per image, YOLO format
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Labels follow the YOLO convention — one `.txt` per image with one line per
object:

```
<class_id> <x_center> <y_center> <width> <height>
```

all normalized to `[0, 1]`.

### Other datasets

```bash
python scripts/download_dataset.py \
    --workspace <workspace> \
    --project   <project> \
    --version   <version> \
    --output    data
```

Then update `dataset_dir` in `configs/default.yaml` (or pass
`--dataset-dir` to `scripts/train.py`).

## 3. Configure

Edit `configs/default.yaml`. The most important fields:

| Field              | Description |
|--------------------|-------------|
| `model`            | `yolo_nas_s` / `yolo_nas_m` / `yolo_nas_l`. |
| `dataset_dir`      | Path to your YOLO dataset root (contains `data.yaml`). |
| `output_dir`       | Where checkpoints + logs are written. |
| `experiment_name`  | Sub-dir under `output_dir` (super-gradients convention). |
| `epochs`           | Full passes over the training set. |
| `batch_size`       | CPU: 2–4. T4: 8–16. A100: 32+. |
| `lr`               | Base learning rate (default `5e-4`). |
| `input_size`       | Square image size. Default 640. |
| `device`           | `cpu` / `cuda` / `mps` (MPS best-effort). |

## 4. Fine-tune

```bash
python scripts/train.py --config configs/default.yaml
```

Quick smoke test (a few minutes):

```bash
python scripts/train.py \
    --config configs/default.yaml \
    --epochs 2 --batch-size 2 \
    --experiment-name smoke-test
```

Any YAML field can be overridden on the CLI (see `scripts/train.py --help`).

Resume from a checkpoint:

```bash
python scripts/train.py \
    --config configs/default.yaml \
    --resume outputs/basketball-v1/ckpt_latest.pth
```

## 5. Inspect checkpoints

Super-gradients writes to `<output_dir>/<experiment_name>/`:

- `ckpt_latest.pth` — latest epoch.
- `ckpt_best.pth` — **use this one for inference / export**.
- `average_model.pth` — EMA / averaged weights (if enabled).
- `events.out.tfevents.*` — TensorBoard logs.

## 6. Run inference

```bash
python scripts/predict.py \
    --weights outputs/basketball-v1/basketball-v1/ckpt_best.pth \
    --model   yolo_nas_s \
    --classes data/Basketball-detection-1/data.yaml \
    --image   path/to/frame.jpg \
    --output  prediction.jpg
```

## 7. Export to ONNX

```bash
python scripts/export.py \
    --weights outputs/basketball-v1/basketball-v1/ckpt_best.pth \
    --model   yolo_nas_s \
    --classes data/Basketball-detection-1/data.yaml \
    --output  outputs/basketball-v1/yolo_nas_s.onnx
```

## 8. Train on CHTC

See [`chtc/README.md`](chtc/README.md) for the Docker + HTCondor workflow
(build image → push to Docker Hub → `condor_submit chtc/train.sub`).

## Model sizes

| Model         | Params | Default resolution | License    |
|---------------|-------:|-------------------:|------------|
| `yolo_nas_s`  |  19 M  | 640×640            | Apache 2.0 |
| `yolo_nas_m`  |  51 M  | 640×640            | Apache 2.0 |
| `yolo_nas_l`  |  66 M  | 640×640            | Apache 2.0 |

## References

- [YOLO-NAS / super-gradients GitHub](https://github.com/Deci-AI/super-gradients)
- [YOLO-NAS docs / starter notebook](https://github.com/Deci-AI/super-gradients/blob/master/notebooks/YOLONAS_Starter_Notebook.ipynb)
- Dataset: <https://universe.roboflow.com/basketball-6vyfz/basketball-detection-srfkd>
- CHTC guides: <https://chtc.cs.wisc.edu/uw-research-computing/guides>
