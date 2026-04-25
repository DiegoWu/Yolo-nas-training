# YOLO-NAS Basketball Fine-Tuning — Setup Notes

A condensed record of how this repo was put together and how to run it, so
future-me (or anyone picking this up) doesn't have to re-derive the
decisions.

This mirrors the sister
[`rf-detr/`](../rf-detr/SETUP_NOTES.md) project — same dataset, same CHTC
target, different model family — so you can A/B compare YOLO-NAS against
RF-DETR on identical data.

---

## Goal

Fine-tune [YOLO-NAS](https://github.com/Deci-AI/super-gradients) on the
[basketball-detection-srfkd](https://universe.roboflow.com/basketball-6vyfz/basketball-detection-srfkd)
dataset (v1), exported in **YOLOv8** format, with two execution targets:

1. **Local Apple Silicon Mac (M4)** — smoke tests and iteration (CPU).
2. **UW–Madison CHTC cluster** (`ap2002.chtc.wisc.edu`, user `twu353`) — for
   serious training, via HTCondor + a Docker image on Docker Hub.

---

## Project layout

```
yolo-nas/
├── README.md                 # User-facing project docs
├── setup-notes.md            # (this file)
├── requirements.txt          # Python deps (super-gradients, pyyaml, ...)
├── .gitignore
├── configs/
│   ├── default.yaml          # Mac/CPU defaults (yolo_nas_s, batch 2)
│   └── chtc.yaml             # CUDA defaults (yolo_nas_m, batch 16)
├── yolonas_project/
│   ├── __init__.py
│   └── config.py             # YAML loader + data.yaml helper
├── scripts/
│   ├── train.py              # Fine-tune (reads a YAML config, CLI overrides)
│   ├── predict.py            # Run a trained checkpoint on an image
│   ├── export.py             # ONNX export
│   ├── download_dataset.py   # Generic Roboflow Universe downloader (yolov8)
│   └── download_basketball.sh# One-liner for this specific dataset (v1)
├── docker/
│   └── Dockerfile            # PyTorch-CUDA + super-gradients; code NOT baked in
├── chtc/
│   ├── README.md             # Docker-based HTCondor workflow
│   ├── train.sh              # Entry point run inside the container
│   └── train.sub             # HTCondor submit file (universe = container)
├── data/                     # Datasets (gitignored)
│   └── Basketball-detection-1/
│       ├── data.yaml
│       ├── train/{images,labels}/
│       ├── valid/{images,labels}/
│       └── test/{images,labels}/
├── outputs/                  # Mac training artifacts (gitignored)
└── runs/                     # CHTC training artifacts returned via HTCondor
```

---

## Key design decisions

| Decision | Why |
|----------|-----|
| Use the official `super-gradients` package | `models.get(...)` + `Trainer.train(...)` gives a clean API; no fork needed. Upgrades are `pip install -U super-gradients`. |
| YAML config + thin CLI (same pattern as `rf-detr/`) | Same code path on Mac and CHTC; differences live entirely in `configs/*.yaml`. |
| Dataset format: **YOLOv8** (darknet `.txt` labels + `data.yaml`) | What super-gradients expects via `coco_detection_yolo_format_{train,val}`. Roboflow exports this directly. |
| Same Roboflow project as `rf-detr/`, different export format | Lets us compare YOLO-NAS vs RF-DETR on identical images and splits. `scripts/download_basketball.sh` calls `version.download("yolov8")` instead of `"coco"`. |
| Local default = `yolo_nas_s`, `device: cpu`, `batch_size=2` | `super-gradients` has incomplete MPS coverage; CPU is the safe, crash-free choice on M4. Use Mac only for smoke tests. |
| CHTC default = `yolo_nas_m`, `device: cuda`, `batch_size=16`, `mixed_precision=true` | Typical CHTC GPU slot has ≥16 GB VRAM; this is the sweet spot for AP/latency. |
| CHTC uses `universe = container` + Docker Hub image | Same pattern as `rf-detr/`; avoids the fragility of shipping conda envs to heterogeneous execute nodes. |
| Docker image contains deps only — code is transferred per job | Iterate on code without rebuilding/pushing the image. |
| `transfer_output_files = runs`, `when_to_transfer_output = ON_EXIT_OR_EVICT` | Checkpoints survive preemption on backfilled GPUs (`+is_resumable = true`). |

---

## Local workflow (Mac M4)

```bash
# One-time
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download dataset (YOLOv8 export)
pip install roboflow
export ROBOFLOW_API_KEY=<key from https://app.roboflow.com/settings/api>
./scripts/download_basketball.sh         # -> data/Basketball-detection-1/

# Smoke test (a few minutes)
python scripts/train.py \
    --config configs/default.yaml \
    --epochs 2 --batch-size 2 \
    --experiment-name smoke-test

# Full local run
python scripts/train.py --config configs/default.yaml

# Inference
python scripts/predict.py \
    --weights outputs/basketball-v1/basketball-v1/ckpt_best.pth \
    --model   yolo_nas_s \
    --classes data/Basketball-detection-1/data.yaml \
    --image   path/to/frame.jpg \
    --output  prediction.jpg
```

Expect training on CPU to be **very** slow (think hours per epoch on the
full set). The Mac path is for validating the pipeline end-to-end; do real
training on CHTC or Colab.

### Why not MPS?

`super-gradients` occasionally calls ops that aren't implemented on the
Metal backend (loss / NMS helpers). The code falls back when
`PYTORCH_ENABLE_MPS_FALLBACK=1` is set (`scripts/train.py` does this for
you when `device: mps`), but the fallback thrashes between GPU and CPU and
often ends up *slower* than pure CPU, while occasionally crashing. Until
upstream coverage improves, CPU is the least-bad local option.

---

## CHTC workflow (Docker + HTCondor)

### Prereqs

- **Docker Hub account**. Based on the prior YOLO submit file, the username
  is `930404d`. Verify with `docker info | grep Username` or check
  <https://hub.docker.com/u/930404d>.
- SSH access to `ap2002.chtc.wisc.edu` as `twu353` (set up in Cursor via
  Remote-SSH → add Host block to `~/.ssh/config`).

### 1. Build & push the Docker image (on the Mac, one-time)

```bash
cd /Users/diegowu/yolo-nas

docker login
docker buildx create --use --name yolonas-builder   # first time only

docker buildx build \
    --platform linux/amd64 \
    -t 930404d/yolonas-train:latest \
    -f docker/Dockerfile \
    --push \
    .

docker buildx imagetools inspect 930404d/yolonas-train:latest
# -> should print: Platform: linux/amd64
```

Make the Docker Hub repo **Public** (Settings → Visibility) — HTCondor
pulls anonymously, so a private repo causes "failed to download docker
image" holds.

The image in `chtc/train.sub` is already set:

```
docker_image = 930404d/yolonas-train:latest
```

Rebuild + push only when `requirements.txt` or the Dockerfile changes.

### 2. Upload the project to the access point

```bash
rsync -avz --exclude '.venv' --exclude 'outputs' --exclude 'runs' \
    /Users/diegowu/yolo-nas/ twu353@ap2002.chtc.wisc.edu:~/yolo-nas/
```

This includes `data/Basketball-detection-1/` so HTCondor will transfer it
into the job. If the dataset grows past a few hundred MB, move it to
`/staging/twu353/` and have `chtc/train.sh` pull from there.

### 3. Submit the training job (on the access point)

```bash
ssh twu353@ap2002.chtc.wisc.edu
cd ~/yolo-nas
mkdir -p logs
condor_submit chtc/train.sub
```

Monitor:

```bash
condor_q                          # queued / running
condor_q -hold                    # any held jobs + reason
condor_tail -f <ClusterId>.0      # live stdout
tail -f logs/<ClusterId>.out      # same thing via the streamed log
```

When the job finishes (or gets evicted), HTCondor rsyncs `runs/` back to
`~/yolo-nas/runs/` on the access point.

### 4. Pull results back to the Mac

```bash
rsync -avz twu353@ap2002.chtc.wisc.edu:~/yolo-nas/runs/ \
    /Users/diegowu/yolo-nas/runs/
```

---

## Cursor Remote-SSH (UI setup)

1. Install the Anysphere Remote-SSH extension (`@id:anysphere.remote-ssh`),
   not the Microsoft fork.
2. `⌘⇧P` → **`Remote-SSH: Open SSH Configuration File...`** → pick
   `~/.ssh/config` → paste:

   ```text
   Host ap2002.chtc.wisc.edu
     HostName ap2002.chtc.wisc.edu
     User twu353
     IdentityFile ~/.ssh/id_ed25519
     ServerAliveInterval 60
     ServerAliveCountMax 5
   ```

3. `⌘⇧P` → **`Remote-SSH: Connect to Host...`** → pick the host. Select
   Linux as the remote platform on first connect.
4. `⌘O` on the new window → type `/home/twu353/yolo-nas` to open the project.

Troubleshooting: if the remote Cursor server hangs, run
**`Remote-SSH: Kill VS Code Server on Host...`** and reconnect.

---

## Key files cheat sheet

| Change | Edit |
|--------|------|
| Dataset path | `configs/default.yaml` and/or `configs/chtc.yaml` → `dataset_dir` |
| Model size | `configs/*.yaml` → `model:` (`yolo_nas_s` / `yolo_nas_m` / `yolo_nas_l`) |
| Epochs / batch | `configs/*.yaml` or CLI (`--epochs`, `--batch-size`) |
| Input resolution | `configs/*.yaml` → `input_size` (default 640) |
| CHTC GPU VRAM requirement | `chtc/train.sub` → `gpus_minimum_memory = 24000` for 24 GB |
| CHTC CPUs / RAM / disk | `chtc/train.sub` → `request_cpus/memory/disk` |
| Dockerfile deps | `docker/Dockerfile` → rebuild & push image |

---

## Outstanding / nice-to-have

- [ ] First-run sanity: smoke test (`--epochs 2 --batch-size 2`) on the Mac
      to confirm `super-gradients` + dataset path resolve cleanly, then one
      full CHTC run with `yolo_nas_m`.
- [ ] Decide if the dataset should move to `/staging/twu353/` (only if it
      grows past ~500 MB).
- [ ] Optional: GitHub Action to auto-rebuild and push the Docker image on
      commits to `main`.
- [ ] Optional: enrol in CHTC GPU Lab for faster matching; then uncomment
      `+WantGPULab = true` / `+GPUJobLength = "short"` in `chtc/train.sub`.
- [ ] Optional: compare final mAP@0.50 against the RF-DETR run on the same
      dataset (log both in a shared spreadsheet).

---

## References

- YOLO-NAS / super-gradients: <https://github.com/Deci-AI/super-gradients>
- YOLO-NAS starter notebook: <https://github.com/Deci-AI/super-gradients/blob/master/notebooks/YOLONAS_Starter_Notebook.ipynb>
- Dataset: <https://universe.roboflow.com/basketball-6vyfz/basketball-detection-srfkd>
- CHTC guides: <https://chtc.cs.wisc.edu/uw-research-computing/guides>
- PyTorch MPS docs: <https://pytorch.org/docs/stable/notes/mps.html>
