# Running on CHTC (ap2002.chtc.wisc.edu)

CHTC is an HTCondor cluster. You log in to an **access point** (AP), but
actual training runs on an **execute node** with a GPU, launched via
`condor_submit`. This folder uses the container-based pattern that CHTC
recommends: the job runs inside a Docker image you've published on Docker
Hub.

## Files in this folder

| File | Purpose |
|------|---------|
| [`../docker/Dockerfile`](../docker/Dockerfile) | Image with Python + PyTorch-CUDA + `super-gradients` preinstalled. No code baked in. |
| `train.sh` | Entry point the container runs. Unpacks dataset tarballs (if any), runs `scripts/train.py`. |
| `train.sub` | HTCondor submit file (`universe = container`, GPU request, file transfers, logging). |
| [`../configs/chtc.yaml`](../configs/chtc.yaml) | CUDA-tuned training config used by `train.sh`. |

---

## One-time setup (on your Mac)

### 1. Build and push the Docker image

CHTC execute nodes are **linux/amd64**, and so is the
`pytorch/pytorch:*-cuda12.1-*` base image (CUDA has no ARM64 build). On an
Apple Silicon Mac you must cross-build for amd64 with `buildx`, otherwise
Docker Desktop warns `InvalidBaseImagePlatform` and may produce an ARM64
image that CHTC can't run.

```bash
cd /Users/diegowu/yolo-nas

# log in once
docker login

# first time on this machine: create a buildx builder
docker buildx create --use --name yolonas-builder

# build + push the amd64 image in one step
docker buildx build \
    --platform linux/amd64 \
    -t <dockerhub-user>/yolonas-train:latest \
    -f docker/Dockerfile \
    --push \
    .

# sanity check the pushed manifest
docker buildx imagetools inspect <dockerhub-user>/yolonas-train:latest
# -> should print: Platform: linux/amd64
```

> First build on M-series Macs takes ~15 min because `pip install` runs under
> x86 emulation. Subsequent builds are much faster thanks to layer caching.

On Docker Hub, open the repo settings and make it **Public**.

Then edit `chtc/train.sub` and replace the placeholder:

```
docker_image = <dockerhub-user>/yolonas-train:latest
```

Rebuild + push only when `requirements.txt` or the Dockerfile changes.

### 2. Push the project to the access point

```bash
rsync -avz --exclude '.venv' --exclude 'outputs' --exclude 'runs' \
    /Users/diegowu/yolo-nas/ twu353@ap2002.chtc.wisc.edu:~/yolo-nas/
```

This *does* include `data/Basketball-detection-1/` (so HTCondor can transfer
it into the job). If the dataset ever grows beyond a few hundred MB, move it
to `/staging/twu353/` and adjust `chtc/train.sh` to pull from there instead.

---

## Submit a training job (on the access point)

```bash
ssh twu353@ap2002.chtc.wisc.edu
cd ~/yolo-nas
mkdir -p logs
condor_submit chtc/train.sub
```

`condor_submit` prints a `ClusterId`. Monitor the job:

```bash
condor_q                          # your queued/running jobs
condor_q -hold                    # any held jobs + reason
condor_tail -f <ClusterId>.0      # live stdout from the container
condor_ssh_to_job <ClusterId>.0   # shell into the running container
```

Because `stream_output = true` and `stream_error = true`, you can also watch
progress in `logs/<ClusterId>.out` as the job runs.

When the job exits (or is evicted), HTCondor copies the entire `runs/`
directory back to `~/yolo-nas/runs/` on the access point. From your Mac:

```bash
rsync -avz twu353@ap2002.chtc.wisc.edu:~/yolo-nas/runs/ \
    /Users/diegowu/yolo-nas/runs/
```

---

## Common tweaks in `train.sub`

| Change | What to edit |
|--------|--------------|
| Bigger GPU | `gpus_minimum_memory = 24000` (24 GB, for `yolo_nas_l` at larger input sizes) |
| Multi-GPU | `request_gpus = 2` (+ update training command for DDP) |
| Pass CLI flags to `scripts/train.py` | `arguments = chtc/train.sh --epochs 100 --batch-size 32` |
| Opt into CHTC GPU Lab slots | `+WantGPULab = true`, `+GPUJobLength = "short"` (requires account enrollment) |
| Large dataset | Move `data/` out of `transfer_input_files`, upload a tarball to `/staging/$USER/`, and extract it in `train.sh`. |

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Job held: "Failed to download docker image" | Image isn't public on Docker Hub, or tag doesn't exist. Check `docker pull <image>` locally. |
| `CUDA: no CUDA-capable device` | Missing `request_gpus = 1`, or container base doesn't have CUDA. Our Dockerfile is fine; double-check the submit file. |
| Job evicted, no output returned | Confirm `when_to_transfer_output = ON_EXIT_OR_EVICT` and that `transfer_output_files = runs` matches the directory the job actually wrote to. |
| Out-of-memory during training | Raise `request_memory`, lower `batch_size`, or drop `input_size` in `configs/chtc.yaml`. |
| Dataset missing inside the container | Ensure `data` is in `transfer_input_files` (it is by default) and the path in `configs/chtc.yaml` matches `data/Basketball-detection-1`. |

Full CHTC docs: <https://chtc.cs.wisc.edu/uw-research-computing/guides>
