# VISTA-3D Self-Hosted CT Segmentation API

Short description: a self-hosted VISTA-3D service for GPU-backed CT segmentation jobs with a FastAPI backend, queue-based workers, and a lightweight React frontend.

A production-oriented, self-hosted HTTP API for **NVIDIA / MONAI VISTA-3D** 3D CT
segmentation, built for an HPC machine with **2× NVIDIA RTX 3090** (24 GB) GPUs.

Users POST a CT scan, the system creates a job, preprocesses the scan, runs
VISTA-3D on a GPU, generates segmentation masks, stores outputs locally, and
exposes download/metadata/preview endpoints.

**Highlights**

- **FastAPI** backend, **async job-based** inference (the API never blocks on a GPU).
- **Database-backed job queue** (SQLite, no Redis required); optional Redis backend.
- **Two persistent GPU workers**, one pinned per RTX 3090, each loading VISTA-3D
  once and kept **warm**. Throughput comes from running two jobs in parallel
  (independent replicas) — **no model sharding**.
- **3 modes:** `automatic` (label prompt), `interactive` (point prompts), and
  `segment_everything` (all 117 supported classes).
- **Official MONAI bundle inference** — reuses the bundle's own network,
  transforms, inferer and evaluator. **No class IDs or mappings are invented**;
  they come from the official `configs/metadata.json`.
- Inputs: `.nii`, `.nii.gz`, or **zipped DICOM series** (auto-converted to NIfTI).
- Geometry-preserving: model preprocessing is **inverted** back to the original
  CT space so masks align with the input scan.
- Outputs: `segmentation.nii.gz`, `metadata.json`, optional **PNG preview slices
  with overlay**.
- **CUDA OOM auto-retry** with progressively safer settings; **peak GPU memory**
  logged per job; GPU cache cleared after every job.
- Minimal but functional **React** frontend.
- **Experimental** multi-GPU **label split** (one CT, labels split across both
  GPUs, masks merged) — correctness-first, **disabled by default**.

> ⚠️ **No authentication** by design. See [Security note](#security-note).

---

## Architecture

```
                       ┌───────────────────────────┐
   HTTP client ───────▶│   FastAPI API server      │  validate → store → enqueue
   (curl / web / SDK)  └─────────────┬──────────────┘
                                     │  shared SQLite DB + local disk
                ┌────────────────────┴────────────────────┐
                ▼                                          ▼
      ┌───────────────────┐                      ┌───────────────────┐
      │ Worker (GPU 0)    │  preprocess →        │ Worker (GPU 1)    │
      │ VISTA-3D warm     │  infer → postprocess │ VISTA-3D warm     │
      └───────────────────┘  one job at a time   └───────────────────┘
```

Workers atomically claim queued jobs, so a job is never processed twice. Jobs
are persisted, so they **survive an API restart**; a worker **recovers jobs
orphaned by a crash** on startup and **re-queues stale jobs** whose heartbeat
timed out.

### Repository structure

```
backend/
  main.py                       # FastAPI app (includes routers)
  config.py                     # env-based settings (.env)
  database.py                   # SQLAlchemy engine/session (SQLite -> Postgres ready)
  models.py                     # Job, InputFile, OutputFile, Worker, InferenceRun, ErrorLog
  schemas.py                    # Pydantic response models
  repository.py                 # JobRepository abstraction (atomic claim, recovery, cancel/delete)
  validation.py                 # prompt validation (mirrors official bundle rules)
  worker.py                     # GPU worker: preprocess -> infer -> postprocess
  state.py                      # settings + repo singletons
  routes/
    health.py  segment.py  jobs.py
  services/
    storage.py                  # disk layout, upload validation
    preprocess.py               # validation, DICOM->NIfTI, geometry checks
    vista3d_inference.py        # warm inference + OOM retry + peak memory (+ TRT/CLI path)
    postprocess.py              # seg inspection, preview slices/overlay, metadata
    scheduler.py                # GPU strategy + experimental label-split/merge
    queue.py                    # sqlite (default) / redis queue backends
  utils/
    gpu.py                      # guarded torch/monai helpers, TF32/AMP, peak mem, OOM detect
    logging.py                  # structured JSON logging
  tests/                        # API + queue + scheduler tests (no GPU needed)
frontend/                       # Vite + React UI
docker/                         # Dockerfile + docker-compose.yml
scripts/                        # download_model.sh, start_api.sh, start_worker_gpu{0,1}.sh,
                                #   run_dev.sh, test_client.py
docs/vista3d_labels.json        # official class-id reference
```

---

## Prerequisites

- Linux, NVIDIA driver supporting CUDA 12.x (target box: driver 535.x / CUDA 12.2).
- 2× RTX 3090 (24 GB).
- Python **3.10 or 3.11** (conda recommended).
- Node 18+ for the frontend (optional).
- ~5–10 GB free disk for the model bundle + working data.

---

## Installation (native — recommended on HPC)

```bash
conda create -n vista3d-api python=3.10 -y
conda activate vista3d-api

# 1) PyTorch with CUDA 12.1 FIRST (must match your driver/CUDA).
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2) MONAI + API + IO + tooling.
pip install monai nibabel SimpleITK fastapi uvicorn python-multipart \
            sqlalchemy pydantic pydantic-settings numpy scipy tqdm \
            matplotlib pydicom einops python-dotenv requests
# Optional (only if you want the Redis queue backend):
pip install redis rq

# (Equivalently: pip install -r backend/requirements.txt — but install torch from
#  the CUDA index URL FIRST as above.)
```

`einops` is required by the VISTA-3D evaluator; `matplotlib` powers previews.

### CUDA / PyTorch sanity check

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
# Expect: 2.x.x True 2
```

### Download / check model weights (MONAI VISTA-3D bundle)

The service uses the **official MONAI bundle**, which contains the network, the
inference config, the label metadata, **and** the bundle `scripts/` (the exact
`Vista3dInferer` / `Vista3dEvaluator` used here).

```bash
# Download into the repo (this is what the project ships with):
python -m monai.bundle download "vista3d" --bundle_dir ./models
#   -> ./models/vista3d/...           (set MODEL_ROOT to this path)
# or to a shared location:
MODEL_ROOT=/models/vista3d bash scripts/download_model.sh /models/vista3d
```

Bundle inference also needs a few optional deps (already in
`backend/requirements.txt`): `pytorch-ignite`, `einops`, `fire`,
`huggingface_hub`. The download CLI uses `fire` + `huggingface_hub`; the warm
worker uses `pytorch-ignite` (the bundle `Vista3dEvaluator`).

Verify the bundle is complete:

```
<MODEL_ROOT>/configs/inference.json
<MODEL_ROOT>/configs/metadata.json     # official label_dict (channel_def)
<MODEL_ROOT>/scripts/inferer.py
<MODEL_ROOT>/scripts/evaluator.py
<MODEL_ROOT>/models/model.pt
```

---

## Configure

Copy `.env.example` → `.env` and adjust. Key variables:

| Variable | Default | Meaning |
|---|---|---|
| `APP_HOST` / `APP_PORT` | `0.0.0.0` / `8000` | API bind address |
| `PUBLIC_BASE_URL` | `http://localhost:8000` | used to build returned status/result/metadata URLs |
| `CORS_ORIGINS` | `*` | allow-list (comma-sep or JSON) |
| `STORAGE_ROOT` | `/data/vista3d-api` | base dir for uploads/working/outputs/previews/logs |
| `MAX_UPLOAD_MB` | `4096` | max upload size |
| `DATABASE_URL` | *(SQLite under storage root)* | swap to Postgres later |
| `MODEL_ROOT` | `/models/vista3d` | downloaded bundle root |
| `QUEUE_BACKEND` | `sqlite` | `sqlite` or `redis` |
| `REDIS_URL` | `redis://localhost:6379/0` | used when `QUEUE_BACKEND=redis` |
| `AMP_ENABLED` / `TF32_ENABLED` | `true` / `true` | mixed precision + TF32 on Ampere |
| `DEFAULT_ROI_SIZE` | `128,128,128`* | sliding-window patch size |
| `DEFAULT_SW_BATCH_SIZE` | `1` | sliding-window batch |
| `DEFAULT_OVERLAP` | `0.5` | sliding-window overlap |
| `AUTO_RETRY_ON_OOM` | `true` | retry with safer settings on CUDA OOM |
| `USE_TRT` | `false` | route inference via the bundle CLI + TensorRT config |
| `ENABLE_LABEL_SPLIT` | `false` | EXPERIMENTAL multi-GPU label split |
| `ENABLE_CALLBACKS` | `true` | allow webhook callbacks on job completion |
| `CALLBACK_TIMEOUT_SECONDS` | `30` | per-request timeout for callback POSTs |
| `CALLBACK_MAX_RETRIES` | `3` | retry attempts (exponential backoff) before `failed` |
| `CALLBACK_ALLOW_PRIVATE_HOSTS` | `true` | allow callbacks to localhost/private IPs (set `false` to harden) |

\* The official VISTA-3D training patch is `128,128,128` (best accuracy). The
`.env.example` ships `96,96,96` as a lower-VRAM option; raise it to `128,128,128`
for best results if memory allows.

Storage layout (created automatically):

```
/data/vista3d-api/uploads/{job_id}/      raw upload
/data/vista3d-api/working/{job_id}/      normalized NIfTI + scratch
/data/vista3d-api/outputs/{job_id}/      segmentation.nii.gz + metadata.json
/data/vista3d-api/previews/{job_id}/     preview PNGs
/data/vista3d-api/logs/
```

If `/data` is not writable, set e.g. `export STORAGE_ROOT=$HOME/vista3d-data`.

---

## Run

The backend is fully **frontend-independent** — any client (curl, Python,
Postman, your app) can call it directly via the secret URL. The frontend is
optional sugar.

```bash
# terminal 1 — API
uvicorn backend.main:app --host 0.0.0.0 --port 8000      # or: bash scripts/start_api.sh

# terminal 2 — GPU 0 worker
CUDA_VISIBLE_DEVICES=0 python -m backend.worker --gpu 0  # or: bash scripts/start_worker_gpu0.sh

# terminal 3 — GPU 1 worker
CUDA_VISIBLE_DEVICES=1 python -m backend.worker --gpu 1  # or: bash scripts/start_worker_gpu1.sh

# terminal 4 — frontend (optional)
cd frontend && npm install && npm run dev                # http://localhost:5173
```

### Production (background with `nohup`)

```bash
mkdir -p "$STORAGE_ROOT/logs"

nohup uvicorn backend.main:app --host 0.0.0.0 --port 8000 \
  > "$STORAGE_ROOT/logs/api.log" 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=0 python -m backend.worker --gpu 0 \
  > "$STORAGE_ROOT/logs/worker_gpu0.log" 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=1 python -m backend.worker --gpu 1 \
  > "$STORAGE_ROOT/logs/worker_gpu1.log" 2>&1 &

# Print the unique secret URL to call:
python -m backend.admin show-endpoint
cat "$STORAGE_ROOT/active_endpoint.txt"
```

### One-command launcher (recommended)

`scripts/serve.sh` starts the API + one worker per GPU + the frontend, writing
PID/log files under `$STORAGE_ROOT`. It sets all config explicitly so it never
inherits a stray `STORAGE_ROOT`/`PUBLIC_BASE_URL` from your shell:

```bash
bash scripts/serve.sh start      # start everything
bash scripts/serve.sh status     # health + process check
bash scripts/serve.sh stop       # stop what it started
bash scripts/serve.sh restart
```

Override any default with `V3D_*` vars (deliberately namespaced so leftover
shell exports can't redirect the stack), e.g.:

```bash
V3D_API_HOSTNAME=vista3d-api V3D_STORAGE_ROOT=$HOME/vista3d-data \
  bash scripts/serve.sh start
```

Once workers finish loading, `/health` shows `"model_loaded": true` and two
workers (one per GPU).

### Friendly API hostname (instead of the raw IP)

The API listens on all interfaces, so any name that resolves to the server's IP
reaches it — the hostname is purely a client-side DNS concern. To call it as
`http://vista3d-api:8000/api/v1/...` instead of `http://<server-ip>:8000/...`:

1. Start the stack with that name so returned `status_url`/`result_url`/
   `metadata_url`/callbacks use it:
   ```bash
   V3D_API_HOSTNAME=vista3d-api bash scripts/serve.sh start
   ```
2. On **each client machine** (the box running your app), map the name to the
   server IP — one line in `/etc/hosts` (Linux/macOS) or
   `C:\Windows\System32\drivers\etc\hosts` (Windows):
   ```
   130.212.4.96   vista3d-api
   ```
3. Use it in your app (with the secret prefix):
   ```
   http://vista3d-api:8000/x/v3d_SECRET/api/v1/segment
   http://vista3d-api:8000/x/v3d_SECRET/api/v1/jobs/{job_id}
   ```

> A truly network-wide name with **zero per-client config** needs either mDNS
> (`avahi-daemon` running on the server → `srva.local`) or a real DNS A-record
> on your network — both require admin rights this server doesn't currently
> have. The `/etc/hosts` entry above is the no-admin option.

---

## Docker (alternative)

Requires `nvidia-container-toolkit`.

```bash
MODEL_ROOT=./models/vista3d bash scripts/download_model.sh ./models/vista3d
docker compose -f docker/docker-compose.yml up --build
```

Starts `api` (port 8000) + `worker0` (GPU 0) + `worker1` (GPU 1). If GPU
passthrough is awkward on your HPC, prefer the native commands above.

---

## Secret capability URL (access)

There is **no auth/login/API key**. Instead the entire API lives under an
unguessable secret prefix — a *capability URL*:

```
http://SERVER_IP:8000/x/v3d_Jf92ksLm40Pq8VxAa19zNw/api/v1/segment
                         └────────── endpoint secret ──────────┘
```

- The secret is generated **once** (`v3d_` + `secrets.token_urlsafe(32)`) on
  first startup and **persisted**, so it survives `nohup` restarts:
  - SQLite table `endpoint_secrets` (source of truth)
  - `$STORAGE_ROOT/endpoint_secret.txt` (the active secret)
  - `$STORAGE_ROOT/active_endpoint.txt` (the full base URL)
- It is printed clearly at startup (look in `api.log`) and never regenerated
  automatically.
- A **wrong/disabled secret returns a plain `404 Not Found`** — identical to an
  unknown route, so it doesn't reveal that a secret route exists.

Admin CLI (run on the server; no API restart needed after rotating):

```bash
python -m backend.admin show-endpoint     # print the active base URL
python -m backend.admin rotate-endpoint   # new URL; old one starts returning 404
python -m backend.admin list-endpoints    # all secrets + active/disabled status
```

In the examples below, `BASE` is your unique base URL:

```bash
BASE=http://SERVER_IP:8000/x/v3d_Jf92ksLm40Pq8VxAa19zNw
```

> This is a secret capability URL, **not** authentication. Keep it private, don't
> log it, and rotate it if it leaks. See [Security note](#security-note).

---

## API

All routes are mounted under `/x/{endpoint_secret}` (shown as `$BASE` below).

| Method | Path | Description |
|---|---|---|
| `GET` | `$BASE/health` | API/DB/storage status, CUDA, GPU count + names, per-worker model-loaded, queue depth, active/completed/failed counts |
| `POST` | `$BASE/api/v1/segment` | submit a job (multipart) → `job_id`, `status_url`, `result_url`, `metadata_url` |
| `GET` | `$BASE/api/v1/jobs/{job_id}` | status: queued/running/completed/failed/cancelled + timing, GPU, runtime, peak mem, error |
| `GET` | `$BASE/api/v1/jobs/{job_id}/result` | download segmentation `.nii.gz` |
| `GET` | `$BASE/api/v1/jobs/{job_id}/metadata` | model/config/versions, input & output shape/spacing, labels, GPU, runtime, pre/post settings |
| `GET` | `$BASE/api/v1/jobs/{job_id}/preview` | JSON list of preview PNG URLs |
| `GET` | `$BASE/api/v1/jobs/{job_id}/preview/{file}` | a preview PNG |
| `DELETE` | `$BASE/api/v1/jobs/{job_id}` | cancel a queued/running job, or delete a finished job's files |

Interactive docs: `http://SERVER_IP:8000/docs` (the secret is still required to
call the routes).

### `POST /api/v1/segment` form fields

| Field | Required | Example | Notes |
|---|---|---|---|
| `image` | yes | `@ct_scan.nii.gz` | `.nii`, `.nii.gz`, or `.zip` (DICOM series) |
| `mode` | yes | `automatic` | `automatic` \| `interactive` \| `segment_everything` |
| `label_prompt` | automatic | `[1,2,3]` | JSON class IDs (see `docs/vista3d_labels.json`) |
| `points` | interactive | `[[138,245,18]]` | `[x,y,z]` in **original image space** |
| `point_labels` | with `points` | `[1]` | `1`=fg, `0`=bg, `-1`=ignore |
| `resample_spacing` | no | `[1.5,1.5,1.5]` | mm; `[-1,-1,-1]`=original res |
| `roi_size` | no | `[128,128,128]` | override sliding-window patch |
| `sw_batch_size` | no | `1` | override sliding-window batch |
| `overlap` | no | `0.5` | override sliding-window overlap |
| `amp_enabled` | no | `true` | override mixed precision |
| `priority` | no | `5` | higher runs first |
| `generate_preview` | no | `true` | render preview slices |
| `return_format` | no | `nii.gz` | currently `nii.gz` |
| `callback_url` | no | `http://host:9000/vista3d-result` | webhook POSTed on completion (`http`/`https` only) |
| `callback_upload_result` | no | `false` | `true` = multipart with the `.nii.gz`; `false` = JSON with URLs |
| `callback_include_metadata` | no | `true` | include metadata (inline JSON / multipart `metadata` field) |

**Prompt rules (from the official bundle):** `0` is not a valid automatic label;
if both `label_prompt` and `points` are given, `label_prompt` must contain
exactly one class; `segment_everything` takes no prompts.

---

## Examples

First set your unique base URL (from `active_endpoint.txt` or the startup log):

```bash
BASE=http://SERVER_IP:8000/x/v3d_Jf92ksLm40Pq8VxAa19zNw
```

### curl — automatic with preview

```bash
curl -X POST $BASE/api/v1/segment \
  -F "image=@ct_scan.nii.gz" \
  -F "mode=automatic" \
  -F "label_prompt=[1,2,3]" \
  -F "generate_preview=true"
# -> {"job_id":"...","status":"queued","status_url":"...","result_url":".../result", ...}
```

### curl — poll, metadata, download

```bash
JOB=xxxxxxxx-...
curl $BASE/api/v1/jobs/$JOB
curl $BASE/api/v1/jobs/$JOB/metadata
curl -OJ $BASE/api/v1/jobs/$JOB/result    # -> {job}_segmentation.nii.gz
```

### curl — interactive / segment everything / cancel

```bash
curl -X POST $BASE/api/v1/segment \
  -F "image=@ct_scan.nii.gz" -F "mode=interactive" \
  -F "points=[[138,245,18],[271,343,27]]" -F "point_labels=[1,0]"

curl -X POST $BASE/api/v1/segment \
  -F "image=@ct_scan.nii.gz" -F "mode=segment_everything"

curl -X DELETE $BASE/api/v1/jobs/$JOB
```

### Python client

```bash
pip install requests
python scripts/test_client.py --server $BASE \
    --image ct_scan.nii.gz --mode automatic --label-prompt "[1,3,4]" \
    --generate-preview --out liver.nii.gz --metadata-out meta.json
```

---

## Result delivery modes

There are three ways to get a result back. **Frontend auto-download and API
polling are the default, most reliable paths.** Webhook callback is optional and
only works if the server can reach your callback URL.

### 1. Browser auto-download (frontend)

Upload in the web UI → it polls `/api/v1/jobs/{job_id}` → on `completed` it
**automatically downloads** `{job_id}_vista3d_segmentation.nii.gz`. There are also
manual **Download segmentation** / **Download metadata** buttons, plus job ID,
status, GPU, runtime, callback status, and any preview images. Auto-download can
be toggled off in the form.

### 2. API polling

`POST /api/v1/segment` returns `job_id`, `status_url`, `result_url`,
`metadata_url`. Poll `status_url` until `status == "completed"`, then GET
`result_url`:

```bash
python scripts/test_client.py --server $BASE \
    --image ct_scan.nii.gz --mode automatic --label-prompt "[3]" --out spleen.nii.gz
```

### 3. Webhook callback (optional)

Pass `callback_url`; when the job finishes the backend POSTs to it (retried up to
`CALLBACK_MAX_RETRIES` times with exponential backoff). A failed callback never
fails the job — the result stays downloadable from `/result`, and
`callback_status` becomes `delivered` / `failed`.

* `callback_upload_result=false` → JSON body:

```json
{ "job_id": "...", "status": "completed",
  "result_url": "http://SERVER_IP:8000/x/v3d_SECRET/api/v1/jobs/.../result",
  "metadata_url": "http://SERVER_IP:8000/x/v3d_SECRET/api/v1/jobs/.../metadata",
  "runtime_seconds": 5.6, "gpu_used": 0 }
```

* `callback_upload_result=true` → multipart with `metadata` (JSON string) and
  `segmentation` (the `.nii.gz` file).

Run the bundled local receiver, then submit with a callback:

```bash
# terminal 1: receiver saves into ./received_results/{job_id}/
uvicorn examples.receive_result:app --host 0.0.0.0 --port 9000

# terminal 2: submit with a callback (file pushed to the receiver)
python scripts/test_client.py --server $BASE \
    --image ct_scan.nii.gz --mode automatic --label-prompt "[3]" \
    --callback-url http://RECEIVER_IP:9000/vista3d-result \
    --callback-upload-result --no-poll
```

curl equivalent:

```bash
curl -X POST $BASE/api/v1/segment \
  -F "image=@ct_scan.nii.gz" -F "mode=automatic" -F "label_prompt=[3]" \
  -F "callback_url=http://RECEIVER_IP:9000/vista3d-result" \
  -F "callback_upload_result=true"
```

> Direct server→client delivery only works if the server can reach your
> `callback_url` (public IP, VPN, or tunnel). Otherwise use polling /
> auto-download. Set `PUBLIC_BASE_URL` so the `result_url`/`metadata_url` in JSON
> callbacks are reachable by the receiver.

---

## Class IDs

Class IDs come **only** from the official bundle metadata
(`<MODEL_ROOT>/configs/metadata.json`, `channel_def`). A human-readable copy of
the name→ID mapping is at [`docs/vista3d_labels.json`](docs/vista3d_labels.json).
Examples: `liver=1`, `spleen=3`, `pancreas=4`, `right kidney=5`, `aorta=6`,
`heart=115`, `airway=132`.

---

## Inference, GPU strategy & optimization

- **Default strategy:** two warm workers (one per GPU), each one job at a time —
  reliable parallel throughput.
- **Warm in-process path** reproduces `configs/inference.json` but keeps the
  network resident, reusing the bundle's `Vista3dInferer`, `Vista3dEvaluator`,
  `VistaPre/PostTransformd`, and `vista3d132`. Each job writes to its own
  `outputs/{job_id}/` dir, so **concurrent jobs never share config/output**.
- **PyTorch `inference_mode`**, **AMP** (`AMP_ENABLED`), and **TF32**
  (`TF32_ENABLED`) on the 3090s. Configurable `roi_size`, `sw_batch_size`,
  `overlap`, `amp_enabled`, `device`.
- **CUDA OOM auto-retry** (`AUTO_RETRY_ON_OOM`): on OOM the job retries with
  `sw_batch_size=1`, AMP on, and progressively smaller ROI (`96³`, then `64³`).
- **Peak GPU memory** is measured per job (logged + stored in metadata).
- **Per-job cleanup:** `torch.cuda.empty_cache()` after every job.
- **TensorRT (optional):** `USE_TRT=true` routes inference through the official
  bundle CLI (`monai.bundle run` with `inference.json` + `inference_trt.json`)
  using an isolated per-job override config. PyTorch/MONAI in-process inference
  is the default, stable path.
- **Experimental label split** (`ENABLE_LABEL_SPLIT=true`): a multi-label
  `automatic`/`segment_everything` job is split into per-GPU child jobs and the
  resulting masks are merged (`scheduler.merge_segmentations`). VISTA-3D segments
  each label prompt independently, so this is well-defined. It is **off by
  default** (correctness first); no model-parallel sharding is used.

---

## Troubleshooting

**CUDA out of memory.**
- VISTA-3D sliding-window inference is memory-hungry on large CTs. With
  `AUTO_RETRY_ON_OOM=true` the worker automatically retries with safer settings
  and the job is not lost. To reduce pressure proactively: lower `DEFAULT_ROI_SIZE`
  (e.g. `96,96,96`), keep `AMP_ENABLED=true`, increase `DEFAULT_RESAMPLE_SPACING`
  (e.g. `2.0,2.0,2.0`), request fewer labels per job, and ensure no other process
  shares the GPU (`nvidia-smi`).
- A persistently OOM job fails (after retries) with the error in its status; the
  worker keeps serving other jobs.

**DICOM / NIfTI issues.**
- DICOM `.zip` needs SimpleITK (included). The zip must contain a readable DICOM
  series (sub-folders are searched; the first series is used if several exist).
- "Could not read image as NIfTI" / "zero intensity range" / "non-positive
  spacing" mean the upload is corrupt, empty, or not a valid CT volume — re-export
  it. Geometry (affine/spacing/orientation) is preserved: model preprocessing is
  inverted so masks align with the original scan.

**`model_loaded: false` in /health.**
- Check `$STORAGE_ROOT/logs/worker_gpu0.log`. Usual cause: wrong `MODEL_ROOT` or
  missing `model.pt`.

**`No module named 'scripts'`.**
- The worker adds `MODEL_ROOT` to `sys.path` to import the bundle's `scripts/`.
  Ensure `MODEL_ROOT` contains `scripts/inferer.py`.

**`einops` not found.** `pip install einops` (the evaluator imports it).

**Jobs stuck in `queued`.** No worker running or still loading — check `/health`
→ `workers`.

---

## Exposing the endpoint publicly

The API binds to `APP_HOST=0.0.0.0:APP_PORT`. To reach it from another machine,
open the port (firewall) and set `PUBLIC_BASE_URL=http://SERVER_IP:8000` so
returned URLs are correct. **Strongly preferred:** keep it on a private/HPC
network and reach it via SSH tunnel (`ssh -L 8000:localhost:8000 user@hpc`) or a
VPN; if you must expose it, put it behind an authenticating reverse proxy.

## Replacing SQLite with Postgres

All persistence goes through `JobRepository` + SQLAlchemy with portable column
types. Install a driver and set the URL — no code changes:

```bash
pip install "psycopg[binary]"
export DATABASE_URL="postgresql+psycopg://user:pass@localhost:5432/vista3d"
```

## Tests

API/queue/scheduler tests run **without** torch/MONAI/GPU (inference is mocked
via the repository and a synthetic merge):

```bash
python -m pytest backend/tests -q
```

---

## Security note

This API has **no authentication, no API keys, no OAuth, no JWT** — by request.
Access is gated only by the **secret capability URL** (`/x/<secret>`). That makes
the endpoint unguessable, but it is **not** real authentication:

- Anyone who learns the URL can upload data, consume your GPUs, and download
  results. Treat the URL like a password: don't share/log it; rotate it
  (`python -m backend.admin rotate-endpoint`) if it leaks.
- The secret is long and random (`token_urlsafe(32)`), and wrong secrets get a
  plain 404, but a URL can still leak via browser history, proxies, or referrers.
- Uploads and outputs are stored unencrypted on local disk.
- There is no audit trail of who submitted what.

Keep it on a private/HPC network or `localhost`; use a VPN / SSH tunnel /
authenticating reverse proxy for remote access; restrict `CORS_ORIGINS`; and do
not process identifiable patient data on an open endpoint.

### ⚠️ Webhook callback URLs (SSRF)

`callback_url` makes the **server** send an outbound HTTP request to a
user-supplied address. On a publicly exposed, no-auth endpoint this can be abused
for **server-side request forgery** — probing internal services or cloud
metadata endpoints. Mitigations built in: only `http`/`https` are accepted,
requests have a timeout and a max retry count, and callbacks can be disabled
(`ENABLE_CALLBACKS=false`) or restricted to public hosts
(`CALLBACK_ALLOW_PRIVATE_HOSTS=false`, which blocks `localhost`/private IPs).
Leave private hosts allowed **only** when the server is on a trusted network and
you use a local receiver.

## License / model usage

This repository's code is provided under Apache-2.0 (matching MONAI). **VISTA-3D
and the MONAI bundle are governed by their own licenses and intended-use terms** —
review them before clinical or commercial use:

- MONAI: https://github.com/Project-MONAI/MONAI (Apache-2.0)
- VISTA-3D bundle/model: https://huggingface.co/MONAI/vista3d and
  https://github.com/Project-MONAI/VISTA

**VISTA-3D is a research tool, not a medical device. Do not use it for diagnosis
or treatment decisions.**
