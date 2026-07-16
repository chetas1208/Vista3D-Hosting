"""Sample local webhook receiver for VISTA-3D callbacks.

Run it:

    uvicorn examples.receive_result:app --host 0.0.0.0 --port 9000

Then submit a job with a callback pointing here, e.g.:

    python scripts/test_client.py --server http://SERVER_IP:8000 \
        --image ct_scan.nii.gz --mode automatic --label-prompt "[1]" \
        --callback-url http://THIS_MACHINE:9000/vista3d-result \
        --callback-upload-result

It accepts EITHER:
  * a JSON callback body (callback_upload_result=false): saves the JSON and
    prints the result_url you can download from; or
  * a multipart upload (callback_upload_result=true): saves the segmentation
    .nii.gz and metadata.json into ./received_results/{job_id}/.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

OUTPUT_DIR = Path("./received_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VISTA-3D callback receiver")


@app.get("/health")
def health():
    return {"status": "ok", "output_dir": str(OUTPUT_DIR.resolve())}


@app.post("/vista3d-result")
async def receive(request: Request):
    content_type = request.headers.get("content-type", "")

    # ---- multipart (callback_upload_result=true): metadata + segmentation file
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        metadata_raw = form.get("metadata")
        metadata = {}
        if metadata_raw:
            try:
                metadata = json.loads(metadata_raw)
            except json.JSONDecodeError:
                metadata = {"raw": str(metadata_raw)}
        job_id = str(metadata.get("job_id", "unknown"))
        job_dir = OUTPUT_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        seg = form.get("segmentation")
        saved = None
        if seg is not None and hasattr(seg, "read"):
            saved = job_dir / (getattr(seg, "filename", None) or f"{job_id}_segmentation.nii.gz")
            data = await seg.read()
            saved.write_bytes(data)
        (job_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        print(f"[receiver] multipart callback for job {job_id}; saved -> {saved}")
        return JSONResponse({"received": True, "job_id": job_id, "saved": str(saved) if saved else None})

    # ---- JSON (callback_upload_result=false): result_url / metadata_url
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"received": False, "error": "unsupported content-type"}, status_code=415)

    job_id = str(payload.get("job_id", "unknown"))
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "callback.json").write_text(json.dumps(payload, indent=2))
    print(f"[receiver] JSON callback for job {job_id}: status={payload.get('status')} "
          f"result_url={payload.get('result_url')}")

    # Optionally pull the result down ourselves from the result_url.
    result_url = payload.get("result_url")
    if result_url:
        try:
            import requests

            r = requests.get(result_url, timeout=120)
            if r.status_code == 200:
                out = job_dir / f"{job_id}_vista3d_segmentation.nii.gz"
                out.write_bytes(r.content)
                print(f"[receiver] downloaded result -> {out}")
        except Exception as exc:  # pragma: no cover
            print(f"[receiver] could not fetch result_url: {exc}")

    return JSONResponse({"received": True, "job_id": job_id})
