#!/usr/bin/env python3
"""Example VISTA-3D API client.

Uploads a CT scan, polls job status, downloads the segmentation, and saves the
metadata JSON.

``--server`` must be the UNIQUE capability base URL, including the secret
prefix, e.g. ``http://SERVER_IP:8000/x/v3d_yourSecret`` (printed at startup and
saved to ``$STORAGE_ROOT/active_endpoint.txt``).

Examples
--------
Automatic segmentation (liver=1, spleen=3, pancreas=4):

    python scripts/test_client.py --server http://SERVER_IP:8000/x/v3d_SECRET \
        --image ct_scan.nii.gz --mode automatic --label-prompt "[1,3,4]" \
        --generate-preview

Segment everything (all supported classes):

    python scripts/test_client.py --server http://SERVER_IP:8000 \
        --image ct_scan.nii.gz --mode segment_everything

Interactive (point clicks):

    python scripts/test_client.py --server http://SERVER_IP:8000 \
        --image ct_scan.nii.gz --mode interactive \
        --points "[[138,245,18],[271,343,27]]" --point-labels "[1,0]"

Requires only the standard library + ``requests``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("This client requires 'requests' (pip install requests).")


def submit(server: str, args) -> str:
    url = f"{server.rstrip('/')}/api/v1/segment"
    data = {"mode": args.mode, "priority": str(args.priority)}
    if args.label_prompt:
        data["label_prompt"] = args.label_prompt
    if args.points:
        data["points"] = args.points
    if args.point_labels:
        data["point_labels"] = args.point_labels
    if args.resample_spacing:
        data["resample_spacing"] = args.resample_spacing
    if args.generate_preview:
        data["generate_preview"] = "true"
    if args.callback_url:
        data["callback_url"] = args.callback_url
        data["callback_upload_result"] = "true" if args.callback_upload_result else "false"
        data["callback_include_metadata"] = "true"

    with open(args.image, "rb") as fh:
        files = {"image": (Path(args.image).name, fh)}
        resp = requests.post(url, data=data, files=files, timeout=600)
    if resp.status_code != 202:
        sys.exit(f"Submit failed ({resp.status_code}): {resp.text}")
    body = resp.json()
    print(f"Submitted job {body['job_id']} (status: {body['status']})")
    return body["job_id"]


def poll(server: str, job_id: str, interval: float, timeout: float) -> dict:
    url = f"{server.rstrip('/')}/api/v1/jobs/{job_id}"
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        status = requests.get(url, timeout=60).json()
        if status["status"] != last:
            extra = f" (gpu {status['gpu']})" if status.get("gpu") is not None else ""
            print(f"  status: {status['status']}{extra}")
            last = status["status"]
        if status["status"] in ("completed", "failed", "cancelled"):
            return status
        time.sleep(interval)
    sys.exit("Timed out waiting for job to finish.")


def download(server: str, job_id: str, out_path: Path) -> None:
    url = f"{server.rstrip('/')}/api/v1/jobs/{job_id}/result"
    with requests.get(url, stream=True, timeout=600) as resp:
        if resp.status_code != 200:
            sys.exit(f"Download failed ({resp.status_code}): {resp.text}")
        with open(out_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    print(f"Saved segmentation -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="VISTA-3D API client")
    p.add_argument("--server", default="http://localhost:8000",
                   help="Unique capability base URL incl. secret, e.g. http://IP:8000/x/v3d_SECRET")
    p.add_argument("--image", required=True, help="Path to .nii/.nii.gz/.zip")
    p.add_argument("--mode", choices=["automatic", "interactive", "segment_everything"], default="automatic")
    p.add_argument("--label-prompt", help='JSON list, e.g. "[1,2,3]"')
    p.add_argument("--points", help='JSON list, e.g. "[[138,245,18]]"')
    p.add_argument("--point-labels", help='JSON list, e.g. "[1]"')
    p.add_argument("--resample-spacing", help='JSON list, e.g. "[1.5,1.5,1.5]"')
    p.add_argument("--priority", type=int, default=0)
    p.add_argument("--generate-preview", action="store_true")
    p.add_argument("--callback-url", help="Webhook URL to POST the result to when the job completes.")
    p.add_argument("--callback-upload-result", action="store_true",
                   help="Send the .nii.gz file in the callback (multipart) instead of just URLs.")
    p.add_argument("--no-poll", action="store_true",
                   help="Submit and exit (use with --callback-url; let the webhook deliver the result).")
    p.add_argument("--out", default="segmentation.nii.gz")
    p.add_argument("--metadata-out", default="metadata.json")
    p.add_argument("--poll-interval", type=float, default=3.0)
    p.add_argument("--timeout", type=float, default=7200.0)
    args = p.parse_args()

    job_id = submit(args.server, args)

    if args.no_poll:
        print("Submitted; not polling. The webhook callback will deliver the result.")
        print(f"Status URL: {args.server.rstrip('/')}/api/v1/jobs/{job_id}")
        return

    status = poll(args.server, job_id, args.poll_interval, args.timeout)
    if status["status"] != "completed":
        sys.exit(f"Job ended as '{status['status']}': {status.get('error_message')}")

    meta = requests.get(f"{args.server.rstrip('/')}/api/v1/jobs/{job_id}/metadata", timeout=60).json()
    Path(args.metadata_out).write_text(json.dumps(meta, indent=2))
    print(f"Saved metadata -> {args.metadata_out}")
    print(f"Runtime: {meta.get('runtime_seconds')}s | GPU: {meta.get('gpu')} | "
          f"peak GPU mem: {meta.get('peak_memory_mb')} MB")
    print(f"Output labels: {meta.get('output_labels')}")
    download(args.server, job_id, Path(args.out))


if __name__ == "__main__":
    main()
