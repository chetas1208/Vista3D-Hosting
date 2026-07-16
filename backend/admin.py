"""Admin CLI for the VISTA-3D API.

Usage:
    python -m backend.admin show-endpoint      # print the active capability URL
    python -m backend.admin rotate-endpoint    # generate a new URL, disable old
    python -m backend.admin list-endpoints     # show all secrets + status

Run this on the server (it reads the same SQLite DB / STORAGE_ROOT as the API).
After rotating, the OLD URL immediately returns 404; no API restart needed.
"""

from __future__ import annotations

import argparse

from .database import init_db
from .services.endpoint import (
    endpoint_base_url,
    ensure_endpoint_secret,
    rotate_endpoint_secret,
)
from .state import repo, settings


def _print_url(secret: str) -> None:
    print("Unique API base URL:")
    print(endpoint_base_url(settings, secret))


def cmd_show(_args) -> None:
    secret = ensure_endpoint_secret(repo, settings)
    _print_url(secret)


def cmd_rotate(_args) -> None:
    new_secret, disabled = rotate_endpoint_secret(repo, settings)
    print(f"Rotated endpoint secret. Disabled {len(disabled)} old secret(s).")
    print("Old URLs now return 404.")
    _print_url(new_secret)


def cmd_list(_args) -> None:
    rows = repo.list_endpoint_secrets()
    if not rows:
        print("No endpoint secrets yet.")
        return
    for r in rows:
        flag = "ACTIVE " if r["active"] else "disabled"
        print(f"[{flag}] {r['secret']}  created={r['created_at']}  disabled={r['disabled_at']}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="backend.admin", description="VISTA-3D admin CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("show-endpoint", help="print the active capability URL")
    sub.add_parser("rotate-endpoint", help="generate a new capability URL and disable the old one")
    sub.add_parser("list-endpoints", help="list all endpoint secrets and their status")

    args = parser.parse_args()
    init_db()
    {
        "show-endpoint": cmd_show,
        "rotate-endpoint": cmd_rotate,
        "list-endpoints": cmd_list,
    }[args.command](args)


if __name__ == "__main__":
    main()
