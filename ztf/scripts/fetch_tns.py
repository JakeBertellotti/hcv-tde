"""Download the TNS public objects CSV into data/tns_public_objects.csv.

    python scripts/fetch_tns.py --bot-id 12345 --bot-name my_bot

The API key is read from the TNS_API_KEY environment variable, or prompted for
without echoing. It is never written to disk or printed.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import zipfile
from getpass import getpass
from pathlib import Path

import requests

URL = "https://www.wis-tns.org/system/files/tns_public_objects/tns_public_objects.csv.zip"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot-id", type=int, required=True, help="numeric TNS bot ID")
    ap.add_argument("--bot-name", required=True, help="TNS bot name")
    ap.add_argument("--out", default="data/tns_public_objects.csv")
    args = ap.parse_args()

    api_key = os.environ.get("TNS_API_KEY") or getpass("TNS API key (hidden): ")
    marker = "tns_marker" + json.dumps({"tns_id": args.bot_id, "type": "bot", "name": args.bot_name})

    print(f"Downloading {URL} ...")
    r = requests.post(URL, headers={"User-Agent": marker}, data={"api_key": api_key}, timeout=300)
    if r.status_code != 200:
        raise SystemExit(f"TNS returned HTTP {r.status_code}: {r.text[:300]}")
    if not r.content.startswith(b"PK"):  # TNS answers errors with text, not a zip
        raise SystemExit(f"TNS did not return a zip file: {r.text[:300]}")

    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(z.read(name))
    n_rows = sum(1 for _ in open(out, encoding="utf-8")) - 2  # timestamp line + header
    print(f"Saved {n_rows:,} TNS objects -> {out}")


if __name__ == "__main__":
    main()
