"""Download the ZFPS light-curve files listed in data/forced_phot/urls.txt (one link per line).

    python scripts/download_forced_phot.py        (from the ztf folder)

Asks for the shared ZFPS web login at the prompt; nothing is saved or printed. Files go to
data/forced_phot/raw/, where scripts/forced_phot.py finds them.
"""
import getpass
from pathlib import Path

import requests

DIR = Path("data/forced_phot")


def main():
    urls = [u.strip() for u in (DIR / "urls.txt").read_text().splitlines() if u.strip().startswith("http")]
    print(f"{len(urls)} links")
    auth = (input("ZFPS web username (the shared one): "), getpass.getpass("ZFPS web password: "))
    out = DIR / "raw"
    out.mkdir(parents=True, exist_ok=True)
    for u in urls:
        r = requests.get(u, auth=auth, timeout=120)
        name = u.rstrip("/").split("/")[-1]
        if r.status_code != 200 or "forcediffimflux" not in r.text:
            print(f"FAILED ({r.status_code}): {name}")
            continue
        (out / name).write_text(r.text)
        print(f"saved {name}")


if __name__ == "__main__":
    main()
