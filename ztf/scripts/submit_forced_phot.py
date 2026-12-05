"""Submit shortlist positions to the ZTF forced-photometry service (ZFPS) as one batch.

    python scripts/submit_forced_phot.py                          all of forced_phot_targets.csv
    python scripts/submit_forced_phot.py ZTF18abbyhjj ZTF23absjzge   only these

Asks for the logins at the prompt; nothing is saved or printed. Batch requests go through the
batchfp.py endpoint described in the ZFPS guide (up to 1500 positions per request). The web form
takes one position at a time.
"""
import getpass
import sys
import time

import pandas as pd
import requests

URL = "https://ztfweb.ipac.caltech.edu/cgi-bin/batchfp.py/submit"
JDSTART = 2458194.5                        # ZTF start (March 2018)
JDEND = round(time.time() / 86400 + 2440587.5, 1)    # today


def main():
    t = pd.read_csv("data/search/forced_phot_targets.csv")
    if sys.argv[1:]:
        t = t[t["oid"].isin(sys.argv[1:])]
        if missing := set(sys.argv[1:]) - set(t["oid"]):
            raise SystemExit(f"not in forced_phot_targets.csv: {sorted(missing)}")
    print(f"{len(t)} positions, JD {JDSTART} - {JDEND}")
    http_user = input("ZFPS web username (the shared one in the ZFPS guide): ")
    http_pass = getpass.getpass("ZFPS web password (also in the guide): ")
    email = input("Email you registered with ZFPS: ")
    userpass = getpass.getpass("Your personal ZFPS password (from the access email): ")
    data = {"ra": str(t["ra"].round(6).tolist()), "dec": str(t["dec"].round(6).tolist()),
            "jdstart": JDSTART, "jdend": JDEND, "email": email, "userpass": userpass}
    r = requests.post(URL, auth=(http_user, http_pass), data=data, timeout=120)
    print("HTTP", r.status_code)
    print(r.text[:1500])


if __name__ == "__main__":
    main()
