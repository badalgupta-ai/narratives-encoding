"""Download the parts of Narratives this project needs.

The preprocessed (AFNI-cleaned, MNI-space) scans and the Gentle word timings
are mirrored in the public `fcp-indi` S3 bucket. Plain HTTPS is enough, no AWS
account or CLI needed.

    python scripts/download_narratives.py --stories pieman tunnel lucy prettymouth --max-subjects 15
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET = "https://s3.amazonaws.com/fcp-indi"
PREFIX = "data/Projects/narratives"


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def list_keys(prefix: str) -> list[str]:
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": f"{PREFIX}/{prefix}"}
        if token:
            q["continuation-token"] = token
        xml = get(f"{BUCKET}?{urllib.parse.urlencode(q)}").decode()
        keys += [k[len(PREFIX) + 1 :] for k in re.findall(r"<Key>([^<]+)</Key>", xml)]
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return keys
        token = m.group(1)


def download(rel: str, dest: Path) -> None:
    out = dest / rel
    if out.exists() and out.stat().st_size > 0:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with urllib.request.urlopen(f"{BUCKET}/{PREFIX}/{rel}", timeout=300) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stories", nargs="+", default=["pieman", "tunnel", "lucy", "prettymouth"])
    ap.add_argument("--max-subjects", type=int, default=15)
    ap.add_argument("--dest", default="data/narratives")
    ap.add_argument("--no-audio", action="store_true")
    args = ap.parse_args()
    dest = Path(args.dest)

    for rel in ["participants.tsv", "code/scan_exclude.json"]:
        download(rel, dest)
    rows = list(csv.DictReader(io.StringIO((dest / "participants.tsv").read_text()), delimiter="\t"))
    exclude = (dest / "code/scan_exclude.json").read_text()

    for story in args.stories:
        download(f"stimuli/gentle/{story}/align.json", dest)
        if not args.no_audio:
            download(f"stimuli/{story}_audio.wav", dest)
        subs = [r["participant_id"] for r in rows if story in r["task"].split(",")]
        subs = [s for s in subs if f"{s}_task-{story}" not in exclude]
        got = 0
        for sub in subs:
            if got >= args.max_subjects:
                break
            keys = list_keys(f"derivatives/afni-nosmooth/{sub}/func/{sub}_task-{story}_")
            bold = sorted(k for k in keys if "MNI152NLin2009cAsym" in k and k.endswith("desc-clean_bold.nii.gz"))
            if not bold:
                continue
            download(bold[0], dest)  # first run only
            for ev in list_keys(f"{sub}/func/{sub}_task-{story}"):
                if ev.endswith("_events.tsv"):
                    download(ev, dest)
            got += 1
            print(f"  {story}: {sub} ({got}/{args.max_subjects})", flush=True)
        print(f"{story}: {got} subjects", flush=True)


if __name__ == "__main__":
    sys.exit(main())
