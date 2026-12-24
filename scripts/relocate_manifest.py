"""Rewrite archive locations for a new machine; preserve IDs/splits/labels.

Always changes the manifest SHA-256. Retrain with this copy and re-run external
audits. Never use this tool to bypass a historical checkpoint's manifest check.
"""
import argparse,csv,hashlib,zipfile
from pathlib import Path
from contextlib import ExitStack
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ladg.manifest import read_manifest,write_manifest
from prepare_public import ARCHIVES

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--archive-root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    with a.manifest.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    with ExitStack() as stack:
        archives={}
        for row in rows:
            name=ARCHIVES.get(row["dataset"])
            if name is None:
                raise ValueError("This helper relocates only the three public source archives; regenerate CATAS from its audit.")
            path=a.archive_root.resolve()/name
            if path not in archives:archives[path]=stack.enter_context(zipfile.ZipFile(path))
            data=archives[path].read(row["image_path"].replace("\\","/"))
            if hashlib.sha256(data).hexdigest()!=row["sha256"]:
                raise ValueError(f"Image SHA-256 mismatch: {row['image_id']}")
            row["archive_path"]=str(path)
    write_manifest(a.out,rows)
    read_manifest(a.out)
    print("Wrote a new manifest. Retrain; do not use with historical checkpoint digests.")
if __name__=="__main__":
    main()
