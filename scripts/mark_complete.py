"""Apply verified training-only completeness decisions without changing a split."""
import argparse
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ladg.manifest import read_manifest, write_manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--review",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    read_manifest(a.manifest)
    with a.manifest.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    with a.review.open(encoding="utf-8-sig",newline="") as f:
        review=list(csv.DictReader(f))
    if not review or not {"image_id","complete"}<=set(review[0]):
        raise ValueError("Review requires image_id,complete columns")
    ids=[r["image_id"] for r in review]
    if len(ids)!=len(set(ids)):
        raise ValueError("Repeated review image IDs")
    if any(r["complete"].strip().upper() not in {"","YES","NO","UNSURE","PENDING"} for r in review):
        raise ValueError("Invalid review decision")
    selected={r["image_id"] for r in review if r["complete"].strip().upper()=="YES"}
    eligible={r["image_id"] for r in rows if r["split"]=="train" and r["label"]=="1" and r["annotation_status"] in {"partial","complete"}}
    if not selected<=eligible:
        raise ValueError("Completeness is restricted to annotated positive training images")
    # Preserve order, annotations and all grouping/split assignments.
    for r in rows:
        if r["image_id"] in selected:
            r["annotation_status"]="complete"
    # Relative paths are relative to the original manifest, so keep output in same directory.
    if a.out.resolve().parent!=a.manifest.resolve().parent:
        raise ValueError("Write beside the original manifest to preserve relative image locations")
    write_manifest(a.out,rows)
    read_manifest(a.out)
    print(f"{len(selected)} reviewed complete positives, {len(rows)} unchanged split assignments")
if __name__=="__main__":
    main()
