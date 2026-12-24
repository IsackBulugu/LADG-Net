"""Strict manifest schema, independent of torch."""
import csv, json, math
from pathlib import Path
from collections import Counter, defaultdict

FIELDS = ["image_id","image_path","archive_path","label","split","group_id",
          "annotation_status","boxes_json","dataset","sha256"]
STATUSES = {"none","partial","complete","negative"}
SPLITS = {"train","val","test","external"}

def read_manifest(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader=csv.DictReader(f)
        missing=set(FIELDS)-set(reader.fieldnames or [])
        if missing: raise ValueError(f"Missing manifest columns: {sorted(missing)}")
        rows=list(reader)
    if not rows: raise ValueError("Empty manifest")
    ids=set(); image_keys=set(); groups=defaultdict(set); hashes=defaultdict(set)
    for r in rows:
        ident=r["image_id"].strip()
        if not ident or ident in ids: raise ValueError(f"Invalid or duplicate ID: {ident}")
        ids.add(ident)
        r["image_id"]=ident
        r["group_id"]=r["group_id"].strip()
        if not r["group_id"]: raise ValueError(f"Blank group ID: {ident}")
        if r["split"] not in SPLITS or r["annotation_status"] not in STATUSES: raise ValueError(f"Invalid split/status: {ident}")
        if str(r["label"]) not in {"0","1"}: raise ValueError(f"Invalid label: {ident}")
        r["label"]=int(r["label"])
        boxes=json.loads(r["boxes_json"] or "[]")
        if not isinstance(boxes,list): raise ValueError(f"Bad boxes: {ident}")
        for b in boxes:
            if not isinstance(b,list) or len(b)!=4 or not all(isinstance(x,(int,float)) and math.isfinite(x) and 0<=x<=1 for x in b) or not (b[0]<b[2] and b[1]<b[3]):
                raise ValueError(f"Invalid normalized xyxy box: {ident}: {b}")
        status=r["annotation_status"]
        if status in {"complete","partial"} and (r["label"]!=1 or not boxes): raise ValueError(f"Positive annotation status without positive boxes: {ident}")
        if status in {"negative","none"} and boxes: raise ValueError(f"Unexpected boxes: {ident}")
        if status=="negative" and r["label"]!=0: raise ValueError(f"Negative annotation on diseased sample: {ident}")
        r["boxes"]=boxes
        if not r["image_path"].strip(): raise ValueError(f"Missing image path: {ident}")
        archive=r["archive_path"].strip()
        if archive:
            r["archive_path"]=str((path.parent/archive).resolve())
            key=(r["archive_path"],r["image_path"])
        else:
            r["image_path"]=str((path.parent/r["image_path"]).resolve())
            key=("",r["image_path"])
        if key in image_keys: raise ValueError(f"Repeated image location: {ident}")
        image_keys.add(key)
        groups[r["group_id"]].add(r["split"])
        sha=r["sha256"].strip().lower()
        if len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha): raise ValueError(f"Missing or invalid SHA-256: {ident}")
        hashes[sha].add(r["split"])
    bad=[g for g,s in groups.items() if len(s)>1]
    if bad: raise ValueError(f"Groups span partitions: {bad[:10]}")
    bad=[h for h,s in hashes.items() if len(s)>1]
    if bad: raise ValueError(f"Exact file duplicates span partitions: {bad[:5]}")
    return rows

def summary(rows):
    return dict(sorted(Counter((r["split"],r["label"],r["annotation_status"]) for r in rows).items()))

def write_manifest(path, rows):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError(f"Refusing to overwrite: {path}")
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction="ignore"); w.writeheader(); w.writerows(rows)
