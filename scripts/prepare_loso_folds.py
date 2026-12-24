r"""Prepare overlap-purged leave-one-public-dataset-out folds for LADG-Net.

Run in LADG-Net project:
  python scripts/prepare_loso_folds.py --manifest data\public_lpfs_pilot.csv --out-dir data\loso

The held-out dataset is assigned only to split=test. Related groups from all
remaining datasets are removed from source training and validation.
No models are evaluated. No source files are modified.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def counts(rows):
    return {
        "images": len(rows),
        "groups": len({r["group_id"] for r in rows}),
        "healthy_images": sum(r["label"]==0 for r in rows),
        "diseased_images": sum(r["label"]==1 for r in rows),
        "healthy_groups": len({r["group_id"] for r in rows if r["label"]==0}),
        "diseased_groups": len({r["group_id"] for r in rows if r["label"]==1}),
        "datasets": dict(sorted(Counter(r["dataset"] for r in rows).items())),
        "annotation_status": dict(sorted(Counter(r["annotation_status"] for r in rows).items())),
        "complete_positive_groups": len({r["group_id"] for r in rows if r["annotation_status"]=="complete"}),
        "eligible_groups": len({r["group_id"] for r in rows if r["annotation_status"] in {"negative","complete"}})
    }

def grouped_source_split(rows, seed=42, trials=10000):
    """20% source-only validation, by conservative groups; both classes necessary.
    Each class must occur in >=2 source train groups and >=2 source validation
    groups. If feasible, require >=2 verified complete-positive training groups
    and >=2 donor-eligible training groups. No held-out labels influence the split.
    """
    d=defaultdict(list)
    for r in rows:
        d[r["group_id"]].append(r)
    names=sorted(d)
    n=len(names)
    if n<4:return None,None,"Fewer than four source groups"
    c=np.array([[sum(r["label"]==k for r in d[g]) for k in (0,1)] for g in names])
    c_complete=np.array([any(r["annotation_status"]=="complete" for r in d[g]) for g in names])
    c_eligible=np.array([any(r["annotation_status"] in {"negative","complete"} for r in d[g]) for g in names])
    present=(c>0)
    if np.any(present.sum(0)<4):
        return None,None,"Fewer than four conservative source groups in at least one class"
    totals=c.sum(0)
    rng=np.random.default_rng(seed)
    best_any=(float("inf"),None)
    best_lpfs=(float("inf"),None)
    for _ in range(trials):
        val=rng.random(n)<.20
        tr=~val
        if not (np.all(present[val].sum(0)>=2) and np.all(present[tr].sum(0)>=2)):continue
        frac=c[val].sum(0)/totals
        score=float(((frac-.20)**2).sum()+.10*(val.mean()-.20)**2)
        if score<best_any[0]:
            best_any=(score,val.copy())
        if c_complete[tr].sum()>=2 and c_eligible[tr].sum()>=2 and score<best_lpfs[0]:
            best_lpfs=(score,val.copy())
    choice=best_lpfs[1] if best_lpfs[1] is not None else best_any[1]
    if choice is None:return None,None,"No class-feasible assignment in deterministic search"
    val_groups={g for g,v in zip(names,choice) if v}
    train=[{**r,"split":"train"} for r in rows if r["group_id"] not in val_groups]
    val=[{**r,"split":"val"} for r in rows if r["group_id"] in val_groups]
    return train,val,"LPFS-ready" if best_lpfs[1] is not None else "classification-only; insufficient complete/donor groups in training"

def main():
    from ladg.manifest import read_manifest,write_manifest
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--out-dir",required=True,type=Path)
    p.add_argument("--split-seed",type=int,default=42)
    a=p.parse_args()
    base=a.manifest.resolve();out=a.out_dir.resolve()
    rows=read_manifest(base)
    if any(r["split"]=="external" for r in rows):
        raise ValueError("Only the public source inventory may enter LOSO folds")
    domains=sorted({r["dataset"] for r in rows})
    if len(domains)<2:raise ValueError("At least two source datasets required.")
    if out.exists():raise FileExistsError(f"Choose a new output directory; refusing overwrite: {out}")
    out.mkdir(parents=True)
    audit={
        "base_manifest_path":str(base),
        "base_manifest_sha256":hashlib.sha256(base.read_bytes()).hexdigest(),
        "split_seed":a.split_seed,
        "source_validation_fraction_target":.2,
        "source_split_rule":"Source groups only; >=2 groups of each class in train and validation; prefer a split with >=2 complete-positive and >=2 donor-eligible train groups",
        "purge_rule":"Any non-target sample belonging to a conservative group represented in the held-out dataset removed from source train and validation",
        "note":"Fold-specific held-out domain testing, not proof of independently acquired images. Earlier pooled pilots included these datasets. No model performance used during fold construction.",
        "folds":{}
    }
    for domain in domains:
        target=[{**r,"split":"test"} for r in rows if r["dataset"]==domain]
        tid={r["group_id"] for r in target}
        purged=[r for r in rows if r["dataset"]!=domain and r["group_id"] in tid]
        pool=[r for r in rows if r["dataset"]!=domain and r["group_id"] not in tid]
        entry=dict(target=counts(target),source_after_purge=counts(pool),purged_source=counts(purged),
                   manifest_written=False,classification_viable=False,lpfs_viable=False)
        audit["folds"][domain]=entry
        if set(r["label"] for r in target)!={0,1}:
            entry["reason"]="Held-out dataset has only one class; excluded from primary binary LOSO."
            print(f"{domain}: SKIP: {entry['reason']}")
            continue
        tr,va,reason=grouped_source_split(pool,a.split_seed)
        if tr is None:
            entry["reason"]=reason
            print(f"{domain}: SKIP: {reason}")
            continue
        entry["classification_viable"]=True
        entry["train"]=counts(tr)
        entry["validation"]=counts(va)
        entry["reason"]=reason
        entry["lpfs_viable"]=entry["train"]["complete_positive_groups"]>=2 and entry["train"]["eligible_groups"]>=2
        assert not ({r["group_id"] for r in tr}|{r["group_id"] for r in va}) & tid
        assert not {r["group_id"] for r in tr}&{r["group_id"] for r in va}
        assert not any(r["dataset"]==domain for r in tr+va)
        path=out/f"holdout_{domain}.csv"
        write_manifest(path,tr+va+target)
        read_manifest(path)
        entry["manifest_written"]=True
        entry["manifest"]=str(path)
        entry["manifest_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{domain}: train {len(tr)}, validation {len(va)}, target/test {len(target)}, purged source {len(purged)}, LPFS-ready={entry['lpfs_viable']}")
    audit_path=out/"loso_audit.json"
    audit_path.write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print("Audit:",audit_path)
    print("No training or held-out inference performed.")
if __name__=="__main__":main()
