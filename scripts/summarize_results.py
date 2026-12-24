"""Reproduce multi-seed tables from the original recorded result ZIP archives.

Writes aggregate scalar metrics only, without machine paths, image identifiers,
image filenames, private data, checkpoints or individual image predictions.
CATAS group F1 uses the original two-level stem-then-group probability mean.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import statistics
import zipfile
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "auroc", "average_precision",
           "precision_disease", "recall_disease", "specificity", "mcc", "brier",
           "group_weighted_macro_f1", "point_hit", "laer", "lac", "catas_group_macro_f1",
           "catas_group_auroc")
SEEDS = set(range(42,47))

def read_entries(z):
    out={}
    for member in z.namelist():
        key=member.replace("\\","/")
        if key in out:
            raise ValueError(f"Duplicate archive entry: {key}")
        out[key]=member
    return out

def name_to_domain(name):
    if name.startswith("eval_catas_"):
        return "CATAS"
    if name.startswith(("eval_main_", "eval_ablation_")):
        return "Public"
    for domain in ("github_arecanut","leaf_spot_v2"):
        if name.startswith("eval_loso_"+domain+"_"):
            return "LOSO_"+domain
    raise ValueError(f"Unexpected run: {name}")

def group_metrics(pred, members):
    """Unweighted mean across original filename stem means within each group."""
    m=members.loc[members.selection.eq("retained"),["image_id","group_id","label","original_stem"]]
    if m.image_id.duplicated().any() or pred.image_id.duplicated().any() or set(m.image_id)!=set(pred.image_id):
        raise ValueError("CATAS predictions must cover retained unique IDs")
    z=pred[["image_id","group_id","label","prob_disease"]].merge(m,on="image_id",suffixes=("","_m"),validate="one_to_one")
    if not (z.label.eq(z.label_m)&z.group_id.eq(z.group_id_m)).all():
        raise ValueError("CATAS labels/groups inconsistent")
    if not np.isfinite(z.prob_disease).all() or not z.prob_disease.between(0,1).all():
        raise ValueError("Invalid probabilities")
    if z.groupby("group_id").label.nunique().max()!=1:
        raise ValueError("Group is not single-label")
    stem=z.groupby(["group_id","label","original_stem"],as_index=False).prob_disease.mean()
    g=stem.groupby(["group_id","label"],as_index=False).prob_disease.mean()
    return dict(catas_group_macro_f1=float(f1_score(g.label,g.prob_disease>=.5,labels=[0,1],average="macro",zero_division=0)),
                catas_group_auroc=float(roc_auc_score(g.label,g.prob_disease)))

def collect(archives):
    members=None
    for path in archives:
        with zipfile.ZipFile(path) as z:
            for key, n in read_entries(z).items():
                if key.endswith("catas_grouped.members.csv"):
                    candidate=pd.read_csv(io.BytesIO(z.read(n)),dtype={"image_id":str,"group_id":str})
                    if members is not None and not candidate.equals(members):
                        raise ValueError("Conflicting CATAS membership files")
                    members=candidate
    rows=[]; seen=set()
    for path in archives:
        with zipfile.ZipFile(path) as z:
            entries=read_entries(z)
            for key,n in sorted(entries.items()):
                if not key.startswith("eval_") or not key.endswith("/metrics.json"):
                    continue
                name=key.rsplit("/",1)[0]; metrics=json.loads(z.read(n))
                domain=name_to_domain(name)
                model=metrics["model"]; seed=int(metrics["seed"])
                k=(domain,model,seed)
                if k in seen:raise ValueError(f"Duplicated evaluation {k}")
                seen.add(k)
                if not name.endswith(f"_{model}_seed{seed}"):
                    raise ValueError(f"Run path/metadata mismatch: {name}")
                row={"domain":domain,"model":model,"seed":seed,
                     **{k:metrics.get(k) for k in ("n","n_groups","n_parameters","best_epoch","localization_annotated_n","training_manifest_sha256","evaluation_manifest_sha256",*METRICS)}}
                if domain=="CATAS":
                    if members is None:raise ValueError("Missing CATAS member table")
                    pred=pd.read_csv(io.BytesIO(z.read(entries[name+"/predictions.csv"])),dtype={"image_id":str,"group_id":str})
                    row.update(group_metrics(pred,members))
                rows.append(row)
    if not rows: raise ValueError("No recorded evaluations")
    return sorted(rows,key=lambda r:(r["domain"],r["model"],r["seed"]))

def summarize(rows):
    expected={"Public":{"resnet50","ladg","mlr","mixstyle_cons","lpfs_nocons","stats_only","protect_only","random_protection"},
              "CATAS":{"resnet50","ladg","mlr","mixstyle_cons","lpfs_nocons","stats_only","protect_only","random_protection"},
              "LOSO_github_arecanut":{"resnet50","ladg"},"LOSO_leaf_spot_v2":{"resnet50","ladg"}}
    groups={}
    for r in rows:groups.setdefault((r["domain"],r["model"]),[]).append(r)
    if set(groups)!={(d,m) for d,models in expected.items() for m in models}:
        raise ValueError("Incomplete or unexpected paper experiment set")
    result=[]
    for (domain,model),runs in sorted(groups.items()):
        if {r["seed"] for r in runs}!=SEEDS or len(runs)!=5:raise ValueError(f"Incomplete seeds: {domain}/{model}")
        for key in ("n","n_groups","evaluation_manifest_sha256","training_manifest_sha256"):
            if len({r[key] for r in runs})!=1:raise ValueError(f"Unmatched runs: {domain}/{model}/{key}")
        for metric in METRICS:
            values=[r[metric] for r in runs if r[metric] is not None]
            if not values:continue
            if len(values)!=5:raise ValueError(f"Incomplete metric: {domain}/{model}/{metric}")
            result.append(dict(domain=domain,model=model,metric=metric,n_seeds=5,mean=statistics.mean(values),sample_sd=statistics.stdev(values)))
    for domain in expected:
        for key in ("n","n_groups","evaluation_manifest_sha256","training_manifest_sha256"):
            if len({r[key] for r in rows if r["domain"]==domain})!=1:
                raise ValueError(f"Models evaluated on mismatched manifests: {domain}/{key}")
    return result

def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives",nargs="+",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    rows=collect(a.archives);summary=summarize(rows)
    a.out.mkdir(parents=True,exist_ok=False)
    write_csv(a.out/"per_seed_metrics.csv",rows)
    write_csv(a.out/"summary_metrics.csv",summary)
    lookup={(r["domain"],r["model"],r["metric"]):r for r in summary}
    def pc(domain,model,metric):
        r=lookup[(domain,model,metric)]
        return f"{r['mean']*100:.2f} ± {r['sample_sd']*100:.2f}"
    table=[]
    for m in ("resnet50","mlr","mixstyle_cons","lpfs_nocons","stats_only","protect_only","random_protection","ladg"):
        table.append(dict(model=m,public_macro_f1=pc("Public",m,"macro_f1"),public_auroc=pc("Public",m,"auroc"),
                          catas_macro_f1=pc("CATAS",m,"macro_f1"),catas_auroc=pc("CATAS",m,"auroc"),
                          catas_group_macro_f1=pc("CATAS",m,"catas_group_macro_f1")))
    write_csv(a.out/"table_ablation_percent.csv",table)
    (a.out/"provenance.json").write_text(json.dumps({"archives":[{"filename":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in a.archives],
        "evaluations":len(rows),"seeds":sorted(SEEDS),"summary":"Arithmetic mean and sample standard deviation across seeds; group F1 uses a mean of stem means at fixed threshold 0.5.","scale":"Raw metrics in [0,1] except MCC [-1,1], LAC ratio and integer counts; table_ablation_percent is percent."},indent=2))
    print(f"Wrote {len(rows)} evaluations and {len(summary)} aggregated metric rows.")
if __name__=="__main__":
    main()
