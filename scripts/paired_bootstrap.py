"""Paired group-bootstrap macro-F1 difference; one pair of matched evaluations."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

def main():
    p=argparse.ArgumentParser();p.add_argument("baseline",type=Path);p.add_argument("proposed",type=Path);p.add_argument("--n",type=int,default=2000);p.add_argument("--seed",type=int,default=42);a=p.parse_args()
    x=pd.read_csv(a.baseline,dtype={"image_id":str,"group_id":str});y=pd.read_csv(a.proposed,dtype={"image_id":str,"group_id":str})
    if x.image_id.duplicated().any() or y.image_id.duplicated().any() or set(x.image_id)!=set(y.image_id):raise ValueError("Predictions must cover identical unique image IDs")
    z=x.merge(y,on="image_id",suffixes=("_a","_b"),validate="one_to_one")
    if not (z.label_a.eq(z.label_b)&z.group_id_a.eq(z.group_id_b)).all():raise ValueError("Mismatched labels/groups")
    groups=[g.index.to_numpy() for _,g in z.groupby("group_id_a")]
    true=z.label_a.to_numpy();aa=z.prediction_a.to_numpy();bb=z.prediction_b.to_numpy()
    def delta(ix):return f1_score(true[ix],bb[ix],labels=[0,1],average="macro",zero_division=0)-f1_score(true[ix],aa[ix],labels=[0,1],average="macro",zero_division=0)
    rng=np.random.default_rng(a.seed);values=[]
    for _ in range(a.n):
        idx=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))])
        if len(np.unique(true[idx]))==2:values.append(delta(idx))
    if len(values)<100:raise ValueError("Too few valid two-class group bootstrap replicates")
    print(json.dumps(dict(delta_macro_f1=float(delta(np.arange(len(z)))),confidence_interval_95=np.percentile(values,[2.5,97.5]).tolist(),n_groups=len(groups),valid_bootstraps=len(values),requested_bootstraps=a.n),indent=2))
if __name__=="__main__":main()
