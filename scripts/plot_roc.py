"""Plot image-level ROC curves from saved per-image predictions, no retraining."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve,roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",required=True,type=Path)
    p.add_argument("--prefix",choices=["eval_main","eval_catas","eval_loso_github_arecanut","eval_loso_leaf_spot_v2"],required=True)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    models={"resnet50":"ResNet50","ladg":"LADG-Net"}
    fig,ax=plt.subplots(figsize=(5.5,4.6),layout="constrained")
    grid=np.linspace(0,1,201);reference=None
    for model,label in models.items():
        curves=[]; scores=[]
        for seed in range(42,47):
            pred=pd.read_csv(a.runs/f"{a.prefix}_{model}_seed{seed}"/"predictions.csv",dtype={"image_id":str,"group_id":str})
            pred=pred.sort_values("image_id")
            if pred.image_id.duplicated().any():raise ValueError("Duplicate prediction IDs")
            identities=pred[["image_id","group_id","label"]].reset_index(drop=True)
            if reference is None:reference=identities
            elif not reference.equals(identities):raise ValueError("Evaluation sample/label mismatch")
            if not pred.prob_disease.between(0,1).all():raise ValueError("Invalid prediction probabilities")
            fpr,tpr,_=roc_curve(pred.label,pred.prob_disease)
            curves.append(np.interp(grid,fpr,tpr))
            scores.append(roc_auc_score(pred.label,pred.prob_disease))
        avg=np.mean(curves,axis=0)
        sd=np.std(curves,axis=0,ddof=1)
        line,=ax.plot(grid,avg,label=f"{label} (AUC {np.mean(scores):.3f} ± {np.std(scores,ddof=1):.3f})")
        ax.fill_between(grid,np.clip(avg-sd,0,1),np.clip(avg+sd,0,1),alpha=.12,color=line.get_color())
    ax.plot([0,1],[0,1],"--",color="0.5",lw=1)
    ax.set(xlabel="False positive rate",ylabel="True positive rate",xlim=(0,1),ylim=(0,1))
    ax.legend(loc="lower right",fontsize=8)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.out,dpi=350)
    plt.close(fig)
if __name__=="__main__":
    main()
