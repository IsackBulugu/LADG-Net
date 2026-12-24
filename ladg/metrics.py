import numpy as np
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,f1_score,precision_score,recall_score,
    matthews_corrcoef,roc_auc_score,average_precision_score,confusion_matrix,brier_score_loss)
from collections import Counter

def measures(y,p,groups=None):
    y=np.array(y,dtype=int);p=np.array(p,dtype=float)
    pred=(p>=.5).astype(int)
    result=dict(n=len(y),accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=[0,1],average="macro",zero_division=0)),
        balanced_accuracy=float(balanced_accuracy_score(y,pred)),precision_disease=float(precision_score(y,pred,zero_division=0)),
        recall_disease=float(recall_score(y,pred,zero_division=0)),specificity=float(recall_score(y,pred,pos_label=0,zero_division=0)),
        mcc=float(matthews_corrcoef(y,pred)),brier=float(brier_score_loss(y,p)),confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())
    result["auroc"]=float(roc_auc_score(y,p)) if len(set(y))==2 else None
    result["average_precision"]=float(average_precision_score(y,p)) if len(set(y))==2 else None
    if groups is not None:
        count=Counter(groups); weights=[1/count[g] for g in groups]
        result.update(n_groups=len(count),group_weighted_macro_f1=float(f1_score(y,pred,labels=[0,1],average="macro",zero_division=0,sample_weight=weights)))
    return result
