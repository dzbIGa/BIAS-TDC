#!/usr/bin/env python3
"""Reproduce the Table 11 controlled within-study comparison."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, matthews_corrcoef, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_DATA=ROOT/'01_dataset_reproducibility'/'BIAS_TDC_dataset_v1.0.csv'
DEFAULT_REPEATED=ROOT/'02_repeated_run_analysis'/'raw_repeated_run_results.csv'

def metrics(y,p):
    pr,rc,f1,_=precision_recall_fscore_support(y,p,average='macro',zero_division=0)
    return {'accuracy':accuracy_score(y,p),'macro_precision':pr,'macro_recall':rc,'macro_f1':f1,'mcc':matthews_corrcoef(y,p)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',default=str(DEFAULT_DATA))
    ap.add_argument('--repeated-results',default=str(DEFAULT_REPEATED))
    ap.add_argument('--output',default=str(Path(__file__).resolve().parent/'generated_baseline_results.csv'))
    ap.add_argument('--models',nargs='+',choices=['linear_svm','random_forest','mlp'],default=['linear_svm','random_forest','mlp'])
    ap.add_argument('--rf-jobs',type=int,default=1,help='Use 1 for maximal determinism; increase for speed if acceptable.')
    args=ap.parse_args()
    dataset=Path(args.dataset)
    if not dataset.exists(): raise FileNotFoundError(f'{dataset} is missing. Run reconstruct_dataset.py first.')
    df=pd.read_csv(dataset)
    features=list(df.columns[5:])
    X=df[features].to_numpy(np.float32)
    names=sorted(df.class_label.unique()); label_map={c:i for i,c in enumerate(names)}
    y=df.class_label.map(label_map).to_numpy(np.int16)
    train=df.split.eq('train').to_numpy(); test=df.split.eq('test').to_numpy()
    Xtr,Xte,ytr,yte=X[train],X[test],y[train],y[test]
    models={
      'linear_svm':('Linear SVM',make_pipeline(StandardScaler(),LinearSVC(C=1.0,class_weight='balanced',max_iter=5000,random_state=2026))),
      'random_forest':('Random Forest',RandomForestClassifier(n_estimators=300,class_weight='balanced_subsample',random_state=2026,n_jobs=args.rf_jobs)),
      'mlp':('Multilayer Perceptron',make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(128,64),activation='relu',solver='adam',learning_rate_init=0.001,batch_size=512,alpha=0.0001,max_iter=100,early_stopping=True,validation_fraction=0.1,n_iter_no_change=8,random_state=2026)))
    }
    rows=[]
    for key in args.models:
        display,model=models[key]; start=time.time(); model.fit(Xtr,ytr); pred=model.predict(Xte); m=metrics(yte,pred); m.update(model=display,runtime_seconds=time.time()-start,source='rerun'); rows.append(m)
        print(display,m,flush=True)
    repeated=pd.read_csv(args.repeated_results)
    g=repeated[(repeated.seed==2026)&(repeated.parameter=='feature_count')&(repeated.parameter_value==25)]
    for _,r in g.iterrows():
        rows.append({'model':r.model,'accuracy':r.accuracy,'macro_precision':r.macro_precision,'macro_recall':r.macro_recall,'macro_f1':r.macro_f1,'mcc':r.mcc,'runtime_seconds':np.nan,'source':'deposited repeated-run result'})
    out=pd.DataFrame(rows)[['model','accuracy','macro_precision','macro_recall','macro_f1','mcc','runtime_seconds','source']]
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); out.to_csv(args.output,index=False,float_format='%.9f')
    print(f'Wrote {args.output}')
if __name__=='__main__': main()
