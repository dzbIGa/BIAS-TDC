#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
auc=pd.read_csv(ROOT/'roc_auc_by_seed.csv')
cm=pd.read_csv(ROOT/'confusion_matrix_row_normalized.csv',index_col=0)
for col in ['macro_auc_ovr','weighted_auc_ovr','micro_auc_ovr']:
    print(f"{col}: {auc[col].mean():.6f} ± {auc[col].std(ddof=1):.6f}")
print(f"Reconnaissance recall: {100*cm.loc['Reconnaissance','Reconnaissance']:.1f}%")
print(f"Benign recall: {100*cm.loc['Benign','Benign']:.1f}%")
print(f"MitM recall: {100*cm.loc['MitM','MitM']:.1f}%")
print(f"MitM→Benign: {100*cm.loc['MitM','Benign']:.1f}%")
