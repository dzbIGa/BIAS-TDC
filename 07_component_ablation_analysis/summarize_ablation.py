#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent

def mean_sd(s):
    return float(s.mean()), float(s.std(ddof=1))

rows=[]
woa=pd.read_csv(ROOT/'woa_ablation_raw.csv')
for module, full_v, off_v in [('WOA','WOA_on_20_features','WOA_off_25_features')]:
    fm,fs=mean_sd(woa.loc[woa.variant==full_v,'macro_f1'])
    am,asd=mean_sd(woa.loc[woa.variant==off_v,'macro_f1'])
    rows.append((module,'Threat classification','Macro-F1',fm,fs,am,asd,am-fm,100*(am-fm)/fm))
cso=pd.read_csv(ROOT/'cso_ablation_raw.csv')
fm,fs=mean_sd(cso.loc[cso.variant=='CSO_on','macro_f1'])
am,asd=mean_sd(cso.loc[cso.variant=='CSO_off','macro_f1'])
rows.append(('CSO','Threat classification','Macro-F1',fm,fs,am,asd,am-fm,100*(am-fm)/fm))
gp=pd.read_csv(ROOT/'ga_pso_ablation_raw.csv')
fm,fs=mean_sd(gp.loc[gp.variant=='GA_PSO_hybrid','energy_j'])
for module,var in [('GA','PSO_only_GA_removed'),('PSO','GA_only_PSO_removed')]:
    am,asd=mean_sd(gp.loc[gp.variant==var,'energy_j'])
    rows.append((module,'Cluster-head optimization','Energy loss (J/round)',fm,fs,am,asd,am-fm,100*(am-fm)/fm))
# Blockchain and AI rows are deterministic module-disable checks reported in the manuscript.
rows.append(('Blockchain','Ledger protection','Ledger-committed validated transactions (%)',100.0,0.0,0.0,0.0,-100.0,-100.0))
rows.append(('AI','Threat classification','BIAS+TDC macro-F1',0.734,0.004,0.079,0.0,-0.655,-89.23705722))
out=pd.DataFrame(rows,columns=['module_removed','subsystem','metric','full_mean','full_sd','ablated_mean','ablated_sd','absolute_change','relative_change_percent'])
out.to_csv(ROOT/'ablation_summary_regenerated.csv',index=False)
print(out.to_string(index=False))
