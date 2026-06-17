#!/usr/bin/env python3
from __future__ import annotations
import hashlib, json, py_compile, tempfile
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
EXP=json.loads((Path(__file__).resolve().parent/'expected_manuscript_values.json').read_text(encoding='utf-8'))

def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(1<<20),b''): h.update(c)
 return h.hexdigest()

def fail(msg): raise AssertionError(msg)

def close(a,b,tol): return abs(float(a)-float(b))<=tol

def main():
 checks=[]
 overs=[(str(p.relative_to(ROOT)),p.stat().st_size) for p in ROOT.rglob('*') if p.is_file() and p.stat().st_size>=EXP['max_individual_file_bytes']]
 if overs: fail(f'Files at or above 25 MB: {overs}')
 checks.append('all individual repository files are below 25,000,000 bytes')
 ds=ROOT/'01_dataset_reproducibility'; meta=json.loads((ds/'dataset_split_manifest.json').read_text())
 with tempfile.TemporaryDirectory() as td:
  out=Path(td)/'dataset.csv'
  with out.open('wb') as dst:
   for i,part in enumerate(meta['parts']):
    with (ds/part['filename']).open('rb') as src:
     h=src.readline()
     if i==0: dst.write(h)
     for line in src: dst.write(line)
  if sha256(out)!=EXP['dataset']['sha256']: fail('dataset reconstructed hash mismatch')
  df=pd.read_csv(out)
 if list(df.shape)!=[EXP['dataset']['rows'],EXP['dataset']['columns']]: fail(f'dataset shape mismatch: {df.shape}')
 if df['split'].value_counts().to_dict()!=EXP['dataset']['splits']: fail('split counts mismatch')
 if df['class_label'].value_counts().to_dict()!=EXP['dataset']['class_counts']: fail('class counts mismatch')
 checks.append('dataset reconstruction, hash, shape, class counts, and split counts verified')
 raw=pd.read_csv(ROOT/'02_repeated_run_analysis'/'raw_repeated_run_results.csv')
 if len(raw)!=660: fail(f'expected 660 repeated-run rows, got {len(raw)}')
 agg=pd.read_csv(ROOT/'02_repeated_run_analysis'/'aggregated_tables_2_8.csv')
 row=agg[(agg.parameter=='feature_count')&(agg.parameter_value==20)&(agg.model=='BIAS+TDC')].iloc[0]
 mapping={'Accuracy':('accuracy_mean','accuracy_sd'),'Macro-precision':('macro_precision_mean','macro_precision_sd'),'Macro-recall':('macro_recall_mean','macro_recall_sd'),'Macro-F1':('macro_f1_mean','macro_f1_sd'),'MCC':('mcc_mean','mcc_sd')}
 for k,(m,s) in mapping.items():
  em,es=EXP['figure2'][k]
  if round(float(row[m]),3)!=em or round(float(row[s]),3)!=es: fail(f'Figure 2 mismatch for {k}')
 checks.append('660 repeated-run rows and Figure 2 values verified')
 stats=pd.read_csv(ROOT/'02_repeated_run_analysis'/'wilcoxon_results.csv')
 if [round(x,8) for x in stats.holm_adjusted_p.tolist()] != [round(x,8) for x in EXP['wilcoxon_adjusted_p']]: fail('Wilcoxon values mismatch')
 checks.append('Wilcoxon/Holm values verified')
 b=pd.read_csv(ROOT/'03_blockchain_benchmark'/'blockchain_benchmark_results.csv')
 if [round(x,3) for x in b.effective_throughput_tps.tolist()] != [round(x,3) for x in EXP['table9_throughput']]: fail('Table 9 mismatch')
 checks.append('Table 9 blockchain values verified')
 # Table 10 ablation summary
 a=pd.read_csv(ROOT/'07_component_ablation_analysis'/'ablation_summary.csv')
 for module,vals in EXP['table10_ablation'].items():
  r=a[a.module_removed==module]
  if r.empty: fail(f'Table 10 missing {module}')
  r=r.iloc[0]
  tol=1e-9 if module not in {'GA','PSO'} else 1e-12
  if not close(r.full_mean,vals['full_mean'],tol) or not close(r.ablated_mean,vals['ablated_mean'],tol): fail(f'Table 10 mismatch for {module}')
 checks.append('Table 10 component-ablation values verified')
 # Table 11 baseline
 t=pd.read_csv(ROOT/'06_baseline_comparison'/'baseline_results_table11.csv')
 for _,r in t.iterrows():
  vals=[round(float(r[c]),3) for c in ['accuracy','macro_precision','macro_recall','macro_f1','mcc']]
  if vals != [round(float(x),3) for x in EXP['table11'][r.model]]: fail(f'Table 11 mismatch for {r.model}')
 checks.append('Table 11 baseline values verified')
 # Figure 3
 auc=pd.read_csv(ROOT/'08_multiclass_diagnostics'/'roc_auc_by_seed.csv')
 if not close(auc.macro_auc_ovr.mean(),EXP['figure3']['macro_auc_mean'],1e-8): fail('Figure 3 macro AUC mismatch')
 if not close(auc.macro_auc_ovr.std(ddof=1),EXP['figure3']['macro_auc_sd'],1e-8): fail('Figure 3 macro AUC SD mismatch')
 if not close(auc.weighted_auc_ovr.mean(),EXP['figure3']['weighted_auc_mean'],1e-8): fail('Figure 3 weighted AUC mismatch')
 if not close(auc.micro_auc_ovr.mean(),EXP['figure3']['micro_auc_mean'],1e-8): fail('Figure 3 micro AUC mismatch')
 cm=pd.read_csv(ROOT/'08_multiclass_diagnostics'/'confusion_matrix_row_normalized.csv',index_col=0)
 for got,key in [(cm.loc['Reconnaissance','Reconnaissance'],'recon_recall'),(cm.loc['Benign','Benign'],'benign_recall'),(cm.loc['MitM','MitM'],'mitm_recall'),(cm.loc['MitM','Benign'],'mitm_to_benign')]:
  if not close(got,EXP['figure3'][key],0.001): fail(f'Figure 3 confusion value mismatch: {key}')
 checks.append('Figure 3 ROC/AUC and confusion-matrix values verified')
 inf=pd.read_csv(ROOT/'05_inference_benchmark'/'inference_benchmark_results.csv')
 combo=inf[inf.model=='BIAS+TDC'].sort_values('batch_size')
 if [round(x,3) for x in combo.mean_latency_ms] != [0.080,0.169,0.430,1.568]: fail('inference mean mismatch')
 if [round(x,3) for x in combo.sd_latency_ms] != [0.022,0.027,0.060,0.093]: fail('inference SD mismatch')
 if [round(x,3) for x in combo.p95_latency_ms] != [0.117,0.221,0.521,1.760]: fail('inference p95 mismatch')
 checks.append('inference benchmark manuscript values verified')
 scripts=list(ROOT.rglob('*.py'))
 with tempfile.TemporaryDirectory() as compile_dir:
  for i,p in enumerate(scripts): py_compile.compile(str(p),cfile=str(Path(compile_dir)/f'{i}.pyc'),doraise=True)
 checks.append(f'{len(scripts)} Python scripts compiled successfully')
 bad=[]
 for p in ROOT.rglob('*'):
  if p.is_file() and p.suffix.lower() in {'.py','.md','.txt','.json','.yaml','.yml','.cff'}:
   text=p.read_text(encoding='utf-8',errors='ignore')
   forbidden='/'+'mnt'+'/data/'
   if forbidden in text: bad.append(str(p.relative_to(ROOT))+': hardcoded sandbox path')
 if bad: fail('stale/nonportable strings: '+str(bad))
 checks.append('no hardcoded sandbox paths in text/code files')
 print('PACKAGE VERIFICATION PASSED')
 for c in checks: print('[OK]',c)
if __name__=='__main__': main()
