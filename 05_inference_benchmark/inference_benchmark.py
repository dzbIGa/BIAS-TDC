from __future__ import annotations
import math, time, json, platform, csv, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits, threadpool_info

PACKAGE_ROOT=Path(__file__).resolve().parents[1]
DATASET=PACKAGE_ROOT/'01_dataset_reproducibility'/'BIAS_TDC_dataset_v1.0.csv'
OUT=Path(__file__).resolve().parent/'generated_results'
OUT.mkdir(exist_ok=True)
FEATURE_RANKING=['unique_dst_count','failed_auth_count','connection_state_score','retransmission_rate','inbound_outbound_ratio','flow_bytes','dst_port','flag_syn','packets_per_second','mean_interarrival_ms','transmission_interval_s','std_interarrival_ms','bytes_per_packet','packet_size_bytes','packet_count','byte_rate_bps','payload_entropy','latency_s','flag_psh','flag_ack','connection_duration_s','protocol_udp','protocol_tcp','flag_rst','src_port']

def standardize_fit(A):
    mu=A.mean(0,dtype=np.float64).astype(np.float32); sd=A.std(0,dtype=np.float64).astype(np.float32); sd=np.where(sd<1e-8,1.0,sd).astype(np.float32); return mu,sd

def standardize_apply(A,mu,sd): return ((A-mu)/sd).astype(np.float32)

def weighted_ridge(Z,y,lam,C=10):
    counts=np.bincount(y,minlength=C).astype(np.float64); class_weight=len(y)/(C*counts); sw=class_weight[y].astype(np.float32); Y=np.eye(C,dtype=np.float32)[y]
    G=Z.T@(Z*sw[:,None])+lam*np.eye(Z.shape[1],dtype=np.float32); R=Z.T@(Y*sw[:,None]); return np.linalg.solve(G.astype(np.float64),R.astype(np.float64)).astype(np.float32)

class BIASReservoir:
    def __init__(self, seed, hidden=48, lam=3.0, steps=5): self.seed=seed; self.hidden=hidden; self.lam=lam; self.steps=steps
    def fit(self,X,y):
        self.mu,self.sd=standardize_fit(X); A=standardize_apply(X,self.mu,self.sd); d=A.shape[1]; self.in_dim=math.ceil(d/self.steps); pad=self.steps*self.in_dim-d
        if pad: A=np.pad(A,((0,0),(0,pad)))
        rng=np.random.default_rng(self.seed); self.Win=rng.normal(0,.45,(self.in_dim,self.hidden)).astype(np.float32); Wr=rng.normal(0,1,(self.hidden,self.hidden)).astype(np.float32)
        eig=max(abs(np.linalg.eigvals(Wr.astype(np.float64)))); self.Wr=(Wr*(.72/float(eig))).astype(np.float32); self.bias=rng.uniform(-.2,.2,self.hidden).astype(np.float32); self.orig_d=d
        Z=self._transform_standardized(A); self.beta=weighted_ridge(Z,y,self.lam); return self
    def _transform_standardized(self,A):
        q=A.reshape(len(A),self.steps,self.in_dim); h=np.zeros((len(A),self.hidden),np.float32); hs=[]
        for t in range(self.steps): h=np.tanh(q[:,t]@self.Win+h@self.Wr+self.bias); hs.append(h)
        hm=np.mean(np.stack(hs),axis=0); return np.concatenate([A,h,hm,np.ones((len(A),1),np.float32)],axis=1)
    def predict_proba(self,X):
        A=standardize_apply(X,self.mu,self.sd); pad=self.steps*self.in_dim-self.orig_d
        if pad: A=np.pad(A,((0,0),(0,pad)))
        return softmax(self._transform_standardized(A)@self.beta,axis=1)

class TDCRVFL:
    def __init__(self, seed, hidden=96, lam=3.0): self.seed=seed; self.hidden=hidden; self.lam=lam
    def fit(self,X,y):
        self.mu,self.sd=standardize_fit(X); A=standardize_apply(X,self.mu,self.sd); rng=np.random.default_rng(self.seed+100000); d=A.shape[1]
        self.W=rng.normal(0,1/np.sqrt(d),(d,self.hidden)).astype(np.float32); self.bias=rng.uniform(-1,1,self.hidden).astype(np.float32); Z=self._transform_standardized(A); self.beta=weighted_ridge(Z,y,self.lam); return self
    def _transform_standardized(self,A): return np.concatenate([A,np.tanh(A@self.W+self.bias),np.ones((len(A),1),np.float32)],axis=1)
    def predict_proba(self,X):
        A=standardize_apply(X,self.mu,self.sd); return softmax(self._transform_standardized(A)@self.beta,axis=1)

print('Loading...')
if not DATASET.exists():
    raise FileNotFoundError(f'{DATASET} is missing. Run 01_dataset_reproducibility/reconstruct_dataset.py first.')
df=pd.read_csv(DATASET)
feature_cols=list(df.columns[5:]); idx=np.array([feature_cols.index(c) for c in FEATURE_RANKING[:20]])
class_names=sorted(df.class_label.unique()); mp={c:i for i,c in enumerate(class_names)}; y=df.class_label.map(mp).to_numpy(np.int16); X=df[feature_cols].to_numpy(np.float32)[:,idx]; split=df.split.to_numpy(); tr=split=='train'; va=split=='validation'; te=split=='test'
Xtr,Xv,Xte=X[tr],X[va],X[te]; ytr,yv=y[tr],y[va]

with threadpool_limits(limits=1):
    b=BIASReservoir(2026).fit(Xtr,ytr); t=TDCRVFL(2026).fit(Xtr,ytr)
    pbv=b.predict_proba(Xv); ptv=t.predict_proba(Xv)
    # reuse weight 0.5 if not evaluating metrics; choose a deterministic best-ish weight through accuracy for benchmark setup
    # timing is insensitive to the chosen scalar weight.
    w=0.5
    rng=np.random.default_rng(2026)
    rows=[]
    for n in [1,64,256,1024]:
        reps={1:1000,64:500,256:300,1024:150}[n]
        # preselect fixed batches so random selection is not timed
        batches=[Xte[rng.integers(0,len(Xte),size=n)] for _ in range(reps+20)]
        def run_bias(A): return b.predict_proba(A).argmax(1)
        def run_tdc(A): return t.predict_proba(A).argmax(1)
        def run_combo(A):
            pb=b.predict_proba(A); pt=t.predict_proba(A); return (w*pb+(1-w)*pt).argmax(1)
        for name,fn in [('BIAS',run_bias),('TDC',run_tdc),('BIAS+TDC',run_combo)]:
            for A in batches[:20]: fn(A)
            vals=[]
            for A in batches[20:]:
                s=time.perf_counter_ns(); fn(A); e=time.perf_counter_ns(); vals.append((e-s)/1e6)
            arr=np.asarray(vals)
            rows.append(dict(model=name,batch_size=n,repetitions=reps,mean_latency_ms=arr.mean(),sd_latency_ms=arr.std(ddof=1),median_latency_ms=np.median(arr),p95_latency_ms=np.quantile(arr,.95),per_flow_us=arr.mean()*1000/n,throughput_flows_s=n/(arr.mean()/1000)))
    pd.DataFrame(rows).to_csv(OUT/'inference_benchmark_results.csv',index=False,float_format='%.9f')

env={'python':platform.python_version(),'numpy':np.__version__,'scipy':__import__('scipy').__version__,'pandas':pd.__version__,'platform':platform.platform(),'machine':platform.machine(),'processor':platform.processor(),'logical_cpus':os.cpu_count(),'thread_limit':1,'feature_count':20,'seed':2026,'training_records':int(tr.sum()),'validation_records':int(va.sum()),'testing_records':int(te.sum()),'timing_method':'time.perf_counter_ns; model preprocessing, probability computation, fusion, and argmax included; batch construction excluded','threadpool_info':threadpool_info()}
(OUT/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
(OUT/'README.md').write_text('''# BIAS+TDC inference benchmark v1.0\n\nSingle-thread CPU timing of the reconstructed reference implementation with 20 input features and seed 2026. Each model was warmed up for 20 iterations. Reported latency includes normalization, model forward inference, probability computation, and class selection; BIAS+TDC additionally includes probability fusion. Batch sampling and disk I/O were excluded. The original author implementation was unavailable, so these timings apply only to the deposited reconstructed reference implementation.\n''',encoding='utf-8')
print(pd.read_csv(OUT/'inference_benchmark_results.csv').to_string(index=False))
print(json.dumps(env,indent=2)[:2500])
