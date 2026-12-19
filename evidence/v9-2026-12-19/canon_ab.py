#!/usr/bin/env python3
# Canonical T28 MP-share estimator: sigma2 = mean(eigenvalues) after trimming top-5%
# (k=int(0.05*d)) of the descending spectrum; edge = sigma2*(1+sqrt(d/n))^2;
# share = %eigenvalues above edge. Reproduces t28_v4_final.json + idxsplit.json exactly.
# NOT the same as spectra.py's iterative bulk-fit (different, much lower sigma2 -> inflated frac).
import sys, json, pickle
import numpy as np
def canon(m):
    X=m[np.any(m!=0,axis=1)].astype(np.float64); Xc=X-X.mean(axis=0)
    n,d=Xc.shape
    C=Xc.T@Xc/max(1,n-1)
    ev=np.clip(np.linalg.eigvalsh(C)[::-1],0,None)
    k=int(0.05*d)
    sig2=float(ev[k:].mean()); edge=sig2*(1+np.sqrt(d/n))**2
    return dict(d=d,n=n,sigma2=sig2,mp_edge=edge,share=round(100*float((ev>edge).mean()),2),
                sig_energy=round(100*float(ev[ev>edge].sum()/ev.sum()),2),
                noise_energy=round(100*float(ev[ev<=edge].sum()/ev.sum()),2),
                cond=round(float(ev[0]/ev[d-1]),2))
if __name__=='__main__':
    p=pickle.load(open(sys.argv[1],'rb')); out={}
    for il in sorted(p.get('csa',{})): out[f'CSA_il{il}']=canon(p['csa'][il]); out[f'KV512_CSA_il{il}']=canon(p['csa'][il][:,:512]); out[f'IDX_CSA_il{il}']=canon(p['csa'][il][:,512:640])
    for il in sorted(p.get('hca',{})): out[f'HCA_il{il}']=canon(p['hca'][il]); out[f'IDX_HCA_il{il}']=canon(p['hca'][il][:,512:640])
    for il in sorted(p.get('swa_K',{})): out[f'RAW_il{il}']=canon(p['swa_K'][il])
    print(json.dumps(out,indent=1,ensure_ascii=False))
