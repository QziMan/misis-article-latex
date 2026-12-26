"""Known-probability benchmark. Use true risks for evaluation only."""
from pathlib import Path
import csv
from math import sqrt
import numpy as np
from experiment import DATA, OUT, HORIZONS, SCENARIOS, METHODS, unpack, cox, logit
def true_risk(xt,h,scenario):
    z,m = xt.T
    exposure = h if scenario=='constant' else np.where(
         m==0,h,2*min(h,14)+3/17*max(0,h-14))
    return -np.expm1(-.016*np.exp(-.65*z+.35*m)*exposure)

def main():
    with np.load(DATA/'subscriptions.npz',allow_pickle=False) as pack:
        rows, seeds=pack['rows'][1:],pack['seeds'][1:]
    measures = ['brier','brier_expected','mse_risk','noise','bias_other','bias_monthly','true_other','true_monthly','expected_hits','optimal_expected_hits','bias_all','true_all']
    records=[]
    lookup={}
    with (OUT/'runs.csv').open() as f:
        for r in csv.DictReader(f):
            lookup[r['scenario'],int(r['seed']),int(r['horizon']),r['method']]=float(r['brier'])
    for s in SCENARIOS:
        for seed, batch in zip(seeds,rows):
            x,t,c,xt,tt=unpack(batch,s)
            full=cox(x,t,c,xt,HORIZONS)
            for h,p in zip(HORIZONS,full):
                short=np.minimum(c,h)
                keep=c>=h
                ph=cox(x,t,short,xt,[h])[0]
                pc=cox(x[keep],t[keep],short[keep],xt,[h])[0] if not keep.all() else ph
                q=true_risk(xt,h,s)
                if h==31:
                    np.testing.assert_array_equal(q,true_risk(xt,h,'constant'))
                best=np.sort(q)[-30:].sum()
                noise=np.mean(q*(1-q))
                m=xt[:,1]==1
                for model,fit in zip(METHODS,[logit(x,t,c,xt,h),p,ph,pc]):
                    err=fit-q
                    brier=np.mean((fit-(tt<=h))**2)
                    assert abs(brier-lookup[s,seed,h,model])<1e-10
                    mse=np.mean(err**2)
                    assert abs(noise+mse-np.mean(q*(1-fit)**2+(1-q)*fit**2))<1e-12
                    expected_hits=q[np.argsort(-fit,kind='stable')[:30]].sum()
                    assert expected_hits<=best+1e-12
                    records.append([s,seed,h,model,brier,noise+mse,mse,noise,
                            err[~m].mean(),err[m].mean(),q[~m].mean(),q[m].mean(),expected_hits,best,err.mean(),q.mean()])
    with (OUT/'diagnostic_runs.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scenario','seed','horizon','method',*measures])
        w.writerows(records)
    t=np.asarray([r[4:] for r in records]).reshape(len(SCENARIOS),len(seeds),len(HORIZONS),len(METHODS),-1)
    with (OUT/'diagnostics.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scenario','horizon','method',*measures,*['mcse_'+k for k in measures]])
        for i,s in enumerate(SCENARIOS):
            for j,h in enumerate(HORIZONS):
                for k,model in enumerate(METHODS):
                    a=t[i,:,j,k,:]
                    w.writerow([s,h,model,*a.mean(axis=0),*np.std(a,axis=0,ddof=1)/sqrt(len(seeds))])
    with (OUT/'diagnostic_pairs.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scenario','horizon','method_A','method_B','metric','mean_A_minus_B','mcse'])
        for i,s in enumerate(SCENARIOS):
            for j,h in enumerate(HORIZONS):
                for k,l in [(0,1),(0,3),(3,2),(2,1),(0,2)]:
                    a=t[i,:,j,k,:]-t[i,:,j,l,:]
                    for name,v in zip(measures,a.T):
                        w.writerow([s,h,METHODS[k],METHODS[l],name,np.mean(v),np.std(v,ddof=1)/sqrt(len(seeds))])
    print('Checked observed and expected Brier scores for',len(records),'fits.')
if __name__=='__main__':
    main()
