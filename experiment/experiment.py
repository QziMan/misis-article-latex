"""Reproduce the Monte Carlo experiment, Python 3.13 + NumPy. No subscriber data."""
from pathlib import Path
import numpy as np
import csv
from math import sqrt

OUT = Path(__file__).resolve().parent
HORIZONS = [7, 14, 30, 31]
METHODS = ['Logit', 'Cox', 'Cox_H', 'Cox_complete_H']
METRICS = ['auc', 'brier', 'hits', 'mean_p']
REPS = 1000

SCENARIOS = ['constant','early']
DATA = OUT.parent/'data'
FIELDS = ['z','m','c','day_constant','day_early']
DTYPE = np.dtype([('z','<f8'),('m','i1'),('c','i1'),('day_constant','<i4'),('day_early','<i4')])

def sample(rng, n, train):
    z = rng.normal(size=n)
    m = rng.binomial(1, .5, n)
    hazard = .016 * np.exp(-.65*z + .35*m)
    u = rng.exponential(1/hazard)
    # Same latent draw in both scenarios. At day 31 the integrated hazards agree.
    v = np.where(m==0, u, np.where(u<=28, u/2, 14+(u-28)*17/3))
    c = rng.integers(7,61,n) if train else np.full(n,31)
    row = np.empty(n, dtype=DTYPE)
    row['z'],row['m'],row['c'] = z,m,c
    row['day_constant'],row['day_early'] = np.ceil(u),np.ceil(v)
    return row

def generate(seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([sample(rng,900,True),sample(rng,300,False)])

def generate_all():
    DATA.mkdir(exist_ok=True)
    seeds = np.array([42,*range(1000,1000+REPS)])
    rows = np.stack([generate(seed) for seed in seeds])
    assert np.array_equal(rows['day_constant']<=31, rows['day_early']<=31)
    np.savez_compressed(DATA/'subscriptions.npz',seeds=seeds,rows=rows)
    with (DATA/'control.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['row_id','subset',*FIELDS])
        for i,row in enumerate(rows[0]):
            writer.writerow([i+1, 'train' if i<900 else 'test', *row.tolist()])
    return seeds,rows

def unpack(rows,scenario):
    x = np.column_stack((rows['z'],rows['m']))
    t = rows['day_'+scenario].astype(int)
    return x[:900],t[:900],rows['c'][:900].astype(int),x[900:],t[900:]

def logit(x, t, c, xt, h):
    # Eligibility depends only on planned follow-up, not on the outcome.
    eligible = c >= h
    a = np.column_stack((np.ones(len(t)), x))[eligible]
    y = (t[eligible] <= h).astype(float)
    beta = np.zeros(3)
    for _ in range(50):
        p = 1/(1+np.exp(-a@beta))
        info = a.T @ ((p*(1-p))[:, None]*a)
        step = np.linalg.solve(info, a.T@(y-p))
        beta += step
        if abs(step).max() < 1.e-10:
            break
    else:
        raise RuntimeError('logit did not converge')
    return 1/(1+np.exp(-beta[0]-xt@beta[1:]))

def cox(x, t, c, xt, horizons):
    # Breslow approximation for events on the same day. At risk up to and
    # including the last observed day, with a recorded event taking priority.
    d = np.minimum(t,c)
    event = t <= c
    n = max(int(d.max()),max(horizons))+1
    counts = np.bincount(d[event],minlength=n)
    target = x[event].sum(axis=0)
    z, m = x.T
    beta = np.zeros(2)
    def risk(w):
        return np.bincount(d,weights=w,minlength=n)[::-1].cumsum()[::-1]
    def baseline(w):
        return np.divide(counts, w, out=np.zeros(n), where=w>0)
    for _ in range(50):
        w = np.exp(x @ beta)
        r = risk(w)
        b = baseline(r)
        wz, wm = w*z, w*m
        rz, rm = risk(wz), risk(wm)
        avg = np.stack((rz,rm))/np.where(r>0,r,1)
        grad = target - avg@counts
        cross = b@risk(wz*m)
        info = np.array([[b@risk(wz*z),cross],[cross,b@rm]])-(avg*counts)@avg.T
        step = np.linalg.solve(info, grad)
        beta += step
        if abs(step).max() < 1.e-10:
            break
    else:
        raise RuntimeError('Cox did not converge')
    cum = baseline(risk(np.exp(x@beta))).cumsum()
    return [-np.expm1(-cum[h]*np.exp(xt@beta)) for h in horizons]

def metrics(p,y):
    # Equal scores, if any, get midranks. Top 30 ties follow row order.
    ranks = np.argsort(-p,kind='stable')
    hits = int(y[ranks[:30]].sum())
    a = np.sort(p[~y])
    vals = p[y]
    auc = (np.searchsorted(a,vals,'left')+np.searchsorted(a,vals,'right')).mean()/(2*len(a))
    return auc, np.mean((p-y)**2), hits, p.mean()

def run(rows,scenario):
    x,t,c,xt,tt = unpack(rows,scenario)
    full = cox(x,t,c,xt,HORIZONS)
    results = []
    for h,p in zip(HORIZONS,full):
        keep = c>=h
        stop = np.minimum(c,h)
        ph = cox(x,t,stop,xt,[h])[0]
        pc = cox(x[keep],t[keep],stop[keep],xt,[h])[0] if not keep.all() else ph
        preds = [logit(x,t,c,xt,h), p, ph, pc]
        results.append([metrics(v,tt<=h) for v in preds])
    return np.asarray(results)

def main():
    import sys
    if '--generate' in sys.argv or not (DATA/'subscriptions.npz').is_file():
        seeds,rows = generate_all()
    else:
        with np.load(DATA/'subscriptions.npz',allow_pickle=False) as pack:
            seeds,rows = pack['seeds'],pack['rows']
    assert np.array_equal(seeds,[42,*range(1000,1000+REPS)])
    assert np.array_equal(rows['day_constant']<=31,rows['day_early']<=31)
    x,t,c,xt,tt = unpack(rows[0],SCENARIOS[0])
    assert [(c>=31).sum(),((c>=31)&(t<=31)).sum(),(t<=c).sum(),(tt<=31).sum()]==[483,236,418,138]
    all_runs = np.array([[run(batch,s) for batch in rows] for s in SCENARIOS])
    assert np.allclose(all_runs[0,0,-1,:2],[[.740,.205,28,.485],[.743,.203,27,.474]],atol=.0005,rtol=0)
    assert np.array_equal(all_runs[0,:,-1,0],all_runs[1,:,-1,0])
    with (OUT/'runs.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['scenario','seed','horizon','method',*METRICS])
        for scenario,experiments in zip(SCENARIOS,all_runs):
            for seed,r in zip(seeds,experiments):
                for h,hs in zip(HORIZONS,r):
                    for method,ms in zip(METHODS,hs):
                        writer.writerow([scenario,seed,h,method,*ms])
    with (OUT/'paired.csv').open('w',newline='') as f, (OUT/'means.csv').open('w',newline='') as g:
        writer,means=csv.writer(f),csv.writer(g)
        writer.writerow(['scenario','horizon','method_A','method_B','metric','mean_A_minus_B','mcse','p025','p975','A_lower','equal','A_higher'])
        means.writerow(['scenario','horizon','method',*METRICS,'n_train','n_events_test'])
        for scenario,r in zip(SCENARIOS,all_runs[:,1:]):
            for ix,h in enumerate(HORIZONS):
                n_train=(rows['c'][1:,:900]>=h).sum(1).mean()
                n_test=(rows['day_'+scenario][1:,900:]<=h).sum(1).mean()
                for j,method in enumerate(METHODS):
                    means.writerow([scenario,h,method,*r[:,ix,j].mean(axis=0),n_train if j in (0,3) else 900,n_test])
                for i,j in [(0,1),(0,3),(3,2),(2,1),(0,2)]:
                    diffs = r[:,ix,i]-r[:,ix,j]
                    for k,metric in enumerate(METRICS):
                        v = diffs[:,k]
                        stats=[np.mean(v),np.std(v,ddof=1)/sqrt(REPS),*np.quantile(v,[.025,.975]),sum(v<0),sum(v==0),sum(v>0)]
                        writer.writerow([scenario,h,METHODS[i],METHODS[j],metric,*stats])
    print('Control experiment verified. Wrote results for',REPS,'paired replications.')

if __name__ == '__main__':
    main()
