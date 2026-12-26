"""Recompute the control ranking and check the values printed in the article."""
from pathlib import Path
import csv
import re
import numpy as np
from experiment import DATA, OUT, HORIZONS, SCENARIOS, METHODS, unpack, cox, logit, metrics

def read(name):
    with (OUT/name).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))

def control():
    with np.load(DATA/'subscriptions.npz',allow_pickle=False) as pack:
        rows=pack['rows']
        assert rows.shape==(1001,1200)
        np.testing.assert_array_equal(rows['day_constant']<=31,rows['day_early']<=31)
        assert np.all(rows['c'][:,900:]==31)
    x,t,c,xt,tt=unpack(rows[0],'constant')
    pl=logit(x,t,c,xt,31)
    pc=cox(x,t,c,xt,[31])[0]
    def order(p):
        return np.argsort(np.argsort(-p,kind='stable'))+1
    rl,rc=order(pl),order(pc)
    assert np.flatnonzero((rl<=30)&(rc>30)).tolist()==[952-901]
    assert np.flatnonzero((rc<=30)&(rl>30)).tolist()==[1176-901]
    assert tt[952-901]==6 and tt[1176-901]>31
    with (OUT/'control_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['row_id','event_by_31','p_logit','p_cox','rank_logit','rank_cox','selected_logit','selected_cox'])
        for i in np.argsort(np.minimum(rl,rc),kind='stable'):
            w.writerow([i+901,int(tt[i]<=31),pl[i],pc[i],rl[i],rc[i],int(rl[i]<=30),int(rc[i]<=30)])
    assert rl[952-901]==30 and rc[952-901]==34
    assert (c>=31).sum()==483 and ((c>=31)&(t<=31)).sum()==236
    assert (t<=c).sum()==418 and (tt<=31).sum()==138
    return np.array([metrics(p,tt<=31) for p in (pl,pc)]).T[[0,1,3,2]]

def printed(table):
    lines=table.splitlines()
    return [[float(v.replace(',','.').replace('−','-')) for v in re.findall(r'[+−]?[0-9]+,[0-9]+',t)] for t in lines if re.search(r'[0-9],[0-9]',t)]

def main():
    tex=(OUT.parent/'article.tex').read_text(encoding='utf-8')
    tables=re.findall(r'\\begin\{tabular\*?\}(.*?)\\end\{tabular\*?\}',tex,flags=re.S)
    assert len(tables)==4
    expected_labels=[(s,h) for s in ('А','Б') for h in HORIZONS]
    assert [(s,int(h)) for s,h in re.findall(r'([АБ])\s*&\s*([0-9]+)\s*&',tables[1])]==expected_labels
    assert re.findall('ЛР|МК',tables[1])==['ЛР','МК','ЛР','МК']
    assert re.findall('ЛР|МК',tables[2])==['ЛР','МК','МК','МК']
    assert re.findall('ЛР|МК',tables[3])==['ЛР','МК','МК']
    pilot=control()
    np.testing.assert_allclose(printed(tables[0]),pilot[:3],rtol=0,atol=.0005)
    assert list(pilot[3])==[28,27] and re.search(r'& 28 & 27',tables[0])
    pairs=read('selection.csv')[1:]
    assert len(pairs)==1000
    assert [int(r['seed']) for r in pairs]==list(range(1000,2000))
    probabilities=read('control_predictions.csv')
    assert len(probabilities)==300 and sum(int(r['event_by_31']) for r in probabilities)==138
    assert sum(int(r['selected_logit'])*int(r['selected_cox']) for r in probabilities)==29
    assert sum(int(r['overlap'])==30 for r in pairs)==331
    assert sum(r['events_logit']==r['events_cox'] for r in pairs)==666
    runs=read('runs.csv')
    assert len(runs)==2*1001*4*4
    order=((s,seed,h,m) for s in SCENARIOS for seed in [42,*range(1000,2000)]
           for h in HORIZONS for m in METHODS)
    assert all((r['scenario'],int(r['seed']),int(r['horizon']),r['method'])==key
               for r,key in zip(runs,order,strict=True))
    a=np.asarray([[float(r[k]) for k in ('brier','hits')] for r in runs]).reshape(2,1001,4,4,2)[:,1:]
    b=a.mean(axis=1)
    main_rows=b[:,:,:2,:].transpose(0,1,3,2).reshape(8,4)
    printed_rows=np.array(printed(tables[1]))
    np.testing.assert_allclose(printed_rows[:,:2],main_rows[:,:2],rtol=0,atol=.000005)
    np.testing.assert_allclose(printed_rows[:,2:],main_rows[:,2:],rtol=0,atol=.0005)
    training=np.column_stack([b[0,3,:,0],b[1,1,:,0]])[[0,3,2,1]]
    np.testing.assert_allclose(printed(tables[2]),training,rtol=0,atol=.000005)
    assert (a[0,:,3,0,0]>a[0,:,3,1,0]).sum()==661
    assert round((1-training[3,0]/training[0,0])*100,2)==.35
    assert round((training[3,1]/training[0,1]-1)*100,2)==2.36
    assert round((training[1,0]-training[2,0])/(training[0,0]-training[3,0])*100)==38
    assert round((1-training[2,1]/training[0,1])*100,2)==.18
    assert (a[1,:,1,0,1]==a[1,:,1,2,1]).sum()==899
    means=read('means.csv')
    r=next(r for r in means if r['method']=='Logit' and r['scenario']=='constant' and r['horizon']=='31')
    assert round(float(r['n_events_test'])/10,2)==14.09
    assert round(float(r['n_train']))==500
    assert np.all(b[:,2:,0,0]>b[:,2:,1,0])
    assert np.all(b[1,:2,0,0]<b[1,:2,1,0])
    np.testing.assert_array_equal(a[0,:,3,0],a[1,:,3,0])
    fig=[r for r in read('paired.csv') if (r['method_A'],r['method_B'],r['metric'])==('Logit','Cox','brier')]
    diff=a[:,:,:,0,0]-a[:,:,:,1,0]
    np.testing.assert_allclose([float(r['mean_A_minus_B']) for r in fig],diff.mean(axis=1).ravel(),atol=1e-12)
    np.testing.assert_allclose([float(r['mcse']) for r in fig],(diff.std(axis=1,ddof=1)/np.sqrt(1000)).ravel(),atol=1e-12)
    assert [(r['scenario'],int(r['horizon'])) for r in fig]==[(s,h) for s in SCENARIOS for h in HORIZONS]
    d=read('diagnostics.csv')
    # Check summaries against the per-replication records, including label order.
    expected=[(s,h,m) for s in SCENARIOS for h in HORIZONS for m in METHODS]
    key=lambda r:(r['scenario'],int(r['horizon']),r['method'])
    assert [key(r) for r in d]==expected
    counts={k:0 for k in expected}
    fields=['mse_risk','noise','bias_other','bias_monthly','true_other','true_monthly','brier_expected','brier','bias_all','true_all']
    sums={k:np.zeros(len(fields)) for k in expected}
    with (OUT/'diagnostic_runs.csv').open(encoding='utf-8',newline='') as f:
        for record in csv.DictReader(f):
            k=key(record)
            assert int(record['seed'])==1000+counts[k]
            counts[k]+=1
            sums[k]+=[float(record[col]) for col in fields]
    for row in d:
        k=key(row)
        assert counts[k]==1000
        np.testing.assert_allclose(sums[k]/1000,[float(row[col]) for col in fields],atol=1.e-12,rtol=0.)
    bias=[r for r in d if r['scenario']=='early' and r['horizon']=='14']
    oracle=[float(bias[0]['true_'+k])*100 for k in ['monthly','other','all']]
    bias_vals=[[float(r['bias_'+k])*100 for k in ['monthly','other','all']] for r in bias[:3]]
    np.testing.assert_allclose(printed(tables[3])[0],oracle,rtol=0,atol=.005)
    np.testing.assert_allclose(printed(tables[3])[1:],bias_vals,rtol=0,atol=.0005)
    assert round(100*(1-bias_vals[2][0]/bias_vals[1][0]))==88
    # All-subscription bias weights the two tariffs by their observed sizes
    # within each test set. Check the calculation directly against the generator.
    with np.load(DATA/'subscriptions.npz',allow_pickle=False) as pack:
        test=pack['rows'][1:,900:]
    q14=-np.expm1(-.016*np.exp(-.65*test['z']+.35*test['m'])*14*(1+test['m']))
    np.testing.assert_allclose(oracle[-1],100*q14.mean(),rtol=0,atol=1.e-10)
    for j in range(3):
        expected_bias=100*(float(next(
            row['mean_p'] for row in means if key(row)==('early',14,METHODS[j])))-q14.mean())
        np.testing.assert_allclose(bias_vals[j][-1],expected_bias,rtol=0,atol=1.e-10)
    assert abs(bias_vals[1][2]) < abs(bias_vals[2][2])
    assert abs(bias_vals[1][0]) > abs(bias_vals[2][0])
    assert abs(bias_vals[1][1]) > abs(bias_vals[2][1])
    assert round(bias_vals[1][-1],2)==-.17
    print('Day 14, scenario B: Cox bias in percentage points (monthly, other, all):',
          [round(v,3) for v in bias_vals[1]])
    g=[r for r in d if r['scenario']=='constant' and r['horizon']=='31']
    assert round(100*(1-float(g[1]['mse_risk'])/float(g[0]['mse_risk'])),1)==54.2
    assert round(float(g[0]['noise']),5)==.20925
    assert all(float(r['mse_risk'])/float(r['brier_expected'])<.01 for r in g[:2])
    print('All four tables and the main numerical comparisons match the CSV results.')
if __name__=='__main__':
    main()
