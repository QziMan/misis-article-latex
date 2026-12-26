"""Check which subscriptions the two main models select at day 31, scenario A."""
import csv
import numpy as np
from experiment import DATA, OUT, unpack, cox, logit
def main():
    with np.load(DATA/'subscriptions.npz', allow_pickle=False) as pack:
        seeds,rows=pack['seeds'],pack['rows']
    def top(p):
        return np.argsort(-p,kind='stable')[:30]
    out=[]
    for seed, batch in zip(seeds,rows):
        x,t,c,xt,tt = unpack(batch,'constant')
        a=top(logit(x,t,c,xt,31))
        b=top(cox(x,t,c,xt,[31])[0])
        common=np.intersect1d(a,b)
        events=lambda ids: int((tt[ids]<=31).sum())
        out.append([seed,len(common),events(common),events(a),events(b)])
        if seed==42:
            print('Control',out[-1])
            for group in (np.setdiff1d(a,b), np.setdiff1d(b,a)):
                print('Only in this list, control.csv row_id and day:',list(zip((group+901).tolist(),tt[group].tolist())))
    with (OUT/'selection.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['seed','overlap','events_in_both_lists','events_logit','events_cox'])
        writer.writerows(out)
    _,overlap,_,a,b=np.array(out[1:]).T
    print('Mean overlap',overlap.mean(),'same lists',sum(overlap==30),
          'same counts',sum(a==b),'same counts but different lists',sum((a==b)&(overlap<30)))
    assert np.all((overlap<=30)&(np.abs(a-b)<=30-overlap))
if __name__=='__main__':
    main()
