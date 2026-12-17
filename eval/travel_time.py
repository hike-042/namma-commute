"""Can a model beat a fixed speed at guessing bus travel time? Trained on real BMTC GPS traces.

Data: 1,942 buses on 1 August 2019, 7 am to 7 pm, released for the CNI Hackathon 2022 at IISc
(https://www.cnihackathon.in/datasciencechallenge.html). No license is stated, so it is not in this repo.
Run:  python eval/travel_time.py path/to/BMTC.parquet.gzip        (also needs: pip install pyarrow)

Each example is a 1.5 to 12 km piece of one bus's day. Buses used for testing are never used for training.
"""
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
d=pd.read_parquet(sys.argv[1]).sort_values(['BusID','Timestamp'],kind='stable')
print('buses',d.BusID.nunique()); d=d[d.Latitude.between(12.7,13.3)]
k=np.cos(np.radians(12.97))*111.32
d['x']=(d.Longitude-77.59)*k; d['y']=(d.Latitude-12.97)*110.574
d['h']=d.Timestamp.dt.hour+d.Timestamp.dt.minute/60; d['t']=d.Timestamp.astype('int64')/6e7
rng=np.random.default_rng(0); out=[]
for b,g in d.groupby('BusID'):
    x,y,t,h=(g[c].to_numpy() for c in 'xyth'); n=len(g)
    if n<300: continue
    step=np.hypot(np.diff(x),np.diff(y)); gap=np.diff(t); ok=(step<1.0)&(gap<3)
    cum=np.r_[0,np.cumsum(step)]; bad=np.r_[0,np.cumsum(~ok)]; mov=np.flatnonzero(step>.02)
    if len(mov)<50: continue
    for i in rng.choice(mov,12):
        want=rng.uniform(1.5,12); j=np.searchsorted(cum,cum[i]+want)
        if j>=n or bad[j]!=bad[i]: continue
        # no long layover (bus parked > 8 min)
        seg=cum[i:j+1]; tt=t[i:j+1]; moved=np.flatnonzero(np.diff(seg)>.01)
        if len(moved)<2 or np.diff(tt[moved]).max()>8: continue
        out.append((b,want,h[i],x[i],y[i],x[j],y[j],np.hypot(x[j]-x[i],y[j]-y[i]),t[j]-t[i]))
s=pd.DataFrame(out,columns='bus km hour x1 y1 x2 y2 direct min'.split()); print(len(s), s['min'].describe())
s['speed']=s.km/s['min']*60
print(s.groupby(s.hour.astype(int)).apply(lambda g:pd.Series({'kmh':g.km.sum()/g['min'].sum()*60,'n':len(g)})))
buses=rng.permutation(s.bus.unique()); te=s.bus.isin(buses[:len(buses)//5]); tr=~te
f=['km','hour','x1','y1','x2','y2','direct']
mae=lambda p:np.abs(p-s['min'][te]).mean()
v=s.km[tr].sum()/s['min'][tr].sum(); print('constant speed MAE',mae(s.km[te]/v), 'kmh',v*60)
hv=s[tr].groupby(s.hour.astype(int)).apply(lambda g:g.km.sum()/g['min'].sum()); print('hourly speed MAE',mae(s.km[te]/s.hour[te].astype(int).map(hv)))
m=HistGradientBoostingRegressor(loss='absolute_error',max_iter=400,learning_rate=.05,min_samples_leaf=30).fit(s[f][tr],s['min'][tr]); print('gradient boosting MAE',mae(m.predict(s[f][te])),'mean',s['min'][te].mean(),te.sum())
m2=HistGradientBoostingRegressor(loss='absolute_error',max_iter=400,learning_rate=.05,min_samples_leaf=30).fit(s[f][tr].drop(columns='hour'),s['min'][tr]); print('without hour',mae(m2.predict(s[f][te].drop(columns='hour'))))
