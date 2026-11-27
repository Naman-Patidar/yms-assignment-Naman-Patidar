import math, csv, os
import numpy as np, pandas as pd

def load_info(folder):
    fr=[]
    for f in sorted(os.listdir(folder)):
        if f.endswith('_n50.info.csv'):
            d=pd.read_csv(os.path.join(folder,f)); d['date']=d['date'].astype(str); fr.append(d)
    return pd.concat(fr,ignore_index=True)

def build(info, all_dates=None):
    """features for every (date,name) in info; uses only rows of info (each row known pre-open of its date)."""
    info=info.sort_values(['name','date']).reset_index(drop=True)
    g=info.groupby('name')
    f=pd.DataFrame({'date':info['date'],'name':info['name']})
    dvol=info['vix']/np.sqrt(252)
    f['dvol']=dvol
    f['vix_z']=info['vix_zscore_smooth']; f['vix_zr']=info['vix_zscore_raw']
    for c in ['vix_1m','vix_3m','vix_1y']:
        f['r_'+c]=info['vix']/info[c]
    f['prange']=(info['phi']-info['plo'])/info['pclose']
    f['prange_n']=f['prange']/(dvol/100)
    f['liq']=np.log(info['mddv_20'])
    f['volrel']=np.log(info['pvolume']/info['mddv_20'])
    # yesterday's close-to-close return: pclose today vs pclose of previous info row (only if consecutive)
    prev_pc=g['pclose'].shift(1); prev_date=g['date'].shift(1)
    f['pret']=np.abs(info['pclose']/prev_pc-1)*100
    if all_dates is not None:
        idx={d:i for i,d in enumerate(all_dates)}
        ok=[(d in idx and p in idx and idx[d]-idx[p]==1) if isinstance(p,str) else False for d,p in zip(info['date'],prev_date)]
        f.loc[~np.array(ok),'pret']=np.nan
    f['pret_n']=f['pret']/dvol
    # lagged range
    f['prange_l1']=g['prange'].shift(1) if 'prange' in info else np.nan
    f['_pr']=f['prange']
    f['prange_l1']=f.groupby('name')['_pr'].shift(1)
    f['pret_l1']=f.groupby('name')['pret'].shift(1)
    f['avg_pr3']=f.groupby('name')['_pr'].transform(lambda s:s.rolling(3,min_periods=1).mean())
    f['avg_pr10']=f.groupby('name')['_pr'].transform(lambda s:s.rolling(10,min_periods=3).mean())
    f['avg_pr10_n']=f['avg_pr10']/(dvol/100)
    f=f.drop(columns='_pr')
    # market-wide (cross-section) per date
    for c in ['dvol','prange','pret','avg_pr10']:
        f['m_'+c]=f.groupby('date')[c].transform('mean')
    f['rel_dvol']=f['dvol']/f['m_dvol']
    f['rel_prange']=f['prange']/f['m_prange']
    f['m_pret_l1']=f.groupby('date')['pret_l1'].transform('mean')
    wd=pd.to_datetime(f['date']).dt.weekday
    f['wd']=wd
    return f.sort_values(['date','name']).reset_index(drop=True)

FEATS=['dvol','vix_z','r_vix_1m','r_vix_3m','r_vix_1y','prange','prange_n','liq','volrel','pret','pret_n','prange_l1','pret_l1','avg_pr3','avg_pr10','avg_pr10_n','m_dvol','m_prange','m_pret','m_avg_pr10','rel_dvol','rel_prange','m_pret_l1']
