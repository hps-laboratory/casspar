"""Compare beta errors of phase 2 with row-standardization, max-row-sum normalization and the auto choice
(from results/norm_revision/phase2_both.jsonl, written by phase2_both.py). Writes data_v3/revision/normalization_compare.csv."""
import json,pandas as pd,numpy as np, warnings; warnings.filterwarnings('ignore')
p=pd.DataFrame([json.loads(l) for l in open(str(__import__('pathlib').Path(__file__).resolve().parent/'results/norm_revision/phase2_both.jsonl'))])
rows=[]
for m in ['CASSPAR-DAG','CASSPAR-ICA','CASSPAR-ICA-cv']:
    r,x=p[f'beta_MAE_{m}_row'],p[f'beta_MAE_{m}_max_row']
    pm=p[f'res_{m}_max_row']<p[f'res_{m}_row']*(1-1e-9)
    d=pd.DataFrame({'m':m,'W':p.W_type,'xsp':p.x_spatial,'P':p.P,'T':p['T'],'row':r,'max':x,'auto':np.where(pm,x,r),'pm':pm.astype(float),'tie':((r-x).abs()<1e-9),'cor':np.where(pm,x<=r,r<=x).astype(float)})
    rows.append(d[r.notna()])
d=pd.concat(rows,ignore_index=True)
d.loc[d.tie,'cor']=np.nan
sel=d
t=sel.groupby(['m','W','xsp','P','T']).agg(row=('row','median'),mx=('max','median'),auto=('auto','median'),pmax=('pm','mean'),correct=('cor','mean'),ties=('tie','mean'))
t.rename_axis(['method','W_type','x_spatial','P','T']).round(4).to_csv(__import__('pathlib').Path(__file__).resolve().parent/'data_v3/revision/normalization_compare.csv')
print('saved')
