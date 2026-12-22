import os
import json, numpy as np, pandas as pd
from pathlib import Path
R=Path(os.environ.get('SO762_ROOT', 'speechocean762'))
scores=json.load(open(R/'resource/scores.json'))
TARGETS=["accuracy","completeness","fluency","prosodic","total"]
def km(p):
    o={}
    for l in open(p,encoding='utf-8',errors='ignore'):
        a=l.strip().split(maxsplit=1)
        if len(a)==2:o[a[0]]=a[1]
    return o
rows=[]
for sp in ['train','test']:
    d=R/sp; wav=km(d/'wav.scp'); u2s=km(d/'utt2spk'); age=km(d/'spk2age'); g=km(d/'spk2gender')
    for u,w in wav.items():
        s=scores.get(u)
        if not s: continue
        spk=u2s.get(u,'')
        p=R/w if (R/w).exists() else next(R.rglob(Path(w).name),None)
        r=dict(utt_id=u,split=sp,speaker=spk,age=pd.to_numeric(age.get(spk),errors='coerce'),gender=g.get(spk),audio_path=str(p) if p else None)
        for t in TARGETS: r[t]=pd.to_numeric(s.get(t),errors='coerce')
        rows.append(r)
df=pd.DataFrame(rows)
if df.completeness.max()<=1.5: df['completeness']*=10
df=df.dropna(subset=['audio_path']+TARGETS).reset_index(drop=True)
df.to_csv('meta.csv',index=False)
print(df.shape, df.groupby('split').speaker.nunique().to_dict(), df.groupby(['split','speaker']).size().describe().to_dict())
desc=df.groupby('split')[TARGETS].agg(['mean','std']).round(3)
print(desc.T)
desc.to_csv('Table_02_full_descriptives.csv')
