import numpy as np, pandas as pd, librosa, sys, time
from joblib import Parallel, delayed
def safe_f0(y, sr):
    try:
        f0,_,_=librosa.pyin(y,fmin=librosa.note_to_hz("C2"),fmax=librosa.note_to_hz("C7"),sr=sr)
        v=f0[np.isfinite(f0)]
        if len(v)==0: return [0.0,0.0,0.0]
        return [float(np.mean(v)),float(np.std(v)),float(np.median(v))]
    except Exception: return [0.0,0.0,0.0]
def ext(path,sr=16000):
    y,_=librosa.load(path,sr=sr,mono=True)
    if len(y)==0: y=np.zeros(sr,dtype=np.float32)
    y,_=librosa.effects.trim(y,top_db=35)
    mfcc=librosa.feature.mfcc(y=y,sr=sr,n_mfcc=20); delta=librosa.feature.delta(mfcc)
    f={}
    for i in range(20):
        f[f"mfcc{i+1}_mean"]=float(np.mean(mfcc[i])); f[f"mfcc{i+1}_std"]=float(np.std(mfcc[i]))
        f[f"d_mfcc{i+1}_mean"]=float(np.mean(delta[i])); f[f"d_mfcc{i+1}_std"]=float(np.std(delta[i]))
    zcr=librosa.feature.zero_crossing_rate(y); rms=librosa.feature.rms(y=y)
    f.update({"duration":len(y)/sr,"zcr_mean":float(zcr.mean()),"rms_mean":float(rms.mean()),"rms_std":float(rms.std()),
      "centroid_mean":float(librosa.feature.spectral_centroid(y=y,sr=sr).mean()),
      "bandwidth_mean":float(librosa.feature.spectral_bandwidth(y=y,sr=sr).mean()),
      "rolloff_mean":float(librosa.feature.spectral_rolloff(y=y,sr=sr).mean())})
    a,b,c=safe_f0(y,sr); f["f0_mean"]=a; f["f0_std"]=b; f["f0_median"]=c
    return f
df=pd.read_csv('meta.csv',dtype={'utt_id':str,'speaker':str})
n=int(sys.argv[1]) if len(sys.argv)>1 else len(df)
sub=df.head(n)
t=time.time()
recs=Parallel(n_jobs=2)(delayed(ext)(p) for p in sub.audio_path)
for r,u in zip(recs,sub.utt_id): r['utt_id']=u
pd.DataFrame(recs).to_csv('acoustic_features%s.csv'%('' if n==len(df) else '_test'),index=False)
print(n,'utts',time.time()-t,'s')
