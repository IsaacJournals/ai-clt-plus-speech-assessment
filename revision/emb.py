import numpy as np, pandas as pd, librosa, torch, sys, time
from transformers import AutoFeatureExtractor, WavLMModel
torch.set_num_threads(2)
N="microsoft/wavlm-base-plus"
fe=AutoFeatureExtractor.from_pretrained(N); m=WavLMModel.from_pretrained(N).eval()
df=pd.read_csv('meta.csv',dtype={'utt_id':str,'speaker':str}); n=int(sys.argv[1]) if len(sys.argv)>1 else len(df)
ids=list(df[df.split=='train'].utt_id)+list(df[df.split=='test'].utt_id); ids=ids[:n] if n<len(df) else ids
pm=dict(zip(df.utt_id,df.audio_path))
out=[];t=time.time()
with torch.no_grad():
    for k,u in enumerate(ids):
        y,_=librosa.load(pm[u],sr=16000,mono=True); y=y[:int(16000*12.0)].astype(np.float32)
        iv=fe(y,sampling_rate=16000,return_tensors='pt')['input_values']
        h=m(iv).last_hidden_state[0]
        out.append(torch.cat([h.mean(0),h.std(0)]).numpy().astype(np.float32))
        if k%250==0: print(k,time.time()-t,flush=True)
np.savez_compressed('wavlm_emb%s.npz'%('' if n>=len(df) else '_test'),ids=np.array([str(i) for i in ids]),emb=np.vstack(out))
print('done',len(ids),time.time()-t)
