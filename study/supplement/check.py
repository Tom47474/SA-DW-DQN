import os,sys,torch as t,numpy as np,time
sys.path.insert(0,os.getcwd())
import forecast as f, bench, sa_dw_dqn as s
t.set_num_threads(1);t.set_grad_enabled(False)
r=f.read_tps();net,m,sd=f._load()
def step(x):return (net(t.tensor((x-m)/sd,dtype=t.float32))*sd+m).clamp_min(0).numpy()
h=np.lib.stride_tricks.sliding_window_view(r,24)[6912-24:-1].copy()
def metrics(e):return np.round([np.abs(e).mean(),np.sqrt((e**2).mean())],6)
for k in range(1,13):
 y=step(h)
 if k in [1,3,6,12]:print('step',k,metrics(y[:1729-k]-r[6912+k-1:]),metrics(r[6911:8640-k]-r[6912+k-1:]))
 h=np.c_[h[:,1:],y]
def fusion(raw,true,w,tau):
 e=np.abs(raw-true[:,None,:])/[1,200]
 cum=np.concatenate([np.zeros_like(e[:1]),e.cumsum(0)])
 idx=np.arange(len(e));z=idx.clip(w)-w
 q=-(cum[idx]-cum[z])/np.maximum(idx-z,1)[:,None,None]/tau
 a=np.exp(q-q.max(1,keepdims=True));return (a*raw).sum(1)/a.sum(1)
perf=np.load('perf.npy');a=np.load('env.npz');pr=a['fcast'][6911:8639];idx=np.rint((pr-10)/5).astype(int).clip(0,38)
for w in [0,3,6,12,24,48]:
 for n in [[0,1,2],[3]]:
  errs=[]
  for i in n:
   for j in range(20):
    raw=perf[i,idx,j];true=a['Y'][6912:8640,i,j]
    pred=raw.mean(1) if not w else fusion(raw,true,w,.05)
    errs.append(pred-true)
  e=np.concatenate(errs);print('fusion',w,n,metrics(e[:,0]),metrics(e[:,1]))
suite=bench.make_env('fresh');env=suite[0];base=env.rate.reshape(96,-1).copy()
nets=[]
for seed in s.SEEDS:
 model=s.Residual();model.load_state_dict(t.load(f'fit/{s.chosen}_{seed}.pt',weights_only=True));nets.append(model.eval())
for kind in ['noise','bias','lag']:
 for v in ([0,.05,.1,.2,.3] if kind=='noise' else [.1,-.1] if kind=='bias' else [1,3]):
  def disturb(x):
   if kind=='lag':return np.pad(x[:,:-v],((0,0),(v,0)),mode='edge')
   z=np.random.default_rng(2026).normal(size=x.shape) if kind=='noise' else 1
   return (x*(1+v*z)).clip(0,2000).astype('f')
  x=disturb(base).clip(10,200)
  env.rate=x.ravel();env.pred=f.predict(x).clip(10,200).ravel()
  ca=s.prepare_policy(suite,s.chosen)
  p=f.predict(disturb(r[None,:]))[0,6911:8639]
  for alpha in ([0,.125,.25,.5,1] if v==0 else [.25]):
   out=np.mean([s.measure(s.roll(suite,ca,ca[1]+alpha*model(ca[0]).numpy())) for model in nets],0)
   print(kind,v,alpha,metrics(p-r[6912:]),out)
