from shared import *
from types import SimpleNamespace
from importlib import import_module
from forecast import CFAD
N=sys.argv[1]
L,H=48,6
class Direct(nn.Module):
 def __init__(self):
  super().__init__();self.base=CFAD().net;self.head=nn.Linear(L,H)
 def forward(self,x):return self.head(self.base(x.transpose(1,2))).transpose(1,2)
def build():
 if N=='CFAD':return Direct()
 src={'TimeKAN':'TimeKAN','WPMixer':'WPMixer','FreqMoE':'FreqMoE-main','xPatch':'xPatch'}.get(N,'Time-Series-Library')
 sys.path.insert(0,str(SRC/src))
 if N=='WPMixer':
  from models.wavelet_patch_mixer import WPMixerCore
  return WPMixerCore(L,H,'db1',1,128,1,16,.1,.1,2,2,t.device('cpu'),8,4,False,False)
 cfg=SimpleNamespace(seq_len=L,pred_len=H,label_len=24,enc_in=1,c_out=1,dec_in=1,task_name='long_term_forecast',d_model=16,n_heads=2,d_ff=32,e_layers=1,d_layers=1,embed='timeF',freq='t',factor=3,num_kernels=2,dropout=.1,activation='gelu',top_k=2,moving_avg=7,decomp_method='moving_avg',channel_independence=1,down_sampling_layers=2,down_sampling_window=2,down_sampling_method='avg',use_future_temporal_feature=False,use_norm=1,begin_order=1,patch_len=8,stride=4,padding_patch='end',alpha=.3,beta=.3,ma_type='ema',revin=True,freq_num_blocks=2,expert_num=3,dropout_freq=.1,p_hidden_dims=[32,32],p_hidden_layers=2,output_attention=False)
 name='Nonstationary_Transformer' if N=='NS-Transformer' else N
 return import_module('models.'+name).Model(cfg)
def out(m,x):
 if N in ('CFAD','WPMixer','xPatch'):p=m(x)
 elif N=='FreqMoE':p=m(x)[0]
 else:p=m(x,None,t.cat((x[:,-24:],t.zeros_like(x[:,:H])),dim=1),None)
 assert p.shape==(len(x),H,1),p.shape
 return p[:,:,0]
def run(ds,seed):
 init(seed);m=build()
 r=np.loadtxt(ROOT/'inputs'/f'{ds}_5min.csv',delimiter=',',skiprows=1,usecols=4)
 b,c=5184,len(r)-1728
 mu,sd=r[:b].mean(),r[:b].std()
 z=t.tensor((r-mu)/sd,dtype=t.float32).unfold(0,L+H,1)
 x=z[:,:L,None];y=z[:,L:]
 tr=t.arange(b-L-H+1);val=slice(b-L,c-L-H+1);test=slice(c-L,None)
 opt=t.optim.Adam(m.parameters(),lr=.002)
 @t.no_grad()
 def evaluate(s):
  m.eval()
  # TimesNet estimates frequencies across samples. Never pool future test windows.
  return t.cat([out(m,q) for q in x[s].split(1 if N=='TimesNet' else 256)])
 start=time.monotonic();best=np.inf;curve=[]
 for ep in range(12):
  m.train()
  for j in tr[t.randperm(len(tr))].split(128):
   opt.zero_grad();loss=(out(m,x[j])-y[j]).square().mean()
   loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  v=(evaluate(val)-y[val]).square().mean().item()
  assert np.isfinite(v),v
  curve.append(v)
  if v<best:best=v;state=copy.deepcopy(m.state_dict());pick=ep
  if ep-pick>=3:break
 train=time.monotonic()-start
 m.load_state_dict(state);p=np.maximum(0,evaluate(test).numpy()*sd+mu)
 y0=np.lib.stride_tricks.sliding_window_view(r[c:],H)
 assert p.shape==y0.shape==(1723,H)
 err=p-y0
 report(f'ts_{N}_{ds}_{seed}',dict(name=N,task='ts',dataset=ds,seed=seed,params=count(m),sec=train,ms=benchmark(lambda:out(m,x[:1])),best_epoch=pick+1,valid=curve,**stats(err),h1=stats(err[:,0]),h6=stats(err[:,-1])),np.stack((y0,p)),state)
if __name__=='__main__':
 if '--check' in sys.argv:
  m=build();out(m,t.randn(16,L,1)).mean().backward();m.eval();print(out(m,t.randn(1,L,1)).shape)
 else:
  datasets=sys.argv[2:] or ['Reserve','BTCUSDT','NASA']  # Default preserves the historical launch.sh sweep.
  if N=='CFAD' and 'Mempool' in datasets:raise SystemExit('Use study/cfad/train.py for the thesis CFAD model.')
  for seed in SEEDS:
   for ds in datasets:
    if not (ROOT/'metrics'/f'ts_{N}_{ds}_{seed}.json').exists():run(ds,seed)
