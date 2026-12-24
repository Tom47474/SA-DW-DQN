from pathlib import Path
import os,sys,torch as t,numpy as np,time
sys.path.insert(0,os.getcwd())
import forecast as f, bench, sa_dw_dqn as s
from simulator import surface
from types import SimpleNamespace
t.set_num_threads(1);t.set_grad_enabled(False)
models=[]
for seed in s.SEEDS:
 model=s.Residual();model.load_state_dict(t.load(f'fit/{s.chosen}_{seed}.pt',weights_only=True));models.append(model.eval())
for name in ['Reserve','BTCUSDT','NASA']:
 a=np.loadtxt(Path(__file__).resolve().parents[1]/'inputs'/(name+'_5min.csv'),delimiter=',',skiprows=1,usecols=4)
 # Freeze mapping before the test
 lo,hi=np.percentile(a[:5184],[1,99]);x=np.clip((a-lo)/(hi-lo),0,1)*170+15
 v=x[-1752:].astype('f')
 pred=f.predict(v[None,:])[0].clip(10,200)
 print(name,lo,hi,np.mean(abs(v[24:]-pred[23:-1])),np.mean(abs(v[24:]-v[23:-1])))
 env=SimpleNamespace(rate=v,pred=pred,y=surface(v))
 suite=env,np.array(np.meshgrid([24],[0,1,2],[4,9,14,19],indexing='ij')).reshape(3,-1),1728
 ca=s.prepare_policy(suite,s.chosen)
 print('SA',np.mean([s.measure(s.roll(suite,ca,ca[1]+.25*net(ca[0]).numpy())) for net in models],0))
 ca=s.prepare(suite,tuple(s.config['mpc']));print('MPC',s.measure(s.roll(suite,ca,ca[1])))
h=t.zeros((1,24))
def bench_ms(op):
 for i in range(15):op()
 times=[]
 for i in range(300):
  j=time.perf_counter_ns();op();times.append((time.perf_counter_ns()-j)/1e6)
 print(np.percentile(times,[50,95]))
bench_ms(lambda:f._load()[0](h))
def ctrl():
 z,q=s.policy_state(env,np.array([100]),np.array([1]),s.chosen)
 return (q+.25*models[0](t.from_numpy(z)).numpy())[0,8:11].argmax()
bench_ms(ctrl)
print('params',sum(p.numel() for p in models[0].parameters()))
