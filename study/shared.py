"""Protocols shared by the forecasting experiments."""
import numpy as np,torch as t,random,os,json,sys,copy,time
from pathlib import Path
from torch import nn
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
SRC=Path(os.environ.get('S',ROOT/'upstream')).resolve()
sys.path.insert(0,str(SRC/'deps'))
t.set_num_threads(1)
SEEDS=[17,29,43]
def init(seed):
 random.seed(seed);np.random.seed(seed);t.manual_seed(seed)
def load(name):
 return np.loadtxt(ROOT/'inputs'/f'{name}.csv',delimiter=',',skiprows=1)
def report(tag,row,pred,model):
 assert np.isfinite(pred).all()
 for folder in ['metrics','weights','outputs']:(ROOT/folder).mkdir(exist_ok=True)
 np.savez_compressed(ROOT/'outputs'/(tag+'.npz'),arr=pred)
 t.save(model,ROOT/'weights'/(tag+'.pt'))
 (ROOT/'metrics'/(tag+'.json')).write_text(json.dumps(row,allow_nan=False,indent=2))
 print(tag,row,flush=True)
def benchmark(fn):
 with t.no_grad():
  for _ in range(5):fn()
  a=[]
  for _ in range(40):
   q=time.perf_counter_ns();fn();a.append((time.perf_counter_ns()-q)/1e6)
 return float(np.median(a))
def stats(e):
 return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e**2).mean())))
def count(m):return sum(i.numel() for i in m.parameters() if i.requires_grad)
