import sys,os,numpy as np,torch as t
sys.path.insert(0,os.getcwd())
import forecast as f
t.set_num_threads(1);t.set_grad_enabled(False)
net,mean,std=f._load();v=f.read_tps()
for lab in ('none','gate','agg','local'):
 handles=[]
 for b in net.net[1:-1]:
  if lab=='gate':handles.append(b.gate.register_forward_hook(lambda m,i,o:t.zeros_like(o)))
  if lab=='agg':handles.append(b.aggregate.register_forward_hook(lambda m,i,o:t.zeros_like(o)))
  if lab=='local':handles.append(b.gate.register_forward_pre_hook(lambda m,i:(t.cat((i[0][:,:12],t.zeros_like(i[0][:,12:])),1),)));handles.append(b.distribute.register_forward_pre_hook(lambda m,i:(t.cat((i[0][:,:12],t.zeros_like(i[0][:,12:])),1),)))
 print(lab,f.metrics(v[6912:],f.predict(v[None,:])[0,6911:8639]))
 for h in handles:h.remove()
