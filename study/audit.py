"""Reconcile stored forecasts with input series and logged errors. No model code."""
import csv
import json
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent
series = ['Reserve', 'BTCUSDT', 'NASA']
models = [x['name'] for x in json.loads((base/'rows.json').read_text())[:9]] + ['CFAD']
seeds = [17, 29, 43]
assert len(set(models)) == 10
rows = []
expected = set()
for ds in series:
    values = np.loadtxt(base/'inputs'/f'{ds}_5min.csv', delimiter=',', skiprows=1, usecols=4)
    target = np.lib.stride_tricks.sliding_window_view(values[-1728:], 6)
    for model in models:
        data = []
        for seed in seeds:
            tag = f'ts_{model}_{ds}_{seed}'
            expected.add(tag)
            record = json.loads((base/'metrics'/(tag+'.json')).read_text())
            assert (record['task'],record['name'],record['dataset'],record['seed']) == ('ts',model,ds,seed)
            with np.load(base/'outputs'/(tag+'.npz'), allow_pickle=False) as z:
                a = z['arr']
            assert a.shape == (2,1723,6) and np.isfinite(a).all()
            np.testing.assert_array_equal(a[0], target)
            assert (base/'weights'/(tag+'.pt')).stat().st_size > 0
            error = a[1]-target
            row = dict(params=record['params'], seconds=record['sec'], forward_ms=record['ms'])
            for h, e in [('',error),('h1',error[:,0]),('h6',error[:,-1])]:
                ref = record[h] if h else record
                for k,v in [('mae',abs(e).mean()),('rmse',np.sqrt((e*e).mean()))]:
                    np.testing.assert_allclose(v,ref[k],rtol=1e-10,atol=1e-12,err_msg=tag)
                    row[(h+'_' if h else '')+k] = v
            data.append(row)
        assert len({r['params'] for r in data}) == 1
        group = dict(dataset=ds,model=model,seeds=len(data),params=data[0]['params'])
        for k in data[0]:
            if k == 'params':
                continue
            vals = [r[k] for r in data]
            group[k] = np.mean(vals)
            group[k+'_sd'] = np.std(vals,ddof=1)
        rows.append(group)
for sub, ext in [('metrics','json'),('outputs','npz'),('weights','pt')]:
    assert {p.stem for p in (base/sub).glob('ts_*.'+ext) if '_Mempool_' not in p.stem} == expected
with (base/'summary.csv').open('w',newline='',encoding='utf8') as f:
    writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
print('Verified',len(expected),'records and',len(rows),'aggregate rows')
for r in rows:
    print(r['dataset'],r['model'],*(round(r[k],5) for k in ['mae','rmse','rmse_sd','h1_mae','h6_mae']))
