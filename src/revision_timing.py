"""Recheck both Table 7 distance paths on a single CPU core and one GPU."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from paths import RESULTS_DIR

OUT=RESULTS_DIR/'revision'
MODES=('gemm_default','exact_nomm')


def run(cpu):
    from threadpoolctl import threadpool_limits
    import torch
    import stage4_exp_A2_systems_faiss as suite
    cpu=min(os.sched_getaffinity(0)) if cpu is None else cpu
    os.sched_setaffinity(0,{cpu})
    dev=torch.device('cuda:0')
    torch.set_num_threads(1)
    samples=[]
    with threadpool_limits(limits=1):
        data=suite.get_real_embeddings_mitdb_swat(dev,'',only_table7=True)
        measurement=suite.benchmark_table7_steady_clock(data,dev,n_rounds=20,samples=samples)
    measurement.update(cpu=cpu,threads=1,gpu=torch.cuda.get_device_name(0),pytorch=str(torch.__version__),
                       cuda=torch.version.cuda)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'timing.json').write_text(json.dumps(measurement,indent=2)+'\n')
    pd.DataFrame(samples).to_csv(OUT/'timing_rounds.csv',index=False)


def check():
    d=json.loads((OUT/'timing.json').read_text())
    df=pd.read_csv(OUT/'timing_rounds.csv')
    assert len(df)==2*11*20 and set(df['mode'])==set(MODES)
    assert (d['N_ev'],d['R'],d['D'],d['threads'])==(10000,2048,64,1)
    assert not df.duplicated(['mode','method','round']).any()
    for (mode,name),g in df.groupby(['mode','method']):
        assert set(g['round'])==set(range(1,21))
        record=d[mode][name]
        for kind in ('build','infer'):
            x=g[kind+'_ms'].to_numpy()
            assert (x>0).all()
            q=np.percentile(x,[25,50,75])
            np.testing.assert_allclose([record[kind+'_med_ms'],record[kind+'_iqr_ms']],
                                       [q[1],q[2]-q[0]],rtol=0,atol=5.1e-5)
    for mode in MODES:
        print(mode,pd.DataFrame.from_dict(d[mode],orient='index').round(2).to_string(),sep='\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--cpu',type=int)
    args=p.parse_args()
    if args.run:
        run(args.cpu)
    check()
