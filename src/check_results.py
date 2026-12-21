"""Compare all offline regenerated tables with the snapshots, independently of row count."""
from pathlib import Path
import os,json
import pandas as pd
import numpy as np

ref=Path(__file__).resolve().parents[1]/'results/tables'
new=Path(os.environ['OUT_TABLES'])
assert ref.resolve()!=new.resolve()
names={p.name for p in ref.iterdir() if p.suffix in ('.csv','.json')}
assert names=={p.name for p in new.iterdir() if p.suffix in ('.csv','.json')}
assert len(names)==22 and {'paired_margins.csv','primary_sources.csv','M1_effects.csv'}<=names
identical=0
for f in sorted(names):
    a,b=ref/f,new/f
    if a.read_bytes()==b.read_bytes():
        identical+=1
    elif a.suffix=='.csv':
        pd.testing.assert_frame_equal(pd.read_csv(a),pd.read_csv(b),
            check_exact=False,check_dtype=False,atol=2e-8,rtol=1e-9)
    else:
        x,y=json.loads(a.read_text()),json.loads(b.read_text())
        assert x.keys()==y.keys()
        for key in x:np.testing.assert_allclose(x[key],y[key],atol=2e-8,rtol=1e-9)
checks=json.loads((new/'paired_checks.json').read_text())
assert checks['bridge_scores']==26838 and checks['changed_std_masks']==0 and checks['scores']==76680
assert len(pd.read_csv(new/'primary_cells.csv'))==36
assert len(pd.read_csv(new/'paired_files.csv'))==1917
assert len(pd.read_csv(new/'M1_seeds.csv'))==639
print('Verified',len(names),'paired and M1 outputs,',identical,'byte-identical.')
