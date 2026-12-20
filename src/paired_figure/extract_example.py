"""Rebuild the figure's NEK timeline from the verified paired injection trace."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "283_NEK_id_7_WebService_tr_500_1st_777.csv"
SEED = 2027
EXCERPTS = {"ES": (727, 852), "Naive": (948, 1073), "CS": (948, 1073)}

def hb(x):
    loc = np.median(x)
    mad = 1.4826*np.median(abs(x-loc))
    q25, q75 = np.percentile(x, [25.,75.])
    return loc, max(mad,(q75-q25)/1.349,1e-3*(1+abs(loc)))

def extract(root, rawdir, target=TARGET, seed=SEED):
    if not __debug__:
        raise RuntimeError("Run without -O to enable the input checks.")
    records = json.loads((root/"data/CLEAN_MANIFEST.json").read_text())["splits"]["U_Eva"]
    catalog = {r["file"]:r for r in records}
    def series(f):
        path = rawdir / f
        assert hashlib.sha256(path.read_bytes()).hexdigest() == catalog[f]["sha256"]
        frame = pd.read_csv(path)
        assert frame.shape[1] == 2
        x = frame.iloc[:,0].ffill().bfill().fillna(0).to_numpy(dtype=np.float64)
        return x, frame.iloc[:,-1].to_numpy(dtype=np.int64)
    data, labels = series(target)
    parts = []
    for name in ["cells","slots"]:
        table = pd.read_csv(root/"results/evidence"/f"injection_{name}.csv",float_precision="round_trip")
        selected = table[(table.file==target)&(table.seed==seed)&
                         (table.morph=="M1_SingleLong")&(table.split=="U_Eva")]
        assert len(selected)==3
        parts.append(selected.set_index("donor_mode"))
    df = parts[0].join(parts[1],rsuffix="_slot")
    for field in ["history_stop","eval_start","eval_stop","start","stop"]:
        assert df[field].nunique()==1
    history, cutoff, last, first, stop = (int(df.iloc[0][col]) for col in
                                        ["history_stop","eval_start","eval_stop","start","stop"])
    assert last == len(data) and stop-first == round(history*.2)
    raw = data[:history]
    loc,scale = hb(raw)
    result = dict(target=target,seed=seed,history=history,cutoff=cutoff,last=last,tail=data[history:].tolist(),slot=[first,stop],
                  sources={},wave={"Clean":raw.tolist()})
    for mode,row in df.iterrows():
        code = {"EventSplit":"ES","CrossSeries":"CS","Naive":"Naive"}[mode.split("_")[0]]
        dname = row.donor_file
        wave, events = series(dname)
        ds, de = int(row.event_start), int(row.event_stop)
        i,j = EXCERPTS[code]
        assert int(row.tiled)==1 and i<=ds<de<=j<=len(wave) and events[ds:de].all()
        assert 1 < de-ds < stop-first and np.isfinite(wave[i:j]).all()
        context = wave[i:j].copy()
        if code=="CS":
            assert catalog[target]["sha256"] != catalog[dname]["sha256"]
            assert catalog[target]["source_group"] == catalog[dname]["source_group"]
            mu,sigma = hb(wave[:catalog[dname]["nominal_tr_index"]])
            context = loc + np.clip((context-mu)/sigma, -50., 50.)*scale
        else:
            assert dname==target and (history<=i and j<=cutoff if code=="ES" else i>=cutoff)
        event = context[ds-i:de-i]
        phase = (int(row.offset) + np.arange(stop-first)) % (2*len(event))
        X = event[np.minimum(phase, 2*len(event)-1-phase)]
        snip = loc + float(row.amplitude)*(X-loc)
        fade = min(6,len(snip)//4)
        w = .5*(1-np.cos(np.pi*(np.arange(fade)+.5)/fade))
        out = raw.copy()
        out[first:stop] = snip
        out[first:first+fade] = (1-w)*raw[first:first+fade]+w*snip[:fade]
        out[stop-fade:stop] = w[::-1]*snip[-fade:]+(1-w[::-1])*raw[stop-fade:stop]
        result["wave"][code] = out.tolist()
        result["sources"][code] = dict(file=dname, event=[ds,de], source=event.tolist(),
                                      offset=int(row.offset), amplitude=float(row.amplitude),
                                      reflected=True, context_start=i, context=context.tolist())
    return result,data,labels

if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("artifact",type=Path,help="Path to paper artifact root")
    ap.add_argument("univariate",type=Path,help="Directory of original TSB-AD-U CSV files")
    ap.add_argument("--out",type=Path,required=True,help="New JSON file for comparison with example.json")
    args = ap.parse_args()
    obj,data,labels = extract(args.artifact,args.univariate)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(json.dumps(obj,separators=(",",":"))+"\n")
