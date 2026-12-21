"""Render Figure 1 with the original artwork and the primary logged estimates."""
import os,sys
from pathlib import Path
from matplotlib import font_manager
import pandas as pd
from paired_figure import draw_figure1 as d
from paired_figure.check_inputs import example,check_trace,KEYS,LIMIT

def render(output):
    for path in sorted(Path(os.environ['PVLDB_FONT_DIR']).iterdir()):
        if path.suffix.lower() in ('.ttf','.otf','.ttc'):
            font_manager.fontManager.addfont(str(path))
    for family in (d.MAIN,d.AXIS,d.MATH):
        font_manager.findfont(family,fallback_to_default=False)
    inputs=Path(os.environ['PRIOR_ROOT'])/'results'/'revision2'
    df=pd.read_csv(inputs/'B_tests.csv')
    df=df.query("rate==20 and contrast=='gap' and weight=='file'")
    values={(row.split,row.track,row.morph):(row.mean,row.lo,row.hi) for row in df.itertuples()}
    assert set(values)==KEYS and len(df)==len(KEYS)
    assert all(LIMIT[0]<=lo<=m<=hi<=LIMIT[1] for m,lo,hi in values.values())
    e=example()
    check_trace(e)
    d.load_inputs=lambda:(e,values)
    d.render(output)
if __name__=='__main__':render(Path(sys.argv[1]))
