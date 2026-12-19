#!/usr/bin/env python3
"""Render the five approved figure layouts to results/approved_figures.

Optionally set PVLDB_FONT_DIR to a local folder containing the required faces.
Print layout and font diagnostics. Never replace the manuscript's PDFs.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import warnings
import json
import re
import os

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "results" / "approved_figures"
RESULTS_DIR = REPO_ROOT / "results"
CLOSURE_JSON = RESULTS_DIR / "phase2_experiments" / "pre_stage3_closure" / "pre_stage3_closure.json"
STAGE4_JSON = RESULTS_DIR / "stage4_closure" / "stage4_summary.json"
SCALER_TABLE9_CSV = RESULTS_DIR / "revision" / "scaler_table9.csv"

SEEDS = [2027, 2028, 2029]
RATES = [0.02, 0.05, 0.10, 0.20]
RATES_PCT = [0, 2, 5, 10, 20]
MORPHS = [
    ("M1_SingleLong", "M1: 1 Long Burst"),
    ("M2_LocalOutbreak", "M2: 4 Local Bursts"),
    ("M3_HighFreqRecur", "M3: 16 Dispersed Bursts"),
]

PALETTE = {
    "dirty_3nn": "#D55E00",          # vermilion
    "best_trad": "#E69F00",          # orange
    "order_k10": "#CC79A7",          # reddish purple
    "b1_selftrim_w2_10": "#7A5195",  # muted purple
    "p3a_B10_m4": "#0072B2",         # strong blue
    "p3b_std": "#009E73",            # bluish green
    "p3b_iqr": "#56B4E9",            # sky blue
    "oracle_cb": "#222222",          # near-black
}

# Figure 1 has its own page box in paired_figure. Retain the other four original sizes.
# The width and height of Fig. 5 are fixed for its single-column slot.
SIZE = {2: (1071.1513671875, 480.9866638183594),
        3: (1071.1513671875, 480.9866638183594),
        4: (1016.5369873046875, 277.50299072265625),
        5: (726.735595703125, 304.0712585449219)}
EN, AXIS, EQUATION = 'Times New Roman', 'Arial', 'Cambria Math'
STYLE = {
    'font.family': EN, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#44494e', 'axes.linewidth': 0.85, 'text.hinting': 'none',
    'xtick.color':'#252A2D','ytick.color':'#252A2D','text.color':'#15191E','axes.labelcolor':'#171B1E',
    'pdf.fonttype': 42, 'figure.dpi': 144, 'savefig.facecolor': 'white',
    'svg.fonttype': 'path', 'svg.hashsalt': 'pvldb-fig-preview-1',
    'mathtext.fontset': 'custom', 'mathtext.fallback': None,
    'mathtext.default': 'it',
    **{'mathtext.' + k: EQUATION for k in ('it','rm','bf','bfit','cal','sf','tt')},
}

def fonts():
    if os.environ.get("PVLDB_FONT_DIR"):
        directory = Path(os.environ["PVLDB_FONT_DIR"]).expanduser()
        if not directory.is_dir():
            raise ValueError("PVLDB_FONT_DIR must be a directory")
        for path in sorted(directory.rglob('*')):
            if path.suffix.lower() in ('.ttf','.ttc','.otf'):
                fm.fontManager.addfont(path)
    for family in (EN, AXIS, EQUATION):
        for wt in (['normal'] if family == EQUATION else ['normal','bold']):
            path = fm.findfont(fm.FontProperties(family=family, weight=wt), fallback_to_default=False)
            face = fm.get_font(path)
            assert face.family_name == family and (wt != 'bold' or 'Bold' in face.style_name)
            print(f'{face.family_name} {face.style_name} / {Path(path).name}')

def canvas(num):
    return plt.figure(figsize=np.array(SIZE[num])/72)

def panel(fig, x0, top, x1, bottom):
    width, height = fig.get_size_inches()*72
    return fig.add_axes((x0/width, 1-bottom/height, (x1-x0)/width, (bottom-top)/height))

def export(fig, num):
    for ax in fig.axes:
        for axis in [ax.xaxis, ax.yaxis]:
            for t in [axis.label, axis.offsetText, *axis.get_ticklabels()]:
                t.set_fontfamily(AXIS)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    metrics = []
    hidden = {t for ax in fig.axes for axis in [ax.xaxis,ax.yaxis] for tick in axis.get_major_ticks()
              if tick not in axis._update_ticks() for t in [tick.label1,tick.label2]}
    for t in fig.findobj(Text):
        if t in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        rect=t.get_window_extent(renderer=renderer)
        if not rect.width or not rect.height:
            continue
        gap = min(rect.x0, rect.y0, fig.bbox.width-rect.x1, fig.bbox.height-rect.y1) * 72 / fig.dpi
        if gap < 1.5:
            print('MARGIN',num,repr(t.get_text()),round(gap,2))
        metrics.append((round(gap,2),t.get_text()))
    width,height=SIZE[num]
    base=OUT / f'Figure_{num}'
    from io import BytesIO
    buffer = BytesIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None}, bbox_inches=None)
    svg = buffer.getvalue().decode("utf-8")
    glyphs=sorted(set(re.findall(r'<path id="([A-Za-z0-9-]+)-[0-9a-f]+"',svg)))
    assert not any(name in svg for name in ('DejaVu','STIX','LiberationSans','cmr10'))
    assert 'TimesNewRoman' in svg and 'Arial' in svg and 'CambriaMath' in svg, glyphs
    print(f'Figure {num}: {width:.4f} × {height:.4f} pt, minimum text margin {min(metrics)[0]} pt, {glyphs}', flush=True)
    fig.savefig(base.with_suffix(".pdf"), metadata={"CreationDate": None}, bbox_inches=None)
    fig.savefig(OUT / f"Figure_{num}.png",dpi=300,facecolor="white")
    plt.close(fig)

def plot_paired_donors():
    if __package__:
        from .paired_figure.draw_figure1 import render
    else:
        from paired_figure.draw_figure1 import render
    render(OUT)


def seed_means(df: pd.DataFrame, n_exp: int) -> pd.DataFrame:
    """Validate complete file/seed grid before computing equal-file seed means."""
    assert set(df["seed"]) == set(SEEDS) and df["file"].nunique() == n_exp
    groups = df.groupby(["seed", "morph", "rho"], as_index=False)
    assert groups.ngroups == 39 and len(df) == n_exp * 39
    assert not df.duplicated(["seed", "morph", "rho", "file"]).any()
    assert not df.filter(regex="_(AP|VUS)$").isna().any().any()
    return groups.mean(numeric_only=True)


def load_event_split_seed_stats(backbone: str, sp: str) -> pd.DataFrame:
    """Return DataFrame with columns: seed, morph, rho, <method>_AP, <method>_VUS."""
    n_exp = 154 if sp == "U_Eva" else 113
    if backbone == "R2_Chronos2":
        df = pd.read_csv(RESULTS_DIR / f"phase2_experiments/stream2_r2_protoB/event_split_{sp}_all_cells.csv")
        return seed_means(df, n_exp)

    bdir = "r1_paano" if backbone == "R1_PaAno" else "r3_raw"
    rows = []
    for sd in SEEDS:
        rdir = RESULTS_DIR / f"leakfree_protoB_event_split/{bdir}/runs/{sp}_seed{sd}"
        for jp in sorted(rdir.glob("*.json")):
            d = json.loads(jp.read_text())
            for cval in d["cells"].values():
                row = {"file": d["file"], "seed": sd, "morph": cval["morph"], "rho": float(cval["rho_target"])}
                for mk, mv in cval["metrics"].items():
                    row[f"{mk}_AP"] = mv["AP"] * 100.0
                    row[f"{mk}_VUS"] = mv["VUS_PR"] * 100.0
                rows.append(row)
    return seed_means(pd.DataFrame(rows), n_exp)


def load_cross_series_dedup_seed_stats(backbone: str, sp: str) -> pd.DataFrame:
    n_exp = 290 if sp == "U_Eva" else 131
    bdir = {"R1_PaAno": "r1_paano", "R2_Chronos2": "r2_chronos2", "R3_RawRobust": "r3_raw"}[backbone]
    df = pd.read_csv(RESULTS_DIR / f"phase2_experiments/pre_stage3_closure/cross_series_dedup_{bdir}_{sp}_allseeds.csv")
    return seed_means(df, n_exp)


def extract_mean_sd_curve(seed_df: pd.DataFrame, morph: str, col: str) -> tuple[np.ndarray, np.ndarray]:
    select = (seed_df["rho"] == 0.0) | (seed_df["morph"] == morph)
    table = seed_df[select].pivot(index="rho", columns="seed", values=col)
    vals = table.loc[[0.0, *RATES], SEEDS].to_numpy(dtype=float)
    assert vals.shape == (5, 3) and np.isfinite(vals).all()
    return vals.mean(axis=1), vals.std(axis=1, ddof=1)


def page_text(fig, x, top, text, size, bold=False, ha='center', family=EN,
              color='#171B1E', **kwargs):
    w,h=fig.get_size_inches()*72
    return fig.text(x/w, 1-top/h, text, fontsize=size, fontfamily=family,
                    fontweight='bold' if bold else 'normal', color=color,
                    va='center', ha=ha, **kwargs)


def rule(fig, x1, top1, x2, top2, color='#ABBAC3', lw=.8, **props):
    w,h=fig.get_size_inches()*72
    fig.add_artist(Line2D([x1/w,x2/w], [1-top1/h,1-top2/h], transform=fig.transFigure,
                          color=color, lw=lw, solid_capstyle='butt', **props))


def page_marker(fig, x, top, mark, color, ms, edge='white', edge_width=.75):
    w,h=fig.get_size_inches()*72
    fig.add_artist(Line2D([x/w],[1-top/h],marker=mark,mfc=color,mec=edge,
                          markersize=ms,mew=edge_width,lw=0,transform=fig.transFigure,zorder=6))


def sweep_ticks(lo,hi):
    # Tick locations change only for legibility. The plot limits are shared within each track and split.
    for step in (5., 2.5, 2., 1., .5, .25):
        ticks=np.arange(np.ceil(lo/step),np.floor(hi/step)+1)*step
        if len(ticks)>=3:
            return ticks
    raise ValueError((lo,hi))


def plot_protoB_3paradigms(protocol: str) -> None:
    is_es=protocol=="event_split"
    num = 2 if is_es else 3
    loader=load_event_split_seed_stats if is_es else load_cross_series_dedup_seed_stats
    u_n,m_n=(154,113) if is_es else (290,131)
    p_lbl="EventSplit" if is_es else "CrossSeries, singleton targets"
    backbones=[("R1_PaAno","R1: PaAno (CleanEnc)"), ("R2_Chronos2","R2: Chronos-2 Only"),
               ("R3_RawRobust","R3: Raw Robust")]
    a3_df=pd.read_csv(RESULTS_DIR/"stage4_closure/exp_A3_anchors_iqr/a3_protoB_iqr_r1_r3_all_cells.csv")
    dedup_keep_map=json.loads((CLOSURE_JSON.parent/"dedup_cross_series_cohorts.json").read_text())
    bk_to_a3={"R1_PaAno":"r1_paano","R3_RawRobust":"r3_raw"}
    # Line weight, fill, and marker shape together identify overlapping methods.
    # 3b-IQR remains endpoint-only on R1 and R3.
    styles={
        # display label, color, dash, marker, size, width, fill opacity, z, open marker
        'oracle': ('OrCB (Oracle)',PALETTE['oracle_cb'],(0,(3.7,1.85)),'',0,1.52,0,3,False),
        'dirty': ('Dirty 3-NN',PALETTE['dirty_3nn'],'-','o',4.55,2.08,.12,6,False),
        'order': ('Order-k 10%',PALETTE['order_k10'],(0,(1.25,1.85)),'s',3.80,1.23,.07,2,True),
        'self': ('B1-SelfTrim',PALETTE['b1_selftrim_w2_10'],'-.','^',4.20,1.28,.07,2.5,True),
        '3a': ('Macro-3a',PALETTE['p3a_B10_m4'],'-','s',4.4,2.12,.11,4,False),
        'std': ('Macro-3b-std',PALETTE['p3b_std'],'-','D',4.55,2.22,.12,5,False),
        'iqr': ('Macro-3b-IQR',PALETTE['p3b_iqr'],'--','v',4.6,1.52,.08,5.4,True)}
    fig=canvas(num)
    origins=(61.3,586.4)
    unit=150.25
    pitch=160.65
    span=pitch*2+unit
    tops=(76.4,201.55,326.7)
    h=109.3
    handles={}
    plotted=0
    for r_i,(bk,bk_lbl) in enumerate(backbones):
        std_col = "p3b_B8_m3_std25" if bk=="R2_Chronos2" else "p3b_B8_m3_mad25"
        cols=dict(oracle='oracle_cb',dirty='dirty_3nn',order='order_k10',
                  self='b1_selftrim_w2_10',**{'3a':'p3a_B10_m4'},std=std_col)
        if bk=="R2_Chronos2":
            cols['iqr']='p3b_B8_m3_iqr25'
        top=tops[r_i]
        page_text(fig,11.9,top+h/2,bk_lbl,11.72,True,family=AXIS,rotation=90)
        page_text(fig,26.0,top+h/2,"AP (%)",11.85,True,family=AXIS,rotation=90)
        for gi,(sp,n_sp) in enumerate([("U_Eva",u_n),("M_Eva",m_n)]):
            sdf=loader(bk,sp)
            group_axes=[]
            for j,(mk,mlbl) in enumerate(MORPHS):
                x0=origins[gi]+j*pitch
                ax=panel(fig,x0,top,x0+unit,top+h)
                group_axes.append(ax)
                ax.set_axisbelow(True)
                for name,m_col in cols.items():
                    cname=f"{m_col}_AP"
                    assert cname in sdf.columns, (protocol,bk,sp,cname)
                    label,col,ls,mrk,ms,lw,opacity,z,open_mark=styles[name]
                    mu,sd=extract_mean_sd_curve(sdf,mk,cname)
                    ln,=ax.plot(RATES_PCT,mu,label=label,color=col,linestyle=ls,
                                marker=mrk or None,markersize=ms,lw=lw,zorder=z,
                                markerfacecolor='white' if open_mark else col,
                                markeredgecolor=col if open_mark else 'white',
                                markeredgewidth=.93 if open_mark else .40,
                                solid_capstyle='round',solid_joinstyle='round')
                    handles[name]=ln
                    plotted+=len(mu)
                    if name!='oracle':
                        ax.fill_between(RATES_PCT,mu-sd,mu+sd,color=col,alpha=opacity,
                                        linewidth=0,zorder=1)
                if bk in bk_to_a3:
                    part=a3_df[(a3_df["protocol"]==protocol)&(a3_df["backbone"]==bk_to_a3[bk])
                               &(a3_df["split"]==sp)&(a3_df["morph"]==mk)]
                    if not is_es:
                        keep_s=set(dedup_keep_map[f"{sp}_keep_{n_sp}"])
                        part=part[part.file.isin(keep_s)]
                    assert len(part)==3*n_sp and part["file"].nunique()==n_sp
                    assert not part.duplicated(["file","seed"]).any()
                    v=part.groupby("seed")[["iqr0_AP","iqr20_AP"]].mean().loc[SEEDS].to_numpy(float)
                    assert v.shape==(3,2) and np.isfinite(v).all()
                    ax.errorbar([0,20],v.mean(axis=0),yerr=v.std(axis=0,ddof=1),
                                color=PALETTE["p3b_iqr"],ls="None",marker="v",markersize=5.1,
                                mfc="white",mec="#2384B3",mew=.91,elinewidth=1.09,capsize=2.3,zorder=7)
                    plotted+=2
                ax.set_xticks(RATES_PCT)
                ax.tick_params(axis='both',which='major',labelsize=12.9,pad=2.4,
                               length=3.25,width=.76,direction='out')
                ax.tick_params(axis='x',labelbottom=(r_i==2))
                if j:
                    ax.tick_params(axis='y',left=False,labelleft=False)
                    ax.spines['left'].set_color('#C4CDD1')
                    ax.spines['left'].set_linewidth(.65)
                ax.grid(axis='y',color='#C1CBD2',linewidth=.69,linestyle=(0,(3.1,2.25)),alpha=.8)
                ax.grid(axis='x',color='#DCE3E8',linewidth=.62,linestyle=(0,(2.4,3)),alpha=.62)
                if r_i==0:
                    page_text(fig,x0+unit/2,62.0,mlbl,13.93,True)
            lo=min(ax.dataLim.y0 for ax in group_axes)
            hi=max(ax.dataLim.y1 for ax in group_axes)
            pad=max(0.7,.075*(hi-lo))
            ticks=sweep_ticks(lo-pad,hi+pad)
            for ax in group_axes:
                ax.set_yticks(ticks,labels=[f'{t:g}' for t in ticks])
                ax.set_ylim(lo-pad,hi+pad)
    assert plotted==594, plotted
    for x0,g,n in ((origins[0],'U',u_n),(origins[1],'M',m_n)):
        mid=x0+span/2
        t=page_text(fig,mid,39.6,f"TSB-AD-{g} ({p_lbl}, $𝑛={n}$)",16.2,True)
        half=t.get_window_extent(renderer=fig.canvas.get_renderer()).width*36/fig.dpi
        for a,b in ((x0,mid-half-9),(mid+half+9,x0+span)):
            if b-a>6:
                rule(fig,a,39.5,b,39.5,'#B2C2CA',.94)
        page_text(fig,mid,464.8,"Nominal contamination (%)",13.9,family=AXIS)
    leg=fig.legend(handles=[handles[k] for k in styles],loc='center',ncol=7,
                   bbox_to_anchor=(.508,1-14.25/SIZE[num][1]),fontsize=14.45,
                   frameon=True,edgecolor='#C7D0D5',borderpad=.255,handlelength=2.0,
                   handletextpad=.48,columnspacing=1.42,markerscale=1.26)
    leg.get_frame().set_linewidth(.78)
    rule(fig,544.4,31.7,544.4,469.3,'#A0ADB4',.98,ls=(0,(4,3.4)))
    print(f'Figure {num}: 18 panels, {plotted} AP estimates, 3 seeds per estimate.')
    export(fig,num)

def plot_scaler_poisoning() -> None:
    table = pd.read_csv(SCALER_TABLE9_CSV)
    data = table[table["weight"] == "file"].set_index(["cohort", "method"], verify_integrity=True)

    # The key, both plots and the count column follow Table 9 top to bottom.
    scalers = [
        ("Zscore", "z-score", "#D55E00", ""),
        ("Robust", "Robust", "#0072B2", ""),
        ("MADstd", "MAD floor", "#CC79A7", ""),
        ("HB", "HB", "#E69F00", ""),
        ("Prefix", "Prefix HB", "#56B4E9", ""),
        ("Oracle", "Oracle HB", "#009E73", "//"),
    ]
    cohorts = [
        ("All", 144, "All (144)"),
        ("RD", 114, "Real-dirty (114)"),
        ("ZD", 30, "Zero-dirty (30)"),
    ]

    for ck, n_exp, _ in cohorts:
        part = data.loc[ck].loc[[s[0] for s in scalers]]
        assert (part["n"] == n_exp).all() and part["orcb_same_AP"].between(31, 63).all()

    fig = canvas(5)
    # Keep the approved single-column page box. The right-hand key identifies
    # the six scalers in the left-to-right order of each group in (a).
    ax1 = panel(fig, 41, 48, 337, 258)
    ax2 = panel(fig, 499, 48, 656, 258)
    x = np.arange(len(cohorts))
    w = 0.145
    for j,(key,_,col,hatch) in enumerate(scalers):
        ap = [data.loc[(cohort,key),'orcb_same_AP'] for cohort,_,_ in cohorts]
        ax1.bar(x+(j-2.5)*w, ap, w*.95, color=col, edgecolor='white', lw=.50, hatch=hatch)
    assert np.allclose(data.loc['ZD','dirty_AP'], data.loc['ZD','orcb_same_AP'])
    ax1.set(xticks=x,xticklabels=['All','RD','ZD'],yticks=[0,20,40,60], ylim=(0,67),xlim=(-.5,2.5))
    fig.text(184/726.7356, .946, '(a) OrCB AP (%)', fontsize=22.4, fontweight='bold', ha='center',va='center')
    fig.text(505/726.7356, .946, r'(b) RD refit $Δ_{\mathrm{sc}}$ (pp)',fontsize=22.4,fontweight='bold',ha='center',va='center')
    page_text(fig,686.6,16.7,r'$𝑛$ (>10×)',19.1,True)
    y=np.arange(len(scalers))
    change=[float(data.loc[('RD',k),'delta_sc_AP']) for k,*_ in scalers]
    cnt=[int(data.loc[('RD',k),'blowups']) for k,*_ in scalers]
    assert min(change)>-.5 and max(change)<2
    ax2.barh(y,change,height=.56,color=[s[2] for s in scalers],edgecolor='none')
    ax2.axvline(0,color='#333333',lw=1.1)
    ax2.set(xticks=[-.5,0,1,2],xticklabels=['−0.5','0','1','2'],xlim=(-.55,2.05),yticks=[],ylim=(5.5,-.5))
    ax2.axhline(4.5,xmin=0,xmax=1,ls='--',color='#909090',lw=.85)
    for j,(_,label,col,hatch) in enumerate(scalers):
        ax2.add_patch(plt.Rectangle((-.922,j-.246),.112,.492,transform=ax2.get_yaxis_transform(),
                                    edgecolor='white',facecolor=col,hatch=hatch,clip_on=False,lw=.3))
        ax2.text(-.753,j,label,fontsize=20.6,ha='left',va='center',transform=ax2.get_yaxis_transform(),
                 fontfamily=AXIS,clip_on=False)
        ax2.text(1.195,j,str(cnt[j]),fontsize=21.5,ha='center',va='center',transform=ax2.get_yaxis_transform(),
                 clip_on=False)
        # Labels clarify sub-point shifts hidden by the zero line at column scale.
        if abs(change[j]) < .05:
            value = f"{change[j]:+.3f}" if abs(change[j]) < .005 else f"{change[j]:+.2f}"
            ax2.text(.148,j,value.replace('-', '−'),ha='left',va='center',fontsize=19.8,
                     color='#292F33',family=AXIS,clip_on=False,
                     bbox=dict(fc='white',ec='none',pad=.28))
    for ax,axis in [(ax1,'y'),(ax2,'x')]:
        ax.tick_params(axis='both',labelsize=19.3,pad=5)
        ax.grid(axis=axis,ls='--',alpha=.34,lw=1.1)
        ax.set_axisbelow(True)
    # Keep the negative tick optically separate from zero.
    from matplotlib.transforms import ScaledTranslation
    neg=ax2.get_xticklabels()[0]
    neg.set_transform(neg.get_transform()+ScaledTranslation(-2.6/72,0,fig.dpi_scale_trans))
    export(fig, 5)


def strip(fig,x0,y0,x1,y1,color):
    from matplotlib.patches import Rectangle
    w,h=fig.get_size_inches()*72
    fig.add_artist(Rectangle((x0/w,1-y1/h),(x1-x0)/w,(y1-y0)/h,
                            transform=fig.transFigure,facecolor=color,ec='none',zorder=-2))


def plot_vldb_systems() -> None:
    from matplotlib.ticker import NullLocator, FixedLocator, LogFormatterMathtext
    s4 = json.loads(STAGE4_JSON.read_text())["A2_systems_faiss"]["highdim_faiss_and_samekernel_3b"]
    cl2 = json.loads(CLOSURE_JSON.read_text())["mine2"]
    df_f = pd.DataFrame(s4["faiss_rows"])
    df_m = pd.DataFrame(s4["macro_gemm_rows"])
    e2e = cl2["e2e_reconciled_gpu"]
    fig=canvas(4)
    red,blue,green,gold=(PALETTE[x] for x in ('dirty_3nn','p3a_B10_m4','p3b_std','best_trad'))
    ink='#20252A'
    grid='#BDCAD2'
    title_y=18.0
    header=42.2
    top,bottom=55.5,224.5
    tick_fs=12.5
    for x in (275,559):
        rule(fig,x,9.6,x,264.0,'#AFBDC5',.8)
    def xguide(ax,values):
        ax.patch.set_alpha(0)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(values))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x',which='major',color=grid,ls=(0,(2.5,2.6)),lw=.79,alpha=.93)
        ax.tick_params(axis='x',labelsize=tick_fs,pad=2.4,width=.9,length=3.7)
        ax.set_axisbelow(True)
    def key(x,y,label,marker,col,size=12.9):
        page_marker(fig,x,y,marker,col,8.75 if marker!='D' else 8.1)
        page_text(fig,x+8.7,y+.2,label,size,ha='left')

    # (a) Align each dimension with its recall column. The color key and
    # numeric percentages share a separate band above the log-time bars.
    page_text(fig,137.5,title_y,"(a) CPU FAISS ($𝑅=50{,}000$)",15.6,True)
    dim_info=[(64,'PaAno'),(768,'Chronos-2'),(2880,'SWaT Raw')]
    index_info=[('FAISS-FlatL2','FlatL2',red),('FAISS-IVFFlat','IVFFlat',blue),
                ('FAISS-HNSWFlat','HNSWFlat',green)]
    strip(fig,5.1,29.4,266.9,53.3,'#EEF2F5')
    page_text(fig,38.8,header,'Recall@3',12.95,True)
    xstart,xend=70.25,266.9
    centers=xstart+(np.arange(3)+.5)*(xend-xstart)/3
    for x,(_,name) in zip(centers,dim_info):
        page_text(fig,x,header,name,12.52,True)
    for y in (69.65,85.4):
        rule(fig,5.1,y,266.9,y,'#DFE5E9',.53)
    rule(fig,5.1,101.4,266.9,101.4,'#B6C4CF',.78)
    ax1=panel(fig,xstart,110.6,xend,bottom)
    ax1.set_yscale("log")
    ax1.set(xlim=(-.5,2.5),ylim=(10,30000))
    ax1.yaxis.set_major_locator(FixedLocator([10,100,1000,10000]))
    ax1.yaxis.set_major_formatter(LogFormatterMathtext())
    ax1.yaxis.set_minor_locator(NullLocator())
    ax1.set_xticks(range(3),[f'$𝐷={dv}$' for dv,_ in dim_info])
    ax1.tick_params(axis='x',labelsize=12.65,pad=3.7,width=.9,length=3.7)
    ax1.tick_params(axis='y',labelsize=tick_fs,pad=3,width=.9,length=3.7)
    ax1.set_ylabel('Time (ms, log scale)',fontsize=12.02,fontweight='bold',labelpad=4.8)
    ax1.grid(axis='y',which='major',color=grid,ls=(0,(2.5,2.6)),lw=.79,alpha=.93)
    ax1.set_axisbelow(True)
    for i,(pref,label,col) in enumerate(index_info):
        y=61.85+i*15.75
        strip(fig,8.2,y-3.85,16.4,y+3.85,col)
        page_text(fig,20.2,y,label,12.2,ha='left')
        times=[]
        for j,(dv,_) in enumerate(dim_info):
            q=df_f[(df_f.R==50_000)&(df_f.D==dv)&df_f['index'].str.startswith(pref)]
            assert len(q)==1
            rec=q.iloc[0]
            v,rv=float(rec.query_med_ms),float(rec.recall_at_3_pct)
            assert 10<v<30000 and 0<=rv<=100
            times.append(v)
            lab='100%' if i==0 else f"{rv:.1f}%"
            page_text(fig,centers[j],y,lab,12.82,rv<85,color='#AA272C' if rv<85 else ink)
        # The bar tip gives the measured time. Display limits exclude zero.
        ax1.bar(np.arange(3)+(i-1)*.246,times,width=.221,color=col,edgecolor='none',zorder=3)
    page_text(fig,137.5,259.4,'10,000 queries on 8 threads',13.0,True,family=AXIS)

    # (b) The marker and dash identify the dimension. All four time series
    # retain the recorded x coordinates. Speedups refer to R = 50,000 only.
    page_text(fig,417,title_y,"(b) Macro-3b cleaning on an RTX 4090",15.35,True)
    ax2=panel(fig,327.5,top,547,bottom)
    ax2.set(yscale='log',ylim=(.74,510.),xlim=(0,55))
    ax2.set_xticks([2.048,8.192,20,50],['2k','8k','20k','50k'])
    ax2.set_ylabel("GEMM time (ms, log scale)",fontsize=12.1,fontweight='bold',labelpad=1.2)
    ax2.tick_params(axis='both',labelsize=tick_fs,pad=2.65,width=.9,length=3.7)
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.set_axisbelow(True)
    ax2.grid(axis='both',which='major',color=grid,ls=(0,(2.5,2.6)),lw=.8,alpha=.94)
    page_text(fig,427.75,259.4,'Reference bank size $𝑅$',13.2,True,family=AXIS)
    for dv,mk,ls,col1,col2 in [(64,'o','-',red,blue),(768,'s',(0,(3.4,2.1)),gold,green)]:
        sub=df_m[df_m.D==dv].sort_values('R')
        assert sub.R.tolist()==[2048,8192,20000,50000]
        assert sub[['exact_gemm_med_ms','approx_gemm_med_ms']].gt(0).all().all()
        for mode,cc in [('exact',col1),('approx',col2)]:
            ax2.plot(sub.R/1000,sub[mode+'_gemm_med_ms'],marker=mk,color=cc,ls=ls,
                     lw=2.15,ms=7.35 if mode=='exact' else 6.65,
                     mfc=cc if mode=='exact' else 'white',
                     mec='white' if mode=='exact' else cc,
                     mew=.68 if mode=='exact' else 1.77,zorder=4)
        end=sub.iloc[-1]
        speed=end.same_kernel_speedup
        assert round(end.exact_gemm_med_ms/end.approx_gemm_med_ms,1)==round(speed,1)
        yex,yap=end.exact_gemm_med_ms,end.approx_gemm_med_ms
        color_ex='#9D6400' if dv==768 else '#B04B02'
        color_ap='#007553' if dv==768 else '#005F98'
        def tag(label,y,color,offset):
            ax2.annotate(label,(50,y),xytext=(5,offset),textcoords="offset points",
                         color=color,ha='right',va='center',fontsize=13.35,fontweight='bold',
                         zorder=6)
        tag(f'{yex:.0f} ms',yex,color_ex,14.2 if dv==768 else -19.6)
        tag(f'{speed:.1f}×',yap,color_ap,14.5 if dv==768 else -15.3)
    strip(fig,283,29.4,550.4,53.3,'#EEF2F5')
    # Compact 2-by-2 key. Each dimension is shown with both curves.
    for x,dv,x1,col1,col2,mk in [(286.9,64,325.4,red,blue,'o'),(419.0,768,462.4,gold,green,'s')]:
        page_text(fig,x,header-.4,f'𝐷={dv}',11.64,ha='left',family=EQUATION)
        for xx,col,word in ((x1,col1,'Exact'),(x1+40.4,col2,'Approx.')):
            if col==col1:
                page_marker(fig,xx,header,mk,col,7.48,edge_width=.53)
            else:
                page_marker(fig,xx,header,mk,'white',6.34,edge=col,edge_width=1.60)
            page_text(fig,xx+6.25,header,word,11.65,ha='left')
    rule(fig,414.8,34.7,414.8,49.7,'#B4C2CB',.83)
    e2e_items = [
        ("R3_Raw_C1_D96_RTX4090", "R3 Raw ($𝐶=1$, $𝐷=96$)"),
        ("R1_PaAno_C1_RTX4090", "R1 PaAno ($𝐶=1$, $𝐷=64$)"),
        ("R2_C1_stride16_RTX4090", "R2 Chronos-2 ($𝐶=1$, $𝑠=16$)"),
        ("R1_PaAno_C19_RTX4090", "R1 PaAno ($𝐶=19$, $𝐷=64$)"),
        ("R3_Raw_C30_D2880_RTX4090", "R3 Raw ($𝐶=30$, $𝐷=2880$)"),
        ("R2_C1_stride1_RTX4090", "R2 Chronos-2 ($𝐶=1$, $𝑠=1$)"),
        ("R2_C19_stride16_RTX4090", "R2 Chronos-2 ($𝐶=19$, $𝑠=16$)"),
        ("R2_C19_stride1_RTX4090", "R2 Chronos-2 ($𝐶=19$, $𝑠=1$)"),
    ]
    y_idx = np.arange(len(e2e_items))
    enc_vals = np.array([float(e2e[k]["encode_med_ms"]) for k, _ in e2e_items])
    sch_vals = np.array([float(e2e[k]["search_gemm_ms"]) for k, _ in e2e_items])
    tot_vals = enc_vals + sch_vals
    assert (enc_vals > 0).all() and (sch_vals > 0).all()
    np.testing.assert_allclose(tot_vals, [float(e2e[k]["e2e_gemm_ms"]) for k, _ in e2e_items])

    # (c) Bar endpoints encode total latency on the common log scale.
    # Search uses an independent diamond. The prep share is tabulated.
    label_x=718.0
    ax3=panel(fig,725.85,top,883.5,bottom)
    xguide(ax3,[.1,1,10,100,1000,10000])
    ax3.set(xlim=(.1,25000),ylim=(len(e2e_items)-.5,-.5))
    ax3.spines['left'].set_visible(True)
    ax3.spines['left'].set_color('#687A85')
    page_text(fig,788.,title_y,"(c) GPU batch time on synthetic inputs ($𝑅=2048$)",15.35,True)
    strip(fig,567.5,29.4,1011.5,53.3,'#EEF2F5')
    page_text(fig,642.7,header,"Representation",13.2,True)
    key(731.5,header,"Search time","D",gold,12.95)
    strip(fig,809.9,header-3.7,822.5,header+3.7,blue)
    page_text(fig,826.7,header+.2,"Est. total",12.95,ha='left')
    page_text(fig,912.9,header,"Total (ms)",12.15,True)
    page_text(fig,977.8,header,"Prep. share",12.1,True)
    for i,((_,label),total,search,enc) in enumerate(zip(e2e_items,tot_vals,sch_vals,enc_vals)):
        assert .1<search<total<25000
        step=(bottom-top)/len(e2e_items)
        y=top+(i+.5)*step
        if i%2:
            strip(fig,567.5,y-step/2,1011.5,y+step/2,'#F5F8FA')
        compact=re.sub(r'([𝐶𝐷𝑠]) *= *',r'\1\\!=\\!',label)
        page_text(fig,label_x,y,compact,12.15,ha='right')
        page_text(fig,935.6,y,f'{total:,.1f}',13.0,ha='right')
        page_text(fig,997.5,y,f'{100.*enc/total:.1f}%',13.05,ha='right')
    ax3.barh(y_idx,tot_vals,height=.59,color=blue,edgecolor='none',zorder=3)
    ax3.plot(sch_vals,y_idx,marker='D',ms=7.1,mec='white',mfc=gold,mew=.95,lw=0,zorder=6)
    page_text(fig,801.8,259.4,"Estimated batch latency (ms, log scale)",12.85,True,family=AXIS)
    export(fig,4)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figures', nargs='*', type=int, default=[])
    args = parser.parse_args()
    selected = args.figures or [1, 2, 3, 4, 5]
    if any(n not in range(1, 6) for n in selected):
        parser.error("Choose figure numbers 1 through 5.")
    inputs = {
        2: [RESULTS_DIR / "leakfree_protoB_event_split/r1_paano/runs/U_Eva_seed2027",
            RESULTS_DIR / "phase2_experiments/stream2_r2_protoB/event_split_U_Eva_all_cells.csv"],
        3: [CLOSURE_JSON.parent / "cross_series_dedup_r1_paano_U_Eva_allseeds.csv"],
        4: [STAGE4_JSON, CLOSURE_JSON],
    }
    if any(not path.exists() for n in selected for path in inputs.get(n, ())):
        parser.error("Redrawing Figures 2–4 requires the named release tarball. "
                     "See REPRODUCTION.md. From a Git checkout, select 1 5.")
    fonts()
    warnings.filterwarnings('error',message="Glyph .* missing from font.*")
    OUT.mkdir(parents=True, exist_ok=True)
    functions = {1: plot_paired_donors, 2: lambda: plot_protoB_3paradigms('event_split'),
                 3: lambda: plot_protoB_3paradigms('cross_series'), 4: plot_vldb_systems,
                 5: plot_scaler_poisoning}
    with mpl.rc_context(STYLE):
        for num in selected:
            functions[num]()


if __name__ == '__main__':
    main()
