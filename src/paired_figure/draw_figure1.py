"""Approved artwork for Figure 1. Use src/render_approved_figures.py 1."""
from __future__ import annotations

import warnings

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as Curve
import numpy as np

from .check_inputs import LIMIT, MORPHS, SPLITS as COHORTS, TRACKS, load_inputs

# Configuration. Coordinates are in bp at the intended 0.99 text width.
W = 499.375
H = W * 331.062255859375 / 899.69873046875
DPI = 432
NOMINAL = 20
MAIN, AXIS, MATH = "Times New Roman", "Arial", "Cambria Math"
INK, TEXT, EDGE, GRID, RULE = "#222222", "#444444", "#444444", "#CECECE", "#B7B7B7"
SPLITS = {"U": (*COHORTS["U"], "#0072B2", "o"), "M": (*COHORTS["M"], "#009E73", "s")}
TICKS = (0, 5, 10, 15, 20)
TITLE, HEAD, ROW, NOTE, TICK = 9.65, 8.45, 8.4, 7.9, 7.55
DIVIDER = 224.2
TITLE_Y = 8.75

class Canvas:
    """White vector page. The y coordinate increases downward."""
    def __init__(self):
        self.fig = plt.figure(figsize=(W / 72, H / 72), dpi=216)
        self.ax = self.fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
        self.ax.set_axis_off()

    def text(self, x, y, value, size=NOTE, bold=False, family=MAIN,
             color=INK, ha="center", **props):
        return self.ax.text(x, y, value, va="center", ha=ha, fontsize=size, color=color,
                            family=family, weight="bold" if bold else "normal",
                            zorder=10, **props)

    def line(self, x1, y1, x2, y2, color=EDGE, width=.5, dash=None, layer=2):
        self.ax.plot((x1, x2), (y1, y2), color=color, lw=width,
                     ls=(0, dash) if dash else "-", solid_capstyle="butt",
                     dash_capstyle="butt", zorder=layer)

    def rect(self, x, y, w, h, fill, stroke="none", width=0, layer=3):
        self.ax.add_patch(Rectangle((x,y), w,h, facecolor=fill, edgecolor=stroke,
                                    lw=width, zorder=layer, joinstyle="miter"))


def tint(color, amount):
    return tuple(1-amount*(1-x) for x in mpl.colors.to_rgb(color))


# One continuous, zero-based time coordinate for each target record.
SIGNAL, INJECTED, SLOT = "#14191F", "#1768BB", "#FBE0DD"
ARROW, TEST = "#858E9D", "#EAF3F9"
ROWS = (
    ("ES","EventSplit (ES)","Earlier event","#265D99","#D7E7F8"),
    ("CS","CrossSeries (CS)","Rescaled peer","#B95808","#F9DFC2"),
    ("Naive","Naive (diagnostic)","Reused test event","#14754B","#D1EAD6"),
)
XA,XB=16.65,214.4
FIRST,STEP,DY=45.15,39.55,19.40

def trace_y(v,top,height=DY):
    v=np.asarray(v,dtype=float)
    if not np.isfinite(v).all() or v.min() < -11.15 or v.max()>2.75:
        raise ValueError("All samples must be in bounds.")
    return top+(2.75-v)*height/13.90

def back_arrow(c,src,dest,top,tip,from_inset):
    """The head points from the observed donor toward the fixed history slot."""
    r=2.35
    if from_inset:
        pts=[(src,top)]
        codes=[Curve.MOVETO]
    else:
        pts=[(src,tip+.5),(src,top+r),(src,top),(src-r,top)]
        codes=[Curve.MOVETO,Curve.LINETO,Curve.CURVE3,Curve.CURVE3]
    pts.extend([(dest+r,top),(dest,top),(dest,top+r),(dest,tip-2)])
    codes.extend([Curve.LINETO,Curve.CURVE3,Curve.CURVE3,Curve.LINETO])
    c.ax.add_patch(PathPatch(Curve(pts,codes),fc="none",ec=ARROW,lw=.94,zorder=5))
    c.ax.add_patch(Polygon([(dest,tip),(dest-2.0,tip-3.54),(dest+2.0,tip-3.54)],fc=ARROW,ec='none',zorder=6))

def dashed(c,lo,hi,y,h,color):
    c.ax.add_patch(Rectangle((lo,y),hi-lo,h,lw=.65,fill=False,ec=color,
             linestyle=(0,(2.85,1.75)),joinstyle='round',zorder=5))

def trace(c,x,v,y,color,width,layer,dy=DY):
    c.ax.plot(x,trace_y(v,y,dy),c=color,lw=width,solid_capstyle='round',
              solid_joinstyle='round',zorder=layer)

def draw_protocols(c,e):
    mid=DIVIDER/2
    c.text(mid,TITLE_Y,"(a)  Paired donor protocols (NEK, file 283)",TITLE,True)
    left,right=3.1,DIVIDER-5.3
    n,cut,last=e['history'],e['cutoff'],e['last']
    a,b=e['slot']
    def pos(q):
        return XA+(XB-XA)*q/last
    xs=pos(np.arange(last)+.5)
    sx=pos((a+b)/2)
    # Section boundaries are anchored to sample indices, with no time compression.
    zones=((left,pos(n)-.8,f"Reference history ({n})"),
           (pos(n)+.8,pos(cut)-.8,f"Earlier period ({cut-n})"),(pos(cut)+.8,right,f"Test ({last-cut})"))
    for i,(l,r,title) in enumerate(zones):
        c.text((l+r)/2,22.45,title,8.25 if i==0 else 7.95,True,color=INK)
        c.line(l,28.4,r,28.4,"#9CA8B2" if i!=2 else "#73A3C0",.55)
    clean=np.r_[e['wave']['Clean'],e['tail']]
    for i,(key,method,label,col,bg) in enumerate(ROWS):
        y=FIRST+i*STEP
        cap=y-8.10
        c.ax.add_patch(FancyBboxPatch((left,cap-5.35),57.6,10.7,boxstyle="round,pad=0,rounding_size=2.15",
                                     fc=bg,ec='none',zorder=2))
        c.text(left+28.8,cap+.23,method,7.28 if i!=2 else 7.06,True,color="#101010")
        c.rect(pos(cut),y,XB-pos(cut),DY,TEST,layer=.1)
        c.rect(pos(a),y,pos(b)-pos(a),DY,SLOT,layer=.3)
        for q in (n,cut):
            c.line(pos(q),y,pos(q),y+DY,"#9AAAB6",.46,layer=.6)
        for tick in (0,-5,-10):
            yy=trace_y(tick,y)
            c.line(XA,yy,XB,yy,"#C7D1D9" if tick==0 else "#DAE0E4",.34,None if tick==0 else (1.4,1.45),layer=.55)
            if tick!=-5:
                c.text(XA-2.2,yy+.08,str(tick).replace("-","−"),6.8,ha="right",family=AXIS,color="#45515D")
        h=e['sources'][key]
        idx,stop=h['event']
        if key=='CS':
            # A separate, enlarged peer excerpt is not on the target axis.
            origin=174.55
            l,r=origin,XB
            # The peer uses its own scale in time. Keep it visibly separate.
            peer=int(h['file'].split('_',1)[0])
            label=f"Rescaled peer {peer}"
            c.rect(l-1.85,cap-6.1,r-l+3.7,12.2,"#FFFAF5","#D8A16D",.44,layer=1.7)
            sample=h['context']
            xx=l+(r-l)*(np.arange(len(sample))+.5)/len(sample)
            lo,hi=(l+(q-h["context_start"])*(r-l)/len(sample) for q in (idx,stop))
            c.rect(lo,cap-4.88,hi-lo,9.76,tint(col,.09),layer=2)
            trace(c,xx,sample,cap-4.88,SIGNAL,.52,4,9.76)
            dashed(c,lo,hi,cap-4.88,9.76,col)
        else:
            origin=pos((idx+stop)/2)
            lo,hi=pos(idx),pos(stop)
            c.rect(lo,y,hi-lo,DY,tint(col,.103),layer=.4)
            dashed(c,lo,hi,y,DY,col)
        back_arrow(c,origin-1.85 if key=="CS" else origin,sx,cap,y-.45,key=="CS")
        c.text(.5*(sx+origin),cap+.22,f"{label} ({stop-idx} points)",7.36 if key=="CS" else 7.5,
               color=col,bbox=dict(fc='white',ec='none',pad=1.5))
        # Plot every observation in the actual target recording. The histories
        # are identical outside the slot. The black trace lies on top there.
        replay=np.r_[e['wave'][key],e['tail']]
        trace(c,xs,replay,y,INJECTED,.58,3)
        trace(c,xs,clean,y,SIGNAL,.535,4)
        # The small rug is separate from the sample-index ticks on the axis.
        for q in np.linspace(0,n-96,12,dtype=int):
            x=pos(q+.5)
            c.line(x,y+DY+.58,x,y+DY+2.68,SIGNAL,.57,layer=4)
        if i<len(ROWS)-1:
            c.line(left,y+STEP-15.34,right,y+STEP-15.34,"#444444",.51,(3.65,2.10),layer=4)
    axis=146.95
    c.line(XA,axis,XB+1.3,axis,SIGNAL,.45,layer=4)
    for side in [-1,1]:
        c.line(XB-.22,axis+side*1.14,XB+1.32,axis,SIGNAL,.46,layer=4)
    for q in [0,a,b,n,e['sources']['ES']['event'][0],cut,e['sources']['Naive']['event'][0],last-1]:
        x=pos(q+.5)
        c.line(x,axis,x,axis+2.03,SIGNAL,.47)
        c.text(x,axis+7.12,str(q),7.12,family=AXIS,color=TEXT)
    y=164.8
    for x,col,word in ((10.2,SIGNAL,"Clean"),(49.6,INJECTED,"Injected")):
        c.line(x,y,x+7.15,y,col,.86)
        c.text(x+9.6,y+.2,word,7.78,ha="left",color=col)
    c.rect(98.0,y-2.66,7.25,5.32,SLOT,layer=3)
    c.text(108.0,y+.2,"M1 slot",7.78,ha="left")
    for j in range(3):
        c.line(145.0+j*2.7,y-2.08,145.0+j*2.7,y+2.08,SIGNAL,.58)
    c.text(154.3,y+.2,"Reference starts",7.78,ha="left")
    c.text(mid,176.55,"Reflection fills the same 100-point slot. The test suffix is fixed.",8,color=TEXT)


def mark(c,x,y,split,size=4.7):
    color,marker = SPLITS[split][3:]
    c.ax.plot(x,y,ls="none",marker=marker,mec="white",mew=.57,
              ms=size if split=="U" else size*.91,mfc=color,zorder=6)

def whisker(c, pos,y, split,stats):
    d,lo,hi=stats
    color=SPLITS[split][3]
    c.line(pos(lo),y,pos(hi),y,color,.90,layer=4)
    for x in (pos(lo),pos(hi)):
        c.line(x,y-1.53,x,y+1.53,color,.73,layer=4)
    mark(c,pos(d),y,split,4.25)

def draw_forest(c, cells):
    xleft,right = DIVIDER+5.4,496.5
    mid=(xleft+right)/2
    c.text(mid,TITLE_Y,f"(b)  Unfiltered 3-NN at {NOMINAL}% nominal contamination",TITLE,True)
    xa,xb=296.9,436.6
    xm=279.85
    c.rect(xleft,17.6,xb-xleft,12.3,"#EEF1F4",layer=0)
    c.text(xleft+2.05,24.1,"Track",8.3,True,ha="left")
    c.text(xm,24.1,"Pattern",7.85,True)
    c.text((xa+xb)/2,24.1,"AP gap (CS $-$ ES, pp)",8.45,True)
    top,base=31.7,146.9
    def pos(x):
        return xa+(xb-xa)*(x-LIMIT[0])/(LIMIT[1]-LIMIT[0])
    def row(i,j):
        return 38.0+38.42*i+12.41*j
    c.rect(xleft,69.7,right-xleft,38.5,"#F3F6F8",layer=0)
    for i in (0,1,2):
        for j in (0,1):
            c.line(xm-10.4,row(i,j)+6.2,right,row(i,j)+6.2,"#DCE3E7",.32,layer=.5)
    for x in TICKS:
        xx=pos(x)
        if x==0:
            c.line(xx,top,xx,base,"#535D65",.74,layer=1)
        else:
            c.line(xx,top,xx,base,"#C1CDD2",.42,(1.4,1.7),layer=1)
        c.line(xx,base,xx,base+1.9,EDGE,.44)
        c.text(xx,base+7.1,str(x),7.3,family=AXIS)
    c.line(xa,base,xb,base,EDGE,.44)
    for i,(t,name) in enumerate(TRACKS.items()):
        c.text(xleft+.9,row(i,1),name,8.15,True,ha="left")
        for j,m in enumerate(MORPHS):
            c.text(xm,row(i,j),m,7.45,bold=True,family=MAIN,color=TEXT)
    for h,(s,(label,n,_,color,shape)) in enumerate(SPLITS.items()):
        x0=439.2+29.35*h
        xc=x0+13.8
        c.rect(x0,17.6,27.8,12.3,tint(color,.12),layer=0)
        c.line(x0,29.9,x0+27.8,29.9,color,.68)
        mark(c,xc-4.35,23.8,s,4.9)
        c.text(xc+3.15,24.1,s,8.3,True)
        for i,t in enumerate(TRACKS):
            for j,m in enumerate(MORPHS):
                key=s,t,m
                y=row(i,j)+(-2.575 if h==0 else 2.575)
                d,lo,hi=cells[key]
                whisker(c,pos,y,s,cells[key])
                c.text(xc+7.85,row(i,j),f"{d:.2f}",7.85,True,ha="right",
                       color=tuple(.755*t for t in mpl.colors.to_rgb(color)))
                if lo<=0<=hi:
                    note=f"[{lo:.2f}, {hi:.2f}]".replace("-","−")
                    c.text(pos(hi)+3.5,y+.3,note,7.32,True,color="#005684",ha="left",
                           bbox=dict(fc="#F3F6F8",ec="none",pad=.5))
        x=xleft+14.9+h*96.5
        mark(c,x,164.7,s,5.4)
        c.text(x+5.5,165.0,f"{label} ({n} files)",7.95,ha="left")
    k=435.1
    c.line(k,164.7,k+13.4,164.7,EDGE,.8)
    for x in (k,k+13.4):
        c.line(x,163.1,x,166.3,EDGE,.73)
    c.text(k+17.4,165,"95% CI",7.95,ha="left")
    c.text(mid,176.55,"A positive gap means a larger AP loss under EventSplit.",8,color=TEXT)

def render(out):
    """Use a local style so the other four approved layouts remain unchanged."""
    example, cells = load_inputs()
    with mpl.rc_context(), warnings.catch_warnings():
        warnings.filterwarnings("error", message="Glyph .* missing from font.*")
        mpl.rcParams.update({
            "path.simplify": False, "font.family": MAIN, "text.hinting": "none", "pdf.fonttype": 42,
            "mathtext.fontset": "custom", "mathtext.fallback": None, "mathtext.default": "rm",
            "figure.facecolor": "white", "savefig.facecolor": "white",
            **{"mathtext." + k: MATH for k in ("it","rm","bf","bfit","cal","sf","tt")},
        })
        c = Canvas()
        try:
            c.line(DIVIDER,3.3,DIVIDER,H-3.3,RULE,.48)
            draw_protocols(c,example)
            draw_forest(c,cells)
            out.mkdir(parents=True,exist_ok=True)
            pdf = out / "Figure_1.pdf"
            c.fig.savefig(pdf, format="pdf", metadata={"Title":"Paired donor protocols and unfiltered 3-NN",
                          "CreationDate":None, "ModDate":None, "Creator":"draw_figure1.py"})
            c.fig.savefig(out/"Figure_1.png",dpi=DPI)
            print(f"Output {pdf} ({W:.2f} x {H:.2f} bp)")
        finally:
            plt.close(c.fig)
