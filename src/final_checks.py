"""Cross-check the paper against results/final. Called by revision_verify.py."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from paths import RESULTS_DIR
from paired_figure.check_inputs import TARGET as FIGURE1_TARGET


def read(name):
    return pd.read_csv(RESULTS_DIR/'final'/(name+'.csv'))


def check(tex, test, values, para):
    # Original numerical audits stay in place. These tests also check whether
    # text, summaries and per-cell records use the same denominator and sign.
    def require(name, ok):
        test('final design',name,ok)

    a = read('exposure/sweep_distribution')
    require('exposure cells', len(a)==225 and not a.duplicated(
        ['protocol','split','length','morph','nominal_pct']).any())
    mid = a.query('length=="all" and nominal_pct==2')
    pool = mid[mid.protocol=='pooled'].sort_values('morph')
    m = pool[pool.morph=='M3'].iloc[0]
    splits = mid.query('morph=="M3"').set_index(['protocol','split'])
    para(r'\textbf{How much of the bank changes?',[
        *pool.point_median,*pool.win_median,*pool.bank_median,m.bank_q25,m.bank_q75,
        *[splits.loc[(p,s),'bank_median'] for p in ['ES','CS'] for s in ['U','M']]])
    require('neutral and localized rates', a[a.nominal_pct==0].bank_max.eq(0).all()
            and a[a.morph!='M3'].full_n.eq(0).all())
    require('pool and overlap',pool.n.eq(2064).all() and '2,064 protocol' in tex)
    short = a.query('protocol=="pooled" and morph=="M3"').set_index(['length','nominal_pct'])
    for h, freq in [('short', (321,317,321)),('long',(1743,12,96))]:
        require(h, (short.loc[(h,2),'n'],short.loc[(h,2),'full_n'],short.loc[(h,20),'full_n'])==freq)
    require('saturation text',all(z in tex for z in ('317 of 321','12 of 1,743','321 and 96')))
    t = read('exposure/locked_targets')
    u = read('exposure/locked_ap').query('cohort=="never_full"')
    require('any seed',len(t)==213 and t.full_seeds.sum()==116 and
            t.retained.eq(t.full_seeds.eq(0).astype(int)).all() and t.retained.sum()==172
            and t.aux_fallback_seeds.gt(0).sum()==43)
    for sp,n,g in [('U',101,12),('M',71,10)]:
        r = u[u.split==sp]
        require('never saturated '+sp,len(r)==9 and r.n.eq(n).all()
                and r.sources.eq(g).all() and r.ci_low.gt(0).all())
    para(r'At 20\% on the shared targets',[u.delta.min(),u.delta.max()])
    require('exclusion scope',all(z in tex for z in ('116 of 639','101 U from 12',
            '71 M from ten','43 targets','41 excluded')))
    inf = read('paired/inference')
    ap = inf[inf.metric == 'AP']
    para(r'Figure~\ref{fig:paired} compares', [ap.delta.min(),ap.delta.max()])
    abstract = tex.split(r'\begin{abstract}',1)[1].split(r'\end{abstract}',1)[0]
    require('abstract paired effect', f'{ap.delta.min():.2f}--{ap.delta.max():.2f} percentage points lower' in abstract)
    cross = ap[(ap.ci_low<=0)&(ap.ci_high>=0)]
    require('figure marginal interval', list(cross[['track','split','morph']].itertuples(index=False,name=None)) == [('R2','U','M3')]
            and 'Only the univariate Chronos-2 interval for M3 includes zero' in tex)
    trace = pd.read_csv(RESULTS_DIR/'evidence/injection_cells.csv')
    example = trace[(trace.file == FIGURE1_TARGET) & (trace.split=='U_Eva')
                    & (trace.seed==2027) & (trace.morph=='M1_SingleLong')]
    counts = example[['point_n','history_stop','bank_n','bank_size']].drop_duplicates()
    require('Figure 1 exposure',len(example)==3 and len(counts)==1 and
            '{} of {} points affect {} of {} references'.format(*counts.iloc[0]) in tex)
    require('paired keys',f'{len(trace)*3:,} score records' in tex
            and f"{len(pd.read_csv(RESULTS_DIR/'evidence/injection_slots.csv')):,} slots" in tex)
    for metric in ['AP','VUS']:
        y = inf[inf.metric==metric]
        require('source enumeration '+metric,len(y)==18 and
                (y.sign_total==2**y.sources).all() and y.holm18_sign.lt(.05).sum()==4 and
                y.holm18.lt(.05).equals(y.holm18_1M.lt(.05)))
    require('flip inference','four AP gaps pass Holm' in tex and 'symmetric about zero' in tex)
    f = read('paired/filters')
    med = read('paired/filter_summary').set_index(['method','morph'])
    block = tex.split(r'$h$ & & $\Delta_0$',1)[1].split(r'\end{tabular}',1)[0]
    lines = [l for l in block.splitlines() if re.search(r'& M[123] &',l)]
    require('paired summary layout',len(lines)==6)
    cols=['delta0','ES_delta20','CS_delta20','ES_G20','CS_G20','D_dirty','D_filtered']
    for i,line in enumerate(lines):
        method = ['3a','3b-std'][i//3]
        k = 'M'+str(1+i%3)
        g = f[(f.method==method)&(f.morph==k)]
        require('column medians',len(g)==6 and '& '+k+' &' in line and
                np.allclose(g[cols].median(),med.loc[(method,k),[c+'_median' for c in cols]],
                            atol=2e-10,rtol=0))
        values('paired summary',line,g[cols].median().tolist())
    for name,cols in [('D_dirty','D_filtered'),('ES_G20','CS_G20'),('ES_delta20','CS_delta20')]:
        require('reduction from '+name,np.allclose(f[name]-f[cols],f.reduction,atol=2e-11,rtol=0))
    a = med.loc['3a','all']
    require('3a joint effects',[a.CS_positive_G20,a.CS_loss,a.CS_loss_positive_G20,
           a.ES_loss,a.narrowed,a.narrowed_both_lose]==[14,16,12,4,15,2])
    std = f[f.method=='3b-std']
    require('std paired endpoints',len(std)==18 and std.D_filtered.gt(0).all()
            and std.reduction.gt(0).all() and std.reduction_lo.gt(0).sum()==14
            and std.ES_delta20.gt(0).all() and std.CS_delta20.gt(0).sum()==14)
    bounds=std.groupby('morph').reduction.agg(['min','max'])
    shrink = pd.read_csv(RESULTS_DIR / 'v6/controls/sensitivity.csv')
    localized = shrink.query('metric=="reduction" and subset=="all" and morph!="M3"')
    require('localized contrasts', len(localized) == 12)
    para('With 3b-std all',[std.D_filtered.min(),std.D_filtered.max(),*bounds.values.flatten(),localized.loso_min.min()])
    require('paired counts',all(z in tex for z in ('recovers in 14','trails Dirty in 16',
        'both outcomes in 12','in four ES cells','All 12 M1/M2 marginal intervals exclude zero, versus two of six for M3',
        'in 15 cells, including two')))
    d = pd.read_csv(RESULTS_DIR/'evidence/paired_details.csv')
    pivot = d.pivot(index=['track','split','morph'],columns='donor',values='ap_change')
    replay = pivot.ES-pivot.naive
    r = read('paired/rankings')
    flip = r[r.flip==1]
    ci = flip.naive_excludes_zero + flip.ES_excludes_zero
    require('rank sensitivity',len(r)==18 and len(flip)==11 and
            (flip.naive>0).all() and (flip.ES<0).all() and
            flip[['naive','ES']].abs().min(axis=1).lt(.5).sum()==5 and
            ci.eq(0).sum()==9 and ci.max()==1 and flip.shift_excludes_zero.sum()==9
            and flip.shift_holm18.lt(.05).sum()==3)
    para(r'\textbf{Does replay change',[replay.min(),replay.max(),flip.naive.min(),
          flip.naive.max(),flip.ES.min(),flip.ES.max(),.5])
    # Check the reported counts in the ranking paragraph independently of the
    # exact phrasing. The numerical test above recomputes them from the CSV.
    rank_text = next(s for s in tex.splitlines() if s.startswith(r'\textbf{Does replay change'))
    require('rank text', all(re.search(pattern, rank_text, re.I) for pattern in (
        rf'\b{len(flip)} of {len(r)} cells\b',
        r'\babsolute margin\b',
        r'\b(?:nine|9) (?:(?:confidence intervals|intervals|CIs|shifts) exclude zero'
        r'|have 95\\% intervals excluding zero)\b',
        r'\b(?:three|3) (?:shifts remain significant after|pass) Holm'
        rf'(?: correction)? across all {len(r)} (?:tests|shifts)\b',
    )))
    ap=read('diagnostics/query_ap')
    require('fixed scale AP',len(ap)==6 and ap.CS_minus_ES.gt(0).all()
            and set(zip(ap[ap.ci_low<=0].split,ap[ap.ci_low<=0].morph))=={('M','M1'),('M','M3')})
    q=read('diagnostics/crossings').query('weighting=="file"')
    require('grid',len(q)==72 and q.first_nonnegative.count()==49 and q.negative_again.sum()==8
            and (q.negative_again & q.negative_start).sum()==4 and q.nonmonotone.sum()==43
            and 'Of 72 curves' in tex and '49 reach' in tex and 'Eight turn negative again' in tex)
    tab=pd.read_csv(RESULTS_DIR/'revision/b_table5.csv')
    key='protocol=="EventSplit" and track=="R1" and split=="U_Eva" and morph=="M3" and weighting=="file"'
    m=tab.query(key).iloc[0]
    ci=pd.read_csv(RESULTS_DIR/'revision/b_contrasts.csv').query(
        key+' and contrast=="std_iqr_d20" and metric=="AP"').iloc[0]
    para(r'\textbf{Two scale estimates.}',[m.std_d20_AP,m.iqr_d20_AP+ci.estimate,m.iqr_d20_AP,
                                            ci.estimate,ci.ci_lo,ci.ci_hi])
    src = read('batch/drift').query('metric=="AP" and track=="R2-U" and method=="dirty_3nn"').iloc[0]
    case = read('batch/r2_scores')
    x = case[(case.file==src.max_file)&(case.metric=='AP')].set_index('method')
    c=read('batch/contrasts').query('metric=="AP" and subset=="all" and lhs=="p3b_B8_m3_std25" and rhs=="dirty_3nn"')
    c = c.set_index(['track','batch'])
    pair = c.loc[[('R2-U','stream1'),('R2-M','stream1')]]
    require('same run comparisons',pair.reversals.tolist()==[3,6] and
            ((pair.lo<0)&(pair.hi>0)).all() and
            (x.loc['dirty_3nn',['base','stream1']]==x.loc['p3b_B8_m3_std25',['base','stream1']]).all())
    r1 = read('batch/contrasts').query('track=="R1-M" and metric=="VUS" and subset=="all" and lhs=="p3a_B10_m4" and rhs=="order_k10"').set_index('batch')
    para(r'\textbf{Scoring batches.}',[x.loc['dirty_3nn','base'],x.loc['dirty_3nn','stream1'],
           src.abs_max,*[c.loc[(tr,b),'mean'] for tr in ['R2-U','R2-M'] for b in ['table','stream1']],r1.loc['table','mean'],r1.loc['base','mean']])
    require('marker definitions',all(r'\newcommand{\%s}{^{\scriptscriptstyle \%s}}'%(k,s) in tex
            for k,s in [('upci','circ'),('dnci','circ'),('holmci','star'),('negci','star')]))
    compare = read('diagnostics/digest_tails').query('track=="R3-M" and method=="p3b_B8_m3_std25"')
    require('digest weights',len(compare)==2 and compare.digests.eq(123).all()
            and compare.opponent.eq('b1_w2_ev5th').all() and compare.draws.tolist()==[10000,1000000])
    return list(compare.holm18)
