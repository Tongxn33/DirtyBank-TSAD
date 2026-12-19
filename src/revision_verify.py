"""Compare new manuscript contrasts and inferential markers to the replay.

Verifies all four in-text data panels, Tables 3–5 marker positions (including
blanks), selected numeric claims in the text, and coverage/weighting invariants.
The separate phase3 verifier checks the numbered tables. Bootstrap intervals
here are marginal unless a Holm column is explicitly used.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from paths import REPO_ROOT, RESULTS_DIR
import final_checks

BASE=RESULTS_DIR/'revision'
MANUSCRIPT=REPO_ROOT/'paper_vldb2027/VLDB-Template-main/main.tex'


def csv(stem):
    return pd.read_csv(BASE/(stem+'.csv'))


def verify(tex,skip_timing=False):
    checks={}
    def test(group,name,ok):
        if not ok:
            raise ValueError(f'{group}: {name}')
        checks[group]=checks.get(group,0)+1

    def values(group,line,truth,atol=.00501):
        found=[float(v) for v in re.findall(r'[+-]?\d+\.\d+',line.replace('--',' '))]
        test(group,f'{found} vs {truth}',len(found)==len(truth) and
             np.allclose(found,np.array(truth,float),rtol=0,atol=atol))
        checks[group]+=len(truth)-1

    def para(prefix,truth,atol=.00501):
        lines=[s for s in tex.splitlines() if s.startswith(prefix)]
        if len(lines)!=1:
            raise ValueError('Expected one paragraph: '+prefix)
        values('text',lines[0],truth,atol)

    # Select the sign from the CI, and multiplicity from the full 54-effect family.
    c=csv('b_contrasts')
    b=c.query('weighting=="file" and metric=="AP"').set_index(['protocol','track','split','morph','contrast'])
    block=tex.split(r'\label{tab:protoB_summary}',1)[1].split(r'\end{tabular}',1)[0]
    seen=set()
    for line in block.splitlines():
        if 'Earlier events' in line or 'earlier events from' in line:
            protocol='EventSplit'
        if 'foreign donors,' in line:
            protocol='CrossDedup'
        if not re.search(r'& M[123] &',line):
            continue
        cells=line.split('&')
        if 'multirow' in cells[0]:
            track,sp=re.search(r'(R\d).*? ([UM]) \(',cells[0]).groups()
        morph=cells[1].strip()
        for j,k in [(6,'3a'),(8,'std'),(9,'iqr')]:
            key=(protocol,track,sp+'_Eva',morph,k+'_d20')
            z=b.loc[key]
            if key in seen: raise ValueError(key)
            seen.add(key)
            target=''
            if z.ci_lo>0: target='holmci' if z.p_holm54<.05 else 'upci'
            if z.ci_hi<0: target='negci' if z.p_holm54<.05 else 'dnci'
            markers=re.findall(r'\\(upci|dnci|holmci|negci)\{\}',cells[j])
            test('table5',key,markers==([target] if target else []) and
                 (not markers or re.search(r'\d+\.\d+\\'+target+r'\{\}',cells[j])))
    test('design','two complete families',len(seen)==108)

    panels=re.findall(r'\\begin\{center\}(.*?)\\end\{center\}',tex,re.S)
    test('design','four in-text panels',len(panels)==4)
    tables=[[s for s in p.splitlines() if '&' in s and re.search(r'\d\.\d+',s)] for p in panels]
    test('design','panel rows',list(map(len,tables))==[6,4,6,6])
    q=csv('mech_queries').set_index(['split','cell'])
    def evidence(stem):
        return pd.read_csv(RESULTS_DIR/'evidence'/(stem+'.csv'))

    for i,panel in enumerate(panels,1):
        test('design','numbered panel '+str(i),'Panel '+str(i)+'.' in panel)
    components=evidence('queries').set_index(['split','morph','donor'],verify_integrity=True)
    point_ap=final_checks.read('diagnostics/query_ap').set_index(['split','morph'],verify_integrity=True)
    for i,line in enumerate(tables[0]):
        sp='UM'[i//3]
        morph='M'+str(i%3+1)
        test('design','query row',line.startswith(sp+' '+morph+' &'))
        for donor in ('ES','CS','naive'):
            x=components.loc[sp,morph,donor]
            v=q.loc[sp,morph+'_'+donor]
            test('design','paired query cohort',x.n==v.n_paired==dict(U=126,M=84)[sp] and
                 x.sources==dict(U=14,M=10)[sp])
            test('design','signed components',abs(x.D-v.any_minus_normal_bounded)<1e-7
                 and abs(x.D-x.anomaly+x.normal)<1e-7)
        es,cs,g=[components.loc[sp,morph,d] for d in ('ES','CS','ES-CS')]
        point=point_ap.loc[sp,morph]
        test('design','paired point AP',point.n==es.n and point.sources==es.sources)
        values('query panel',line,[es.anomaly,es.normal,cs.anomaly,cs.normal,
                                   g.anomaly,g.anomaly_lo,g.anomaly_hi,g.D,point.CS_minus_ES,
                                   point.ci_low,point.ci_high])
        test('design','query contrasts',g.anomaly_lo>0 and g.D_lo>0 and g.normal_lo<=0<=g.normal_hi)
    signed=components.xs('ES',level='donor')
    test('design','positive ES means',len(signed)==6 and signed.anomaly.gt(0).all()
         and signed.anomaly_lo.gt(0).sum()==5 and signed.loc['U','M3'].anomaly_lo<0)
    p=csv('mech_placement').set_index(['split','track','cell'])
    m=csv('mech_contrasts')
    placement=evidence('placement').set_index(['track','split','metric'],verify_integrity=True)
    for i,line in enumerate(tables[1]):
        sp='UM'[i%2]
        tr=['R1','R3'][i//2]
        test('design','placement row',line.startswith(tr+'-'+sp+' &'))
        truth=[]
        for metric in ['3a_gain','std_gain','support']:
            z=m[(m.test=='placement')&(m.metric==metric)&(m.split==sp)&(m.track==tr)].iloc[0]
            saved=placement.loc[tr,sp,metric]
            truth.extend([z['mean'],z.ci_low,z.ci_high])
            test('design','placement cohort',z.n==dict(U=29,M=42)[sp] and z.sources==dict(U=6,M=9)[sp])
            for count in (2,4,6,8):
                test('placement data',(sp,tr,metric,count),
                     abs(p.loc[(sp,tr,count),metric]-saved['blocks'+str(count)])<1e-7)
            test('design','endpoint summary',np.allclose([saved.delta,saved.ci_low,saved.ci_high],
                 truth[-3:],rtol=0,atol=1e-7))
            test('design','placement interval',z.ci_low>0 if metric=='support' else
                 ((z.ci_high<0)==(tr=='R3' and sp=='U' and metric=='3a_gain')))
        values('placement panel',line,truth)
    z=m.query('test=="placement" and metric in ["3a_gain","std_gain"]')
    test('design','placement endpoints',len(z)==8 and (z['mean']<0).all() and z.ci_high.ge(0).sum()==7)
    d=csv('dirty_contrasts').query('panel=="full" and weighting=="file" and method=="3b_std"')
    d=d.set_index(['split','morph','ref'])
    for i,line in enumerate(tables[2]):
        key=('UM'[i//3]+'_Eva','M'+str(i%3+1))
        g=d.loc[key+('expanded_trad',)]
        values('retraining panel',line,[d.loc[key+('Dirty',)].delta,g.delta,g.ci_lo,g.ci_hi])
    prog=csv('dirty_progress')
    test('design','DirtyEnc coverage',prog.completed_cells.eq(9).all() and len(prog)==267)
    an=csv('ann_summary').set_index(['D','index'])
    test('design','all ANN batches',len(csv('ann_runs'))==20 and an.batches.sum()==20)
    if not skip_timing:
        for i,line in enumerate(tables[3]):
            row=an.loc[([64,768,2880][i//2],['IVFFlat','HNSWFlat'][i%2])]
            values('retrieval panel',line,[row.recall3,row.delta_AP,row.delta_VUS_PR])

    a=csv('a_contrasts')
    orcb=a.query('metric=="AP" and method=="oracle_cb"')
    ah=orcb.query('weight=="hash"')
    af=orcb.query('weight=="file"')
    para(r'Table~\ref{tab:protoA_main} shows a consistent gap',[*af.delta,ah.delta.min(),ah.delta.max(),af.loso_min.min(),ah.loso_min.min()])
    same=pd.read_csv(RESULTS_DIR/'v6/batch/contrasts.csv')
    primary=same.query("weighting=='file' and selection=='file'")
    base=primary.query("cohort=='all'")
    wins=base.query("metric=='AP' and holm18<0.05").sort_values('track',key=lambda x:x.map({'R2-U':0,'R2-M':1,'R3-M':2}))
    for metric in ('AP','VUS'):
        v=base.loc[base.metric==metric]
        pval=v.p.fillna(1).sort_values()
        check=(pval*np.arange(18,0,-1)).cummax().clip(upper=1).reindex(v.index)
        test('design','within-run family '+metric,len(v)==18 and v.p.count()==13 and
             np.allclose(v.holm18.dropna(),check.loc[v.holm18.notna()],atol=1e-8,rtol=0) and
             v.holm18.lt(.05).sum()==(3 if metric=='AP' else 1))
    test('design','opponents',wins.candidates.tolist()==[8,8,7] and wins.reselect_lo.lt(0).all() and wins.reselect_hi.gt(0).all())
    test('design','AP selection',len(wins)==3 and not (a.query('metric=="AP" and weight=="hash"').holm18<.05).any())
    para('The evidence for choosing',[*wins.delta,*wins[['reselect_lo','reselect_hi']].values.flatten()])
    lock=csv('locked_provenance').query('subset=="all"')
    para(r'\textbf{Earlier versus foreign events.}',[lock.delta_prov.min(),lock.delta_prov.max(),
        lock.hit_ES_minus_CS.min(),lock.hit_ES_minus_CS.max()])
    main_ap=evidence('paired').query('metric=="AP"')
    by_source=evidence('paired_sources').query('metric=="AP" and split=="M" and track=="R1" and morph=="M1"')
    test('design','source composition',by_source.n.sum()==84 and
         by_source.nlargest(3,'n').n.sum()==54 and
         set(by_source.nlargest(3,'n').source)=={'SVDB','SMD','GHL'})
    v6dir=RESULTS_DIR/'v6'/'controls'
    controls=pd.read_csv(v6dir/'sensitivity.csv')
    case=controls.query("subset=='all' and metric=='AP_delta' and track=='R3' and split=='M' and morph=='M3'").iloc[0]
    test('design','file effect composition',case.positive==53 and case.n==84 and '53/84 positive' in tex)
    para('Three sources (SVDB' ,[main_ap.source_mean.min(),main_ap.source_mean.max(),
        lock.min_loso.min(),lock.max_loso.max(),case.avg,case["median"]])
    lock=csv('locked_cost_gain').query('subset=="all" and method=="3a"')
    row=lock.query('split=="M" and backbone=="R1" and morph=="M1"').iloc[0]
    para(r'\textbf{A common clean baseline.}',[row.delta0,row.CS_G20,row.CS_delta20,row.ES_delta20])
    for s in ['all','Ltr_ge_960']:
        y=csv('locked_cost_gain').query('subset==@s and method=="3a"')
        test('design','CS vs ES losses',y.CS_delta20.lt(0).sum()==16 and y.ES_delta20.lt(0).sum()==4)
    for w in ['file','sha256']:
        y=c.query('protocol=="EventSplit" and weighting==@w and metric=="AP" and contrast=="std_d20"')
        test('design','ES comparisons',len(y)==18 and y.estimate.gt(0).all() and y.ci_lo.gt(0).sum()==11
             and y.p_holm.lt(.05).sum()==5 and y.p_holm54.lt(.05).sum()==5 and y[y.morph!='M3'].loso_min.gt(0).all())
    z=m.query('test=="query_es_minus_cs" and metric=="any_minus_normal_bounded"')
    test('design','query compression',len(z)==6 and z.ci_low.gt(0).all())
    example=components.loc['U','M3','CS']
    para('Under ES, $A$ is positive',[example.D,example.anomaly,example.normal])
    u,v=p.loc['U','R1',2],p.loc['U','R1',8]
    para('Support rises in all four',[u.support,v.support,u.std_ordinary_retained,v.std_ordinary_retained])

    # Table 3 targets a single family across all filters and representations.
    cohort=primary
    full=cohort.query('cohort=="all"').set_index(['track','metric','method'],verify_integrity=True).sort_index()
    long=cohort.query('cohort=="nonoverlap"').set_index(['track','metric','method'],verify_integrity=True).sort_index()
    test('design','matched subsets',len(full)==36 and full.index.equals(long.index) and
         full.opponent.equals(long.opponent) and np.sign(full.delta).equals(np.sign(long.delta)) and full.delta.count()==26
         and full.holm18.lt(.05).equals(long.holm18.lt(.05)))
    hist=evidence('short_files').query('matched')
    for sp,n,fallback,clean in [('U',265,8,30),('M',138,1,8)]:
        files=hist[hist.split==sp]
        test('design','short histories '+sp,len(files)==n and files.lof_fallback.sum()==fallback
             and files.orcb_size.min()==clean and files.lof_fallback.eq(files.L_tr<306).all()
             and (long.loc[[f'R{i}-{sp}' for i in (1,2,3)]].n==n-fallback).all())
    block=tex.split(r'\label{tab:protoA_main}',1)[1].split(r'\end{tabular}',1)[0]
    rows=[l.split('&')[1:] for l in block.splitlines() if 'Trad.' in l and r'\dagger' in l]
    test('design','filter rows',len(rows)==3 and all(len(row)==6 for row in rows))
    for method,row in zip(('3a','3b-std','3b-IQR'),rows):
        for track,cell in zip(('R1-U','R1-M','R2-U','R2-M','R3-U','R3-M'),row):
            z=full.loc[track,'AP',method]
            test('table3 stars',(track,method),cell.count(r'\star')==int(z.holm18<.05))
    ap=full.xs('AP',level='metric')
    test('design','Holm families',ap.delta.count()==13 and ap.holm18.lt(.05).sum()==3)
    tails=final_checks.check(tex,test,values,para)
    para('Weighting digests equally retains',tails,.000051)
    for sel,n in [('file',2),('digest',0)]:
        x=same.query("cohort=='all' and weighting=='digest' and selection==@sel and metric=='AP'")
        test('design','digest '+sel,len(x)==18 and x.holm18.lt(.05).sum()==n)
    methods=['static_mp_1nn','dirty_3nn','order_k10','b1_selftrim','sub_kmeans','sub_pca',
             'sub_iforest','p3a_B10_m4','p3b_B8_m3_std25','p3b_B8_m3_iqr25','oracle_cb']
    sf=json.loads((RESULTS_DIR/'stage4_closure/stage4_summary.json').read_text())
    sf=sf['A3_anchors_and_iqr']['same_feature_znorm_clean']
    block=tex.split(r'\label{tab:db_anchors}',1)[1].split(r'\end{tabular}',1)[0]
    rows=[l.split('&') for l in block.splitlines() if '&' in l and re.search(r'\d+\.\d+',l)]
    test('design','database baselines',len(rows)==13)
    for key,row in zip(methods,rows[2:]):
        test('design','no RD stars',all('^*' not in row[k] for k in (2,4)))
        for col,sp in ((1,'U_Eva'),(3,'M_Eva')):
            pair=row[col].split('/')
            test('design','AP/VUS pair',len(pair)==2)
            for cell,metric in zip(pair,('AP','VUS')):
                name='ci_p3b_B8_m3_std25_minus_m_'+metric
                lower=0 if key=='p3b_B8_m3_std25' else sf[sp][key][name][1]
                test('table4 stars',(key,sp,metric),cell.count(r'^\circ')==int(lower>0))
    paired=evidence('paired')
    for metric,corrected in [('AP',14),('VUS',16)]:
        frame=paired[paired.metric==metric]
        test('design','common suffix '+metric,len(frame)==18 and frame.delta.gt(0).all()
             and frame.holm18.lt(.05).sum()==corrected and (metric!='AP' or frame.ci_low.gt(0).sum()==17))
    test('design','timing grid',len(range(0,10095-96+1,16))==625 and '625 at stride 16' in tex)
    t=csv('b_table5').query('protocol=="EventSplit" and track=="R1" and split=="M_Eva" and morph=="M2" and weighting=="file"').iloc[0]
    h=csv('b_table6').query('protocol=="EventSplit" and track=="R1" and split=="M_Eva" and morph=="M2" and weighting=="file"').iloc[0]
    para('The bank changes how',[h.DD_CD_AP,h.encoder_interaction_AP,t.dirty20_AP+t['3a_d20_AP'],
            t.dirty20_AP+t.std_d20_AP,h.DirtyEnc_3a_AP,h.DirtyEnc_std_AP])
    dr=csv('dirty_drift').query('panel=="full"')
    para(r'\textbf{Same-model comparison.}',[dr.drift_AP.abs().max(),dr.cell_max_abs_AP.max()])
    y=csv('scaler_bank').query('protocol=="event_split"')
    z=y[y.weight=='hash']
    mid=z[z.morph.str.startswith('M2')].iloc[0]
    para(r'\textbf{Scaling and bank composition interact.}',[*y[y.weight=='file'].interaction,*z.interaction,
                                                              -mid.bank_clean_scaler,-mid.bank_dirty_scaler,.06])
    s=csv('stride_summary').query('protocol=="A"').set_index('stride')
    iv=csv('stride_b1_s1').set_index('baseline')
    seq=['p3a_B10_m4','b1_w2_ev5th','b1_w2_ev3nn','b1_selftrim_w2_10']
    para(r'\textbf{Query stride.}',[*s.loc[1,seq],*iv.loc[seq[1:],['ci_lo','ci_hi']].values.flatten(),*s.loc[16,seq]])
    z=csv('mech_spikes').query('split=="U" and morph=="M1"').set_index('cell')
    base,stress=z.loc['0.000_0'],z.loc['0.001_1000']
    amp=m.query('test=="spikes" and split=="U" and condition=="M1 0.001_1000 minus 0.001_100" and metric=="std_minus_iqr"').iloc[0]
    para('On U M1, 3b-std retains',[base.std_ordinary_retained,stress.std_ordinary_retained,base.std_gain,
       stress.std_gain,stress.iqr_ordinary_retained,stress.iqr_gain,amp['mean'],amp.ci_low,amp.ci_high,.5])
    dd=csv('scaler_joint_paired').query('contrast=="DiD_HB-Robust"').set_index('weight')
    para('Subtracting the RobustScaler',[*dd.loc['file',['mean','ci_lo','ci_hi','p']],*dd.loc['hash',['mean','ci_lo','ci_hi']]])
    if not skip_timing:
        cpu=csv('cpu_summary').set_index('method')
        lf=csv('lof_summary').set_index(['mode','transfer'])
        para(r'\textbf{Why report dispersion?}',[*cpu.loc[['lof_mm','lof_direct'],'build_med_ms'],
          *cpu.loc[['lof_mm','lof_direct'],'build_iqr_ms'],*cpu.loc['weighted_kmeans',['build_med_ms','build_iqr_ms']],
          lf.loc[('gemm_default','cpu')].d2h_iqr_ms,lf.loc[('gemm_default','pinned')].d2h_iqr_ms,lf.total_max_ms.max()])
        g=an.loc[(2880,'HNSWFlat')]
        h=an.loc[(2880,'FlatDefault')]
        para('On SWaT, the HNSW',[g.min_delta_AP,g.max_delta_AP,h.recall3,h.delta_AP,an.loc[(2880,'IVFFlat'),'recall3_vs_flat'],g.recall3_vs_flat])
    return dict(checks=checks,total=sum(checks.values()),skip_timing=skip_timing)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--skip-gpu-timing',action='store_true')
    args.add_argument('--tex',type=Path,default=MANUSCRIPT)
    args.add_argument('--no-write',action='store_true')
    a=args.parse_args()
    report=verify(a.tex.read_text(),a.skip_gpu_timing)
    if not a.no_write:
        (BASE/'revision_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Revision checks passed',report)
