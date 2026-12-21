"""Compact effect tables from the long-form exports. All AP effects are in pp."""
from review_data import out
import pandas as pd
from review_stats import save

def overview(folder):
    tests=pd.read_csv(folder/'B_tests.csv')
    ctrl=pd.read_csv(folder/'B_controls.csv')
    diff=pd.read_csv(folder/'B_rate_and_archive.csv')
    fields=['track','split','morph']
    rows=[]
    for item,vals in tests.groupby(fields):
        track,split,morph=item
        paired=vals[vals.weight=='file'].set_index(['rate','contrast'])
        filt=ctrl[(ctrl.track==track)&(ctrl.split==split)&(ctrl.weight=='file')].set_index(['rate','morph','arm','contrast'])
        change=diff[(diff.track==track)&(diff.split==split)&(diff.morph==morph)&(diff.weight=='file')].set_index('contrast')
        r=dict(zip(fields,item))
        def add(name,x):
            r[name]=x['mean']
            for c in ['lo','hi']:r[name+'_'+c]=x[c]
        for rate in [5,20]:
            add('gap'+str(rate),paired.loc[rate,'gap'])
            add('reduction'+str(rate),paired.loc[rate,'reduction'])
        for what,alias in [('increase','gap20_minus_gap5'),('gap_shift','gap20_minus_archived'),('reduction_shift','reduction20_minus_archived')]:
            add(alias,change.loc[what])
        for what in ['strict_gap','strict_change']:add(what,paired.loc[20,what])
        add('clean_effect',filt.loc[0,'M0','clean','std_net'])
        for arm in ['ES','CS']:
            for what in ['std_net','std_block','std_total','pct_keep']:
                add(arm+'20_'+what,filt.loc[20,morph,arm,what])
        rows.append(r)
    assert len(rows)==18
    save(folder/'B_overview.csv',rows)

def summarize_A():
    names=['track','method','metric','weight','opponent']
    fixed=pd.read_csv(out/'A_fixed.csv')
    dynamic=pd.read_csv(out/'A_reselection.csv')
    fixed=fixed[(fixed.subset=='all')&(fixed.weight==fixed.selection)].copy()
    dynamic=dynamic[dynamic.subset=='all']
    z=fixed[names+['mean','lo','hi','holm18']].merge(dynamic[names+['lo','hi']],on=names,suffixes=['_fixed','_reselected'],validate='one_to_one')
    assert len(z)==108
    save(out/'A_overview.csv',z)

if __name__=='__main__':
    summarize_A()
    for folder in [out,out/'singleton_first']:overview(folder)
