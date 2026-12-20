"""CPU-only checks on synthetic arrays. Does not require any CSV or model."""
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score
from macro_defenses import compute_macro_3b_keep_mask
import revision_mechanisms as r


def check_masks(rng):
    x=rng.normal(size=(12000,3))
    donors=[rng.normal(size=(71,3))]
    snippets=[]
    for k,z,m,_ in r.place(x,donors,seed=283):
        spans=r.get_event_spans(m)
        assert len(spans)==16 and m.sum()==1200
        assert r.window_mask(m).sum()==1200+16*95
        snippets.append([z[i+6:j-6] for i,j in spans])
        touched=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(m,96).any(1))
        assert len(set(np.searchsorted(np.linspace(0,len(x)-95,9,dtype=int),touched,side="right")))==int(k)
    for frame in snippets[1:]:
        np.testing.assert_array_equal(frame,snippets[0])
    for m in (0,1):
        ref,*rest=list(r.mixed(x,donors,373,m))
        for key,z,flags,bad in rest:
            np.testing.assert_array_equal(flags,ref[2])
            np.testing.assert_array_equal(z[bad==0],ref[1][bad==0])
            assert (flags*bad).sum()==0 and bad.sum()==round(float(key.split('_')[0])*len(x))


def check_scores(rng):
    x=rng.normal(size=(685,3))
    q=rng.normal(size=(340,3))
    y=np.zeros(len(q),int)
    y[17:20]=1
    y[102:220]=1
    loc,scale=r.fit_scaler(x,'HighBreakdown')

    def windows(v):
        a=(v-loc)/scale
        return np.stack([a[i:i+96].ravel() for i in range(len(v)-95)])/np.sqrt(3*96)
    data=list(r.mixed(x,[q[102:220]],213,1))
    rows=list(r.compare(x,q,y,data,'spikes',None,torch.device('cpu')))
    for (_,z,flags,bad),row in zip(data,rows):
        bank=windows(z)
        d=cdist(windows(q),bank)
        rr=torch.from_numpy(cdist(bank,bank))
        dirty=np.sort(d,1)[:,:3].mean(1)
        edges=np.linspace(0,len(bank),11,dtype=int)
        blocks=np.stack([d[:,a:b].min(1) for a,b in zip(edges,edges[1:])],1)
        checks={'dirty':dirty,'3a':np.sort(blocks,1)[:,3]}
        for key in ['std','iqr']:
            keep=compute_macro_3b_keep_mask(rr,scale_mode=key)
            checks[key]=np.sort(d[:,keep],1)[:,:3].mean(1)
        for name,scores in checks.items():
            pts=np.convolve(scores,np.ones(96))/np.convolve(np.ones(len(scores)),np.ones(96))
            ap=100*average_precision_score(y,pts)
            np.testing.assert_allclose(row[name+'_ap'],ap,atol=.01,rtol=0)
    clean=list(r.compare(x,q,y,[('clean',x,np.zeros(len(x),int),None)],'queries',None,torch.device('cpu')))[0]
    assert clean['any_hit']==clean['normal_hit']==clean['ap_shift']==clean['any_minus_normal_bounded']==0


if __name__=='__main__':
    r.torch=torch
    torch.set_num_threads(1)
    rng=np.random.default_rng(2027)
    check_masks(rng)
    check_scores(rng)
    print('OK: placement masks and interiors, spike isolation, independent scores and empty injection.')
