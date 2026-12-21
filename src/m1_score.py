"""Paired M1 measurement. Use the scoring environment after staging the recorded inputs."""
from m1_plan import *
import torch,time,fcntl,sys
from torch.nn.functional import normalize
cache=Path(os.environ['EXP_SCRATCH'])/'cache'
device=torch.device('cuda:0')
@lru_cache(48)
def raw(k,part='X'):
    return np.load(cache/(meta[k]['sha256']+'.'+part+'.npy'),mmap_mode='r')
@lru_cache(2)
def hbs(sp):return json.loads((prev/('HB_prefix_'+sp+'.json')).read_text())
def hb(k):return [np.array(a)[None,:] for a in hbs(k[0])[k[1]]]
def paste(x,start,snip):
    y=x.copy();n=len(snip);end=start+n
    y[start:end]=snip
    fade=min(6,n//4)
    if fade>=2:
        w=(.5*(1-np.cos(math.pi*(np.arange(fade,dtype=np.float64)+.5)/fade)))[:,None]
        y[start:start+fade]=(1-w)*x[start:start+fade]+w*snip[:fade]
        y[end-fade:end]=w[::-1]*snip[n-fade:]+(1-w[::-1])*x[end-fade:end]
    return y
def history(k,z,x,mode,arm):
    dk=(k[0],z['donor_file'])
    seg=raw(dk)[z['event_start']:z['event_stop']]
    idx=z['offset']+np.arange(z['stop']-z['start'])
    if z['tiled']:
        b=idx%(2*len(seg));idx=np.minimum(b,2*len(seg)-1-b)
    m,s=hb(k);l,t=hb(dk)
    vals=seg[idx];unit=(vals-l)/t
    clipped=np.clip(unit,-50,50)
    rms=float(np.sqrt(np.mean(clipped**2)))
    if mode=='original':
        signal=vals if arm=='ES' else m+clipped*s
    else:
        if mode=='rms' and rms>0:clipped=clipped/rms
        signal=m+clipped*s
    snip=m+z['amplitude']*(signal-m)
    return paste(x,z['start'],snip),rms,int((np.abs(unit)>50).sum())
def subset(ix):
    return ix[np.linspace(0,len(ix)-1,min(256,len(ix)),dtype=np.int64)]
def point_ap(v,ws):
    n=len(v);idx=np.arange(n)
    c=np.zeros(len(ws)+1,np.float64);np.cumsum(ws,dtype=np.float64,out=c[1:])
    lo=np.maximum(0,idx-95);hi=np.minimum(len(ws),idx+1)
    p=(c[hi]-c[lo])/(hi-lo)
    assert np.isfinite(p).all() and 0<v.sum()<n
    order=np.argsort(-p);scores=-p[order];at=np.flatnonzero(v[order])
    last=np.searchsorted(scores,scores[at],side='right')
    return float((np.searchsorted(at,last,side='left')/last).mean())
def window_matrix(h,starts):
    rows=np.lib.stride_tricks.sliding_window_view(h,96,axis=0)[starts]
    a=np.ascontiguousarray(rows,dtype=np.float32).reshape(len(starts),-1)
    a*=1./math.sqrt(a.shape[1])
    return a
@torch.inference_mode()
def execute(k,sd):
    rec=choose(k,sd);p=plan(k);st=np.array(p['starts']);a,b=rec['original'][0]['start'],rec['original'][0]['stop']
    rvalid=subset(np.flatnonzero((st>=a)&(st+96<=b)))
    x=raw(k)[:p['H']];q=raw(k)[p['cut']:];v=raw(k,'y')[p['cut']:]
    assert len(q)+p['cut']==p['T'] and len(rvalid)>0
    c=np.r_[0,np.cumsum(v,dtype=np.int64)]
    qvalid=subset(np.flatnonzero(c[96:]>c[:-96]))
    m,s=hb(k);scale=1/math.sqrt(96*q.shape[1])
    qdev=torch.from_numpy(np.ascontiguousarray(q).copy()).to(device)
    scaled=((qdev-torch.from_numpy(m).to(device))/torch.from_numpy(s).to(device)).clamp_(-1.e6,1.e6)
    view=scaled.float().unfold(0,96,1);del scaled,qdev
    cosq=normalize(view[torch.as_tensor(qvalid,device=device)].flatten(1),dim=1)
    old=gz(prev/'B_runs'/(ident(k,sd)+'.json.gz'))
    check=json.loads((prev/'R3_factor_runs'/(ident(k,sd)+'.json')).read_text())
    values=[]
    for mode in ('original','matched','rms'):
        for ix,arm in enumerate(('ES','CS')):
            z=rec['original' if mode=='original' else 'paired'][ix]
            h,rms,nclip=history(k,z,x,mode,arm)
            hid=digest(np.ascontiguousarray(h).tobytes())
            ref=torch.from_numpy(window_matrix(np.clip((h-m)/s,-1.e6,1.e6),st)).to(device)
            sim=(cosq@normalize(ref[torch.as_tensor(rvalid,device=device)],dim=1).T).amax(1).double().mean()
            scores=torch.empty(len(view),dtype=torch.float32,device=device)
            for i in range(0,len(view),2048):
                qr=view[i:i+2048].contiguous().flatten(1).mul_(scale)
                d=torch.cdist(qr,ref,compute_mode='use_mm_for_euclid_dist_if_necessary')
                scores[i:i+len(qr)]=d.topk(3,largest=False,dim=1).values.mean(1)
            w=scores.cpu().numpy()
            ap=point_ap(v,w)
            row=dict(mode=mode,arm=arm,similarity=sim.item(),ap=ap,rms=rms,nclip=nclip,
                     history_sha256=hid,window_sha256=digest(w.tobytes()))
            if mode=='original':
                prior=next(y for y in old['rows'] if y['arm']==arm and y['morph']=='M1' and y['rate']==20)
                assert prior['history_sha256']==hid,(arm,k,sd)
                f=next(y for y in check['rows'] if y['arm']==arm and y['morph']=='M1')
                if f['history_sha256']==hid:row['ap_delta_same_input_pp']=100*(ap-f['fixed_cap_mm'])
            values.append(row)
    rec.update(raw_sha256=meta[k]['sha256'],similarity_ref_starts=st[rvalid].tolist(),similarity_query_starts=qvalid.tolist(),
               numeric='frozen HB, cap 1e6, FP32 GEMM, stride 1, 2048 query batch',gpu=torch.cuda.get_device_name(),
               torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,results=values)
    return rec
def main():
    jobs=tasks()
    locks=Path(os.environ['WORK_M1'])/'locks';locks.mkdir(exist_ok=True,parents=True)
    dest.mkdir(parents=True,exist_ok=True)
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    if 'small' in sys.argv:jobs.reverse()
    for k,sd in jobs:
        f=dest/(ident(k,sd)+'.json')
        if f.exists():continue
        with (locks/f.name).open('a') as lk:
            try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if f.exists():continue
            if torch.cuda.mem_get_info()[0] < 3000*1024**2:
                torch.cuda.empty_cache()
                if torch.cuda.mem_get_info()[0]<3000*1024**2:continue
            tic=time.monotonic()
            rec=execute(k,sd)
            dump(f,rec)
            print(f.stem,round(time.monotonic()-tic,3),[r.get('ap_delta_same_input_pp') for r in rec['results'][:2]],flush=True)
            if 'one' in sys.argv:return
if __name__=='__main__':main()
