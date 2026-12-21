"""Checkpoint replay and independent R1 retraining. Same seeds and ES inputs, two files."""
from review_B import *
import gzip
def audit():
    version=torch.__version__.split('+')[0]
    old=tab('stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv')
    old=old[(old.backbone=='r1_paano')&(old.seed==2027)]
    model=startmodel('R1');rows=[]
    for sp,prefix in [('U','828_'),('M','003_')]:
        k=next(k for k in cohortB() if k[0]==sp and k[1].startswith(prefix))
        x,y,q,v,_,_=unit('B',k)
        s=starts(len(x));name=ident('B',k,'R1',2027)
        orig=json.loads(gzip.decompress((report/(name+'.json.gz')).read_bytes()))
        cases=[]
        for m in ['M1','M2','M3']:
            z=next(z for z in read_plan(k)['rows'] if z['rate']==20 and z['seed']==2027 and z['morph']==m)
            xd,_=build(k,x,z['arms']['ES'],'ES')
            record=next(t for t in orig['rows'] if t['rate']==20 and t['morph']==m and t['arm']=='ES')
            assert hashlib.sha256(np.ascontiguousarray(xd)).hexdigest()==record['history_sha256']
            before=old[(old.file==k[1])&old.morph.str.startswith(m)&old.donor_mode.str.startswith('Event')].iloc[0]
            cases.append((m,xd,before.dirty20_AP,100*record['ap'][0]))
        cases.insert(0,('clean',x,before.clean0_dirty_AP,100*orig['rows'][0]['ap'][0]))
        fixed=get_r1(model,k,'B',2027)
        for mode in ['checkpoint','refit'] if version=='2.7.1' else ['checkpoint']:
            net=fixed if mode=='checkpoint' else train_paano_native(x,model,2027,device)
            delta=max(float((a.double()-b.double()).abs().max().item()) for a,b in zip(net.state_dict().values(),fixed.state_dict().values()))
            with torch.inference_mode():
                queries=tensor(encode_windows(net,q,None,device))
                for m,p,reference,new in cases:
                    qr=tensor(encode_windows(net,p,s,device))
                    w=torch.cat([distances('R1',qq,qr).topk(3,dim=1,largest=False).values.mean(1) for qq in queries.split(2048)])
                    ap=100*point_ap(v,w.cpu().numpy()[None,:],None)[0]
                    rows.append(dict(split=sp,file=k[1],condition=m,mode=mode,seed=2027,weight_max_abs=delta,
                              archive=reference,recorded=new,replay=ap,diff=ap-new))
    f=pd.DataFrame(rows)
    print(f[['file','mode','condition','weight_max_abs','archive','recorded','replay','diff']].to_string(index=False))
    f.to_csv(out/f'R1_audit_torch{version}.csv',index=False)
if __name__=='__main__':audit()
