"""Replay only fixed-shape Chronos-2 forwards. Test each captured shape against eager execution."""
import review_stage as impl
from review_stage import torch,np,os
import torch.nn.functional as F
import math
from collections import OrderedDict
class FrozenForward:
    def __init__(self):
        self.graphs=OrderedDict()
        self.pool=None
    @torch.inference_mode()
    def __call__(self, model, raw, starts, device, ch_batch=512):
        C=raw.shape[1]; batch=ch_batch//C
        if batch<1:return impl_eager(model,raw,starts,device,ch_batch)
        assert len(starts)>0
        key=(id(model),batch*C)
        scale=1./math.sqrt(float(C))
        def f(z):
            g=torch.arange(z.shape[0],device=device,dtype=torch.long)
            eo,*_=model.encode(context=z,group_ids=g)
            return F.normalize(torch.nan_to_num(eo[0][:,:6,:].float().mean(dim=1),nan=0.,posinf=0.,neginf=0.),p=2,dim=1)
        result=np.empty((len(starts),C*768),dtype=np.float16)
        x=torch.from_numpy(np.ascontiguousarray(raw,dtype=np.float32)).to(device)
        idx=torch.from_numpy(starts).to(device)
        view=x.unfold(0,96,1)
        # Chunk the output buffer to bound peak device memory.
        outer=batch*64
        for offset in range(0,len(starts),outer):
            u=min(offset+outer,len(starts)); w=u-offset
            full=view.index_select(0,idx[offset:u]).reshape(-1,96)
            output=torch.empty((w*C,768),device=device,dtype=torch.float16)
            for b in range(0,w*C,batch*C):
                flat=full[b:b+batch*C]
                if len(flat)!=batch*C:
                    t=f(flat)
                else:
                    if key not in self.graphs:
                        if len(self.graphs)>5:self.graphs.popitem(last=False)
                        stream=torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            static=flat.clone()
                            for _ in range(2):ref=f(static)
                        torch.cuda.current_stream().wait_stream(stream)
                        gr=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(gr,pool=self.pool,stream=stream):
                            resultg=f(static)
                        if self.pool is None:self.pool=gr.pool()
                        gr.replay()
                        assert torch.equal(ref,resultg),'CUDA graph/eager discrepancy'
                        self.graphs[key]=(gr,static,resultg)
                        print('exact graph',key[1],flush=True)
                    gr,static,t=self.graphs[key]
                    self.graphs.move_to_end(key)
                    static.copy_(flat);gr.replay()
                output[b:b+len(flat)].copy_(t*scale)
            result[offset:u]=output.view(w,-1).cpu().numpy()
        return result
impl_eager=impl.encode_chronos2_windows
graph_encode=FrozenForward()
if __name__=='__main__':
    impl.encode_chronos2_windows=graph_encode
    impl.main()
