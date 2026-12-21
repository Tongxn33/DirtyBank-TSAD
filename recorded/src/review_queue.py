"""Resume staged fits and score waiting files as additional embeddings become available."""
import sys,time
import review_A as A
import review_B as B
from review_stage import staging,out,torch
def queue():
    d,t=sys.argv[1:3]
    assert t in ('R1','R2','R3') and d in ('A','B')
    target=(403*(3 if t=='R1' else 1) if d=='A' else 639)
    sys.argv=[sys.argv[0],t]
    while True:
        before=len(list((out/(d+'_runs')).glob(d+'_'+t+'*.json*')))
        if before==target:break
        (A if d=='A' else B).main()
        after=len(list((out/(d+'_runs')).glob(d+'_'+t+'*.json*')))
        if after==target:break
        if before==after:
            torch.cuda.empty_cache()
            time.sleep(45)
if __name__=='__main__':queue()
