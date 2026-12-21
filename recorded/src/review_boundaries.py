"""Save the two labels adjacent to the chronological split, with cohort identifiers."""
from review_data import *
def main():
    rows=[]
    for k in cohortA():
        rec=records[k];y=load(rec)[1];a=rec["nominal_tr_index"]
        mid=a+(rec['length']-a)//2
        rows.append(dict(split=k[0],file=k[1],digest=rec['sha256'],mid=mid,
                 left=int(y[mid-1]),right=int(y[mid]),train_pos=int(y[a:mid].sum()),
                 valid_starts=int((~affected(y[a:mid])).sum()),suffix_pos=int(y[mid:].sum())))
    x=pd.DataFrame(rows)
    assert len(x)==403 and x.valid_starts.min()>=3
    x.to_csv(out/'A_boundaries.csv',index=False)
    print(x.query("left==1 and right==1").groupby("split").size())
if __name__=='__main__':main()
