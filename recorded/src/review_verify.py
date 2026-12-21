"""Regenerate scientific summaries from stored measurements in a separate workspace."""
from review_data import *
import subprocess,sys,shutil
tools=Path(__file__).resolve().parent
ref=tools.parent/'results/revision2'
def run(name,*args):
    print('Running',name,*args,flush=True)
    subprocess.run([sys.executable,'-B',str(tools/('review_'+name+'.py')),*args],check=True)
def verify():
    assert ref.resolve()!=out.resolve(), 'Use run.sh verify to create an isolated work directory.'
    read_only=['A_boundaries.csv','B_reconstructed_clipping.csv','B_targets.csv','strict_pool_U.csv','strict_pool_M.csv',
               'data_verified.json','staging','A_runs','A_metrics','B_manifest','B_runs','B_singleton_runs','B_singleton_manifest','R3_factor_runs']
    for name in read_only:
        assert (ref/name).exists(),name
        dest=out/name
        if not dest.exists():dest.symlink_to(ref/name)
        assert dest.resolve()==(ref/name).resolve()
    run('integrity')
    run('stats_A')
    run('agreement')
    run('v1_sensitivity')
    run('stats_B','exposure')
    run('stats_B')
    run('pool_stats')
    run('trace','archive')
    run('pairs')
    run('factor_stats')
    run('overview')
    n=0
    for path in sorted(out.rglob('*.csv')):
        if path.is_symlink():continue
        original=ref/path.relative_to(out)
        assert original.is_file(),original
        if hashlib.sha256(path.read_bytes()).digest()!=hashlib.sha256(original.read_bytes()).digest():
            a=pd.read_csv(original,low_memory=False)
            b=pd.read_csv(path,low_memory=False)
            pd.testing.assert_frame_equal(a,b,check_exact=False,check_dtype=False,atol=2e-8,rtol=1e-9)
        n+=1
    assert n>=35,n
    print('Verified',n,'regenerated CSVs in',out,flush=True)
def install():
    # Restore fitted weights in a *new* run. Model identities come from the packaged manifests.
    count=0
    for p in (ref/'staging').glob('?_R1_*.json'):
        w=scratch/'frozen'/(p.stem+'.pt')
        if not w.exists():raise RuntimeError(f'Missing weight file {w}')
        assert hashlib.sha256(w.read_bytes()).hexdigest()==json.loads(p.read_text())['checkpoint']
        dest=out/'staging'/p.name
        dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists():assert dest.read_bytes()==p.read_bytes()
        else:shutil.copyfile(p,dest)
        count+=1
    assert count==1848
    print('Verified and attached',count,'R1 checkpoints')
if __name__=='__main__':
    if 'fits' in sys.argv:install()
    else:verify()
