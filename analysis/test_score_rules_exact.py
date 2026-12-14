# Independent brute-force check of ScoreClass.group_errors, the LP, and the bound, on random instances.
import sys, os, types
sys.path.insert(0, os.getcwd())
_tw = types.ModuleType('src.torch_wrapper'); _tw.MLPClassifier = None
sys.modules['src.torch_wrapper'] = _tw
import numpy as np
from analysis.score_rules_exact import ScoreClass, solve_minimax_lp, modulus, alg1_exact
rng=np.random.default_rng(0)
for trial in range(200):
    n=rng.integers(20,80); G=rng.integers(2,5); K=rng.integers(1,4)
    U=np.round(rng.normal(size=(n,K)),1 if trial%2 else 6)   # ties in half the trials
    g=rng.integers(0,G,size=n); g[:G]=np.arange(G)
    y=(rng.random(n)<0.5).astype(int)
    taus=np.round(rng.random(G)*2,1); taus[rng.integers(0,G)]=0.0
    sc=ScoreClass(U,y,g,G)
    ks,th=sc.candidates(taus)
    E=sc.error_matrix(ks,th,taus)
    # brute force best responses
    for j in rng.choice(len(ks),size=min(30,len(ks)),replace=False):
        k,t=ks[j],th[j]
        s=U[:,k]-t; tv=taus[g]
        acc=(s>=0)|((s<0)&(-s<tv))
        err=(acc!=(y==1))
        bf=np.array([err[g==a].mean() for a in range(G)])
        assert np.allclose(bf,E[j]), (trial,j,bf,E[j])
    # every threshold on a fine grid is matched by some candidate labeling (per score), up to exact ties with a reach value
    for k in range(K):
        for t in rng.uniform(U[:,k].min()-1,U[:,k].max()+3,size=20):
            s=U[:,k]-t; tv=taus[g]; acc=(s>=0)|((s<0)&(-s<tv)); err=(acc!=(y==1))
            bf=np.array([err[g==a].mean() for a in range(G)])
            assert (np.abs(E[ks==k]-bf).sum(1)<1e-12).any()
    v,q=solve_minimax_lp(E)
    assert abs((q@E).max()-v)<1e-8 and (q>0).sum()<=G
    assert v<=E.max(1).min()+1e-12
    p=alg1_exact(E,np.bincount(g,minlength=G).astype(float),3000)
    assert (p@E).max()>=v-1e-9 and (p@E).max()<=v+0.08, ((p@E).max(),v)
    # uniform-correction bound for K=1, deterministic
    sc1=ScoreClass(U[:,:1],y,g,G); zero=np.zeros(G)
    k0,t0=sc1.candidates(zero); E0=sc1.error_matrix(k0,t0,zero); j0=int(np.argmin(E0.max(1))); V0=E0[j0].max()
    tbar=float(taus[g].mean())
    k1,t1=sc1.candidates(taus); OPT=sc1.error_matrix(k1,t1,taus).max(1).min()
    naive=sc1.error_matrix(k0[[j0]],t0[[j0]]+tbar,taus).max()
    M=max(modulus(U[g==a,0],y[g==a],abs(taus[a]-tbar)) for a in range(G))
    assert naive-OPT<=2*M+1e-12, (naive,OPT,M)
    assert abs(OPT-V0)<=M+1e-12, (OPT,V0,M)
print('self-test passed')
