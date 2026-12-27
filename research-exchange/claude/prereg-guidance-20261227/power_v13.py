# Synthetic only. Monthly noise from the draft's own scaling; D1/D2 correlation is an assumption.
import numpy as np
rng=np.random.default_rng(20261227); se21=(0.0069373897+0.0066108545)/2/1.96
def power(mu,floor,scale,M=80,rho=.6,n=100000,gap=0.,z=2.2414):
    sd=se21*21**.5*scale; first=36
    e=rng.standard_normal((n,2,2)); a=np.stack([e[:,:,0],rho*e[:,:,0]+(1-rho**2)**.5*e[:,:,1]],2).transpose(0,2,1)  # n, (D1,D2), half
    mu=np.array([mu,mu-gap]); m1=mu+a[:,:,0]*sd/first**.5; m2=mu+a[:,:,1]*sd/(M-first)**.5
    m=(m1*first+m2*(M-first))/M; se=sd/M**.5; lo=m-z*se
    draft=(lo[:,0]>0); full=draft&(lo[:,1]>0)&(m[:,0]>=floor)&(m1>0).all(1)&(m2>0).all(1)
    return draft.mean(),(m[:,0]>=floor).mean(),full.mean()

# gap = D1 minus D2 when the signal is worth nothing. Costs cancel in D1 and are paid once in D2, so gap = cost + how far ordinary event names trail SPY.
# That second part, gross, was -0.04% per 10 sessions (Codex maintain-only, 2017-26) and +0.06% (Codex all earnings, 2025-26). It grows with time; cost does not.
if __name__=="__main__":
    for nm,fl,sc,k,zz in (("C10 at 97.5%",.005,1,1,2.2414),("CNE at 97.5%",.015,6.2**.5,6.2,2.2414),("CNE at 95%, only claim",.015,6.2**.5,6.2,1.96)):
        for cost in (.002,.0047):
            for drift in (-.0004,.0006):
                g=cost+k*drift; lo,hi=0,.06
                for _ in range(18):
                    mid=(lo+hi)/2; lo,hi=(lo,mid) if power(mid,fl,sc,n=60000,gap=g,z=zz)[2]>.8 else (mid,hi)
                print(f"{nm:24s} cost {100*cost:.2f}% gap {100*g:.2f}% | true D1 edge for 80%: {100*hi:.2f}% | odds if true edge is", " ".join(f"{100*m:.1f}%:{power(m,fl,sc,gap=g,z=zz)[2]:.2f}" for m in ((.003,.005,.01) if sc==1 else (.01,.015,.02,.025))))
