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

# gap = D1 minus D2 when the signal is worth nothing = cost paid once + how far ordinary event names trail SPY, gross, over the hold.
# Gross lag per 10 sessions, from Codex's results.json files:
#   maintain-only 2017-26: spy_excess -0.163% is NET of 0.20% cost  -> gross lag -0.04%
#   all earnings 2025-26:  mean_excess_same_cost -0.255% has costs cancelled -> gross lag +0.26%   (v1.3 wrongly treated it as net: +0.06%)
# Stretching a 10-session lag linearly to 62 sessions is an assumption.
if __name__=="__main__":
    k=6.2; sc=k**.5
    for lag in (-.0004,.0010,.0026):
        for cost in (.002,.0047):
            g=cost+k*lag; lo,hi=0,.08
            for _ in range(18):
                mid=(lo+hi)/2; lo,hi=(lo,mid) if power(mid,.015,sc,n=60000,gap=g,z=1.96)[2]>.8 else (mid,hi)
            print(f"lag {100*lag:+.2f}%/10 sessions, cost {100*cost:.2f}%, gap {100*g:+.2f}% | edge for 80%: {100*hi:.1f}% | odds at true edge", " ".join(f"{100*m:.1f}%: {100*power(m,.015,sc,gap=g,z=1.96)[2]:.0f}%" for m in (.015,.02,.03)))
