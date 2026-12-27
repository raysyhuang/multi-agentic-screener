# Synthetic only. Monthly noise from the draft's own scaling; D1/D2 correlation is an assumption.
import numpy as np
rng=np.random.default_rng(20261227); se21=(0.0069373897+0.0066108545)/2/1.96
def power(mu,floor,scale,M=80,rho=.6,n=100000):
    sd=se21*21**.5*scale; first=36
    a=rng.standard_normal((n,2,2)); a[:,1]=rho*a[:,0]+(1-rho**2)**.5*a[:,1]
    m1=mu+a[:,:,0]*sd/first**.5; m2=mu+a[:,:,1]*sd/(M-first)**.5
    m=(m1*first+m2*(M-first))/M; se=sd/M**.5; lo=m-2.2414*se
    draft=(lo[:,0]>0); full=draft&(lo[:,1]>0)&(m[:,0]>=floor)&(m1>0).all(1)&(m2>0).all(1)
    return draft.mean(),(m[:,0]>=floor).mean(),full.mean()
for nm,fl,sc,g in (('C10',.005,1,(0,.005,.0065,.007,.0075,.008)),('CNE',.015,6.2**.5,(0,.015,.0185,.02,.022))):
    print(nm,'half97.5 %.2f%%'%(224.14*se21*sc*(21/80)**.5),'floor80 %.2f%%'%(100*(fl+.8416*se21*sc*(21/80)**.5)))
    for mu in g: print('  true %.2f%%  interval-only %.2f  floor-only %.2f  gates1-4 %.3f'%(100*mu,*power(mu,fl,sc)))
    lo,hi=0,.05
    for _ in range(18):
        mid=(lo+hi)/2; lo,hi=(lo,mid) if power(mid,fl,sc,n=40000)[2]>.8 else (mid,hi)
    print('  true effect for 80%% on gates 1-4: %.2f%%'%(100*hi)); print('  rho .3/.9:',[round(power(hi,fl,sc,rho=r)[2],2) for r in(.3,.9)])
