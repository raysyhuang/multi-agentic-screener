"""Synthetic only: Poisson range for the raise count, and pass odds when there are few events."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from power_v14 import power,se21
from math import sqrt
from scipy.stats import chi2
print("poisson 95% for 4:",chi2.ppf(.025,8)/2,chi2.ppf(.975,10)/2, "need rate",3000/60874, "est",4/300*60874,4/225*60874,"upper",chi2.ppf(.975,10)/2/225*60874)
base=se21*sqrt(21)*sqrt(6.2)          # monthly sd in the approved plan
print("plan se %.2f%%"%(100*base/sqrt(80)))
for vol in (.35,.45):
  ev=vol*sqrt(62/252)*sqrt(1+1/3)     # one event against about 3 peers
  for n in (800,1100,3000):
    se=sqrt((base**2)/80+ev**2/n); sc=se*sqrt(80)/(se21*sqrt(21))
    print(vol,n,"se %.2f%%"%(100*se),[ (m,"%.0f%%"%(100*power(m,.015,sc,gap=.002-6.2*.0004,z=1.96)[2])) for m in (.02,.03,.04)])
