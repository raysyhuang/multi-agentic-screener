#!/usr/bin/env python3
"""Claude: compare the pack's momentum deciles with Ken French's "10 Portfolios Formed Monthly on Momentum" (CRSP-based). Stdlib only.

Engine side: month-end engine classes reused from ../next-steps-20261114/breadth_study.py (Era). Signal 12-1 (prior 2-12 return, as French).
Each month-end: eligible S&P 500 members sorted on 12-1; top 10% and bottom 10%, equal weight, held one month, no costs.
A name with no next month-end price contributes 0 for that month.
Not like-for-like: French deciles are value-weighted over all NYSE/AMEX/NASDAQ stocks with NYSE breakpoints and include dividends;
ours are equal-weighted S&P 500 members, price only. Compare correlation and the sign/size of top-minus-bottom, not levels.
Usage: python3 decile_check.py [path/to/10_Portfolios_Prior_12_2.CSV]  -> pack_deciles_monthly.csv (+ comparison on stdout if the French file is given)"""
import os,sys,csv,math,statistics as st
HERE=os.path.dirname(os.path.abspath(__file__)); SRC=os.path.join(HERE,'..','next-steps-20261114','breadth_study.py')
code=open(SRC).read().split('\nrows=[]')[0].replace("os.path.dirname(os.path.abspath(__file__))",repr(os.path.dirname(SRC)))
ns={}; exec(compile(code,SRC,'exec'),ns); Era,PACKS=ns['Era'],ns['PACKS']
out=[]
for dec,(P,first) in PACKS.items():
    E=Era(P,first,dec=='2015-2025')
    for m in range(E.i0,E.i0+120):
        r=E.ranking(m,'12-1'); n=max(1,len(r)//10); a,b=E.ME[m],E.ME[m+1]
        f=lambda names: st.mean((E.ret(t,a,b) or 0.0) for t in names)
        out.append(dict(decade=dec,yyyymm=b[:4]+b[5:7],n_ranked=len(r),n_decile=n,top_decile=f(r[:n]),bottom_decile=f(r[-n:]),universe=f(r)))
w=csv.DictWriter(open(os.path.join(HERE,'pack_deciles_monthly.csv'),'w',newline=''),fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
ann=lambda x: (math.prod(1+v for v in x)**(12/len(x))-1)*100
for dec in PACKS:
    d=[o for o in out if o['decade']==dec]; s=[o['top_decile']-o['bottom_decile'] for o in d]
    print(f"{dec}: months {len(d)}, names ranked {min(o['n_ranked'] for o in d)}-{max(o['n_ranked'] for o in d)} | annualised top {ann([o['top_decile'] for o in d]):.1f}%  bottom {ann([o['bottom_decile'] for o in d]):.1f}%  universe {ann([o['universe'] for o in d]):.1f}% | top-bottom mean {st.mean(s)*1200:+.1f} pp/yr, t={st.mean(s)/st.stdev(s)*math.sqrt(len(s)):+.2f}")
if len(sys.argv)>1:
    fr={}
    for line in open(sys.argv[1],encoding='latin-1'):
        p=[x.strip() for x in line.split(',')]
        if len(p)==11 and len(p[0])==6 and p[0].isdigit():
            if p[0] in fr: break            # first block only: value-weighted monthly returns
            fr[p[0]]=[float(x)/100 for x in p[1:]]
    def corr(x,y):
        mx,my=st.mean(x),st.mean(y); return sum((a-mx)*(b-my) for a,b in zip(x,y))/math.sqrt(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))
    for dec in PACKS:
        d=[o for o in out if o['decade']==dec and o['yyyymm'] in fr]
        if not d: print(dec,'no overlapping French months'); continue
        T=[fr[o['yyyymm']][9] for o in d]; B=[fr[o['yyyymm']][0] for o in d]; S=[t-b for t,b in zip(T,B)]; s=[o['top_decile']-o['bottom_decile'] for o in d]
        print(f"{dec} vs French ({len(d)} months): corr top {corr([o['top_decile'] for o in d],T):.2f}, bottom {corr([o['bottom_decile'] for o in d],B):.2f}, top-bottom {corr(s,S):.2f} | French top-bottom mean {st.mean(S)*1200:+.1f} pp/yr vs pack {st.mean(s)*1200:+.1f}")
