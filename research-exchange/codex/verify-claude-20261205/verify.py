#!/usr/bin/env python3
"""Independent, stdlib-only V1/V2/V3/V5 verifier. Never executes a rule on held-out months.

Run from any directory: python3 verify.py. Optional French CSV: --french PATH.
French file is read only for 200501..202412; its bytes must not be committed.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv, gzip, json, hashlib, math, statistics as stat, argparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLAUDE = ROOT/'research-exchange/claude'
PACKS = {
    '2005-2015': (ROOT/'research-exchange/queen/w10h2-w12h4-oos-2005-2015-20261112/pack', '2004-12-31'),
    '2015-2025': (ROOT/'research-exchange/shared/inputs-pack-full-20261109', '2014-12-31'),
}
def rows(p):
    with (gzip.open(p,'rt',newline='') if str(p).endswith('.gz') else open(p,newline='')) as f:
        return list(csv.DictReader(f))
def save_csv(name, data):
    if not data: return
    with open(HERE/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
def cagr(r): return math.prod(1+x for x in r)**(12/len(r))-1
def stats(r):
    return {'months':len(r),'mean_annual':stat.mean(r)*12,'t_iid':stat.mean(r)/stat.stdev(r)*math.sqrt(len(r))}
def allowed(a,b,universe='SPX'):
    # a is a signal/lookback endpoint; b is the holding-month endpoint.
    assert a < b
    assert b[:7] >= ('2005-01' if universe=='SPX' else '2007-01'), (a,b,universe)
    assert b[:7] <= '2024-12', (a,b,universe)
    # Rule B is deliberately not implemented in this verifier.

class Pack:
    def __init__(self,folder,fix=False):
        self.p=defaultdict(dict); self.f=defaultdict(list); self.eligible=defaultdict(list)
        for r in rows(folder/'rank_prices_month_end.csv.gz'):
            if r['rank_price']: self.p[r['engine_ticker']][r['month_end']]=float(r['rank_price'])
        if fix:
            for r in rows(CLAUDE/'input-audit-20261112/price_corrections.csv'):
                if r['kind']=='scale_prices_on_or_before':
                    for d in self.p[r['engine_ticker']]:
                        if d<=r['month_end']: self.p[r['engine_ticker']][d]*=float(r['factor'])
        for r in rows(folder/'corporate_actions_applied.csv'):
            t=r['engine_ticker']; d=r['ex_date']
            if r['kind'] in ('spin','special_div') and r['factor_F']: self.f[t].append((d,float(r['factor_F'])))
            if r['kind'].startswith('deal') and d:
                self.p[t]={date:price for date,price in self.p[t].items() if date<d}
        for r in rows(folder/'eligibility_by_signal.csv.gz'):
            if r['eligible_final']=='True': self.eligible[r['signal_date']].append(r['engine_ticker'])
        self.dates=sorted({d for prices in self.p.values() for d in prices})
    def ratio(self,t,a,b):
        pa=self.p[t].get(a); pb=self.p[t].get(b)
        if pa is None or pb is None: return None
        adjustment=math.prod(f for d,f in self.f[t] if a<d<=b)
        return pb/pa/adjustment-1

def deciles(pack,first,exclude=()):
    i=pack.dates.index(first); out=[]; missing=[]
    for k in range(i,i+120):
        s,e=pack.dates[k:k+2]; allowed(s,e)
        ranked=[]
        # 12-1: signal end t-1, beginning t-12. No holding returns in lookback.
        for name in pack.eligible[s]:
            if name in exclude: continue
            momentum=pack.ratio(name,pack.dates[k-12],pack.dates[k-1])
            if momentum is not None: ranked.append((name,momentum))
        ranked.sort(key=lambda x:(-x[1],x[0])); names=[x[0] for x in ranked]; n=len(names)//10
        r={'decade':'','yyyymm':e[:4]+e[5:7],'n_ranked':len(names),'n_decile':n}
        for label,chosen in [('top_decile',names[:n]),('bottom_decile',names[-n:]),('universe',names)]:
            rr=[pack.ratio(t,s,e) for t in chosen]
            r[label]=sum(x if x is not None else 0 for x in rr)/len(chosen)
            absent=[t for t,x in zip(chosen,rr) if x is None]
            r[label+'_missing']=len(absent)
            # Diagnostic bounds, not replacement estimates or new selection rules.
            r[label+'_minus100_stress']=r[label]-len(absent)/len(chosen)
            known=[x for x in rr if x is not None]
            r[label+'_drop_missing_diagnostic']=stat.mean(known) if known else 0
            for t in absent: missing.append({'signal':s,'end':e,'portfolio':label,'ticker':t})
        out.append(r)
    return out,missing

def ew_twelve_tranches(pack,first,cost=0.0025):
    """Reproduce the quoted EW benchmark convention, not a momentum rule.
    Twelve independently drifting sleeves; all initially invested; offset renewal schedules.
    """
    start=pack.dates.index(first); sleeves=[]
    for offset in range(12):
        value={}; cash=1.; nav=[1.]
        for step in range(120):
            a,b=pack.dates[start+step:start+step+2]; allowed(a,b)
            if step==0 or (step-offset)%12==0:
                target_names=[t for t in sorted(pack.eligible[a]) if a in pack.p[t]]
                total=cash+sum(value.values()); lo=0.; hi=total
                # Solve cost-funded equal weights by bisection, independent of Claude's fixed point.
                target_set=set(target_names)
                for _ in range(70):
                    invest=(lo+hi)/2; w=invest/len(target_names)
                    traded=sum(abs(w-value.get(t,0)) for t in target_names)+sum(v for t,v in value.items() if t not in target_set)
                    if invest+cost*traded>total: hi=invest
                    else: lo=invest
                value={t:(lo+hi)/2/len(target_names) for t in target_names}; cash=0.
            for t in list(value):
                change=pack.ratio(t,a,b)
                if change is None: cash+=value.pop(t)
                else: value[t]*=1+change
            nav.append(cash+sum(value.values()))
        nav[-1]=cash+(1-cost)*sum(value.values()); sleeves.append(nav)
    composite=[stat.mean(x[j] for x in sleeves) for j in range(121)]
    return composite[-1]**0.1-1

def ndx_universe():
    p=ROOT/'research-exchange/queen/ndx100-fill-20261114-v1.1/out/prices/queen_rank_prices_month_end_all_members.csv'
    m=CLAUDE/'queen-ndx100-fill-review-20261114/ndx100_membership_month_end_2006_2026.csv'
    if not p.exists() or not m.exists(): return {'blocked':'missing NDX inputs'}
    prices=defaultdict(dict)
    for r in rows(p):
        if r['rank_price']: prices[r['engine_ticker']][r['month_end']]=float(r['rank_price'])
    original={t:set(v) for t,v in prices.items()}
    successors={'FB':'META','PCLN':'BKNG','CTRP':'TCOM','SYMC':'NLOK','ERTS':'EA','WFMI':'WFM','HANS':'MNST','LINTA':'QVCA','QVCA':'QRTEA','SUNW':'JAVA','KFT':'MDLZ','NWSA':'FOXA','FISV':'FI'}
    # Identity mapping is an input convention, not a reused engine. Original-date availability is retained.
    for old,new in successors.items():
        overlap=sorted(set(prices[old])&set(prices[new]))
        if overlap:
            d=overlap[-1]; scale=prices[new][d]/prices[old][d]
            for date,price in list(prices[old].items()):
                if date<d and date not in prices[new]: prices[new][date]=price*scale
    members={r['month_end']:r['tickers'].split() for r in rows(m)}
    dates=sorted(members); result={}
    for first,last in [('2006-12-29','2014-12-31'),('2014-12-31','2024-12-31')]:
        returns=[]; misses=0; start=dates.index(first); stop=dates.index(last)
        for k in range(start,stop):
            a,b=dates[k:k+2]; allowed(a,b,'NDX'); rr=[]
            for t in members[a]:
                if a not in original.get(t,set()): continue
                change=None
                for symbol in [t,successors.get(t)]:
                    if symbol and a in prices[symbol] and b in prices[symbol]:
                        change=prices[symbol][b]/prices[symbol][a]-1; break
                misses+=change is None; rr.append(change if change is not None else 0.)
            returns.append(stat.mean(rr))
        result[first+'..'+last]={'CAGR':cagr(returns),'months':len(returns),'missing_next_member_months':misses}
    return result

def french_compare(path,pack_rows):
    raw=Path(path).read_bytes(); french={}
    for line in raw.decode('latin1').splitlines():
        cells=[x.strip() for x in line.split(',')]
        if len(cells)!=11 or len(cells[0])!=6 or not cells[0].isdigit(): continue
        date=cells[0]
        if date in french: break  # first block = value-weighted monthly
        french[date]=[float(x)/100 for x in cells[1:]]
    def corr(a,b):
        ma,mb=stat.mean(a),stat.mean(b)
        return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
    out={'sha256':hashlib.sha256(raw).hexdigest(),'results':{}}
    for era in PACKS:
        d=[r for r in pack_rows if r['decade']==era and r['yyyymm'] in french]
        ft=[french[r['yyyymm']][9] for r in d]; fb=[french[r['yyyymm']][0] for r in d]
        assert len(d)==120, (era,len(d))
        assert all(x>-0.9999 for x in ft+fb), 'French missing value'
        fs=[x-y for x,y in zip(ft,fb)]; ps=[r['top_decile']-r['bottom_decile'] for r in d]
        out['results'][era]={'months':len(d),'corr_top':corr([r['top_decile'] for r in d],ft),'corr_bottom':corr([r['bottom_decile'] for r in d],fb),'corr_spread':corr(ps,fs),'French_spread':stats(fs),'French_top_CAGR':cagr(ft),'French_bottom_CAGR':cagr(fb)}
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--french'); args=ap.parse_args()
    integrity=[]
    for folder in ['prereg-20261205','universe-bias-check-20261205','french-decile-check-20261205']:
        manifest=CLAUDE/folder/'SHA256SUMS.txt'
        for line in manifest.read_text().splitlines():
            expected,name=line.split(maxsplit=1); actual=hashlib.sha256((manifest.parent/name).read_bytes()).hexdigest()
            integrity.append({'folder':folder,'file':name,'expected':expected,'actual':actual,'match':expected==actual})
    save_csv('integrity.csv',integrity)
    sign=(CLAUDE/'prereg-20261205/SIGNOFF.md').read_text()
    assert all(r['match'] for r in integrity)
    for r in integrity:
        if r['folder']=='prereg-20261205' and r['file'] in ('PREREG.md','policy.json'): assert r['actual'] in sign
    summary={'integrity':{'matched':sum(r['match'] for r in integrity),'total':len(integrity),'signed_hashes_match':True},'deciles':{},'EW_H12':{}}
    all_months=[]; all_missing=[]
    for era,(folder,first) in PACKS.items():
        p=Pack(folder,era=='2015-2025'); d,missing=deciles(p,first)
        for r in d: r['decade']=era
        for r in missing: r['decade']=era
        all_months+=d; all_missing+=missing
        result={'ranked_min':min(r['n_ranked'] for r in d),'ranked_max':max(r['n_ranked'] for r in d)}
        for label in ['top_decile','bottom_decile','universe']:
            result[label]={'CAGR':cagr([r[label] for r in d]),'missing_member_months':sum(r[label+'_missing'] for r in d),'minus100_stress_CAGR':cagr([r[label+'_minus100_stress'] for r in d]),'drop_missing_diagnostic_CAGR':cagr([r[label+'_drop_missing_diagnostic'] for r in d])}
        result['spread']=stats([r['top_decile']-r['bottom_decile'] for r in d])
        summary['deciles'][era]=result
        summary['EW_H12'][era]={'CAGR':ew_twelve_tranches(p,first),'cost_bp_per_side':25,'holding_months':120}
        if era=='2005-2015':
            sensitivity,_=deciles(p,first,('BMS','MWW'))
            summary['exclude_known_bad_names_2005_2015']={label:cagr([r[label] for r in sensitivity]) for label in ['top_decile','bottom_decile','universe']}
    save_csv('deciles_monthly.csv',all_months); save_csv('missing_next_prices.csv',all_missing)
    reference=rows(CLAUDE/'french-decile-check-20261205/pack_deciles_monthly.csv')
    ref={(r['decade'],r['yyyymm']):r for r in reference}
    summary['decile_comparison']={'months':len(all_months),'max_abs_monthly_return_difference':max(abs(r[col]-float(ref[(r['decade'],r['yyyymm'])][col])) for r in all_months for col in ['top_decile','bottom_decile','universe'])}
    summary['NDX_EW_monthly_no_costs']=ndx_universe()
    breadth=rows(CLAUDE/'next-steps-20261114/breadth_results.csv')
    r=next(r for r in breadth if r['decade']=='2015-2025' and r['universe']=='all names' and r['signal']=='W10-12' and r['K']=='20' and r['H']=='12')
    mu=float(r['active_vs_EW_per_year']); t=float(r['active_t_stat']); te=mu*math.sqrt(10)/t
    summary['power_iid']={'active_mean_annual':mu,'t_over_10_years':t,'annual_tracking_error':te,'SE_24_months':te/math.sqrt(2),'years_for_expected_t_2':(2*te/mu)**2,'method':'IID monthly assumption; reconstructed from rounded-independent CSV statistics, not raw monthly active series; expected t=2 is not 80% statistical power'}
    # These endpoints are Claude's reported FMP numbers, NOT a second vendor verification.
    summary['ETF_arithmetic_only_not_vendor_verified']=[{'ticker':t,'start_price':a,'end_price':b,'years':n,'CAGR':(b/a)**(1/n)-1} for t,a,b,n in [('RSP',39.04,80.05,10),('RSP',80.05,175.23,10),('QQEW',20.15,42.83,8),('QQEW',42.83,124.96,10)]]
    summary['fee_sensitivity_not_historical_reconstruction']=[]
    pack_cagrs=[summary['EW_H12'][era]['CAGR'] for era in PACKS]+[v['CAGR'] for v in summary['NDX_EW_monthly_no_costs'].values()]
    for pack,etf,fee in zip(pack_cagrs,summary['ETF_arithmetic_only_not_vendor_verified'],[0.002,0.002,0.0055,0.0055]):
        gross=(1+etf['CAGR'])*math.exp(fee)-1
        summary['fee_sensitivity_not_historical_reconstruction'].append({'ticker':etf['ticker'],'constant_current_fee':fee,'ETF_fee_added_CAGR':gross,'pack_minus_fee_added_ETF_pp':100*(pack-gross)})
    input_files=set()
    for folder,_ in PACKS.values():
        input_files.update(folder/n for n in ['rank_prices_month_end.csv.gz','eligibility_by_signal.csv.gz','corporate_actions_applied.csv'])
    input_files.update([CLAUDE/'input-audit-20261112/price_corrections.csv',CLAUDE/'next-steps-20261114/breadth_results.csv',CLAUDE/'queen-ndx100-fill-review-20261114/ndx100_membership_month_end_2006_2026.csv',ROOT/'research-exchange/queen/ndx100-fill-20261114-v1.1/out/prices/queen_rank_prices_month_end_all_members.csv'])
    save_csv('input_hashes.csv',[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(input_files)])
    summary['French']=french_compare(args.french,all_months) if args.french else {'blocked':'official ZIP unavailable: shell DNS restriction; no French data substituted'}
    (HERE/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
