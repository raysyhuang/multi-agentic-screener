"""Aggregate only; uses existing 2016 model-extracted records. No label/answer output, no calls."""
import json,collections,datetime as dt,random,pathlib,sys
from decimal import Decimal as D
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'claude-code' / 'guidance-pilot-v1.6'))
from score import year
from validate import check
W=pathlib.Path(sys.argv[1])
R=[r for r in json.load(open(W/'pilot_releases.json')) if r['set']=='pilot']; M={r['id']:r['answer'] for r in map(json.loads,open(W/'pilot16/main.jsonl'))}; companies=sorted({x['cik'] for x in R}); q={x['acc']:(int(x['time'][5:7])-1)//3+1 for x in R}; E=60794
norm=lambda c:(c or '').strip().upper().replace('US$','USD').replace('$','USD')

def calc(require_usd=False, barriers=False):
  pairs=[]; has=collections.defaultdict(set); events=collections.defaultdict(set); diagnostic=collections.Counter(); co=collections.defaultdict(list)
  for r in R: co[r['cik']].append(r)
  for c,rs in co.items():
    prev={}
    for r in sorted(rs,key=lambda x:x['time']):
      a=r['acc'];t=dt.date.fromisoformat(r['time'][:10]);
      if a not in M: continue
      valid,rejected=check(M[a],r['passage']); vkeys=collections.defaultdict(list); nuisance=[]
      for x in valid:
        if x['metric']!='eps' or x['period_type']!='full_year' or x['source_of_number']!='company_guidance': continue
        y=year(x['fiscal_year_label']); b=x['basis']; cc=norm(x['currency']); key=(y,b,cc if require_usd else '')
        if x['form'] in ('range','point') and x['unit']=='units' and y is not None and x['low'] is not None and x['high'] is not None and (not require_usd or cc=='USD'):
          value=(D(str(x['low']))+D(str(x['high'])))/2; vkeys[key].append((value,x['attributed_to_deal'])); has[b].add(a)
          if cc!='USD':diagnostic['numeric_without_explicit_usd']+=1
        else:
          nuisance.append((y,b));diagnostic['noncomparable_item']+=1
      # Any explicit nonnumeric/missing-basis forecast is a barrier for that year/basis.
      if barriers:
        for y,b in nuisance:
          for k in list(prev):
            if (y is None or k[0]==y) and k[1]==b:prev.pop(k,None);diagnostic['prior_cleared']+=1
      for k,ls in vkeys.items():
        vals={v for v,d in ls};
        if len(vals)!=1:
          diagnostic['conflicting_numeric_key']+=1
          if barriers:prev.pop(k,None);continue
        val,deal=ls[-1]
        if k in prev and 0<(t-prev[k][0]).days<=200 and prev[k][1]>0:
          change=val/prev[k][1]-1;pairs.append((a,c,k[1],change,deal))
        prev[k]=(t,val)
  return pairs,has,diagnostic

def summary(name,pairs,condition=lambda b:True,conflict_cut=None,exclude_deal=False):
  raises={a:c for a,c,b,ch,deal in pairs if condition(b) and ch>=D('.01') and not(exclude_deal and deal)}
  if conflict_cut is not None:raises={a:c for a,c in raises.items() if not any(x==a and ch<=conflict_cut for x,_,b,ch,d in pairs)}
  counts=collections.Counter(raises.values());rng=random.Random(1); bs=sorted(sum(counts[rng.choice(companies)] for _ in companies) for _ in range(20000));n=len(raises)
  return (name,n,len(counts),round(n*E/300),[round(bs[i]*E/300) for i in (500,19499)],round(sum(v*E/300>=3000 for v in bs)/200,1),[sum(q[a]==i for a in raises) for i in range(1,5)])
for name,usd,bar in [('original-style',False,False),('explicit USD',True,False),('explicit USD + intervening nonspecific EPS barrier',True,True)]:
  p,h,di=calc(usd,bar);print(name,'pairs',len({a for a,*_ in p}),'detection by basis',[(b,len(v)) for b,v in sorted(h.items())], 'diagnostics',dict(di))
  for row in [summary('any basis',p),summary('no any basis -1% cut',p,conflict_cut=D('-.01')),summary('non-GAAP explicit',p,lambda b:b=='non_gaap'),summary('non-GAAP explicit, no -1% cut',p,lambda b:b=='non_gaap',D('-.01')),summary('non-GAAP explicit, no negative cut, exclude deal',p,lambda b:b=='non_gaap',D('-.000000001'),True),summary('GAAP only',p,lambda b:b=='gaap'),summary('unstated basis only',p,lambda b:b=='unstated')]:print(*row,sep=' | ')
