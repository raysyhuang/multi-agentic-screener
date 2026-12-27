"""Invented data only. Run: python3 test_count.py"""
import count
from decimal import Decimal as Dc
def I(b,lo,hi=None,y=2018,**k): hi=hi or lo; return dict(dict(measure="eps",fiscal_year=y,year_quote=str(y),basis=b,form="range",low=float(lo),high=float(hi),currency="USD",quote=f"{b} eps of ${lo} to ${hi}",attributed_to_deal=False,deal_quote=None),**k)
def mk(rel,sic="1"):
    s=count.S.__new__(count.S); s.F={"c":["Co",[],"1231",[[d,"8-K",it,a,d+"T12"] for a,d,it,_ in rel]]}; s.P={}; s.A={}
    for a,d,it,items in rel:
        s.P[a]=dict(passage="2017 2018 2019 because of the merger "+" ".join(i["quote"] for i in items or []));
        if items is not None: s.A[a]=dict(id=a,status="ok",answer=dict(items=items))
    m,e=s.judge(dict(cik="c",sic=sic,n="1",company="Co",filed=rel[-1][1],accession=rel[-1][0])); return m,[(x["verdict"],x.get("basis"),x.get("change_pct")) for x in e]
F,M="2018-02-01","2018-05-01"; R=[]
def t(n,got,want): R.append(got==want); print("ok  " if got==want else "FAIL",n,"" if got==want else got)
two=lambda o,n,**k:mk([("a",F,"2.02",o),("b",M,"2.02",n)],**k)[1]
t("raise",two([I("adjusted","2.00")],[I("adjusted","2.05")]),[("raise","adjusted",2.5)]); t("exactly 1%",two([I("gaap","2.00")],[I("gaap","2.02")]),[("raise","gaap",1.0)]); t("just under 1%",two([I("gaap","2.00","2.10")],[I("gaap","2.02","2.12")]),[("not up 1%","gaap",0.98)])
t("adjusted flat beats GAAP up",two([I("adjusted","2.00"),I("gaap","1.00")],[I("adjusted","2.00"),I("gaap","1.50")]),[("not up 1%","adjusted",0.0)])
t("conflict makes adjusted unusable, GAAP decides",two([I("adjusted","2.00"),I("gaap","1.00")],[I("adjusted","2.10"),I("adjusted","2.20"),I("gaap","1.00")]),[("not up 1%","gaap",0.0)]); t("equal figures count once",two([I("adjusted","2.00")],[I("adjusted","2.10"),I("adjusted","2.10")]),[("raise","adjusted",5.0)])
t("trust GAAP",two([I("gaap","1.00")],[I("gaap","1.50")],sic="6798"),[("trust, not adjusted","gaap",50.0)]); t("trust unlabelled",two([I("unlabelled","1.00")],[I("unlabelled","1.50")],sic="6798"),[("trust, not adjusted","unlabelled",50.0)]); t("trust adjusted",two([I("adjusted","1.00")],[I("adjusted","1.50")],sic="6798"),[("raise","adjusted",50.0)])
t("FFO is not EPS",two([I("adjusted","2.00",measure="ffo_per_share")],[I("adjusted","2.10",measure="ffo_per_share")]),[]); t("other currency",two([I("adjusted","2.00",currency="EUR")],[I("adjusted","2.10",currency="EUR")]),[]); t("no year",two([I("adjusted","2.00")],[I("adjusted","2.10",fiscal_year=None,year_quote=None)]),[])
t("other basis only",two([I("constant_currency","2.00")],[I("constant_currency","2.10")]),[]); t("losses and small",two([I("gaap","0.10")],[I("gaap","0.20")]),[("prior below $0.20","gaap",None)]); t("deal",two([I("adjusted","2.00")],[I("adjusted","2.10",attributed_to_deal=True,deal_quote="because of the merger")]),[("deal","adjusted",5.0)])
t("over 200 days",mk([("a","2017-08-01","2.02",[I("gaap","2.00")]),("b",M,"2.02",[I("gaap","2.10")])])[1],[("no pair",None,None)])
t("already raised in between",mk([("a",F,"2.02",[I("adjusted","2.00")]),("m","2018-03-10","7.01",[I("adjusted","2.10")]),("b",M,"2.02",[I("adjusted","2.10")])])[1],[("not up 1%","adjusted",0.0)])
t("unread in-between is asked for, not guessed",mk([("a",F,"2.02",[I("adjusted","2.00")]),("m","2018-03-10","8.01",None),("b",M,"2.02",[I("adjusted","2.10")])]),(["m"],[]))
print(sum(R),"of",len(R)); assert all(R)
