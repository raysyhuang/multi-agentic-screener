"""Invented text only. Run: python3 test_validate.py"""
from validate import clean,tokens
from decimal import Decimal as Dc
def I(q,lo,hi,**k): return dict(dict(measure="eps",fiscal_year=2019,year_quote="fiscal 2019",basis="adjusted",form="range",low=lo,high=hi,currency="USD",quote=q,attributed_to_deal=False,deal_quote=None),**k)
def why(q,lo,hi,text=None,**k):
    g,b=clean(dict(items=[I(q,lo,hi,**k)]),"Fiscal 2019 outlook. "+(text or q)); return b[0]["why"] if b else (str(g[0]["low"]),str(g[0]["high"]))
R=[]
def t(name,got,want): R.append(got==want); print("ok  " if got==want else "FAIL",name,got if got!=want else "")
t("profit",why("EPS of $1.20 to $1.30",1.2,1.3),("1.2","1.3"))
t("bracket loss",why("Net loss per share ($9.40) - ($6.70)",-9.4,-6.7),("-9.4","-6.7"))
t("bracket loss read as profit",why("Loss per diluted share ($9.40) - ($6.70)",6.7,9.4),"sign contradicts quote")
t("$(0.40) style",why("GAAP EPS $(0.40) to $(0.30)",-.4,-.3),("-0.4","-0.3"))
t("loss in words",why("a net loss per share of $0.40 to $0.30",-.4,-.3),("-0.4","-0.3"))
t("loss in words read as profit",why("a net loss of $0.40 to $0.30 per share",.3,.4),"sign contradicts quote")
t("profit read as loss",why("EPS of $1.20 to $1.30",-1.3,-1.2),"sign contradicts quote")
t("swapped ends",why("Loss per share ($0.47) - ($0.52)",-.47,-.52),("-0.52","-0.47"))
t("minus sign",why("EPS of -$0.10 to $0.05",-.1,.05),("-0.1","0.05"))
t("range dash is not a minus",why("EPS $1.20-$1.30",1.2,1.3),("1.2","1.3")); t("spaced dash",why("EPS $1.20 - $1.30",1.2,1.3),("1.2","1.3")); t("dash stuck to second",why("EPS $1.20 -$1.30",1.2,1.3),("1.2","1.3"))
t("label dash",why("Adjusted EPS - $1.20 to $1.30",1.2,1.3),("1.2","1.3"))
t("income (loss) label",why("Net income (loss) per share $1.20 - $1.30",1.2,1.3),("1.2","1.3")); t("loss on debt, then EPS",why("excluding a loss on debt, EPS of $1.20 to $1.30",1.2,1.3),("1.2","1.3"))
t("loss narrowing to profit",why("from a loss of $(0.05) to earnings of $0.05",-.05,.05),("-0.05","0.05"))
t("whole range in brackets",why("EPS (0.40 - 0.30)",-.4,-.3),"sign cannot be settled")
t("capital letters",why("The Company expects EPS of $2.25 to $2.75",2.25,2.75,"Today the Company expects EPS of $2.25 to $2.75"),("2.25","2.75")); t("changed words",why("Company expects EPS of $2.25 to $2.75",2.25,2.75,"Company now expects EPS of $2.25 to $2.75"),"quote not in passage")
t("dash and quote marks",why("company's EPS $1.20 - $1.30",1.2,1.3,"company’s EPS $1.20 – $1.30"),("1.2","1.3"))
t("number absent",why("EPS of $1.20 to $1.30",1.2,1.4),"number not in quote"); t("cents",why("EPS of 45 to 50 cents",.45,.5),("0.45","0.5")); t("footnote digit",why("EPS $13.40 - $14.702",13.4,14.7),("13.4","14.7"))
t("percent is no amount",why("growth in adjusted EPS of 8-10 percent",8,10),"number not in quote"); t("percent beside an amount",why("EPS of $8.00 to $10.00, up 8% to 10%",8,10),("8","1E+1"))
t("year absent",why("EPS of $1.20 to $1.30",1.2,1.3,fiscal_year=2020),"year not in its quote"); t("year quote invented",why("EPS of $1.20 to $1.30",1.2,1.3,year_quote="full year 2019"),"year quote not in passage")
t("two-digit year",clean(dict(items=[I("FY19 EPS of $1.20 to $1.30",1.2,1.3,year_quote="FY19")]),"FY19 EPS of $1.20 to $1.30")[1],[]); t("no year stays, as null",why("EPS of $1.20 to $1.30",1.2,1.3,fiscal_year=None,year_quote=None),("1.2","1.3"))
print(sum(R),"of",len(R)); assert all(R)
