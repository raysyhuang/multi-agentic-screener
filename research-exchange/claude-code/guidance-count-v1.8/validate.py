"""COUNT_v1.8 repairs 2 to 5 and 7. clean(answer, passage) -> valid items (signed, low<=high), rejected items with a reason.
Signs are read from the quote: brackets around one number, a minus that is not a range dash, or "loss" as the last measure word before the number."""
import re
from decimal import Decimal as Dc
T=str.maketrans({"\u00a0":" ","\u2009":" ","\u202f":" ","’":"'","‘":"'","“":'"',"”":'"',"–":"-","—":"-","−":"-","‑":"-","‐":"-"})
N=lambda s:re.sub(r"\s+"," ",(s or "").translate(T)).strip().lower()
NUM=re.compile(r"\d[\d,]*\.\d+|\.\d+|\d[\d,]*")
WORD=re.compile(r"\(loss(?:es)?\)|\bloss(?:es)?\b(?! (?:on|from|related|associated|due))|\b(?:income|earnings|profit|eps)\b")
def tokens(q):
    """[(absolute values it may stand for, sign)]; sign -1, 1 or None = cannot be settled"""
    q=N(q); out=[]
    for m in NUM.finditer(q):
        a,b=q[:m.start()],q[m.end():]; v=Dc(m.group().rstrip(",").replace(",","")); vs={v}
        d=m.group().split(".")
        if len(d)==2 and len(d[1])>2: vs.add(Dc(d[0].replace(",","") or "0")+Dc("0."+d[1][:2]))      # a footnote digit glued on: 14.702
        if re.match(r"(?:\s*(?:to|-|and)\s*\d+(?:\.\d+)?)?\s*(?:%|percent\b)",b): continue      # a growth rate is never an amount
        if re.match(r"(?:\s*(?:to|-|and)\s*\d+(?:\.\d+)?)?\s*(?:cents?\b|¢)",b): vs={v/100}
        inner=re.search(r"\(\s*\$?\s*$",a) and re.match(r"\s*\)",b); openr=re.search(r"\(\s*\$?\s*$",a) and re.match(r"\s*(?:to|-)\s*\$?\s*[\d.]+\s*\)",b); clos=re.match(r"\s*\)",b) and re.search(r"\(\s*\$?\s*[\d.]+\s*(?:to|-)\s*\$?\s*$",a)
        k=re.search(r"(?:-\$?|\$-)$",a); minus=bool(k) and not re.search(r"[\d)%]\s*$",a[:k.start()])      # touching the number, and not a range dash
        w=[x.group() for x in WORD.finditer(a) if not x.group().startswith("(")]; loss=bool(w) and w[-1].startswith("loss")
        out.append((vs,-1 if inner or minus or loss else None if openr or clos else 1))
    return out
def signed_ok(v,toks):
    v=Dc(str(v)); s=[g for vs,g in toks if abs(v) in vs]
    if not s: return "number not in quote"
    if v==0 or (1 if v>0 else -1) in s: return None
    return "sign cannot be settled" if None in s else "sign contradicts quote"
def usd(c): return c is None or re.sub(r"[\s.]","",c).upper() in("USD","US$","$","USDOLLARS","USDOLLAR","DOLLARS")
def clean(a,p):
    P=N(p); keep=[]; bad=[]
    for i in (a or {}).get("items",[]):
        q=N(i["quote"]); why=None; tk=tokens(i["quote"]) if q else []; lo,hi=i["low"],i["high"]; y=i["fiscal_year"]
        if not q or q not in P: why="quote not in passage"
        elif lo is None and hi is None: why="no number"
        elif i["form"] in("range","point") and (lo is None or hi is None): why="one end missing"
        else: why=next((w for w in(signed_ok(v,tk) for v in(lo,hi) if v is not None) if w),None)
        if not why and y is not None:
            z=N(i["year_quote"])
            if not z or z not in P: why="year quote not in passage"
            elif not re.search(rf"(?<!\d){y}(?!\d)|(?<!\d)'?{y%100:02d}(?!\d)",z): why="year not in its quote"
        if not why and i["attributed_to_deal"] and not(i["deal_quote"] and N(i["deal_quote"]) in P): why="deal quote not in passage"
        if why: bad.append(dict(i,why=why)); continue
        v=lambda x:None if x is None else Dc(str(x)).normalize()+0
        lo,hi=v(lo),v(hi)
        if lo is not None and hi is not None and lo>hi: lo,hi=hi,lo
        keep.append(dict(i,low=lo,high=hi,form="point" if i["form"]=="range" and lo==hi else i["form"]))
    return keep,bad
