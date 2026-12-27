"""Fetch EX-99 exhibits of a filing and cut out guidance passages. Raw exhibits stay on the build machine."""
import os,re,html,gzip,hashlib,json
from sec_client import open_url
def exhibits(cik,acc,store):
    d=f"{store}/{acc}"; m=d+"/index.json"
    if os.path.exists(m): return [(n,to_text(gzip.open(f"{d}/{n}.gz").read().decode("utf8","replace"))) for n,_ in json.load(open(m))]
    base=f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-','')}/"
    h=html.unescape(open_url(base+acc+"-index-headers.html").read().decode("latin1"))
    docs=re.findall(r"<TYPE>(EX-99[^\s<]*).*?<FILENAME>([^\s<]+)",h,re.S); out=[]; os.makedirs(d,exist_ok=True)
    for t,f in docs:
        if not f.lower().endswith((".htm",".html",".txt")): continue
        b=open_url(base+f).read(); x=to_text(b.decode("utf8","replace")); n=f"{t}_{f}"
        gzip.open(f"{d}/{n}.gz","wb").write(b); out.append((n,x,hashlib.sha256(b).hexdigest()))
    json.dump([(n,s) for n,_,s in out],open(m,"w")); return [(n,x) for n,x,_ in out]
def to_text(b):
    b=re.sub(r"(?is)<(script|style|title)[^>]*>.*?</\1>"," ",b)
    if re.search(r"(?i)<(p|div|td|br)\b",b) and not re.search(r"(?i)<pre\b",b):
        b=re.sub(r"\s+"," ",b)                                         # source line breaks mean nothing in HTML
        b=re.sub(r"(?is)<tr\b.*?</tr>",lambda m:"\n"+re.sub(r"(?i)<br[^>]*>|</?(p|div|li|td|th|tr)\b[^>]*>"," ",m.group(0))+"\n",b)   # one table row, one line
    b=re.sub(r"(?i)</(td|th)>"," ",b); b=re.sub(r"(?i)<br[^>]*>|</(p|div|tr|li|h\d|table)>","\n",b) if "<" in b else b
    b=html.unescape(re.sub(r"<[^>]+>","",b)).replace("\u200b","").replace("\xad","")
    L=[l for l in (re.sub(r"\s+"," ",x).strip() for x in b.split("\n")) if l]; out=[]
    for l in L:                                                       # a bullet alone on a line belongs to the next line
        if out and re.fullmatch(r"[^\w$]{1,3}|\(?\w{1,2}[.)]",out[-1]): out[-1]+=" "+l
        else: out.append(l)
    return "\n".join(out)
FWD=re.compile(r"outlook|guidance|forecast|expect|anticipat|project(?:s|ed|ing|ion)|estimate[sd]? (?:for|that)|full[- ]?year|fiscal(?: year)? ?(?:20)?\d\d|for (?:the year |calendar )?20\d\d|raises?|raising|reaffirm|reiterat|narrow",re.I)
MET=re.compile(r"\brevenues?\b|\b(?:net |total )?sales\b|per (?:diluted |common |basic )?share|\bEPS\b|top[- ]line",re.I)
YR=re.compile(r"full[- ]?year|fiscal|year|20\d\d|FY ?\d\d|annual|twelve months|outlook|guidance",re.I)
HEAD=re.compile(r"outlook|guidance|forecast|expectations",re.I)
def passages(t,cap=16000):
    L=t.split("\n"); keep=set(); hot=-1
    for i,l in enumerate(L):
        if HEAD.search(l) and len(l)<160: hot=i+30; keep.add(i)      # heading of an outlook block or table
        num=re.search(r"\d",l) or re.search(r"high end|low end|upper|lower|above|below|exceed",l,re.I)
        if num and ((FWD.search(l) and MET.search(l) and YR.search(l)) or (i<=hot and MET.search(l))): keep.update((i-1,i,i+1))
        if i<=hot and MET.search(l) and len(l)<160: keep.update((i+2,i+3))
    out=[]; n=0; p=None
    for i in sorted(k for k in keep if 0<=k<len(L)):
        l=L[i]
        if re.search(r"forward-looking statements",l,re.I) and not re.search(r"\d\s*(?:million|billion)|\$\s?\d",l): continue
        if n+len(l)>cap: return "\n".join(out),True
        if p is not None and i>p+1: out.append("[...]")
        out.append(l); n+=len(l)+1; p=i
    if not any(re.search(r"\d",x) and MET.search(x) for x in out): return "",False
    return "\n".join(out),False
