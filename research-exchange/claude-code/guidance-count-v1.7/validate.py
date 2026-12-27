"""Rejects any item whose numbers or quotes are not literally in the passage (v1.5 section 4, point 4). check(answer, passage) -> kept, rejected"""
import re
N=lambda s:re.sub(r"\s+"," ",s.replace("\u00a0"," ").replace("’","'").replace("‘","'").replace("“",'"').replace("”",'"').replace("–","-").replace("—","-")).strip()
def nums(s): return {float(m.replace(",","")) for m in re.findall(r"\d[\d,]*\.?\d*|\.\d+",s) if m.strip(",.")}
def check(a,p):
    P=N(p); keep=[]; bad=[]
    for i in a["items"]:
        q=N(i["quote"] or ""); why=None
        if not q or q not in P: why="quote not in passage"
        elif any(v is not None and abs(v) not in nums(q) for v in(i["low"],i["high"])): why="number not in quote"
        elif (i["restated_previous_low"] is not None or i["restated_previous_high"] is not None) and not(i["previous_quote"] and N(i["previous_quote"]) in P and all(v is None or abs(v) in nums(N(i["previous_quote"])) for v in(i["restated_previous_low"],i["restated_previous_high"]))): why="previous range not in its quote"
        elif i["attributed_to_deal"] and not(i["deal_quote"] and N(i["deal_quote"]) in P): why="deal quote not in passage"
        (bad if why else keep).append(dict(i,why=why) if why else i)
    return keep,bad
