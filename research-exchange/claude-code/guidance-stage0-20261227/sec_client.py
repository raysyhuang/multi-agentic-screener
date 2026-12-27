"""SEC access for G-v1.5: at most 5 requests a second. SEC_CONTACT comes from the environment or MAS .env; it is never printed or stored."""
import os,time,threading,urllib.request,urllib.error
_lock=threading.Lock(); _next=[0.0]
def _contact():
    v=os.environ.get("SEC_CONTACT")
    if not v:
        for l in open(os.path.join(os.environ["MAS_ROOT"],".env")):
            if l.startswith("SEC_CONTACT="): v=l.split("=",1)[1].strip()
    if not v: raise SystemExit("SEC_CONTACT is not set")
    return v
def open_url(url,method="GET",tries=4):
    if not url.startswith(("https://www.sec.gov/","https://data.sec.gov/")): raise ValueError("SEC hosts only")
    for k in range(tries):
        with _lock:
            w=_next[0]-time.monotonic()
            if w>0: time.sleep(w)
            _next[0]=time.monotonic()+0.21
        try: return urllib.request.urlopen(urllib.request.Request(url,method=method,headers={"User-Agent":"research "+_contact()}),timeout=60)
        except urllib.error.HTTPError as e:
            if e.code in (403,404) or k==tries-1: raise RuntimeError(f"HTTP {e.code} {url}") from None
        except OSError:
            if k==tries-1: raise RuntimeError("network error "+url) from None
        time.sleep(5*(k+1))
