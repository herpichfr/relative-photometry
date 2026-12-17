import pandas as pd, numpy as np, re, math
d=pd.read_csv('/ssdsto1/data/mnt/wasp_lit/tap/ps_all.csv',low_memory=False)
def bib(s):
    m=re.search(r'abs/(.*?)/abstract',s) if isinstance(s,str) else None; return m.group(1) if m else 'ExoFOP'
d['bib']=d.pl_refname.map(bib)
TC4=2460928.609318232; TC4E=0.0017589482622660964
TC145=2460930.6429937663; TC145E=0.0008366375014326956
rows=[]
for pl,tc,tce,sys in (('WASP-4 b',TC4,TC4E,'4'),('WASP-145 A b',TC145,TC145E,'145')):
    for _,r in d[d.pl_name==pl].iterrows():
        if not (r.pl_tranmid==r.pl_tranmid and r.pl_orbper==r.pl_orbper): continue
        P,Pe,T0,T0e=r.pl_orbper,r.pl_orbpererr1,r.pl_tranmid,r.pl_tranmiderr1
        n=round((tc-T0)/P); pred=T0+n*P; sig=math.hypot(T0e,n*Pe)
        rows.append((pl,r.bib,r.pl_tsystemref,n,pred,sig,(tc-pred)*1440,math.hypot(sig,tce)*1440,(tc-pred)/math.hypot(sig,tce)))
df=pd.DataFrame(rows,columns=['planet','bib','tsys','E','pred','sig_d','OC_min','sig_comb_min','z'])
pd.set_option('display.width',200)
print(df.to_string(float_format=lambda x:'%.6f'%x))
df.to_csv('/ssdsto1/data/mnt/wasp_lit/ephem_archive_rows.csv',index=False)
