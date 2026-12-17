"""A scoring slice with test-style source alphabet, monolingual labels and aligned punctuation."""
from data import *
from rapidfuzz.distance import Levenshtein as L
from collections import Counter,defaultdict
import numpy as np
import random
badsrc=re.compile(r"""[^A-Za-z0-9\s.,!?:%"';()\-–—»…]""")
badtgt=re.compile('[A-Za-z0-9]')
indic=str.maketrans('0123456789','٠١٢٣٤٥٦٧٨٩')
def flat(t):return ' '.join(t.split())
def accept(x,y):
    return not badsrc.search(x) and not badtgt.search(y) and .69*len(x)<len(y)<1.01*len(x) and all(x.count(l)==y.count(r) for l,r in zip(',.?!:;','،.؟!:؛'))
def dev():
    with (EVALUATION/'dev_preds_conformer_v3_bpe6k.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            x=flat(r['Franco']);y=flat(r['Target']);z=flat(r['Prediction']).translate(indic)
            if accept(x,y):yield (x,y,z)
def metrics(y,z):
    c=sum(L.distance(t,p) for t,p in zip(y,z));l=sum(map(len,y))
    w=sum(L.distance(t.split(),p.split()) for t,p in zip(y,z));u=sum(len(t.split()) for t in y)
    e=sum(t==p for t,p in zip(y,z))
    return {'docs':len(y),'edits':c,'chars':l,'cer':100*c/l,'wer':100*w/u,'exact':100*e/len(y)}
if __name__=='__main__':
    rows=list(dev())
    x,y,z=zip(*rows)
    print(metrics(y,z))
    changes=Counter();sub=Counter();typ=Counter()
    for a,b,c in rows:
        u=c.split();v=b.split()
        for op,i,j,p,q in L.opcodes(u,v):
            if op!='equal':
                s,t=' '.join(u[i:j]),' '.join(v[p:q])
                changes[s,t]+=1
                typ[(op,min(j-i,3),min(q-p,3))]+=L.distance(s,t)
        for op,i,j,p,q in L.opcodes(c,b):
            if op!='equal':sub[c[i:j],b[p:q]]+=1
    print(typ)
    print(changes.most_common(55))
    print(sub.most_common(28))
    print(sum(n*L.distance(s,t) for (s,t),n in changes.items() if n>=2))
    for k in range(5):
        group=[(a,b,c) for a,b,c in rows if (('يا نهار أبيض' in b), (' - ' in a),len(a)>3100,'أنا ' in b,'أنا ' not in b)[k]]
        print(k,metrics(*list(zip(*group))[1:]))
    for m in ['[ً-ْـ]','[ـ]','[ً-ْ]','[ٌ-ْ]','[ً]']:
        print(m,metrics(y,[re.sub(m,'',s) for s in z]))
