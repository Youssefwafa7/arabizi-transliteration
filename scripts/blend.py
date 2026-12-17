"""Word-level ROVER. Conflicts are resolved as entire spans, including insertions."""
from data import *
from rapidfuzz.distance import Levenshtein as L
from collections import Counter,defaultdict
def spans(base,models):
    edits=[]
    for m,seq in enumerate(models):
        for op,i,j,a,b in L.opcodes(base,seq):
            if op!='equal':edits.append((i,j,m,tuple(seq[a:b])))
    edits.sort()
    group=[]
    stop=-1
    for e in edits:
        if group and e[0]>stop:
            yield alternatives(base,group,len(models))
            group=[]
        group.append(e)
        stop=max(stop,e[1])
    if group:yield alternatives(base,group,len(models))

def alternatives(base,group,num):
    lo=group[0][0];hi=max(v[1] for v in group)
    opts=[tuple(base[lo:hi])]
    for k in range(num):
        x=[];p=lo
        for i,j,m,t in group:
            if m==k:
                x.extend(base[p:i]);x.extend(t);p=j
        opts.append(tuple(x+base[p:hi]))
    return lo,hi,opts

def vote(opts,weights):
    # Exact weighted median under character edit loss among complete alternatives.
    weights_by_option=Counter()
    for x,w in zip(opts,weights):weights_by_option[x]+=w
    if max(weights_by_option.values())*2>=sum(weights):
        return max(weights_by_option,key=weights_by_option.get)
    return min(weights_by_option,key=lambda x:sum(w*L.distance(' '.join(x),' '.join(y)) for y,w in weights_by_option.items()))

def blend(pred,weights):
    base=pred[0].split()
    out=[];k=0
    for lo,hi,opts in spans(base,[p.split() for p in pred[1:]]):
        out.extend(base[k:lo])
        out.extend(vote(opts,weights))
        k=hi
    out.extend(base[k:])
    return ' '.join(out)

def report(name,base,final):
    dist=[L.distance(a,b) for a,b in zip(base,final)]
    print(name,'changed rows',sum(x>0 for x in dist),'edits',sum(dist),'max',max(dist),flush=True)
    save(name,final)
if __name__=='__main__':
    names=['p7','p9','v5','p4','v3']
    pred=[load(x) for x in names]
    new=[blend(row,[39,21,20,13,7]) for row in zip(*pred)]
    report('v11_vote',pred[0],new)
    stripped=[re.sub('[ً-ْـ]','',s) for s in new]
    report('v11_plain',new,stripped)
