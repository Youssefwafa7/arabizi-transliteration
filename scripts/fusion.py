"""Fuse independent segmentations and models without mixing incompatible tokenizers."""
from blend import *
from proxy import metrics,indic
import math, json, gzip
from collections import Counter
import sys

def simple_risk(pred,weights):
    # The same candidate can be supported by several tokenizers or segmentations.
    return blend(pred,weights)
def words(s):return ' '.join(s.split()).translate(indic).split()
def normalize(s):
    return ' '.join(words(s))

def weighted_options(pool, temperature=1.0):
    # Approximate raw log scores from the length-normalized beam scores.
    # The temperature is specified in units of approximate character likelihood.
    string0=pool[0][0]
    length_estimate=max(1,len(string0)/3.15)
    scale=((5.+length_estimate)/6.)**.6 /temperature
    scores=[math.exp(max(-40,min(0,(v-pool[0][1])*scale))) for t,v in pool]
    return [s/sum(scores) for s in scores]

def beam_vote(beams,temp):
    weights=[]
    altrows=[]
    for candidates in beams:
        rows=[words(s) for s,_ in candidates]
        altrows.append(rows)
        weights.append(weighted_options(candidates,temp))
    out=[]
    for rows,conf in zip(altrows,weights):
        ref=rows[0];pos=0
        for lo,hi,opts in spans(ref,rows[1:]):
            out.extend(ref[pos:lo])
            out.extend(vote(opts,conf))
            pos=hi
        out.extend(ref[pos:])
    return ' '.join(out)
def stream_pools(path,n):
    with gzip.open(path,'rt',encoding='utf8') as f:
        curr=0;beam=[]
        for line in f:
            idx,pool=json.loads(line)
            if idx!=curr:
                assert idx==curr+1 and beam
                yield beam
                curr=idx;beam=[]
            assert pool and all(math.isfinite(s) for _,s in pool)
            beam.append(pool)
        assert curr==n-1 and beam
        yield beam
def from_beams(tag,stage='test',n=5668,temp=1.25):
    suffix='_'+stage if tag.startswith(('doc','baseline')) else ''
    path=INPUTS/(tag+suffix+'.jsonl.gz')
    return [beam_vote(b,temp) for b in stream_pools(path,n)]

def validate_compare(predictions):
    for a,b in zip(predictions,predictions[1:]):
        ds=[L.distance(x,y) for x,y in zip(predictions[a],predictions[b])]
        print(a,b,'differences',sum(ds),'max',max(ds),'exact',sum(x==0 for x in ds),flush=True)
def choose(predictions,weights):
    models=list(weights);w=list(weights.values())
    assert all(value>0 for value in w)
    return [simple_risk(r,w) for r in zip(*(predictions[name] for name in models))]
def combine(name,weights,control='v14_guard'):
    pred={}
    for key in weights:
        pred[key]=load(key) if not key.endswith('_mbr') else from_beams(key[:-4])
    validate_compare(pred)
    out=choose(pred,weights)
    report(name,load(control),out)
    (OUT/(name+'.json')).write_text(json.dumps(weights,indent=2))
    return out
def single(tag,name):
    x=load(tag)
    out=[normalize(s) for s in x]
    report(name,load('p7'),out)
    print('non-Arabic',sum(bool(re.search('[a-zA-Z]',s)) for s in out),'extra format changes',sum(a!=b for a,b in zip(x,out)))
def audit():
    pred={};ref=None;idx=None
    for name in ['baseline12','doc320','doc245']:
        with gzip.open(INPUTS/(name+'_audit.json.gz'),'rt',encoding='utf8') as f:
            nums,raw,targets,decoded=zip(*json.load(f))
        if ref is None:ref=targets;idx=nums
        assert targets==ref and idx==nums
        pred[name]=decoded
        pred[name+'_mbr']=from_beams(name,'audit',len(ref))
    for name,p in pred.items(): print(name,metrics(ref,p))
    cfgs=[{'baseline12':30,'doc320':44,'doc245':26},{'baseline12':30,'doc320_mbr':44,'doc245_mbr':26},{'baseline12_mbr':37,'doc320_mbr':34,'doc245_mbr':29}]
    for w in cfgs:
        y=choose(pred,w)
        print(w,metrics(ref,y))
    validate_compare(pred)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='single':single(*sys.argv[2:])
    elif mode=='combine':combine(sys.argv[2],{k:int(v) for k,v in (arg.split('=') for arg in sys.argv[3:])})
    elif mode=='audit':audit()
