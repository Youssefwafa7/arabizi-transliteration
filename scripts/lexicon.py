"""Training-only lexical and phrase counts for the matched domain."""
from proxy import *
from collections import defaultdict
from array import array
import json, time, gc
import pyarrow.parquet as pq
from functools import lru_cache
DIR=ROOT/'lm'
def tokens(s):
    return re.findall(r'[ء-يً-ْـ]+|[٠-٩]+|[،.؟!:؛"-]',s)
# 1=BOS 2=EOS 0=OOV
def build():
    DIR.mkdir(parents=True, exist_ok=True)
    t0=time.monotonic()
    table={'<unk>':0,'<s>':1,'</s>':2}
    ids=array('I')
    n=0
    for b in pq.ParquetFile(CACHE/'_cache_train.parquet').iter_batches(1000):
        d=b.to_pydict()
        for s,t in zip(d['Franco'],d['Egyptian']):
            if not accept(s,t):continue
            ids.append(1)
            ids.extend(table.setdefault(w,len(table)) for w in tokens(t))
            ids.append(2)
            n+=1
    print('docs',n,'types',len(table),'tokens',len(ids),'seconds',round(time.monotonic()-t0),flush=True)
    assert n==87034
    (DIR/'words.json').write_text(json.dumps(list(table),ensure_ascii=False),encoding='utf8')
    del table
    gc.collect()
    idx=np.frombuffer(ids,dtype='uint32')
    np.save(DIR/'unigram.npy',np.bincount(idx).astype(np.int32))
    # Sort a 64-bit rolling hash once for fast vectorized counts at inference.
    key=idx.astype(np.uint64)
    for k in [2,3,4]:
        key=key[:-1]
        key*=1000003
        key+=idx[k-1:]
        ordered=np.sort(key)
        begin=np.r_[np.int64(0),np.flatnonzero(ordered[1:]!=ordered[:-1])+1]
        np.save(DIR/f'key{k}.npy',ordered[begin])
        cnt=np.diff(np.r_[begin,len(ordered)])
        np.save(DIR/f'count{k}.npy',cnt.astype(np.int32))
        print(k,len(begin),round(time.monotonic()-t0),flush=True)
        del begin,cnt,ordered
        gc.collect()

class LM:
    def __init__(self):
        self.table={s:i for i,s in enumerate(json.loads((DIR/'words.json').read_text(encoding='utf8')))}
        self.u=np.load(DIR/'unigram.npy')
        self.key={k:np.load(DIR/f'key{k}.npy',mmap_mode='r') for k in [2,3,4]}
        self.count={k:np.load(DIR/f'count{k}.npy',mmap_mode='r') for k in [2,3,4]}
    def freq(self,x):
        k=len(x)
        if k==1:return self.u[x[0]]
        h=x[0].astype(np.uint64)
        for ids in x[1:]:
            h*=1000003
            h+=ids.astype(np.uint64)
        pos=np.minimum(np.searchsorted(self.key[k],h),len(self.key[k])-1)
        return np.where(self.key[k][pos]==h,self.count[k][pos],0)
    def featurize(self,windows):
        v=np.array([[self.table.get(w,0) for w in window] for window in windows],dtype=np.uint64).T
        a=[]
        for n in (1,2,3,4):
            group=[]
            for start in range(4-n,4):group.append(self.freq(v[start:start+n]))
            a.append(np.log1p(group).T)
        return np.hstack(a)

if __name__=='__main__':build()
