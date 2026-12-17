"""Learn broad document styles from the training split and measure them on held-out documents."""
from style import *
arlex=re.compile('[ء-يً-ْ]+')
formal=set('لم لن هذه ذلك الذي التي هذا كما تلك قد هناك يمكن سوف ليس حيث الذين جميع عند عندما يتم بحيث لأنه وعلى إذ ومن أحد ولكن منذ خلال باستخدام إلى أيضاً أيضًا فإن إنها بسبب لدى يجب إذا بينما فإن ففي وقد كانت وذلك مثل وقد وذلك وذلك يكون كان ومن هنا بين'.split())
dialect=set('مش اللي دي ده عشان أوي أنا بس لو بيكون بتكون كمان حاجة أكتر تاني وده ودي عايز عايزة يعني إيه فيه إزاي دايماً كنت إحنا كده كدا معانا بقى يقدر ممكن زي لما على علشان ولا ليه لو كتير بتاع بتاعة كمان بس برضه برضو'.split())
def stats(s):
    a=arlex.findall(s)
    n=max(1,len(a))
    f=sum(t in formal for t in a)
    d=sum(t in dialect for t in a)
    score=100*(f-.38*d)/(30+n)
    return [n,f,d,score,s.count('أ')+s.count('إ')+s.count('آ'),s.count('ة'),s.count('ى'),s.count(' و ')]
def extract_labels():
    scored=[]
    data=pq.ParquetFile(CACHE/'_cache_train.parquet')
    for i,b in enumerate(data.iter_batches(2000)):
        d=b.to_pydict()
        for s,t in zip(d['Franco'],d['Egyptian']):
            if not accept(s,t):continue
            scored.append(stats(flat(t)))
    np.save(ROOT/'register.npy',np.array(scored,np.float32))
def fit_regs():
    import lightgbm as lgb
    table=np.load(ROOT/'register.npy')
    x=np.vstack([np.load(p)['x'] for p in sorted(ROOT.glob('style_*.npz'))])
    assert len(x)==len(table)==87034
    xt=np.load(ROOT/'eval_features.npz')['xt']
    refs=list(dev())
    target=np.array([stats(y)for _,y,z in refs])
    pred=np.array([stats(z) for _,y,z in refs]+[stats(z) for z in load('p7')])
    y=table[:,3]
    n=len(target)
    results=[]
    print('train distribution',np.percentile(y,[0,10,50,75,90,95,98,99,99.5,100]))
    for threshold in [1,2,3,4,5]:
        ii=y>=threshold
        clf=lgb.train(dict(objective='binary',learning_rate=.07,num_leaves=14,max_depth=6,min_data_in_leaf=25,lambda_l2=1.,bagging_fraction=.85,bagging_freq=1,feature_fraction=.7,verbosity=-1,seed=451,num_threads=4),lgb.Dataset(x,label=ii.astype(np.int32)),num_boost_round=170)
        p=clf.predict(xt,num_threads=4)
        results.append(p)
        print('threshold',threshold,'train',int(ii.sum()),'dev actual',int(sum(target[:,3]>=threshold)))
        for m in [.15,.4,.6]:
            selected=p[:n]>m
            print('confidence',m,'hits',np.sum((target[:,3]>=threshold)&selected),'of selected',selected.sum(),'test selected',sum(p[n:]>m))
    print('hard validation cases')
    for i in sorted(range(n),key=lambda i:-L.distance(refs[i][1],refs[i][2]))[:14]:
        print(i,len(refs[i][1]),L.distance(refs[i][1],refs[i][2]),round(target[i,3],1),round(pred[i,3],1),[round(float(p[i]),2) for p in results])
    np.savez(ROOT/'register_out.npz',probs=np.array(results).T,observed=pred,ref=target)
if __name__=='__main__':
    if not (ROOT/'register.npy').exists():extract_labels()
    fit_regs()
