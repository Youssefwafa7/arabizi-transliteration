"""Document-level spelling model, trained from source features and training targets."""
from proxy import *
from collections import Counter
import time, json, pickle
import pyarrow.parquet as pq
# Each pair is oriented from majority convention to minority convention.
styles=[
('hamza','[أإآ]',''),('taa','ة','ه'),('yaa','ي','ى'),('space','و','و '),('tanwin','اً','ًا'),
('vowel','اً|ًا','ا'),
('eh','إيه','ايه'),('how','إزاي','ازاي'),('why','عشان','علشان'),('also','برضو','برضه'),('stay','كده','كدة'),
('go','أوي','قوي'),('this','ده','دا'),('like','لسه','لسة'),('there','في','فيه'),('us','إحنا','احنا'),
('me','أنا','انا'),('that','إن','ان'),('you','إنت','انت'),('all','اللي','اللى'),('days','النهاردة','النهارده'),
('out','بره','برا'),('inside','جوه','جوا'),('very','جداً','جدا'),('spec','خصوصاً','خصوصًا'),('sure','طبعاً','طبعًا'),
('always','دايماً','دايمًا'),('ah','آه','أه'),('thing','حاجة','حاجه'),('no','لأ','لا'),
('again','تاني','تانى'),('name','اسمه','إسمه'),('them','إنهم','انهم'),('on','على','علي')]
wordre=re.compile(r'[a-z0-9\']+')
arword=re.compile('[ء-يً-ْـ]+')
charlist="abcdefghijklmnopqrstuvwxyz0123456789-'!?.:,;()%"+'"'
nums="""2al 2awi 2awy 2n 2ol 2wy 3al 3ala 3alashan 3aly 3an 3and 3andy 3ashan 3ayez 3ayz 3ayza 3la 3laa 3lshan 3n 3nd 3ndi 3shan 3yza 7abayby 7ad 7aga 7ay 7d 7elwa 7gah 7na a7na akhbar aktar akthar aktr al al- allah ally ana ant aw awe awey awi awl awy b b2a b2y ba2a ba2y bab bardo bardoh bardu bas be bein bel ben bet bl bs by byn da dah dal de dee deh di dih e e7na eh ehna eih el el- el-donia eli elli elly elmawdoo3 elnas elnharda ely en enno eno enta ezai ezay ezzay f fe fee feeh feh fekr fel fi fl fy fyh gama3a gamed gdan gdn gedan haga hat hay heia heya how howa hwa hy hya isa kam kaman kan kda ke keda keteer ketir kida kl kman kn knt kol koll kolo kont ktab kteer ktyr kwys l law le le2n leeh leh lesa lissa lo lw m3 m3a ma ma3 masr masry meen men mesh min misr mmkn mn mnen mo7afez mohem mohim momken msh msr nahar nas nhar no3 nta om or q rabbena rabena sa7 sabah sh she so tani tania tany tanya w w- w-el wa wala we weel wel wla y3ny ya ya3ni ya3ny ye yo yom youm zay zy""".split()
patterns=[re.compile(p) for p in [r'\bel\w',r'\bw\w',r'\bwe\w',r'\bal\w',r'\bel-',r'\bw-',r'\bbt',r'\bby',r'\bbey',r'\bbet',r'\bha',r'\b7a',r'\bmo',r'\bm[bcdfghjklmnpqrstvwxyz2-9]',r'\b[A-Za-z0-9] ',r' [a-z0-9]{2} ',r'ah\b',r'a\b',r'y\b',r'ee\b',r'i\b',r'eh\b',r'iy[ae]',r'ey[ae]',r'ya\b',r'ia\b',r'eya\b',r'i[ae]\b',r'([a-z])\1',r'[aeiou]{2}',r'[aeiou]',r'[aeiouy]',r'[a-z][3-9]',r'[a-z]2',r'2[a-z]',r'th',r'kh',r'sh',r'ch',r'gh',r'aa',r'ee',r'oo',r'aw',r'ei',r"3'",r"7'",r' - ',r'\b[0-9]{2,}\b']]
def attributes(x):
    ws=wordre.findall(x);n=max(1,len(ws))
    c=Counter(ws)
    base=[len(x),n,len(c)/n,len(x)/n, sum(len(w)<=2 for w in ws)/n,sum(len(w)>7 for w in ws)/n,max(c.values(),default=0)/n]
    return base+[x.count(ch)/n for ch in charlist]+[c[w]/n for w in nums]+[len(p.findall(x))/n for p in patterns]
def labels(y):
    tokens=arword.findall(y)
    counts=Counter(tokens)
    c=counts.copy()
    for w,n in counts.items():
        if w.startswith('و') and len(w)>2:c[w[1:]]+=n
    a=sum(y.count(x) for x in 'أإآ')
    n=len(tokens)
    return [int(a<.009*n),int(y.count('ة')<.009*n),int(y.count('ى')>y.count('ي')*.35),int(counts['و']>=max(3,n*.016)),int(y.count('ًا')>y.count('اً')),int('ً' not in y)]+[int(c[q]>c[p]) if (c[q]+c[p]) else -1 for _,p,q in styles[6:]]
def extract():
    start=time.time()
    data=pq.ParquetFile(CACHE/'_cache_train.parquet')
    n=0
    X=[];Y=[]
    for i,b in enumerate(data.iter_batches(1000)):
        d=b.to_pydict()
        for s,t in zip(d['Franco'],d['Egyptian']):
            if not accept(s,t):continue
            X.append(attributes(flat(s)));Y.append(labels(flat(t)))
            n+=1
        if i%80==79:print(i,n,round(time.time()-start),flush=True)
        if len(X)>5000:
            p=ROOT/('style_%03d.npz'%i)
            np.savez(p,x=np.array(X,np.float32),y=np.array(Y,np.int8))
            X=[];Y=[]
    if X:np.savez(ROOT/'style_last.npz',x=np.array(X,np.float32),y=np.array(Y,np.int8))
    print('total',n,round(time.time()-start),flush=True)
if __name__=='__main__':extract()
