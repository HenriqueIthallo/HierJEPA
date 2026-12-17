"""Importação incremental, deduplicação indexada em disco e fontes opcionais."""
import sqlite3,sys,tempfile,urllib.request,unicodedata
from jl import *
def records(src):
    if src in ('gsm8k','mbpp'):
        url={'gsm8k':'openai/grade-school-math/master/grade_school_math/data/train.jsonl','mbpp':'google-research/google-research/master/mbpp/mbpp.jsonl'}[src]
        with urllib.request.urlopen('https://raw.githubusercontent.com/'+url,timeout=60) as r:
            for line in r:
                if not line.strip():continue
                x=json.loads(line)
                if src=='gsm8k':yield dict(input=x['question'],output=x['answer'])
                elif 601<=x['task_id']<=974:yield dict(input=x['text'],output=x['code'])
    elif src.endswith('.parquet'):
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(src).iter_batches(batch_size=256):yield from batch.to_pylist()
    else:
        with open(src,encoding='utf-8-sig') as f:
            if src.endswith('.json'):yield from json.load(f)
            else:
                for l in f:
                    if l.strip():yield json.loads(l) if src.endswith('.jsonl') else l
def ingest(src):
    with tempfile.TemporaryDirectory(dir=DATA) as temp:
        db=sqlite3.connect(temp+'/index')
        db.execute('CREATE TABLE docs(k BLOB PRIMARY KEY, data BLOB) WITHOUT ROWID')
        kind=None
        for x in records(src):
            if isinstance(x,dict) and 'text' in x and 'input' not in x:x=x['text']
            if isinstance(x,str):a=' '.join(x.split());b=None;value=a.encode();fmt='text'
            else:
                fmt='pairs' if 'a' in x else 'instruction'
                a,b=(x['a'],x['b']) if fmt=='pairs' else (x['input'],x['output'])
                value=dump([a,b])
                if fmt=='pairs':a='\n'.join(sorted([a,b]))
            if not 2<=len(a)<=65536 or b is not None and not 1<=len(b)<=65536:continue
            require(kind in (None,fmt),'Arquivo com esquemas diferentes')
            kind=fmt
            k=hashlib.sha256(' '.join(unicodedata.normalize('NFKC',a).casefold().split()).encode()).digest()
            db.execute('INSERT OR IGNORE INTO docs VALUES (?,?)',(k,value))
        db.commit();count=db.execute('select count(*) from docs').fetchone()[0]
        require(count>=10,'Mínimo de 10 grupos')
        files=[Path(temp)/str(i) for i in range(3)];out=[p.open('wb') for p in files]
        digest=hashlib.sha256(kind.encode());sizes=[0]*3
        for i,(key,x) in enumerate(db.execute('select k,data from docs order by k')):
            idx=1 if i<count//10 else 2 if i<2*(count//10) else 0
            out[idx].write(x+b'\n');sizes[idx]+=1;digest.update(x+b'\n')
        for f in out:f.close()
        db.close()
        key='u'+digest.hexdigest()[:16]
        for f,p in zip(files,fileset(key)):os.replace(f,p)
        meta=dict(name=Path(src).name[:60],key=key,kind=kind,rows=sizes,source='Importação incremental · partições próprias')
        atomic(DATA/(key+'.dataset'),dump(meta));return meta
if __name__=='__main__':print(ingest(sys.argv[1]))
