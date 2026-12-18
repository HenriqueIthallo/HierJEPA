import json,gzip,hashlib,random,re,unicodedata,ast,os
from pathlib import Path
from model import BASE,tok
from events import emit
import numpy as np
def digest(s):return hashlib.sha256(' '.join(unicodedata.normalize('NFC',s).casefold().split()).encode()).hexdigest()
def dialogs(texts):
    tokens=[257];labels=[-1]
    for j,s in enumerate(texts):
        a=[261+j%2]+tok.encode(s)+([258] if j%2 else [])
        tokens+=a;labels+=([-1]+a[1:] if j%2 else [-1]*len(a))
    return tokens,labels
def prepare(folder,large=False,limit=100000,preview=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    index=folder/'index.json'
    if index.exists():
        emit('dados','Reutilizando o cache de dados')
        return json.loads(index.read_text())
    emit('dados','Carregando as 12 mil conversas incluídas')
    files={k:(folder/(k+'.bin')).open('wb') for k in ('train','dev')}
    seen=set();counts={'train':0,'dev':0,'extra':0,'docs':0,'math':0,'code':0}
    def add(k,x,y):
        a=np.array([x,y],dtype='<i2').T;files[k].write(a.tobytes())
        counts[k]+=len(x)
    def record(k,turns):
        if len(turns)<2 or len(turns)%2 or not all(isinstance(s,str) and s.strip() for s in turns):return False
        keys={digest(s) for s in turns[::2]}
        if keys&seen:return False
        seen.update(keys)
        if k!='test':add(k,*dialogs(turns))
        return True
    source=BASE.parent/'corpus'/'Conversas-PTBR-12k.jsonl.gz'
    # Reserve dev/test before any extra records.
    for part in ('test','dev','train'):
        emit('dados','Separando '+{'train':'treino','dev':'validação','test':'teste'}[part])
        with gzip.open(source,'rt',encoding='utf8') as f:
            accepted=0
            for line in f:
                row=json.loads(line)
                if row['split']==part and record(part,[m['content'] for m in row['messages']]):
                    accepted+=1
                    if part=='train' and accepted%500==0:emit('dados',f'Preparando conversas • {accepted} aceitas para treino')
    emit('dados','Preparando exercícios de matemática e Python')
    for i in range(1500):
        a,b=divmod(i,50)
        counts['math']+=record('train',[f'Quanto é {a} vezes {b}?',f'{a} × {b} = {a*b}.'])
        counts['code']+=record('train',[f'Qual é a saída de print({a} + {b}) em Python?',str(a+b)])
    if large:
        emit('dados','Buscando conversas no UltrachatBR')
        from datasets import load_dataset
        for row in load_dataset('recogna-nlp/UltrachatBR',split='train',streaming=True):
            raw=row['conversa']
            try:
                if isinstance(raw,str):
                    if len(raw)>64000:continue
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore',SyntaxWarning)
                        raw=ast.literal_eval(raw)
                turns=[turn[k] for turn in raw for k in ['humano','assistente']]
                counts['extra']+=record('train',turns)
            except (TypeError,ValueError,KeyError,SyntaxError,RecursionError):continue
            if counts['extra'] and not counts['extra']%500 and counts['extra']!=counts.get('reported'):
                counts['reported']=counts['extra']
                emit('dados',f"UltrachatBR • {counts['extra']} conversas adicionais")
            if counts['extra']>=(100 if preview else limit):break
        for repo,subset,total in [('HuggingFaceFW/fineweb-2','por_Latn',20000),('HuggingFaceFW/fineweb-edu','sample-10BT',3000)]:
            n=0
            emit("dados",f"Carregando {repo} • {subset}")
            for row in load_dataset(repo,subset,split='train',streaming=True):
                s=row['text'][:32000];key=digest(s)
                if len(s)<500 or key in seen or re.search(r'\S+@\S+\.\S+',s):continue
                seen.add(key);x=[257]+tok.encode(s)+[258];add('train',x,[-1]+x[1:])
                counts['docs']+=1;n+=1
                if n%250==0:emit("dados",f"{subset} • {n} documentos aceitos")
                if n>=(10 if preview else total):break
        emit('dados','Buscando exercícios do GSM8K')
        for row in load_dataset('openai/gsm8k','main',split='train',streaming=True):
            counts['math']+=record('train',[row['question'],row['answer']])
            if preview and counts['math']>=1510:break
    counts.pop('reported',None)
    for f in files.values():f.close()
    for k in files:counts[k+'_sha']=hashlib.file_digest(open(folder/(k+'.bin'),'rb'),'sha256').hexdigest()
    counts['bpe']=hashlib.sha256((BASE/'bpe.json').read_bytes()).hexdigest()
    tmp=index.with_suffix('.tmp');tmp.write_text(json.dumps(counts));os.replace(tmp,index)
    return counts
if __name__=='__main__':
    import sys
    print(prepare(sys.argv[1],'--large' in sys.argv))
