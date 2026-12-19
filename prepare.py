"""Prepara JSONL ou o pacote PT550. Um registro por sequência independente."""
from tokens import Tokenizer
import json, hashlib,sys,zipfile
from pathlib import Path
import numpy as np
from functools import lru_cache

vocab=Path(__file__).with_name('bpe.json')
tok=Tokenizer(json.loads(vocab.read_bytes()))
tok.piece=lru_cache(150000)(tok._piece)
def digest(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

kinds=('texto','conversa','matematica')
def encode(row):
    ids=[257];labels=[-1]
    if 'messages' in row:
        messages=row['messages']
        if not messages or len(messages)%2:raise ValueError('Esperado par user/assistant')
        for i,m in enumerate(messages):
            if m['role']!=('user','assistant')[i%2]:raise ValueError('Ordem de diálogo inválida')
            tokens=tok.encode(m['content'].strip())
            if not tokens:raise ValueError('Turno vazio')
            ids.extend([261+i%2]+tokens)
            labels.extend([-1]+(tokens if i%2 else [-1]*len(tokens)))
            if i%2:ids.append(258);labels.append(258)
        key=messages[0]['content']
    else:
        key=row['text']
        if not key.strip():raise ValueError('Texto vazio')
        ids.extend(tok.encode(key.strip())+[258]);labels=ids.copy();labels[0]=-1
    return ids,labels,key

def records(src,split):
    if src.is_file():
        with zipfile.ZipFile(src) as z:
            manifest=json.loads(z.read('manifest.json'))
            for kind in kinds:
                entry=kind+'-'+split+'.jsonl'
                h=hashlib.sha256();count=0
                with z.open(entry) as f:
                    for line in f:
                        h.update(line);count+=1
                        row=json.loads(line)
                        if (kind=='texto')!=('text' in row):raise ValueError('Tipo inconsistente')
                        if kind=='conversa' and len(row['messages'])<4:raise ValueError('Diálogo curto')
                        yield kind,row
                if count!=manifest['files'][entry]['rows'] or h.hexdigest()!=manifest['files'][entry]['sha256']:
                    raise ValueError('Pacote inconsistente em '+entry)
    else:
        with (src/(split+'.jsonl')).open(encoding='utf8') as data:
            for line in data:
                if not line.strip():continue
                row=json.loads(line)
                yield ('texto' if 'text' in row else 'matematica' if row.get('category')=='matematica' else 'conversa'),row

def stage(phase,**info):
    print('HJ_STAGE '+json.dumps(dict(phase=phase,**info),ensure_ascii=False),flush=True)

def prepare(src,out):
    goal=None
    if src.is_file():
        with zipfile.ZipFile(src) as z:
            files=json.loads(z.read('manifest.json'))['files']
            goal=sum(files[k+'-'+part+'.jsonl']['rows'] for k in kinds for part in ('dev','train'))
    stage('Preparando exemplos',done=0,total=goal)
    out.mkdir(parents=True,exist_ok=False)
    index={'bpe':digest(vocab),'format':'isolated-v1'}
    seen=set()
    for split in ['dev','train']:
        path=out/(split+'.bin')
        offsets=[];counts={k:0 for k in kinds};total=0
        with path.open('wb') as f:
            for kind,row in records(src,split):
                ids,labels,key=encode(row)
                fingerprint=hashlib.sha256(' '.join(key.casefold().split()).encode()).digest()
                if fingerprint in seen:
                    if src.is_file():raise ValueError('Duplicata no pacote')
                    continue
                seen.add(fingerprint);counts[kind]+=1
                offsets.append((total,len(ids),kinds.index(kind)))
                f.write(np.array([ids,labels],dtype='<i2').T.tobytes())
                total+=len(ids)
                if counts[kind]==1 or len(seen)%5000==0:
                    stage('Tokenizando '+('validação' if split=='dev' else 'treino'),done=len(seen),total=goal,kind=kind,split_tokens=total)
        stage('Gravando '+('validação' if split=='dev' else 'treino'),done=len(seen),total=goal,split_tokens=total)
        if not offsets:raise ValueError('Partição vazia')
        idx=out/(split+'.npy');np.save(idx,np.asarray(offsets,dtype='<i8'))
        index[split+'_idx']=digest(idx)
        index[split+'_counts']=counts
        index[split]=total
        index[split+'_sha']=digest(path)
    tmp=out/'index.tmp';tmp.write_text(json.dumps(index));tmp.replace(out/'index.json')
    print(index)
if __name__=='__main__':prepare(Path(sys.argv[1]),Path(sys.argv[2]))
