"""Converte dois arquivos JSONL locais para o cache de tokens V4/V5."""
from hj5 import tok
import json, hashlib,sys
import numpy as np
from pathlib import Path

def digest(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(src,out):
    out.mkdir(parents=True,exist_ok=False)
    index={'bpe':digest(Path(__file__).with_name('bpe.json'))}
    seen=set()
    for split in ['dev','train']:
        path=out/(split+'.bin')
        with path.open('wb') as f,(src/(split+'.jsonl')).open(encoding='utf8') as data:
            for line in data:
                if not line.strip():continue
                row=json.loads(line)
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
                    if not key.strip():continue
                    ids.extend(tok.encode(key.strip())+[258]);labels=ids.copy();labels[0]=-1
                fingerprint=hashlib.sha256(' '.join(key.casefold().split()).encode()).digest()
                if fingerprint in seen:continue
                seen.add(fingerprint)
                f.write(np.array([ids,labels],dtype='<i2').T.tobytes())
        index[split]=path.stat().st_size//4
        index[split+'_sha']=digest(path)
    (out/'index.json').write_text(json.dumps(index))
    print(index)
if __name__=='__main__':prepare(Path(sys.argv[1]),Path(sys.argv[2]))
