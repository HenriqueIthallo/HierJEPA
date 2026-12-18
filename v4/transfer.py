"""Portable checkpoint handoff. This module also runs as plain source inside a Colab cell."""
import hashlib,json,os,shutil,fcntl
from pathlib import Path

def digest(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def mirror(src,dest,meta):
    dest.mkdir(parents=True,exist_ok=True)
    for k in ('train','dev'):
        source=src/(k+'.bin')
        final=dest/source.name
        expected=meta[k+'_sha']
        if final.exists() and digest(final)==expected:continue
        tmp=final.with_suffix('.partial')
        shutil.copyfile(source,tmp)
        if digest(tmp)!=expected:raise ValueError('Cache incompatível ou incompleto • '+k)
        os.replace(tmp,final)
    tmp=dest/'index.partial'
    tmp.write_text(json.dumps(meta))
    os.replace(tmp,dest/'index.json')

def stage(root,target,step):
    root,target=Path(root),Path(target)
    with (root/'training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        file=target/f's{step:010d}.pt'
        if not file.exists() or digest(file)!=file.with_suffix('.ok').read_text().strip():
            raise ValueError('Checkpoint do Drive não confirmado.')
        status=json.loads((target/'status.json').read_text())
        if status['step']!=step:raise ValueError('O passo do Drive mudou. Confira a sessão.')
        meta=json.loads((root/'dataset/index.json').read_text())
        for key in ('train_sha','dev_sha','bpe'):
            if meta[key]!=status['counts'][key]:raise ValueError('Cache diferente do treino salvo.')
        print('Checkpoint conferido. Copiando e verificando os dados no Drive…',flush=True)
        mirror(root/'dataset',target/'cache-v5',meta)
        print('CACHE5 '+str(step),flush=True)
