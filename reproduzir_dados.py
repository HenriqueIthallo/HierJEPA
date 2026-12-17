"""Reconstrói os arquivos corpus/*.txt quando chamado com as fontes brutas."""
import re,hashlib,sys
from pathlib import Path
def save(name,ls):
    b=('\n'.join(ls)+'\n').encode()
    Path('corpus/'+name+'.txt').write_bytes(b)
    print(name,len(ls),len(b),hashlib.sha256(b).hexdigest())
def digest(p):
    print('source',p.name,hashlib.sha256(p.read_bytes()).hexdigest())
def main(root):
    seen=set()
    for key in ('train','dev','test'):
        src=root/'ud'/('pt_gsd-ud-'+key+'.conllu')
        digest(src)
        rows=[]
        for li in src.open(encoding='utf-8'):
            if li.startswith('# text = '):
                t=li[9:].strip(); norm=' '.join(t.split()).lower()
                if len(t)>=16 and norm not in seen:seen.add(norm);rows.append(t)
        save('gsd_'+key,rows)
    path=root/'original.txt'
    digest(path)
    s=path.read_text('utf-8').split('\nFIM\n')[0]
    chapters=re.split(r'^[IVXLCDM]+\.?\s*$',s,flags=re.M)[1:]
    assert len(chapters)==148,len(chapters)
    chapters=[' '.join(ch.split()).replace('_','') for ch in chapters]
    for key,docs in [('train',chapters[:132]),('dev',chapters[132:140]),('test',chapters[140:])]:
        save('dom_'+key,docs)
if __name__=='__main__':main(Path(sys.argv[1]))
