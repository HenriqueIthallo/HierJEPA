"""Produz recorte com duas rodadas completas. Uso: python recorte.py diretorio_com_main0_a_main3."""
import ast,hashlib,gzip,sys,re,json,os,unicodedata,warnings
from pathlib import Path
warnings.filterwarnings('ignore',category=SyntaxWarning)
BAD=re.compile(r'http:|https:|@|[\w.-]+\.com\b|(\d\D?){10}|[\u4e00-\u9fff]|[<>]|\b(?:como (?:um |uma )?(?:modelo de linguagem|assistente virtual|ia)|nao (?:sou capaz|tenho (?:a capacidade|acesso)|posso|consigo)|[ae]ssistente:|chatgpt|linguagem de ia|inteligencia artificial,|desculp[ea]|porn\w*|sexo|sexu\w*|nudez|suic\w*|autoles\w*|armas?|munica\w*|bombas?|explosiv\w*|apostas?|cassino\w*|tabaco|cigar\w*|alcool\w*|bebidas?|vinhos?|cervejas?|drogas?|cocaina|cannabis|maconha|vape\w*|hacker\w*|doses?|medicamento\w*|remedio\w*|diagnostic\w*|human:|assistant:|sinto muito|lament[o]|infelizmente)\b')
def ascii_(s):
    return unicodedata.normalize('NFKD',s.casefold()).encode('ascii','ignore').decode()
def key(s):
    return hashlib.sha256(re.sub('[^a-z0-9]','',ascii_(s)).encode()).hexdigest()
def main(root):
    seen=set();seenid=set();rows=[];repeated=set()
    for i in range(4):
        path=root/('main'+str(i));print(path,hashlib.sha256(path.read_bytes()).hexdigest())
        for raw in path.open('rb'):
            if not raw.endswith(b'\n') or len(raw)>64000:continue
            try:
                obj=json.loads(raw);conv=ast.literal_eval(obj['conversa'])
                idx=int(obj['conversation_id'])
                if len(conv)<2:continue
                first=[msg[k].strip() for msg in conv[:2] for k in ('humano','assistente')]
                if not all(isinstance(s,str) for s in first):continue
            except (ValueError,KeyError,IndexError,TypeError,SyntaxError):continue
            if idx in seenid:continue
            if not all(10<=len(s)<550 for s in first[::2]) or not all(20<=len(s)<3000 for s in first[1::2]):continue
            if first[1]==first[3] or first[0]==first[2]:continue
            joined=' '.join(first)
            if '\\' in joined or '\ufffd' in joined or '\x00' in joined or BAD.search(ascii_(joined)):continue
            if len(re.findall(r'\b(de|em|como|uma?|você|não|para|com|dos?|da|e|que|o|a|é|ao|as|os)\b',joined.lower()))<8:continue
            h=key(first[0]);resp=key(first[1])
            if h in seen or resp in repeated:continue
            seen.add(h);seenid.add(idx);repeated.add(resp)
            rows.append((len(joined),h,idx,first))
    print('Aptas:',len(rows));assert len(rows)>=12000
    chosen=sorted(sorted(rows)[:12000],key=lambda r:r[1])
    dest=Path('corpus/Conversas-PTBR-12k.jsonl.gz')
    with gzip.GzipFile(str(dest),'wb',compresslevel=6,mtime=0) as f:
        for i,(_,h,idx,msgs) in enumerate(chosen):
            split='train' if i<10800 else 'dev' if i<11400 else 'test'
            row=dict(id='ultrachatbr-'+str(idx),split=split,messages=[dict(role='user' if j%2==0 else 'assistant',content=v) for j,v in enumerate(msgs)])
            f.write((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode())
    print(dest, dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest(),max(x[0] for x in chosen))
if __name__=='__main__':main(Path(sys.argv[1]))

