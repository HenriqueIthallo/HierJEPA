import functools,re
def require(ok,msg):
    if not ok:raise ValueError(msg)
class Tokenizer:
    def __init__(self,merges=()):
        require(type(merges) in (list,tuple) and len(merges)<=1784,'Vocabulário inválido')
        self.words=[bytes([i]) for i in range(256)]+[b'']*8
        self.rules={};self.merges=list(merges)
        for i,(a,b) in enumerate(merges,264):
            for v in a,b:
                require(type(v)==int and (0<=v<256 or 264<=v<i),'Fusão inválida')
            word=self.words[a]+self.words[b]
            require(len(word)<=64 and (a,b) not in self.rules,'Fusão longa ou repetida')
            self.words.append(word);self.rules[a,b]=i
        self.size=len(self.words)
        self.piece=functools.lru_cache(12000)(self._piece)
    def _piece(self,b):
        x=list(b)
        while len(x)>1:
            best,index=min(((self.rules.get((a,c),65536),j) for j,(a,c) in enumerate(zip(x,x[1:]))),default=(65536,0))
            if best==65536:break
            x[index:index+2]=[best]
        return x
    def encode(self,s):
        if self.size==264:return list(s.encode())
        return [x for w in re.findall(r' ?\w{1,24}|[^\w]',s) for x in self.piece(w.encode())]
    def decode(self,ids):return b''.join(self.words[i] for i in ids).decode('utf-8','replace')
