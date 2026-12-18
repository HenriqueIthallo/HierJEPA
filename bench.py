from mobile import Reader,tok
import sys
def score(file):
    for n in (0,128,1024):
        hits=0
        for i in range(10):
            q=f'O código é {i}.'+' texto'*n+' Qual é o código?'
            ids=[257,261,*tok.encode(q),262]
            r=Reader(file)
            try:
                for t in ids[:-1]:r.step(t,False)
                logits=r.step(262,True,.95)
                if max(range(1024),key=logits.__getitem__)==48+i:
                    logits=r.step(48+i,True,.95)
                    hits+=int(max(range(1024),key=logits.__getitem__)==258)
            finally:r.close()
        print(file,len(ids),'tokens',hits,'/10',flush=True)
for f in sys.argv[1:]:score(f)
