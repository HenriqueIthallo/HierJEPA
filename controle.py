from roll import *
def main(seed):
    prepare_chat()
    tok=Tokenizer(Net.load(BASE/'dialogos.jepa').tok.merges[:248])
    tr,dev=[corpus(tok,p) for p in fileset('chat')[:2]]
    rng=random.Random(seed)
    m=Net(dict(d=35,m=35,z=18,L=2,K=2,T=48,hop=4,span=16,lr=.002,batch=4,seed=seed,dataset='chat',mode='instruction',rolls=4),tok)
    ids=[[rng.randrange(len(tr)) for _ in range(4)] for i in range(1200)]
    start=time.process_time()
    for b in ids:train(m,windows([tr[j] for j in b]),4)
    cpu=time.process_time()-start
    result=score(m,dev[:128],2)
    result.update(name='Base larga',seed=seed,params=m.n,tokens=m.tokens,steps=m.step,cpu=cpu)
    print(json.dumps(result),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
