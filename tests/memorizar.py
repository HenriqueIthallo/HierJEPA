import sys
sys.path.insert(0,'v4')
from model import *
torch.set_num_threads(3)
torch.manual_seed(13);m=Model(32)
x=torch.tensor([[257,261]+tok.encode("Diga cinco palavras em português.")+[262]+tok.encode('lua, rio, casa, vento, sol.')+[258]])
opt=torch.optim.AdamW(m.parameters(),.01)
for i in range(101):
 opt.zero_grad();loss,ce,pred=m(x[:,:-1],x[:,1:])
 if not i:original=ce.item()
 loss.backward();opt.step()
print('Memorização de uma sequência. CE antes e depois:',original,ce.item());assert ce.item()<original*.3
