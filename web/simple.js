'use strict'
const $=s=>document.getElementById(s),hide=(s,b)=>$(s).hidden=!!b,put=(s,v)=>$(s).textContent=v
let cloud=false,remote={},local={},hist=[],cache='',timer
async function api(path,body){
 const res=await fetch('/api/'+path,body?{method:'POST',headers:{'X-Lab':document.querySelector('meta[name=auth]').content},body:body instanceof File?body:JSON.stringify(body)}:{})
 const obj=await res.json();if(!res.ok||obj.error&&path!=='cloud')throw Error(obj.error||'Erro na operação')
 return obj
}
function fail(e){put('error',e.message);hide('error',false);clearTimeout(timer);timer=setTimeout(()=>hide('error',true),10000)}
function click(id,fn){$(id).onclick=async()=>{hide('error',true);$(id).disabled=true;try{await fn();await refresh()}catch(e){fail(e)}finally{$(id).disabled=false}}}
function tab(id){for(const b of document.querySelectorAll('nav button')){b.classList.toggle('active',b.dataset.view===id);hide(b.dataset.view,b.dataset.view!==id)}window.scrollTo(0,0)}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>tab(b.dataset.view))
function mode(c){
 cloud=c; $('here').classList.toggle('active',!c);$('there').classList.toggle('active',c)
 for(const k of ['link','sizing','driveLine'])hide(k,!c)
 $('data').options[1].hidden=!c; for(let i=3;i<5;i++)$('goal').options[i].hidden=!c
 if(!c){$('data').value='small';if(+$('goal').value>300)$('goal').value=3}
 explain();show()
}
function explain(){
 put('explain',cloud?($('data').value==='large'?'Busca até 100 mil conversas extras e textos públicos. A preparação pode demorar. ':'Inclui exercícios de matemática e Python. ')+($('goal').value==='3'?'O teste verifica o funcionamento.':'O tempo depende da GPU.'):'Treino local da V3 em CPU. Para testar a V4 agora, abra Conversar.')
}
$('here').onclick=()=>mode(false);$('there').onclick=()=>mode(true);$('data').onchange=$('goal').onchange=explain
function show(){
 const info=local.info||{},r=cloud?remote.result||{}:local,working=cloud?remote.working:['preparing','training','pausing'].includes(info.phase)
 put('hint',cloud?(remote.cli?'V4 · contexto de 8.192 tokens. Autorizações podem aparecer no terminal. Pausar não libera a GPU.':'No Termux, encerre o servidor e execute hierjepa4 colab. Ou use o notebook do projeto.'):'Sem conta e sem envio de dados. O modo local treina a versão compacta anterior.')
 const phase=cloud?remote.phase:({idle:'Pronto',finished:'Concluído',training:'Treinando',paused:'Pausado',preparing:'Preparando',pausing:'Salvando',error:'Falha'}[info.phase]||info.phase)
 put('phase',phase||'Pronto');if(cloud&&remote.error)put('phase','Atenção')
 const last=cloud?r:(r.history||[]).at(-1)||{}
 const bar=document.querySelector('progress');bar.max=r.goal||1;bar.value=r.step||0
 put('detail',[(cloud?remote.error:info.msg)||'',cloud&&remote.session?'Máquina reservada · '+remote.session:'',r.step?'Passo '+r.step+' de '+r.goal:'',last.ce!=null?'Erro de treino '+last.ce.toFixed(3):'',last.val!=null?'Erro de validação '+last.val.toFixed(3):'',r.rate?'Ritmo '+r.rate+' tokens/s':'',cloud&&working?'Dados atualizados ao final de cada bloco.':''].filter(Boolean).join('\n'))
 hide('pause',!working);hide('resume',working||(cloud?(!remote.run||r.step>=remote.goal||(!remote.session&&!remote.drive)):info.phase!=='paused'))
 hide('pull',!cloud||!remote.sha||!remote.session||working);for(const k of ['stop','forget'])hide(k,!cloud||!remote.session||working)
 hide('config',working||cloud&&remote.session)
 if(remote.models&&JSON.stringify(remote.models)!==cache){
  cache=JSON.stringify(remote.models);const current=$('selected').value;$('selected').replaceChildren();$('list').replaceChildren()
  for(const key of remote.models){
   $('selected').add(new Option(key,key));let a=document.createElement('article'),b=document.createElement('button'),h=document.createElement('h2'),link=document.createElement('a')
   h.textContent=key;link.href='/api/hj4?name='+encodeURIComponent(key);link.textContent='Baixar .hj4';b.textContent='Conversar';b.onclick=()=>{$('selected').value=key;clearChat();tab('chat')};a.append(h,link,b);$('list').append(a)
  }
  if(remote.models.includes(current))$('selected').value=current
 }
}
async function refresh(){[local,remote]=await Promise.all([api('state'),api('cloud')]);show()}
click('start',async()=>{
 if(cloud){
  if(!remote.cli)throw Error('Abra hierjepa4 colab no Termux.')
  if(!confirm('Solicitar uma GPU T4 para '+$('goal').value+' passos? O uso pode consumir recursos. Se houver erro, confira a sessão e encerre a GPU.'))return
  if(+$('goal').value>300&&!confirm('Treino longo. Pode exigir várias sessões e muitas horas. Continuar?'))return
  await api('cloud',{op:'new',steps:+$('goal').value,large:$('data').value==='large',profile:$('profile').value,drive:$('drive').checked})
 }else await api('new',{dataset:'chat',mode:'instruction',d:32,m:32,z:16,L:2,K:2,T:48,batch:2,seed:23,rolls:4,gr:1,ng:256,hop:4,span:16,vocab:512,steps:+$('goal').value,lr:.002})
 $('progress').scrollIntoView()
})
for(const op of ['pause','resume','stop','pull','forget','link'])click(op,async()=>{
 if(cloud&&op==='stop'&&!confirm('Encerrar a máquina? Sem cópia no Drive, o progresso remoto será perdido.'))return
 if(cloud&&op==='resume'&&!confirm('Retomar o treino usando a GPU?'))return
 await api(cloud?'cloud':op,{op:op==='link'?'connect':op})
})
function clearChat(){hist=[];$('messages').replaceChildren();put('used','')}
$('selected').onchange=$('clear').onclick=clearChat
click('ask',async()=>{
 const text=$('prompt').value.trim();if(!text)return
 put('used','Gerando no aparelho…')
 try{
 const result=await api('v4chat',{model:$('selected').value,text,history:hist})
 hist.push([text,result.answer]);$('prompt').value=''
 for(const msg of [text,result.answer||'O modelo encerrou sem texto.']){const div=document.createElement('div');div.textContent=msg;$('messages').append(div)}
 put('used',result.used+' / 8.192 tokens');$('prompt').scrollIntoView({block:'center'})
 }catch(e){put('used','');throw e}
})
$('upload').onchange=async()=>{try{if($('upload').files[0]){let r=await api('hj4',$('upload').files[0]);await refresh();$('selected').value=r.name;clearChat()}}catch(e){fail(e)}}
tab('train');refresh().then(()=>mode(remote.cli||!!remote.session)).catch(fail)
setInterval(()=>refresh().catch(fail),2500)
