'use strict'
const $=s=>document.getElementById(s),hide=(s,b)=>$(s).hidden=!!b,put=(s,v)=>$(s).textContent=v
let cloud=false,remote={},local={},hist=[],cache='',timer
async function api(path,body){
 const res=await fetch('/api/'+path,body?{method:'POST',headers:{'X-Lab':document.querySelector('meta[name=auth]').content},body:body instanceof File?body:JSON.stringify(body)}:{signal:AbortSignal.timeout(10000)})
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
const num=Number.isFinite
const fmt=(v,k=0)=>num(v)?v.toLocaleString('pt-BR',{minimumFractionDigits:k,maximumFractionDigits:k}):'—'
const duration=v=>v<60?Math.ceil(v)+' s':v<3600?Math.ceil(v/60)+' min':Math.floor(v/3600)+' h '+Math.floor(v%3600/60)+' min'
function node(tag,text){const el=document.createElement(tag);el.textContent=text;return el}
let savedText='',logKey='',chartKey='',pending=null
function journal(items){
 const f=$('filter').value,box=$('logs')
 const list=items.filter(x=>!f||(f==='train'?['treino','validacao','salvo'].includes(x.kind):x.kind===f))
 const key=JSON.stringify([cloud,f,list])
 if(logKey===key)return
 logKey=key
 const old=box.scrollTop,rows=[]
 savedText=list.map(x=>{
  const date=x.at?new Date(x.at*1000).toLocaleTimeString('pt-BR'):''
  const el=node('div','');el.className=x.kind
  if(date)el.append(node('time',date))
  el.append(x.text);rows.push(el)
  return [date,x.text].filter(Boolean).join(' ')
 }).join('\n')
 box.replaceChildren(...(rows.length?rows:[node('div',f?'Sem eventos neste filtro.':'Aguardando os primeiros registros…')]))
 $('copy').disabled=$('exportlog').disabled=!rows.length
 box.scrollTop=$('follow').checked?box.scrollHeight:old
}
$('follow').onchange=()=>{if($('follow').checked)$('logs').scrollTop=$('logs').scrollHeight}
$('logs').onscroll=()=>{const b=$('logs');if(b.scrollHeight-b.scrollTop-b.clientHeight>15)$('follow').checked=false}
$('filter').onchange=$('metric').onchange=()=>show()
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText(savedText);put('copy','Copiado');setTimeout(()=>put('copy','Copiar'),1600)}catch(e){fail(Error('Sem permissão para copiar. Use Salvar histórico.'))}}
$('exportlog').onclick=()=>{
 const a=document.createElement('a');a.download='HierJEPA-'+(cloud?'colab':'local')+'-'+Date.now()+'.txt'
 a.href=URL.createObjectURL(new Blob([savedText+'\n'],{type:'text/plain;charset=utf-8'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000)
}
click('openColab',async()=>{
 const w=window.open('about:blank','_blank')
 try{
  if(w)w.opener=null
  const u=new URL((await api('cloud-url',{})).url)
  if(u.origin!=='https://colab.research.google.com'||u.pathname!=='/notebooks/empty.ipynb')throw Error('Endereço do Colab inválido.')
  if(w&&!w.closed)w.location.replace(u.href)
  else location.assign(u.href)
 }catch(e){if(w)w.close();throw e}
})
function plot(points){
 const key=$('metric').value
 const data=points.filter(p=>num(p.step)&&num(p[key]))
 const val=key==='ce'?points.filter(p=>num(p.step)&&num(p.val)):[]
 const id=JSON.stringify([key,data,val]);if(id===chartKey)return
 chartKey=id;put('legend','')
 if(!data.length&&!val.length){put('chart','Ainda não há medições para esta métrica.');return}
 const xs=data.concat(val).map(p=>p.step),ys=data.map(p=>p[key]).concat(val.map(p=>p.val))
 const lo=Math.min(...ys),hi=Math.max(...ys),left=Math.min(...xs),right=Math.max(...xs)
 const x=s=>left===right?181:58+251*(s-left)/(right-left),y=v=>hi===lo?72:128-110*(v-lo)/(hi-lo)
 const line=data.map(p=>x(p.step)+','+y(p[key])).join(' ')
 let svg='<svg viewBox="0 0 320 162" role="img" aria-label="Histórico da métrica por passo" fill="#a9bece" font-size="11">'
 for(const v of hi===lo?[lo]:[hi,(hi+lo)/2,lo]){
  svg+='<path stroke="#304451" stroke-dasharray="4 4" d="M58 '+y(v)+'H309"/><text x="0" y="'+(y(v)+4)+'">'+(Math.abs(v)>999||Math.abs(v)<.001&&v!==0?v.toExponential(1):fmt(v,3))+'</text>'
 }
 for(const step of new Set([left,right]))svg+='<text text-anchor="'+(right===left?'middle':step===left?'start':'end')+'" x="'+x(step)+'" y="152">'+fmt(step)+'</text>'
 svg+='<polyline points="'+line+'" stroke="#82eac9" stroke-width="2" fill="none"/>'
 for(const p of data)svg+='<circle fill="#82eac9" r="2" cx="'+x(p.step)+'" cy="'+y(p[key])+'"/>'
 for(const p of val)svg+='<circle fill="#c4b3ff" r="3.6" cx="'+x(p.step)+'" cy="'+y(p.val)+'"/>'
 $('chart').innerHTML=svg+'</svg>'
 put('legend','Verde · treino'+(key==='ce'?'   /   Lilás · validação':'')+'   ·   '+new Set(xs).size+' passos registrados')
}
let initializedTuning=false
function options(){return {gpu:$('gpu').value,fused:$('fused').checked,interval:+$('interval').value,precision:$('precision').value,compare:$('compare').checked}}
function show(){
 const info=local.info||{},r=cloud?remote.result||{}:local,working=cloud?remote.working:['preparing','training','pausing'].includes(info.phase)
 const mon=cloud?remote.monitor||{}:{},m=mon.meta||{}
 const events=cloud?mon.events||[]:(local.logs||[]).map(text=>({text,kind:/Falha/i.test(text)?'erro':/Passo|salvo/i.test(text)?'treino':'painel'}))
 const points=cloud?(mon.points?.length?mon.points:r.step?[r]:[]):(local.history||[]).map(p=>({...p,jepa:p.pred,grad:p.norm,rate:p.tps}))
 const last=points.at(-1)||{},step=cloud?last.step??r.step:r.step,goal=cloud?remote.goal:r.goal
 const saved=cloud?Math.max(m.saved||0,r.step||0,remote.confirmed||0):info.saved,validation=points.findLast(p=>num(p.val))||{}
 const run=cloud?remote.run:info.phase!=='idle',busy=cloud&&working&&/^Executando/.test(remote.phase)
 const pausing=cloud?remote.pausing:info.phase==='pausing',err=cloud?remote.error:info.msg
 const age=m.signal?Math.max(0,Math.floor(Date.now()/1000-m.signal)):null,late=busy&&(age>40||(!num(age)&&m.requested&&Date.now()/1000-m.requested>40))
 const phase=cloud?(busy&&m.stage?m.stage:remote.phase):({idle:'Pronto',finished:'Concluído',training:'Treinando',paused:'Pausado',preparing:'Preparando',pausing:'Salvando',error:'Falha'}[info.phase]||info.phase)
 put('hint',cloud?(remote.cli?(remote.session?'Pausar mantém a máquina reservada. O treino pode continuar sem o celular enquanto a sessão durar.':'Contexto de até 8.192 tokens. Autorize no terminal quando solicitado.'):'No Termux, use hierjepa4 colab para conectar.'):'Treino local da V3. Os dados ficam no celular.')
 put('session',cloud?['COLAB',remote.profile,busy?'contínuo':null].filter(Boolean).join(' · '):'NESTE CELULAR')
 put('phase',err?'Atenção':pausing?'Pausa solicitada':phase||'Pronto')
 put('signal',busy?(num(age)?'Sinal há '+duration(age):'Aguardando sinal'):working?'Em andamento':'')
 $('signal').classList.toggle('late',!!late)
 const measured=num(step)&&goal>0&&run&&!(info.phase==='preparing'&&!cloud)
 const bar=document.querySelector('progress');hide('steps',!measured);bar.hidden=!measured
 if(measured){
  bar.max=goal;bar.value=step
  put('step','Passo '+fmt(step)+' de '+fmt(goal));put('pct',fmt(Math.floor(1000*step/goal)/10,1)+'%')
 }
 const details=[err,cloud&&remote.pending&&!working?'Confira a execução existente antes de retomar.':null,pausing&&cloud?'Aguarde o fim do passo e a confirmação do salvamento.':null,late?'Sem sinal recente. O treino pode continuar. Confira a sessão no Colab.':null,
  cloud&&remote.session?'Máquina · '+remote.session:null,cloud&&remote.session&&remote.run?'Pasta em /content · '+remote.run:null,
  run&&saved>0?'Último passo salvo · '+fmt(saved):null,cloud&&run&&!saved&&working?'Nenhum checkpoint confirmado ainda.':null]
 put('detail',details.filter(Boolean).join('\n'))
 hide('pause',!working||cloud&&(!['resume','new','watch'].includes(remote.operation)||/^Baixando/.test(remote.phase))||pausing)
 hide('resume',working||(cloud?(remote.pending||!remote.run||r.step>=remote.goal||(!remote.session&&!remote.drive)):info.phase!=='paused'))
 hide('watch',!cloud||working||!remote.session||!remote.pending||!remote.cli)
 if(cloud&&!initializedTuning&&remote.phase){
  initializedTuning=true
  $('gpu').value=remote.gpu||'T4'
  $('fused').checked=remote.tuning?.fused!==false
  if(remote.tuning){$('interval').value=remote.tuning.interval;$('precision').value=remote.tuning.precision;$('compare').checked=remote.tuning.compare}
 }
 const resumeOnly=cloud&&remote.session
 const anchor=resumeOnly?$('detail'):$('driveLine')
 if(anchor.nextElementSibling!==$('hardware'))anchor.after($('hardware'),$('tuning'))
 const ready=!!remote.portable&&remote.portable===r.step
 const locked=!!resumeOnly&&(!ready||remote.linked)
 hide('hardware',!cloud||working||remote.pending||resumeOnly&&$('resume').hidden)
 hide('stage',remote.linked||!locked||!remote.drive||!r.step)
 $('gpu').disabled=locked
 if(locked)$('gpu').value=remote.gpu||'T4'
 put('gpuHint',remote.linked?'Notebook vinculado à CLI. Não execute células durante o treino. Encerre a GPU pelo Colab ao terminar.':locked?(remote.drive?'Prepare uma cópia no Drive para trocar de GPU.':'Troca indisponível sem checkpoint no Drive.'):resumeOnly?'Cópia verificada. Escolha a GPU e toque em Continuar.':'Disponibilidade e tarifa variam por GPU.')
 hide('cost',!cloud)
 if(cloud&&$('tariff').dataset.device!==(remote.gpu||'T4')){
  $('tariff').dataset.device=remote.gpu||'T4'
  $('tariff').value=''
 }
 hide('tuning',!cloud||working||remote.pending||resumeOnly&&$('resume').hidden)
 hide('openColab',!cloud||!remote.session||!remote.cli)
 hide('reconnect',!cloud||!remote.session||!remote.cli||working)
 hide('pull',!cloud||remote.pending||!remote.sha||!remote.session||working);for(const k of ['stop','forget'])hide(k,!cloud||!remote.session||working)
 hide('bind',!cloud||working||remote.session||remote.pending||!remote.cli||!remote.drive||!remote.portable||$('resume').hidden)
 put('bind','Vincular '+$('gpu').value+' aberta à CLI')
 hide('detach',!cloud||working||remote.pending||!remote.linked||!remote.session)
 if(cloud&&remote.linked)hide('stop',true)
 hide('config',working||cloud&&remote.session)
 const active=!!(run||working||events.length)
 if(active&&$('train').lastElementChild!==$('config'))$('train').append($('config'))
 if(!active&&$('config').nextElementSibling!==$('progress'))$('progress').before($('config'))
 $('train').classList.toggle('active-run',active)
 hide('monitor',!active);hide('progress',!active&&!err&&!(cloud&&remote.session))
 put('logtitle',cloud?'Logs do Colab':'Registro local')
 journal(events)
 const metrics=!!(measured&&points.length)
 hide('measures',!metrics);hide('plot',!metrics)
 if(metrics){
  const valStep=m.valStep??validation.step
  put('checkpoint',num(saved)&&saved>0?'Salvo · '+fmt(saved):'')
  const rate=cloud&&last.overall>0?last.overall:last.rate
  const eta=working&&!pausing&&!late&&last.rate>0&&step<goal&&(!cloud||busy&&m.stage==='Treinando')?(goal-step)*(cloud?last.context*last.batch/rate:1/last.sps):null
  const tariff=Number($('tariff').value.replace(',','.'))
  put('estimate',!num(eta)?'Aguardando velocidade de treino.':tariff>0&&num(tariff)?'≈ '+fmt(tariff*eta/3600,2)+' unidades até o fim, se o ritmo e a tarifa se mantiverem.':'Informe a tarifa individual. O total de várias sessões pode distorcer a conta.')
  $('stats').replaceChildren(...[['Erro de treino',fmt(last.ce,3)],['Validação'+(num(valStep)?' · '+fmt(valStep):''),fmt(m.val??validation.val,3)],['Tokens/s',fmt(last.rate,1)],['Treino restante',num(eta)?'≈ '+duration(eta):'—']].map(([k,v])=>{const cell=node('div','');cell.append(node('small',k),node('b',v));return cell}))
  const rows=[['Dispositivo',cloud?m.device||r.device:'CPU'],['Parâmetros',m.params??r.params],['Contexto',last.context??(cloud?r.context:local.c?.T)],['Lote',last.batch??(cloud?undefined:local.c?.batch)],['Média da execução',num(last.overall)?fmt(last.overall,1)+' tok/s':null],['Tokens processados',last.tokens??r.tokens],['Perda total',fmt(last.loss,4)],['JEPA',fmt(last.jepa,4)],['Gradiente',fmt(last.grad,4)],['Taxa de aprendizado',num(last.lr)?last.lr.toExponential(2):'—'],['Precisão',m.precision],['AdamW',num(m.fused)?(m.fused?'Fundido':'Padrão'):null],['Microlote',m.micro],['Compilação',num(m.compiled)?(m.compiled?'Ativa':'Desligada'):null],['GPU em uso',cloud?(num(m.util)?fmt(m.util)+'%':'Sem leitura'):null],['Pico alocado',num(m.peak)?fmt(m.peak)+' MiB':null],['Memória GPU',num(m.vram)?fmt(m.vram)+' / '+fmt(m.capacity)+' MiB':null],['RAM do processo',num(m.ram)?fmt(m.ram)+' MiB':!cloud&&num(local.sensors?.ram)?fmt(local.sensors.ram)+' MiB':null],['Destino',cloud?(remote.drive?'Google Drive':'Disco temporário'):'Celular'],['Execução',cloud?remote.run:info.name],['Arquivo na máquina',cloud&&remote.run?'/content/'+remote.run+'/atividade.log':null]]
  $('extra').replaceChildren(...rows.filter(([,v])=>v!=null).flatMap(([k,v])=>[node('dt',k),node('dd',num(v)?fmt(v):v)]))
  plot(points)
 }
 if(remote.models&&JSON.stringify(remote.models)!==cache){
  cache=JSON.stringify(remote.models);const current=$('selected').value;$('selected').replaceChildren();$('list').replaceChildren()
  for(const key of remote.models){
   $('selected').add(new Option(key,key));let a=document.createElement('article'),b=document.createElement('button'),h=document.createElement('h2'),link=document.createElement('a')
   h.textContent=key;link.href='/api/hj4?name='+encodeURIComponent(key);link.textContent='Baixar .hj4';b.textContent='Conversar';b.onclick=()=>{$('selected').value=key;clearChat();tab('chat')};a.append(h,link,b);$('list').append(a)
  }
  if(remote.models.includes(current))$('selected').value=current
 }
}
function refresh(){
 if(pending)return pending
 pending=Promise.all([api('state'),api('cloud')]).then(pair=>{[local,remote]=pair;hide('offline',true);show()})
 .catch(e=>{hide('offline',false);throw e}).finally(()=>{pending=null})
 return pending
}
click('start',async()=>{
 if(cloud){
  if(!remote.cli)throw Error('Abra hierjepa4 colab no Termux.')
  if(!confirm('Solicitar uma GPU '+$('gpu').value+' para '+$('goal').value+' passos? O uso pode consumir recursos mesmo sem o celular conectado. Se houver erro, confira a sessão e encerre a GPU.'))return
  if(+$('goal').value>300&&!confirm('Treino longo. Pode exigir várias sessões e muitas horas. Continuar?'))return
  await api('cloud',{op:'new',...options(),steps:+$('goal').value,large:$('data').value==='large',profile:$('profile').value,drive:$('drive').checked})
 }else await api('new',{dataset:'chat',mode:'instruction',d:32,m:32,z:16,L:2,K:2,T:48,batch:2,seed:23,rolls:4,gr:1,ng:256,hop:4,span:16,vocab:512,steps:+$('goal').value,lr:.002})
 await refresh();$('progress').scrollIntoView({block:'start'})
})
$('tariff').oninput=show
$('gpu').onchange=show
click('bind',async()=>{
 const gpu=$('gpu').value
 if(confirm('Vincular a única '+gpu+' da sua conta sem nome na CLI? Use apenas um notebook seu, vazio e ocioso. Ao continuar, a CLI executará o treino nessa máquina. Encerre a GPU manualmente no Colab ao terminar.'))await api('cloud',{op:'bind',gpu,confirm:true})
})
click('detach',async()=>{
 if(confirm('Remover apenas o vínculo local? A GPU pode continuar consumindo unidades.'))await api('cloud',{op:'detach'})
})
click('stage',async()=>{
 if(confirm('Copiar os dados tokenizados deste treino para o Drive? Reserve espaço adicional. A máquina continua ativa durante a cópia.'))await api('cloud',{op:'stage'})
})
for(const op of ['pause','resume','stop','pull','forget','link'])click(op,async()=>{
 if(cloud&&op==='stop'&&!confirm('Encerrar a máquina? Sem cópia no Drive, o progresso remoto será perdido.'))return
 const swap=!!(cloud&&op==='resume'&&remote.session&&$('gpu').value!==(remote.gpu||'T4'))
 if(swap&&!confirm('Encerrar '+(remote.gpu||'T4')+' e solicitar '+$('gpu').value+'? A reserva pode falhar e a tarifa pode mudar. O progresso salvo fica no Drive.'))return
 if(!swap&&cloud&&op==='resume'&&!confirm('Continuar do checkpoint em '+$('gpu').value+'? A GPU pode continuar consumindo recursos sem o celular até a meta, a pausa ou o fim da sessão.'))return
 await api(cloud?'cloud':op,{op:op==='link'?'connect':op,...(cloud&&op==='resume'?{...options(),switch:swap}:{})})
})
click('watch',()=>api('cloud',{op:'watch'}))
click('reconnect',()=>api('cloud',{op:'connect'}))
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
async function checkActive(){
 await refresh()
 if(remote.session&&remote.pending&&remote.cli&&!remote.working){
  await api('cloud',{op:'watch'})
  await refresh()
 }
}
tab('train');refresh().then(()=>{mode(remote.cli||!!remote.session);if(remote.pending&&!remote.error)return checkActive()}).catch(fail)
window.addEventListener('online',()=>checkActive().catch(fail))
setInterval(()=>{if(!document.hidden)refresh().catch(()=>{})},1600)
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh().catch(fail)})
