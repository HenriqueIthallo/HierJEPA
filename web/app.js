'use strict';
const $=id=>document.getElementById(id), put=(id,s)=>$(id).textContent=s;
const esc=s=>String(s??'').replace(/[&<>"']/g,x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
const int=x=>Number(x).toLocaleString('pt-BR'),num=(x,d=3)=>x==null?'—':Number(x).toFixed(d).replace('.',',');
const getv=id=>$(id).type==='number'?$(id).valueAsNumber:$(id).value;
const auth=document.querySelector('meta[name=auth]').content;
const icons={
train:'M3 19h18M4 15l5-6 4 3 7-9M15 3h5v5',
generate:'M4 4h16v13H9l-5 4z M8 9h8M8 13h4',
data:'M4 6a8 3 0 1 0 16 0a8 3 0 1 0-16 0v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0',
latent:'M12 5a2 2 0 1 0 0 .1M4 18a2 2 0 1 0 0 .1M20 18a2 2 0 1 0 0 .1M5 14l5-7M14 6l5 8M7 18h10',
layers:'M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
models:'M12 2L2 7v10l10 5 10-5V7zM2 7l10 5 10-5M12 12v10M7 4.5l10 5',
console:'M3 4h18v16H3z M7 9l3 3-3 3M13 15h4',plus:'M12 4v16M4 12h16',
x:'M5 5l14 14M19 5L5 19',save:'M4 3h12l5 5v13H3V3z M8 3v6h8V3M8 21v-7h8v7',
play:'M6 4l14 8-14 8z',pause:'M8 4v16M16 4v16'};
const icon=k=>'<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[k]+'"/></svg>';
const tabs={train:'Treino',generate:'Gerar',latent:'Latentes',data:'Dados',models:'Modelos'};
const modes={roll:'Roll · supervisão dupla',dialog:'Instruções + JEPA',text:'Texto causal',future:'JEPA futuro',hybrid:'Híbrido',views:'Duas vistas',instruction:'Instruções'};
const phase={idle:'Pronto',training:'Treinando',paused:'Pausado',finished:'Concluído',error:'Falha',pausing:'Pausando',generating:'Gerando',preparing:'Preparando'};
let state=null,cat,tab='train',timer,pending=false,waiting=false,reply='',latest='',historyList=[];
const busy=()=>['training','preparing','generating','pausing'].includes(state?.info.phase);
let turns=[];const titles={v3:'V3 · Quatro vias + n-gramas',moe:'V3 · Delta + MoE',roll:'Roll4 · 2.000 passos',hier:'HierJEPA · PT-BR',exemplo:'Leve · GSD',dialogos:'Conversas · BPE'};
const modelTitle=s=>titles[s]||s;
function toast(s){put('toast',s);$('toast').hidden=false;clearTimeout(timer);timer=setTimeout(()=>$('toast').hidden=true,4600)}
const options=async (url,opts={})=>{const f=await fetch('/api/'+url,opts);const r=await f.json();if(!f.ok)throw Error(r.error||'Erro no servidor.');return r};
const post=(url,data={})=>options(url,{method:'POST',headers:{'X-Lab':auth},body:data instanceof Blob?data:JSON.stringify(data)});
const guard=fn=>async(...args)=>{try{await fn(...args)}catch(e){toast(e.message)}};
function toggle(id,visible){$(id).hidden=!visible}
function changeTab(x){
 tab=x;for(let k in tabs){toggle(k,k===x);$('tab-'+k).classList.toggle('sel',k===x)}
 if(x==='data'||x==='models')guard(refreshCatalog)();
 if(x==='train')chart();window.scrollTo(0,0)
}
for(let [k,v] of Object.entries(tabs)){
 let btn=document.createElement('button');btn.id='tab-'+k;btn.innerHTML='<i>'+icon(k)+'</i>'+v;btn.onclick=()=>changeTab(k);$('nav').appendChild(btn);
}
document.querySelectorAll('[data-i]').forEach(el=>el.innerHTML=icon(el.dataset.i));
function chart(){
 if(!state||tab!=='train')return;
 const m=getv('metric'),vm=m==='ce'?'val':m==='loss'?'v_loss':m==='acc'?'accuracy_val':'';
 const rows=state.history;if(!rows.length){put('graph','Aguardando os primeiros dados.');put('legend','');put('foot','');return}
 const series=[rows.filter(a=>a[m]!=null),rows.filter(a=>a[vm]!=null)];
 let values=[...series[0].map(a=>a[m]),...series[1].map(a=>a[vm])];
 $('legend').innerHTML='<span class="mint">Treino</span>'+(vm?'<span class="lav">Validação</span>':'');
 if(!values.length){put('graph','Métrica inativa nesta sessão.');put('foot','');return}
 let W=Math.max(235,$('graph').clientWidth),H=$('graph').clientHeight;
 let low=Math.min(...values),high=Math.max(...values),spread=(high-low)||high*.1||.01;
 let min=Math.max(0,low-spread*.12),max=high+spread*.08,step0=rows[0].step,step1=rows.at(-1).step;
 const px=n=>48+(W-70)*(n-step0)/Math.max(1,step1-step0),py=v=>H-29-(H-46)*(v-min)/(max-min);
 let svg='<svg viewBox="0 0 '+W+' '+H+'" aria-label="Evolução por passo" role="img"><defs><linearGradient id="area" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#68e7bd" stop-opacity=".18"/><stop offset="1" stop-color="#68e7bd" stop-opacity=".01"/></linearGradient></defs>';
 for(let j=0;j<=4;j++){
  let v=min+j*(max-min)/4,y=py(v),st=Math.round(step0+(step1-step0)*j/4);
  svg+='<path stroke="#2b343e" stroke-dasharray="4 4" d="M48 '+y+'H'+(W-22)+'"/><g fill="#94a3b6" font-size="10" font-family="monospace"><text x="40" y="'+(y+3)+'" text-anchor="end">'+num(v,m==='lr'?5:2)+'</text>';
  if(j===0||step1-step0>=4||(j===4&&step1>step0))svg+='<text x="'+px(st)+'" y="'+(H-7)+'" text-anchor="middle">'+int(st)+'</text>';
  svg+='</g>'
 }
 series.forEach((arr,k)=>{
  if(!arr.length)return;
  const key=k?vm:m,color=k?'#b5a0ff':'#77ecc5',line=arr.map((a,i)=>(i?'L':'M')+px(a.step).toFixed(1)+' '+py(a[key]).toFixed(1)).join('');
  if(!k)svg+='<path fill="url(#area)" d="'+line+'V'+(H-29)+'H'+px(arr[0].step)+'Z"/>';
  svg+='<path stroke="'+color+'" stroke-width="1.9" fill="none" stroke-linejoin="round" d="'+line+'"/>';
  for(const a of arr)svg+='<circle r="'+(arr.length<36?2.6:1.1)+'" cx="'+px(a.step)+'" cy="'+py(a[key])+'" fill="'+color+'"><title>Passo '+a.step+' · '+num(a[key],5)+'</title></circle>';
 });
 $('graph').innerHTML=svg+'</svg>';
 put('foot',int(rows.length)+' registros recentes · eixo horizontal em passos')
}
$('metric').onchange=chart;window.addEventListener('resize',chart);
function render(){
 const s=state,inf=s.info,c=s.c,r=s.history.at(-1)||{},v=s.history.filter(a=>a.val!=null||a.v_loss!=null).at(-1)||{},isJEPA=!c.ce;
 const isRunning=busy(),pct=100*(s.step-s.origin)/Math.max(1,s.goal-s.origin),ex=titles[inf.name];
 const source=cat?.sets.find(x=>x.key===c.dataset)?.name||c.dataset;
 const title=ex||('Sessão '+inf.name.slice(9,15).replace(/(..)(..)(..)/,'$1:$2:$3'));
 put('modelname',title);put('detail',(c.rolls?'Roll × '+c.rolls:modes[c.mode])+' · '+source+' · '+int(s.params)+' pesos do gerador');
 put('phase',inf.phase==='idle'&&s.goal>s.step?'Retomável':phase[inf.phase]);
 $('phase').className='badge '+(isRunning?'running':'');
 put('step','Passo '+int(s.step)+' de '+int(s.goal));put('percent',num(pct,1)+'%');$('fill').style.width=Math.min(100,pct)+'%';
 put('saved',ex?'Checkpoint incluído · treino no computador':'Salvo no passo '+int(inf.saved));
 $('go').innerHTML='<i>'+icon(isRunning?'pause':'play')+'</i>'+(isRunning?'Pausar':s.goal>s.step?'Retomar':'Continuar');
 $('go').disabled=['pausing','generating'].includes(inf.phase);
 toggle('save',inf.phase==='training');$('try').disabled=isRunning;$('new').disabled=isRunning;
 put('err',inf.msg);toggle('err',!!inf.msg);
 $('metrics').innerHTML=[[isJEPA?'Perda de treino':'CE de treino',num(isJEPA?r.loss:r.ce),'mint'],[isJEPA?'Perda de validação':'CE de validação',num(isJEPA?v.v_loss:v.val),'lav'],[c.reg?'SIGReg':'Perplexidade',num(c.reg?r.reg:v.ppl,2),''],[inf.phase==='training'?(c.ce?'Tokens/s':'Passos/s'):(c.ce?'Tokens de treino':'Lote lógico'),inf.phase==='training'?num(c.ce?r.tps:r.sps,1):int(c.ce?s.tokens:c.batch),'']].map(([t,v,cls])=>'<div class="metric"><div class="sub">'+t+'</div><div class="val '+cls+'">'+v+'</div></div>').join('');
 const {cpu,ram,temp}=s.sensors;
 const speed=s.history.slice(-10).filter(x=>x.sps>0);
 const eta=speed.length?(s.goal-s.step)*speed.reduce((a,x)=>a+1/x.sps,0)/speed.length:0;
 put('tele','CPU '+num(cpu,0)+'% · '+(ram==null?'RAM indisponível':num(ram,1)+' MiB')+' · '+(temp==null?'Sem sensor térmico':num(temp,1)+' °C')+(inf.phase==='training'&&eta?' · ≈ '+Math.ceil(eta/60)+' min restantes':''));
 const rows=[['Resíduo',c.gr?'4 vias dinâmicas':'Simples'],['N-gramas',c.ng?int(2*c.ng)+' entradas':'Desligados'],['Memória delta',c.delta?'8 canais':'Desligada'],['Especialistas',c.experts?c.top+' de '+c.experts+' + via comum':'Denso'],['Ativos · token usual¹',int(s.active)],['Escalas',c.hop?'1 / '+c.hop+' / '+c.span+' tokens':'V1 · local'],['Objetivo auxiliar',c.rolls?'Roll × '+c.rolls:c.sadl?'SIGReg + SADL':c.reg?'SIGReg':'Desligado'],['Pesos totais',int(s.total)],['Encoder',c.L+' × '+c.d],['Memória / latente',c.m+' / '+c.z],['Decoder','GRU · '+c.d],['Loops',c.K],['Contexto',c.T+' tokens'],['Vocabulário',s.vocab===264?'Bytes · 264':'BPE · '+s.vocab],['Vetores AdamW¹',num(s.total*(c.target===2?20:c.qat?22:16)/1048576,2)+' MiB']];
 $('arch').innerHTML=rows.map(([k,v])=>'<dt>'+k+'</dt><dd>'+esc(v)+'</dd>').join('')+'<dt class="sub">¹ Por loop, fora das trocas de segmento. RAM inclui pesos e gradientes.</dt><dd></dd>';
 toggle('live',!!inf.sample);put('sample',inf.sample);
 document.querySelectorAll('.modelinfo').forEach(el=>el.textContent=title+' · '+(s.text_steps?int(s.text_steps)+' passos textuais. Modelo pequeno e experimental. Pode produzir palavras incompletas.':'Sem treino textual. A geração bruta não é uma resposta treinada.'));
 if(latest!==inf.name){
  turns=[];latest=inf.name;$('planner').value='auto';$('metric').value=isJEPA?'loss':'ce';$('lk').value=c.K;$('loops').value=c.K;$('chatmode').checked=['instruction','dialog'].includes(c.mode);put('testresult','');put('output','');reply='';$('prompt').value=$('chatmode').checked?'Como funciona a chuva?':'O Brasil';
 }
 chart()
}
async function refresh(){
 if(pending)return;pending=true;
 try{
  const prev=state?.info.phase;state=await options('state');put('conn','Local');render();
  if(prev!==state.info.phase&&['paused','finished','error'].includes(state.info.phase)){await refreshCatalog();if(state.info.phase==='finished')toast('Treino salvo no passo '+int(state.step))}
 }catch(e){put('conn','Sem conexão');console.warn(e)}finally{pending=false}
}
function field(id,name,val,min,max,step=1){
 return '<label>'+name+'<input type="number" required id="'+id+'" name="'+id+'" value="'+val+'" min="'+min+'" max="'+max+'" step="'+step+'"></label>'
}
function select(id,name,choices,sel){
 return '<label>'+name+'<select id="'+id+'" name="'+id+'">'+Object.entries(choices).map(([k,v])=>'<option value="'+esc(k)+'" '+(k===sel?'selected':'')+'>'+esc(v)+'</option>').join('')+'</select></label>'
}
$('options').innerHTML=[['temp','Temperatura',.7,0,3,.01],['topk','Top-k',32,0,2048],['topp','Top-p',.93,.001,1,.001],['penalty','Repetição',1.05,1,3,.01],['limit','Novos tokens',160,1,1024],['loops','Loops',2,0,8],['seed','Semente',42,0,2147483646]].map(x=>field(...x)).join('');
function modal(title,html,button,fn){
 put('title',title);$('content').innerHTML=html;put('dialogerror','');put('ok',button||'');toggle('actions',!!fn);$('ok').disabled=false;
 $('form').onsubmit=async ev=>{ev.preventDefault();if(!fn)return;$('ok').disabled=true;
 try{await fn();$('dlg').close();await refresh()}catch(e){put('dialogerror',e.message)}finally{$('ok').disabled=false}};
 $('dlg').showModal();$('dlg').scrollTop=0
}
document.querySelectorAll('[data-close]').forEach(el=>el.onclick=()=>$('dlg').close());
$('console').onclick=()=>modal('Console técnico','<pre>'+esc((state?.logs||[]).slice().reverse().join('\n\n'))+'</pre>');
function edit(start){
 let c=start?{...state.c,mode:'roll',dataset:'chat',T:48,batch:3,lr:.002,schedule:'cosine',seed:42,K:1,reg:.005,pred:.08,wd:.01,slices:16,clip:1}:state.c;
 if(!start&&c.rolls)c={...c,mode:'roll'};
 const strs=Object.fromEntries(cat.sets.map(x=>[x.key,x.name]));
 const names=Object.fromEntries(Object.entries(cat.presets).map(([n,v])=>[n,n+' · '+v[0]+' dim']));
 names.MoE50='MoE · alvo 50M';
 let model=start?select('profile','Tamanho inicial',names,'Compacto')+'<details><summary>Editar arquitetura</summary><div class="fields">'+[['d','Dimensão',96,16,2048],['m','Memória',96,8,2048],['z','Latente',48,4,1024],['L','Camadas',3,1,20],['K','Loops',2,0,8],['vocab','Vocabulário',512,264,2048],['nseed','Semente',42,0,2147483646]].map(x=>field(...x)).join('')+'</div></details><div id="budget"></div>':'<p class="hint">Cria uma nova sessão a partir dos pesos e momentos atuais. O arquivo original será preservado.</p>';
 if(start)model+='<details open class="v3"><summary>Arquitetura V3</summary><div class="fields">'+
 select('gr','Caminhos residuais',{'1':'Quatro vias','0':'Original'},'1')+field('ng','Entradas por n-grama',256,0,65536)+
 select('delta','Memória delta',{'0':'Desligada','1':'Ativada'},'0')+field('experts','Especialistas',0,0,64)+field('top','Ativos por loop',2,2,8)+'</div><p class="sub">Zero desliga a tabela ou os especialistas. Cada loop pode escolher especialistas diferentes.</p></details>';
 if(start)model+='<details open><summary>Escalas e aprendizado</summary><div class="fields">'+
  field('hop','Segmento · 0 desliga',4,0,64)+field('span','Plano em tokens',16,2,192)+
  field('sadl','Peso SADL',.01,0,1,'any')+field('mtp','Peso do token +2',0,0,1,'any')+
  field('threads','Threads AdamW',1,1,4)+select('qat','QAT · pesos',{'0':'FP32','8':'INT8 simulado','4':'INT4 simulado'},'0')+field('duty','Tempo ativo (%)',100,10,100)+field('thermal','Pausa em °C · 0 desliga',0,0,95)+'</div>'+
  select('target','Alvo da predição',{'0':'Compartilhado · stop-gradient','1':'Compartilhado · conjunto','2':'EMA · 0,98','3':'Identidade · alvo fixo'},'0')+'</details>';
 let html='<div class="fields">'+select('dataset','Conjunto de dados',strs,c.dataset)+select('mode','Objetivo',modes,c.mode)+'</div><p class="hint" id="mdesc"></p><div id="rollOpts">'+field('rolls','Saltos no treino',c.rolls||4,1,8)+'</div>'+model+
 '<div class="fields">'+field('steps','Passos adicionais',500,1,500000)+field('lr','Taxa de aprendizado',start?c.lr:.0005,.000001,.03,'any')+field('T','Janela em tokens',c.T,8,192)+field('batch','Lote lógico',c.batch,1,32)+'</div>'+
 select('schedule','Taxa ao longo da sessão',{cosine:'Aquecimento + cosseno',fixed:'Constante'},c.schedule)+
 '<details><summary>Otimizador e perdas</summary><div class="fields">'+[['ce','Peso textual',c.ce||1,.001,10,'any'],['pred','Peso JEPA futuro',c.pred||.08,.001,10,'any'],['views','Peso de duas vistas',c.views||.1,.001,10,'any'],['reg','Peso SIGReg',c.reg||.005,.00001,10,'any'],['slices','Projeções',c.slices,2,256],['clip','Clipping',c.clip,.01,20,'any'],['wd','Decay',c.wd,0,1,'any']].map(x=>field(...x)).join('')+'</div><p class="sub">Só são usados os termos do objetivo selecionado. Processamento de uma janela por vez, acumulando os gradientes.</p></details>';
 modal(start?'Novo treino':'Continuar treinamento',html,'Iniciar treino',async()=>{
  const args={};for(const [key] of new FormData($('form')))args[key]=getv(key);
  if(start){args.gr=Number(args.gr);args.delta=Number(args.delta);args.seed=args.nseed;args.target=Number(args.target);args.qat=Number(args.qat)}
  if(args.mode==='roll'){args.mode='instruction';args.T=48;args.reg=0;if(start)args.sadl=0}else args.rolls=0;
  if(!['views'].includes(args.mode))args.views=0;
  if(!['hybrid','future','dialog'].includes(args.mode))args.pred=0;
  if(args.mode==='hybrid'&&cat.sets.find(x=>x.key===args.dataset).kind==='pairs'){args.pred=0;args.views=getv('views')}
  await post(start?'new':'more',args);changeTab('train')
 });
 const help=()=>{
  const n=getv('mode');toggle('rollOpts',n==='roll');$('T').readOnly=n==='roll';if(n==='roll')$('T').value=48;
  put('mdesc',({roll:'Pergunta + 32 tokens de resposta. Janela fixa 48. CE dupla e previsão final com peso 0,08. Alvo conjunto fixo no Roll. SIGReg e SADL desligados. Use FP32, seletor de alvo padrão, peso textual 1, MTP 0, decay 0,01 e clipping 1.',dialog:'Combina a previsão da resposta com JEPA de trecho futuro e SIGReg. Use Conversas PT-BR ou JSONL de instruções.',instruction:'Treina só os tokens da resposta. Use Conversas PT-BR ou seu JSONL.',text:'Prevê o próximo token com entropia cruzada.',hybrid:'Combina texto, previsão de trecho futuro e SIGReg. Com pares, alinha as duas vistas.',future:'Somente JEPA e SIGReg. O decoder não recebe treino textual.',views:'Requer JSONL com pares de descrições do mesmo conceito.'})[n]);
 };help();$('mode').onchange=help;
 $('dataset').onchange=()=>{const k=cat.sets.find(x=>x.key===getv('dataset')).kind;$('mode').value=({chat:'dialog',instruction:'instruction',text:'hybrid',pairs:'views'})[k];help()};
 if(start){
  const budget=()=>{
    const [d,m,z,L,V]=['d','m','z','L','vocab'].map(getv);
    const ng=getv('ng'),ne=getv('experts'),k=getv('top'),g=Number(getv('gr')),dm=Number(getv('delta'));
    const p=8*z*g+(ng?16*ng+8*d:0)+ne*z*(1+2*z)+16*z*dm+(getv('hop')?4*z*z:0)+z*z+z+V*d+L*(3*d*m+2*m+d)+2*d*z+3*z*z+3*z+6*d*d+4*d;
    const bad=p-z*z-z>cat.limit||!Number.isFinite(p);
    $('budget').classList.toggle('warn',bad);$('ok').disabled=bad;
    const bytes=getv('target')==='2'?20:getv('qat')!=='0'?22:16;
    const cost=2*((ng?8*d:0)+16*z*dm+getv('K')*(8*z*g+(ne?ne*z+2*k*z*z:0))+V*d+3*L*d*m+2*d*z+3*getv('K')*z*z+6*d*d+(getv('hop')?z*z*(1+1/getv('hop')+1/getv('span')):0));
    const usual=p-z*z-z-(getv('hop')?3*z*z:0)-(ng?16*ng-16:0)-(ne?2*(ne-k)*z*z:0)-(getv('K')?0:3*z*z+3*z);
    put('budget',(bad?'Estimativa · limite '+int(cat.limit)+' pesos principais. ':'')+int(p)+' pesos · '+int(usual)+' ativos por loop típico · '+num(cost/1e6,2)+' MFLOP/token · '+num(p*bytes/1048576,1)+' MiB + ativações');
  };
  let preLarge; $('profile').onchange=()=>{const big=getv('profile')==='MoE50';const [d,l,v]=big?[320,2,1024]:cat.presets[getv('profile')];if(!big&&preLarge){for(const [id,v] of preLarge)$(id).value=v;preLarge=null}if(big){preLarge=['experts','top','ng','gr','delta'].map(id=>[id,$(id).value]);$('experts').value=64;$('top').value=2;$('ng').value=8192;$('gr').value=1;$('delta').value=1;}$('d').value=$('m').value=d;$('z').value=big?600:d/2;$('L').value=l;$('vocab').value=v;budget()};
  for(let k of ['d','m','z','L','vocab','target','hop','span','K','qat','ng','experts','top','gr','delta'])$(k).oninput=budget;budget()
 }
}
$('new').onclick=guard(async()=>{await refreshCatalog();edit(true)});
$('go').onclick=guard(async()=>{if(busy())await post('pause');else if(state.goal>state.step)await post('resume');else{await refreshCatalog();edit(false)}await refresh()});
$('save').onclick=guard(async()=>{await post('save');toast('Salvamento solicitado. Confira o passo salvo no painel.')});
$('try').onclick=()=>changeTab('generate');


function histories(){
 $('history').innerHTML=historyList.length?historyList.map((row,i)=>'<div class="list"><b>'+esc(row.model)+'</b><p>'+esc(row.inp+row.out)+'</p><button class="mini" data-h="'+i+'">Usar como início</button></div>').join(''):'<p class="hint">Nenhuma continuação salva.</p>';
 document.querySelectorAll('[data-h]').forEach(el=>el.onclick=()=>{const row=historyList[+el.dataset.h];$('prompt').value=(row.inp+row.out).slice(-4096);window.scrollTo(0,0)});
 try{localStorage.setItem('jl-results',JSON.stringify(historyList))}catch{}
}
try{historyList=JSON.parse(localStorage.getItem('jl-results'))||[]}catch{}
histories();
$('clear').onclick=()=>{historyList=[];histories()};
$('wipe').onclick=()=>{put('output','');reply='';$('prompt').value='';put('speed','')};
$('copy').onclick=guard(async()=>{await navigator.clipboard.writeText(reply);toast('Texto copiado')});
$('cancel').onclick=guard(()=>post('pause'));
async function generate(){
 if(waiting)return;
 if(busy())return toast('Pause o treino para gerar.');
 const body=Object.fromEntries(['temp','topk','topp','penalty','limit','loops','seed'].map(id=>[id,getv(id)]));
 body.bits=Number(getv('bits'));body.turns=$('remember').checked?turns:[];body.planner=getv('planner');body.budget=getv('budgetPlan');body.prompt=getv('prompt');body.instruction=$('chatmode').checked;
 if(body.prompt.length>4096)return toast('Use até 4096 caracteres.');
 waiting=true;toggle('cancel',true);$('run').disabled=$('extend').disabled=true;put('output','');reply='';put('speed','Calculando o primeiro token…');
 try{
  const res=await fetch('/api/generate',{method:'POST',headers:{'X-Lab':auth},body:JSON.stringify(body)});
  if(!res.ok)throw Error((await res.json()).error);
  const reader=res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer='';
  while(true){
   const {value,done}=await reader.read();if(done)break;
   const lines=(buffer+value).split('\n');buffer=lines.pop();
   for(const raw of lines){if(!raw)continue;
    const x=JSON.parse(raw);if(x.error)throw Error(x.error);
    if(x.done)put('trace',x.plans.length?x.plans.length+' decisões · última pontuação por alternativa '+x.plans.at(-1).scores.map(v=>num(v,2)).join(' / '):'Sem busca adicional');
    reply+=x.piece;
    if(!x.done)put('speed',int(x.n)+' tokens · '+(x.tps?num(x.tps,1)+' tok/s · ':'')+num(x.ttft,1)+' ms até o primeiro token');
    else if(!x.n)put('speed','O modelo emitiu o token de fim.');
   }
   put('output',reply)
  }
  if(reply){if(body.instruction&&$('remember').checked){turns.push([body.prompt,reply.slice(0,4096)]);turns=turns.slice(-4)}historyList.unshift({model:modelTitle(state.info.name)+' · '+int(state.step),inp:body.prompt,out:reply});historyList=historyList.slice(0,15);histories()}
 }catch(e){put('speed',e.message)}
 finally{waiting=false;toggle('cancel',false);$('run').disabled=$('extend').disabled=false;await refresh()}
}
$('run').onclick=guard(generate);
$('extend').onclick=guard(async()=>{if(reply)$('prompt').value=(getv('prompt')+reply).slice(-4096);await generate()});
$('compare').onclick=guard(async()=>{
 const lines=getv('sentences').split('\n').map(a=>a.trim()).filter(Boolean);
 const r=await post('latent',{lines,loops:getv('lk')});
 $('cos').innerHTML='<p class="sub">Similaridade por cosseno</p><table><tr><th></th>'+lines.map((_,i)=>'<th>'+(i+1)+'</th>').join('')+'</tr>'+r.sim.map((row,i)=>'<tr><th>'+(i+1)+'</th>'+row.map(v=>'<td style="background:rgba('+(v>=0?'75,210,174':'210,100,120')+','+(.05+.32*Math.abs(v))+')">'+num(v,2)+'</td>').join('')+'</tr>').join('')+'</table>';
 $('spectra').innerHTML='<p>Distância de Poincaré · '+num(r.hyp)+'</p>'+r.spectra.map((a,i)=>!state.c.hop&&[2,3].includes(i)?'':'<div class="list"><b>'+['Encoder','Local','Segmento','Plano','Saída'][i]+' · posto '+num(a.rank,2)+'</b><p>Variância '+num(a.var,4)+' · cov. fora da diagonal '+num(a.cov,3)+' · entropia '+num(a.entropy,2)+' · inativas '+a.inactive+'</p><p>Valores singulares '+a.sv.map(v=>num(v,2)).join('  ')+'</p>'+(a.frac<.05?'<p class="warn">Pouca variação nesta amostra</p>':'')+'</div>').join('');
 const points=r.points,scale=112/Math.max(.000001,...points.flat().map(Math.abs));
 $('pca').innerHTML='<svg viewBox="0 0 280 270" role="img" aria-label="Projeção bidimensional"><path d="M8 135H272M140 8V262" stroke="#465160" stroke-dasharray="5 4"/>'+points.map(([x,y],i)=>'<g transform="translate('+(140+x*scale)+' '+(135-y*scale)+')"><circle fill="'+(i%2?'#b3a2ff':'#79ebc4')+'" r="11"/><text text-anchor="middle" y="4" font-size="11" fill="#0a1216">'+(i+1)+'</text><title>'+esc(lines[i])+'</title></g>').join('')+'</svg>';
 put('distance','Distância 1–2  ·  '+num(r.distance)+'    /    Variância média  ·  '+num(r.var,5))
});
async function preview(key){
 put('previewtitle',cat.sets.find(a=>a.key===key).name);
 let rows=await options('preview?key='+encodeURIComponent(key));$('preview').innerHTML=rows.map(s=>'<div class="list"><p>'+esc(s)+'</p></div>').join('')
}
async function refreshCatalog(){
 cat=await options('catalog');
 $('sets').innerHTML=cat.sets.map(o=>'<div class="list"><b>'+esc(o.name)+'</b><span class="sub">'+esc(o.source)+'</span><p>'+o.rows.map((n,i)=>int(n)+' '+['treino','validação','teste'][i]).join(' · ')+'</p><button class="mini" data-preview="'+esc(o.key)+'">Ver amostras</button></div>').join('');
 document.querySelectorAll('[data-preview]').forEach(b=>b.onclick=guard(()=>preview(b.dataset.preview)));
 if(tab==='data')await preview(cat.sets[0].key);
 $('modelslist').innerHTML=cat.models.map(o=>'<div class="list"><b>'+esc(modelTitle(o.name))+(state?.info.name===o.name?' · ativo':'')+'</b><p>'+(o.error||esc(modes[o.mode])+' · '+int(o.step)+' passos · '+int(o.params)+' pesos · '+(o.v3?'V3':o.hop?'V2':'V1')+' · CE val. '+num(o.val))+' · '+num(o.bytes/1048576,2)+' MiB</p><div class="row">'+(state?.info.name!==o.name?'<button class="mini" data-load="'+esc(o.name)+'">Carregar</button>':'')+'<a class="btn mini" href="/api/download?name='+encodeURIComponent(o.name)+'" download>Exportar .jepa</a>'+(!titles[o.name]&&state?.info.name!==o.name?'<button class="mini" data-del="'+esc(o.name)+'">Excluir</button>':'')+'</div></div>').join('');
 document.querySelectorAll('[data-load]').forEach(b=>b.onclick=guard(async()=>{await post('load',{name:b.dataset.load});await refresh();changeTab('train');toast('Pesos verificados e carregados.')}));
 document.querySelectorAll('[data-del]').forEach(b=>b.onclick=()=>modal('Excluir modelo?','<p class="hint">Isso apaga o checkpoint '+esc(b.dataset.del)+' e a cópia anterior.</p>','Excluir',async()=>{await post('delete',{name:b.dataset.del});await refreshCatalog()}))
}
$('add').onclick=()=>modal('Importar dados','<p class="hint">Arquivo UTF-8 local até 16 MiB. Mínimo de 10 linhas distintas. A divisão por grupo é automática.</p>'+select('kind','Formato',{text:'TXT · uma linha por documento',instruction:'Instruções · JSON / JSONL',pairs:'Duas vistas · JSON / JSONL'},'text')+
 '<pre>Instruções\n{"input":"pergunta","output":"resposta"}\n\nDuas vistas\n{"a":"descrição","b":"outra descrição"}</pre><label>Arquivo<input type="file" id="up" required></label>','Importar',async()=>{
 let f=$('up').files[0];if(f.size>16*1024*1024)throw Error('Arquivo acima de 16 MiB.');
 let r=await post('dataset?name='+encodeURIComponent(f.name)+'&kind='+getv('kind'),f);await refreshCatalog();await preview(r.key);toast('Dados importados.')
});
$('loadfile').onchange=guard(async()=>{
 let f=$('loadfile').files[0];if(!f)return;$('loadfile').value='';
 await post('import',f);await refresh();changeTab('train');toast('Modelo importado.')
});
$('tokenize').onclick=guard(async()=>{
 let r=await post('tokens',{text:getv('phrase')});put('tokstats',int(r.ids.length)+' tokens · '+(r.match?'texto recuperado integralmente':'falha na decodificação')+' · até 512 IDs exibidos');
 $('chips').innerHTML=r.ids.slice(0,512).map((x,i)=>'<span>'+esc(r.pieces[i])+' '+x+'</span>').join('')
});
$('evaluate').onclick=guard(async()=>{put('testresult','Avaliando…');try{let r=await post('test');put('testresult','Perda total '+num(r.v_loss)+' · CE '+num(r.val)+' · PPL '+num(r.ppl)+' · '+int(r.val_tokens)+' tokens textuais')}catch(e){put('testresult',e.message)}});
async function init(){
 changeTab('train');
 try{await refreshCatalog();await refresh()}catch(e){toast(e.message)}
 const poll=async()=>{await refresh();setTimeout(poll,document.hidden?3500:busy()?700:2200)};setTimeout(poll,1000)
}init();


$('wipe').addEventListener('click',()=>{turns=[]});$('remember').onchange=()=>{turns=[]};
