'use strict';
const $ = id => document.getElementById(id);
const state = {user:null,chat:null,places:[],busy:false,controller:null,authMode:'login',pending:null,view:'search'};
let toastTimer;
function node(tag, cls, text) { const el=document.createElement(tag); if(cls)el.className=cls; if(text!==undefined)el.textContent=text; return el; }
function renderAnswer(el,text){el.replaceChildren();for(const line of text.split('\n')){if(!line.trim())continue;const p=node('p');for(const part of line.split(/(\*\*[^*]+\*\*)/g)){p.append(part.startsWith('**')&&part.endsWith('**')?node('strong','',part.slice(2,-2)):document.createTextNode(part));}el.append(p);}}
function toast(text){$('toast').textContent=text;$('toast').classList.remove('hidden');clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').classList.add('hidden'),5000);}
async function api(path, options={}){
 const response=await fetch(path,{credentials:'same-origin',...options,headers:{'Content-Type':'application/json',...(options.headers||{})}});
 if(!response.ok){let data;try{data=await response.json();}catch{data={};}const error=new Error(typeof data.detail==='string'?data.detail:'Не удалось выполнить запрос. Попробуйте ещё раз.');error.status=response.status;throw error;}
 return response.status===204?null:response.json();
}
function setView(view){state.view=view;$('searchView').classList.toggle('hidden',view!=='search');$('catalogView').classList.toggle('hidden',view!=='catalog');$('discover').classList.toggle('hidden',view!=='search');$('searchNav').classList.toggle('active',view==='search');$('catalogNav').classList.toggle('active',view==='catalog');$('sidebar').classList.remove('open');$('menuButton').setAttribute('aria-expanded','false');$('menuButton').setAttribute('aria-label','Открыть меню');}
function resetSearch(){if(state.busy){toast('Остановите текущий ответ перед новым поиском.');return;}state.chat=null;$('messages').replaceChildren();$('welcome').classList.remove('hidden');setView('search');$('question').focus();loadHistory();}
function renderAccount(){const user=state.user;$('statsNav').classList.toggle('hidden',!user?.is_admin);$('userName').textContent=user?user.name:'Ваше пространство';$('userHint').textContent=user?'Выйти из аккаунта':'Войдите, чтобы сохранять диалоги';$('userAvatar').textContent=user?user.name[0].toUpperCase():'М';}
function authMode(mode){state.authMode=mode;const registering=mode==='register';$('nameLabel').classList.toggle('hidden',!registering);$('authName').required=registering;$('authPassword').autocomplete=registering?'new-password':'current-password';$('loginTab').classList.toggle('selected',!registering);$('registerTab').classList.toggle('selected',registering);$('authTitle').textContent=registering?'Ваши открытия начинаются здесь':'С возвращением';$('authSubtitle').textContent=registering?'Сохраняйте поиски и продолжайте диалоги.':'Войдите, чтобы продолжить свои открытия.';$('authSubmit').textContent=registering?'Создать аккаунт':'Войти';$('authError').textContent='';}
function openAuth(){authMode('login');$('authDialog').showModal();}
async function loadHistory(){
 const container=$('history');container.replaceChildren();if(!state.user){container.append(node('p','history-empty','Войдите, чтобы сохранять поиски и продолжать диалоги.'));return;}
 try{const data=await api('/api/chats');if(!data.chats.length)container.append(node('p','history-empty','Первое открытие ещё впереди. Задайте вопрос помощнику.'));
 for(const chat of data.chats){const row=node('div','history-row'+(chat.id===state.chat?' selected':''));const button=node('button','',chat.title);button.title=chat.title;button.addEventListener('click',()=>openChat(chat.id));row.append(button);const remove=node('button','delete-chat','×');remove.setAttribute('aria-label','Удалить диалог '+chat.title);remove.addEventListener('click',async()=>{if(state.busy)return toast('Сначала остановите ответ.');if(!confirm('Удалить этот диалог и его историю?'))return;try{await api('/api/chats/'+chat.id,{method:'DELETE'});if(state.chat===chat.id)resetSearch();else loadHistory();}catch(e){toast(e.message);}});row.append(remove);container.append(row);}}
 catch(e){toast(e.message);}
}
function art(place){const category=PLACE_CATEGORIES.find(c=>c.id===placeCategory(place))||PLACE_CATEGORIES.find(c=>c.id==='other');const el=node('div','food-art category-art');el.dataset.category=category.id;el.setAttribute('aria-hidden','true');const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 24 24');const path=document.createElementNS('http://www.w3.org/2000/svg','path');path.setAttribute('d',category.icon);svg.append(path);el.append(svg);return el;}
function card(place){const el=node('article','place-card');el.append(art(place));const body=node('div','card-body');body.append(node('h3','',place.name),node('div','card-meta',place.cuisine+' · '+place.street),node('p','card-description',place.description.slice(0,100)));const footer=node('div','card-footer');const button=node('button','details-button','Подробнее');button.addEventListener('click',()=>showPlace(place));footer.append(button);body.append(footer);el.append(body);return el;}
function showPlace(place){const content=$('placeContent');content.replaceChildren(art(place));const body=node('div','place-detail-body');body.append(node('h2','',place.name),node('div','detail-meta',place.cuisine),node('p','',place.description),node('h3','','Где и когда'),node('p','',place.street+'\n'+(place.hours||'Часы работы не указаны')));if(Number.isFinite(place.lat)&&Number.isFinite(place.lon)&&Math.abs(place.lat)<=90&&Math.abs(place.lon)<=180){body.append(node('h3','','Координаты'),node('p','place-coordinates','Широта: '+place.lat+'°\nДолгота: '+place.lon+'°'));}if(place.source_url?.startsWith('https://www.openstreetmap.org/')){const link=node('a','','© OpenStreetMap contributors · ODbL · Открыть источник');link.href=place.source_url;link.target='_blank';link.rel='noopener';body.append(link);}const ask=node('button','primary-button','Уточнить у помощника');ask.addEventListener('click',()=>{$('placeDialog').close();sendQuestion('Расскажи подробнее о месте «'+place.name+'», ID '+place.id+': какие сведения о нём известны?');});body.append(ask);content.append(body);$('placeDialog').showModal();}
function renderCatalog(category='Все'){const filtered=state.places.filter(p=>category==='Все'||placeCategory(p)===category);$('catalogSummary').textContent=(PLACE_CATEGORIES.find(c=>c.id===category)?.label||'Все места')+' · '+filtered.length.toLocaleString('ru-RU');const grid=$('catalogGrid');grid.replaceChildren();if(!filtered.length)grid.append(node('p','empty-catalog','Нет мест выбранной категории.'));let shown=0;function more(){grid.querySelector('.load-more')?.remove();grid.append(...filtered.slice(shown,shown+60).map(card));shown+=60;if(shown<filtered.length){const button=node('button','primary-button load-more','Показать ещё · '+Math.min(shown,filtered.length)+' из '+filtered.length);button.addEventListener('click',more);grid.append(button);}}more();for(const button of $('catalogFilters').children){const selected=button.dataset.category===category;button.classList.toggle('active',selected);button.setAttribute('aria-pressed',String(selected));}}
function addMessage(role,text,status='complete',cards=[]){const el=node('article','message '+role+(status!=='complete'?' '+status:''));if(role==='assistant'){const label=node('div','message-label');const img=node('img');img.src='/static/mark.svg';img.alt='';label.append(img,node('span','','Место'));el.append(label);}const body=node('div','message-text',text);if(role==='assistant'&&text)renderAnswer(body,text);el.append(body);cards=cards.map(p=>state.places.find(current=>current.id===p.id)).filter(Boolean);if(cards.length){const grid=node('div','message-cards');grid.append(...cards.map(card));el.append(grid);}$('messages').append(el);return {el,body};}
function scrollBottom(){const area=$('searchView');area.scrollTo({top:area.scrollHeight,behavior:'auto'});}
async function openChat(id){if(state.busy)return toast('Сначала остановите текущий ответ.');try{const chat=await api('/api/chats/'+id);state.chat=id;$('messages').replaceChildren();$('welcome').classList.add('hidden');for(const message of chat.messages){const rendered=addMessage(message.role,message.content,message.status,message.cards);if(message.role==='assistant'&&message.status==='complete')attachFeedback(rendered.el,message.id,message.feedback);}setView('search');await loadHistory();scrollBottom();}catch(e){toast(e.message);}}
function setBusy(value){state.busy=value;$('question').disabled=value;$('sendButton').classList.toggle('hidden',value);$('stopButton').classList.toggle('hidden',!value);}
function eventParts(block){let event='message',data=[];for(const line of block.split('\n')){if(line.startsWith('event:'))event=line.slice(6).trim();if(line.startsWith('data:'))data.push(line.slice(5).trimStart());}return data.length?{event,data:JSON.parse(data.join('\n'))}:null;}
async function sendQuestion(text){
 text=text.trim();if(!text||state.busy)return;
 if(!state.user){state.pending=text;openAuth();return;}
 setView('search');setBusy(true);let draft,trail,trailList,grid;let done=false,errored=false;const cards=new Map();
 try{
  if(!state.chat){const chat=await api('/api/chats',{method:'POST'});state.chat=chat.id;}
  $('welcome').classList.add('hidden');$('question').value='';addMessage('user',text);draft=addMessage('assistant','');draft.body.classList.add('pending-answer');
  trail=node('details','action-trail running');trail.open=true;trail.append(node('summary','','Как идёт поиск'));trailList=node('ul');trail.append(trailList);draft.el.insertBefore(trail,draft.body);grid=node('div','message-cards');draft.el.append(grid);
  state.controller=new AbortController();scrollBottom();
  const response=await fetch('/api/chats/'+state.chat+'/messages',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json','Accept':'text/event-stream'},body:JSON.stringify({text}),signal:state.controller.signal});
  if(!response.ok){const data=await response.json();throw Object.assign(new Error(data.detail||'Не удалось начать поиск.'),{status:response.status});}
  const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='';
  function receive(item){if(!item)return;const data=item.data;
   if(item.event==='status'){if(trailList.lastChild?.textContent!==data.text){trailList.append(node('li','',data.text));}if(!draft.body.textContent)draft.body.textContent='Подбираю варианты…';}
   else if(item.event==='token'){if(draft.body.classList.contains('pending-answer')){draft.body.textContent='';draft.body.classList.remove('pending-answer');}draft.body.textContent+=data.text;}
   else if(item.event==='answer'){draft.body.classList.remove('pending-answer');renderAnswer(draft.body,data.text);}
   else if(item.event==='places'){if(data.replace)cards.clear();for(const place of data.places)cards.set(place.id,place);grid.replaceChildren(...[...cards.values()].slice(0,6).map(card));}
   else if(item.event==='error'){errored=true;draft.body.classList.remove('pending-answer');draft.body.textContent=data.text;draft.el.classList.add('error');}
   else if(item.event==='done'){done=true;if(data.ok&&data.message_id)attachFeedback(draft.el,data.message_id);}
   scrollBottom();
  }
  while(true){const {value,done:finished}=await reader.read();if(finished)break;buffer+=decoder.decode(value,{stream:true});buffer=buffer.replace(/\r\n/g,'\n');let split;while((split=buffer.indexOf('\n\n'))!==-1){const block=buffer.slice(0,split);buffer=buffer.slice(split+2);receive(eventParts(block));}}
  buffer+=decoder.decode();if(buffer.trim())receive(eventParts(buffer));if(!done)throw new Error('Соединение прервано. Откройте диалог повторно, чтобы проверить ответ.');
 }catch(e){if(draft){draft.body.classList.remove('pending-answer');draft.body.textContent=e.name==='AbortError'?'Ответ остановлен. Можно продолжить диалог.':e.message;draft.el.classList.add(e.name==='AbortError'?'interrupted':'error');}else toast(e.message);if(e.status===401){state.user=null;renderAccount();openAuth();}}
 finally{if(trail){trail.classList.remove('running');trail.open=false;trail.querySelector('summary').textContent=errored?'Поиск не завершён':'Действия помощника';}setBusy(false);state.controller=null;await loadHistory();$('question').focus();}
}
$('questionForm').addEventListener('submit',e=>{e.preventDefault();sendQuestion($('question').value);});
$('question').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendQuestion($('question').value);}});
$('stopButton').addEventListener('click',()=>state.controller?.abort());
$('searchNav').addEventListener('click',resetSearch);$('catalogNav').addEventListener('click',()=>setView('catalog'));
$('menuButton').addEventListener('click',()=>{const open=$('sidebar').classList.toggle('open');$('menuButton').setAttribute('aria-expanded',String(open));$('menuButton').setAttribute('aria-label',open?'Закрыть меню':'Открыть меню');});
$('userButton').addEventListener('click',async()=>{if(!state.user)return openAuth();if(state.busy)return toast('Сначала остановите ответ.');try{await api('/api/auth/logout',{method:'POST'});state.user=null;renderAccount();resetSearch();toast('Вы вышли из аккаунта.');}catch(e){toast(e.message);}});
$('loginTab').addEventListener('click',()=>authMode('login'));$('registerTab').addEventListener('click',()=>authMode('register'));$('closeAuth').addEventListener('click',()=>$('authDialog').close());$('closePlace').addEventListener('click',()=>$('placeDialog').close());
document.querySelectorAll('[data-prompt]').forEach(button=>button.addEventListener('click',()=>sendQuestion(button.dataset.prompt)));
$('authForm').addEventListener('submit',async e=>{
 e.preventDefault();$('authError').textContent='';$('authSubmit').disabled=true;
 try{
  const data={email:$('authEmail').value.trim(),password:$('authPassword').value};
  if(state.authMode==='register')data.name=$('authName').value.trim();
  state.user=await api('/api/auth/'+state.authMode,{method:'POST',body:JSON.stringify(data)});
  // Never carry visible content or a selected chat across account changes.
  state.chat=null;$('messages').replaceChildren();$('welcome').classList.remove('hidden');
  $('authPassword').value='';$('authDialog').close();renderAccount();await loadHistory();
  const pending=state.pending;state.pending=null;if(pending)sendQuestion(pending);
 }catch(error){$('authError').textContent=error.message;}
 finally{$('authSubmit').disabled=false;}
});
async function initialize(){try{const catalog=await api('/api/catalog');state.places=catalog.places;document.querySelector('.nav-count').textContent=state.places.length;$('discoverCards').replaceChildren(...state.places.filter(p=>['cafe','restaurant'].includes(p.kind)&&!p.name.includes('без названия')).slice(0,2).map(card));const counts=new Map();for(const p of state.places){const group=placeCategory(p);counts.set(group,(counts.get(group)||0)+1);}for(const item of [{id:'Все',label:'Все места',color:'#25664c',icon:'M4 4h6v6H4Zm10 0h6v6h-6ZM4 14h6v6H4Zm10 0h6v6h-6Z'},...PLACE_CATEGORIES]){const button=node('button','category-button');button.type='button';button.dataset.category=item.id;button.setAttribute('aria-pressed','false');const circle=node('span','category-circle');const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('aria-hidden','true');const path=document.createElementNS('http://www.w3.org/2000/svg','path');path.setAttribute('d',item.icon);svg.append(path);circle.append(svg);circle.dataset.color=item.id;button.append(circle,node('span','category-label',item.label),node('span','category-count',(item.id==='Все'?state.places.length:counts.get(item.id)||0).toLocaleString('ru-RU')));button.addEventListener('click',()=>renderCatalog(item.id));$('catalogFilters').append(button);}renderCatalog();}catch(e){toast('Каталог пока недоступен. Обновите страницу через минуту.');}
 try{state.user=await api('/api/auth/me');}catch(e){if(e.status!==401)toast(e.message);}renderAccount();await loadHistory();}
initialize();








const FEEDBACK_REASONS={not_relevant:'Не подходит',wrong_address:'Неверный адрес',not_found:'Не нашёл нужное',other:'Другое'};
function attachFeedback(message,messageId,saved=null){
 if(message.querySelector('.answer-feedback'))return;
 const box=node('div','answer-feedback'),label=node('span','','Ответ помог?'),up=node('button','feedback-button','👍'),down=node('button','feedback-button','👎'),reason=node('select','feedback-reason'),notice=node('span','feedback-notice');
 up.type=down.type='button';up.setAttribute('aria-label','Полезный ответ');down.setAttribute('aria-label','Неполезный ответ');reason.setAttribute('aria-label','Причина отрицательной оценки');
 const placeholder=node('option','','Причина (необязательно)');placeholder.value='';reason.append(placeholder);for(const [value,text] of Object.entries(FEEDBACK_REASONS)){const option=node('option','',text);option.value=value;reason.append(option);}
 let value=saved,pending=false;
 function render(){up.setAttribute('aria-pressed',String(value?.rating===1));down.setAttribute('aria-pressed',String(value?.rating===-1));reason.classList.toggle('hidden',value?.rating!==-1);reason.value=value?.reason||'';notice.textContent=value?'Спасибо за оценку':'';}
 async function save(rating,why=''){if(pending)return;pending=true;up.disabled=down.disabled=reason.disabled=true;try{value=await api('/api/messages/'+messageId+'/feedback',{method:'PUT',body:JSON.stringify({rating,reason:why})});}catch(e){toast(e.message);}finally{pending=false;up.disabled=down.disabled=reason.disabled=false;render();}}
 up.addEventListener('click',()=>save(1));down.addEventListener('click',()=>save(-1,value?.rating===-1?value.reason:''));reason.addEventListener('change',()=>save(-1,reason.value));box.append(label,up,down,reason,notice);message.append(box);render();
}
let statsRequest=0;
async function loadStats(){
 const request=++statsRequest,content=$('statsContent');content.textContent='Загружаем статистику…';
 try{const data=await api('/api/admin/stats?days='+$('statsDays').value);if(request!==statsRequest)return;content.replaceChildren();
 const percent=x=>x===null?'—':(x*100).toLocaleString('ru-RU',{maximumFractionDigits:1})+'%';
 const seconds=x=>x===null?'—':(x/1000).toLocaleString('ru-RU',{maximumFractionDigits:2})+' с';
 const grid=node('div','stats-grid');for(const [label,value] of [['Вопросы',data.questions],['Ошибки',data.errors+' · '+percent(data.error_rate)],['Пустые выдачи',data.empty_results+' · '+percent(data.empty_rate)],['Медианное время',seconds(data.median_ms)],['Время p95',seconds(data.p95_ms)],['Оценка стоимости',data.cost_rub===null?'Нет тарифов / данных':data.cost_rub.toLocaleString('ru-RU',{maximumFractionDigits:4})+' ₽'],['Полезные ответы',data.positive],['Неполезные ответы',data.negative]]){const card=node('div','stat-card');card.append(node('span','',label),node('strong','',String(value)));grid.append(card);}content.append(grid);
 content.append(node('p','stats-note',`Успешных ответов: ${data.completed}. Остановлено: ${data.interrupted}. Время включает очередь и рассчитывается только для успешных ответов. Доля пустых выдач — среди ${data.searches} успешных вопросов с поиском. p95 — время, в которое уложились 95% успешных ответов.`));
 content.append(node('p','stats-note',`Стоимость рассчитана для ${data.costed_turns} из ${data.questions} вопросов по тарифам на момент запроса; это сумма известной части, без скидок за кеш. Ошибочные и прерванные запросы могут также расходовать средства. Первичная индексация вне диалога в сумму не входит. Метрики собираются с момента установки этой версии.`));
 function table(headers,rows){const wrapper=node('div','stats-table-wrap'),t=node('table','stats-table'),head=node('thead'),hr=node('tr');for(const h of headers){const th=node('th','',h);th.scope='col';hr.append(th);}head.append(hr);t.append(head);const body=node('tbody');for(const row of rows){const tr=node('tr');for(const cell of row)tr.append(node('td','',String(cell)));body.append(tr);}t.append(body);wrapper.append(t);return wrapper;}
 content.append(node('h3','','Запросы по дням · Москва'));if(data.daily.length)content.append(table(['Дата','Вопросы','Ошибки'],data.daily.map(r=>[r.date,r.questions,r.errors])));else content.append(node('p','','За этот период запросов нет.'));
 content.append(node('h3','','Токены'));const components={agent:'Основной агент',reranker:'Проверка релевантности',embedding:'Embeddings'};content.append(table(['Компонент','Входные','Выходные'],Object.entries(data.usage).map(([k,v])=>[components[k]||k,v.input_tokens,v.output_tokens])));
 content.append(node('h3','','Последние оценки'));if(data.feedback.length)content.append(table(['Оценка','Причина','Запрос'],data.feedback.map(r=>[r.rating===1?'👍':'👎',FEEDBACK_REASONS[r.reason]||'—',r.turn_id||'До сбора метрик'])));else content.append(node('p','','Пока нет оценок.'));
 }catch(e){if(request===statsRequest)content.textContent=e.message;}
}
$('statsNav').addEventListener('click',()=>{$('statsDialog').showModal();loadStats();});
$('closeStats').addEventListener('click',()=>{$('statsDialog').close();statsRequest++;});
$('statsDays').addEventListener('change',loadStats);$('refreshStats').addEventListener('click',loadStats);
