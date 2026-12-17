// One set of rows and forms serves all three layouts. Store preferences, never selected files.
const groups=['trailers','bonus','versions','other'];
const groupButton=extra.querySelector('[data-group]');
const views=extra.querySelector('.view-dialog');
const drawer=extra.querySelector('.extra-drawer');
const modes=[...extra.querySelectorAll('[data-layout-mode],.extra-compact')];
const historyBox=drawer.querySelector('[data-history]');
const viewIndex=storage+'-views-v1';
const lastView=storage+'-preferences-v1';
const positionKey=storage+'-position-'+panel.dataset.show;
let layout='list',grouped=false;
function node(tag,text,style){
  const n=document.createElement(tag);
  if(text!=null)n.textContent=text;
  if(style)n.className=style;
  return n;
}
function readLocal(name){
  try{return JSON.parse(localStorage.getItem(name))}catch{return null}
}
function preferences(){
  return {layout,grouped,order:sort.value,descending,errors:failures.checked,
    facets:Object.fromEntries(filters.map(s=>[s.dataset.facet,s.value]))};
}
function remember(){
  try{localStorage.setItem(lastView,JSON.stringify(preferences()))}catch{}
}
function setMode(mode){
  layout=['list','cards','compact'].includes(mode)?mode:'list';
  for(const key of ['cards','compact'])extra.classList.toggle(key,layout===key);
  if(ready)artModeChanged();
  for(const button of modes)
    button.setAttribute('aria-pressed',String((button.dataset.layoutMode||'compact')===layout));
}
function syncGroups(){
  groupButton.setAttribute('aria-pressed',String(grouped));
  for(const header of tbody.querySelectorAll('[data-heading]'))header.remove();
  if(!grouped)return;
  const sections=new Map();
  for(const row of rows){
    if(row.hidden)continue;
    const body=row.parentElement;
    if(!sections.has(body))sections.set(body,new Map());
    const categories=sections.get(body);
    const key=row.dataset.category;
    if(!categories.has(key))categories.set(key,[]);
    categories.get(key).push(row);
  }
  for(const categories of sections.values()){
    for(const [key,members] of categories){
      const heading=node('tr');
      heading.dataset.heading=key;
      const cell=node('th',words[key]+' · '+members.length);
      cell.colSpan=2;
      heading.append(cell);
      members[0].before(heading);
    }
  }
}
function apply(view){
  setMode(view.layout);
  grouped=view.grouped===true;
  if([...sort.options].some(o=>o.value===view.order)){
    sort.value=view.order;
    descending=view.descending===true;
  }
  if(typeof view.query==='string')search.value=view.query.slice(0,250);
  failures.checked=view.errors===true;
  rebuildFilters();
  for(const select of filters){
    const value=view.facets?.[select.dataset.facet]||'';
    if(typeof value!=='string')continue;
    if(value&&![...select.options].some(o=>o.value===value))
      select.add(new Option(value===unknown?words.unknown:value,value));
    select.value=value;
  }
  sortExtra();
  filterExtra();
}
function renderViews(){
  const area=views.querySelector('[data-saved]');
  area.replaceChildren();
  const saved=readLocal(viewIndex);
  if(!Array.isArray(saved))return;
  for(const view of saved){
    if(!view||typeof view.name!=='string')continue;
    const line=node('div');
    const use=node('button',view.name);
    use.onclick=()=>{apply(view);remember();views.close()};
    const remove=node('button','×');
    remove.setAttribute('aria-label',words.remove+' · '+view.name);
    remove.onclick=()=>{
      if(writeViews(saved.filter(v=>v!==view)))renderViews();
    };
    line.append(use,remove);
    area.append(line);
  }
}
const notice=views.querySelector('[data-notice]');
function writeViews(next){
  try{localStorage.setItem(viewIndex,JSON.stringify(next));notice.textContent='';return true}
  catch{notice.textContent=words.storage_error;return false}
}
views.querySelector('[data-save]').onsubmit=e=>{
  e.preventDefault();
  const input=e.target.querySelector('input'),name=input.value.trim();
  if(!name)return;
  const previous=readLocal(viewIndex);
  const saved=Array.isArray(previous)?previous.filter(v=>v?.name!==name):[];
  if(saved.length>=12){notice.textContent=words.full;return}
  saved.push({...preferences(),name,query:search.value});
  if(writeViews(saved)){
    input.value='';
    notice.textContent=words.saved;
    renderViews();
  }
};
views.querySelector('[data-reset]').onclick=()=>{
  apply({layout:'list',order:episodes?'episode':'name',query:''});remember();views.close();
};
extra.querySelector('[data-views]').onclick=()=>{
  notice.textContent='';renderViews();views.showModal();
};
for(const dialog of [drawer,views]){
  dialog.querySelector('[data-close]').onclick=()=>dialog.close();
  dialog.addEventListener('click',e=>{
    if(e.target!==dialog)return;
    const b=dialog.getBoundingClientRect();
    if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)dialog.close();
  });
}
for(const button of modes)button.onclick=()=>{
  const mode=button.dataset.layoutMode||'compact';
  setMode(layout==='compact'&&mode==='compact'?'list':mode);
  remember();
};
groupButton.onclick=()=>{grouped=!grouped;sortExtra();remember()};
extra.querySelector('.extra-tools').addEventListener('change',remember);
direction.addEventListener('click',remember);
extra.querySelector('[data-clear]').addEventListener('click',remember);
function storePosition(){
  try{sessionStorage.setItem(positionKey,String(scrollY))}catch{}
}
window.addEventListener('pagehide',storePosition);
extra.addEventListener('submit',storePosition);
function restorePosition(){
  try{
    const top=Number(sessionStorage.getItem(positionKey));
    if(top>0)requestAnimationFrame(()=>scrollTo({top,behavior:'instant'}));
  }catch{}
}

// The drawer contains read-only information. All mutation forms remain in the row.
let historyRequest;
let openKey;
function clock(ms){
  const seconds=Math.round(ms/1000);
  return Math.floor(seconds/60)+':'+String(seconds%60).padStart(2,'0');
}
function entry(job){
  const card=node('article');
  const stamp=new Date(job.created);
  card.append(node('strong','#'+job.id+' · '+job.status));
  if(!isNaN(stamp))card.append(node('small',stamp.toLocaleString(locale)));
  card.append(node('p',job.elapsed==null?words.time_missing:words.time+' · '+clock(job.elapsed)));
  if(job.hardware||job.models.length)
    card.append(node('p',[job.hardware,...job.models].filter(Boolean).join(' · ')));
  if(job.error)card.append(node('p',job.error,'history-error'));
  if(job.report){
    const link=node('a',words.report);
    link.href='/report?job='+encodeURIComponent(job.id);
    card.append(link);
  }
  return card;
}
async function loadHistory(before){
  historyRequest?.abort();
  const request=historyRequest=new AbortController();
  if(!before)historyBox.replaceChildren();
  const pending=node('p',words.loading);
  historyBox.append(pending);
  try{
    const params=new URLSearchParams({kind,ids:openKey});
    if(before)params.set('before',before);
    const response=await fetch('/api/extra/history?'+params,{signal:AbortSignal.any([request.signal,AbortSignal.timeout(10000)])});
    if(!response.ok)throw Error();
    const data=await response.json();
    if(request!==historyRequest)return;
    if(!data.jobs.length&&!before)historyBox.append(node('p',words.no_jobs));
    for(const job of data.jobs)historyBox.append(entry(job));
    if(data.before){
      const more=node('button',words.earlier);
      more.onclick=()=>{more.remove();loadHistory(data.before)};
      historyBox.append(more);
    }
  }catch{
    if(request!==historyRequest||request.signal.aborted)return;
    const retry=node('button',words.retry);
    const error=node('p',words.load_error);
    retry.onclick=()=>{error.remove();retry.remove();loadHistory(before)};
    historyBox.append(error,retry);
  }finally{pending.remove()}
}
function describe(row){
  drawer.querySelector('h2').textContent=[row.dataset.code,row.querySelector('.extra-name').textContent].filter(Boolean).join(' · ');
  const file=drawer.querySelector('[data-file]');
  const state=row.querySelector('.extra-state').innerText;
  file.replaceChildren(node('p',state),row.querySelector('.track-details').cloneNode(true));
}
extra.addEventListener('click',e=>{
  const target=e.target.closest('[data-open]');
  if(!target)return;
  const row=target.closest('tr');
  openKey=row.dataset.key;
  describe(row);
  drawerArt(row);
  drawer.showModal();
  drawer.scrollTop=0;
  loadHistory();
});
drawer.addEventListener('close',()=>{historyRequest?.abort();openKey=null});
function syncDrawer(){
  if(!drawer.open)return;
  const row=rows.find(r=>r.dataset.key===openKey);
  if(!row||row.hidden){drawer.close();return}
  describe(row);
}
