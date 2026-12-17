const search=extra.querySelector('[data-extra-search]');
let rows=[...extra.querySelectorAll('table.files tbody tr')];
const sort=extra.querySelector('[data-extra-sort]');
const direction=extra.querySelector('[data-extra-direction]');
const dateNote=extra.querySelector('[data-extra-date-note]');
const tbody=extra.querySelector('.library-list');
const locale=extra.querySelector('.extra-panel').dataset.locale;
const collator=new Intl.Collator(locale,{numeric:true,sensitivity:'base'});
const dateFormat=new Intl.DateTimeFormat(locale);
const numeric=['resolution','size','added','episode'];
let descending=false;
function sortExtra(){
  const key=sort.value;
  const isNumber=numeric.includes(key);
  const dir=descending?-1:1;
  rows.sort((a,b)=>{
    if(grouped&&a.dataset.category!==b.dataset.category)
      return groups.indexOf(a.dataset.category)-groups.indexOf(b.dataset.category);
    const x=a.dataset[key], y=b.dataset[key];
    const emptyX=!x||(isNumber&&x==='0'), emptyY=!y||(isNumber&&y==='0');
    if(emptyX!==emptyY)return emptyX?1:-1;
    if(key==='added'&&a.hasAttribute('data-legacy')!==b.hasAttribute('data-legacy'))
      return a.hasAttribute('data-legacy')?1:-1;
    const order=key==='name'
      ?collator.compare(a.querySelector('.extra-name').textContent,b.querySelector('.extra-name').textContent)
      :isNumber?Number(x)-Number(y):collator.compare(x,y);
    return dir*order||collator.compare(a.dataset.name,b.dataset.name);
  });
  for(const heading of tbody.querySelectorAll('[data-heading]'))heading.remove();
  const cursors=new Map();
  for(const row of rows){
    const date=row.querySelector('[data-extra-date]');
    if(date){
      date.hidden=key!=='added';
      if(!date.hidden&&!date.dataset.formatted){
        date.append(dateFormat.format(Number(row.dataset.added)));
        date.dataset.formatted='1';
      }
    }
    const body=episodes?owners.get(row.dataset.key).querySelector('tbody'):tbody.querySelector('tbody');
    const cursor=cursors.has(body)?cursors.get(body):body.firstElementChild;
    if(row!==cursor)body.insertBefore(row,cursor);
    cursors.set(body,row.nextElementSibling);
  }
  direction.textContent=descending?'↓':'↑';
  direction.title=descending?direction.dataset.desc:direction.dataset.asc;
  direction.setAttribute('aria-label',direction.title);
  if(dateNote)dateNote.hidden=key!=='added'||!rows.some(r=>r.hasAttribute("data-legacy"));
  syncGroups();
}
sort.addEventListener('change',()=>{descending=numeric.includes(sort.value);sortExtra();});
direction.addEventListener('click',()=>{descending=!descending;sortExtra();});
document.addEventListener('click',event=>{
  extra.querySelectorAll('.extra-more[open],.scan-menu[open]').forEach(menu=>{
    if(!menu.contains(event.target))menu.open=false;
  });
});
extra.addEventListener('keydown',event=>{
  const menu=event.target.closest('.extra-more[open],.scan-menu[open]');
  if(menu&&event.key==='Escape'){
    menu.open=false;
    menu.querySelector('summary').focus();
  }
});
const panel=extra.querySelector('.extra-panel');
const words=JSON.parse(panel.dataset.labels);
const filters=[...extra.querySelectorAll('[data-facet]')];
const failures=extra.querySelector('[data-errors]');
const hitsLabel=extra.querySelector('[data-hits]');
const unknown='?';
const timing=new Map();
const kind=panel.dataset.kind;
const storage=kind==='media'?'extra':'library-'+kind;
const api=(resource,params)=>'/api/extra/'+resource+'?'+new URLSearchParams({kind,...params});
// series_browser
function values(fields,key){
  const raw=fields[key];
  if(key==='source')return raw.split(' ');
  if(key==='language'){
    const codes=raw?raw.split(' / '):[];
    if(fields.unknown)codes.push(unknown);
    return codes;
  }
  return [raw||unknown];
}
function rebuildFilters(){
  const fieldsList=episodes?catalog:rows.map(rowFields);
  for(const select of filters){
    const key=select.dataset.facet, chosen=select.value;
    const choices=new Set(fieldsList.flatMap(fields=>values(fields,key)));
    // A disappearing choice must not silently broaden a pending selection.
    if(chosen)choices.add(chosen);
    select.length=1;
    for(const value of [...choices].sort(collator.compare)){
      const label=value===unknown?words.unknown:key==='source'?words[value]:value;
      select.add(new Option(label,value));
    }
    select.value=chosen;
  }
}
function rowFields(row){
  return {...row.dataset,unknown:row.hasAttribute('data-unknown'),failed:row.hasAttribute('data-failed'),
    text:(row.dataset.name+' '+row.querySelector('.extra-name').textContent).toLowerCase()};
}
function filterExtra(preserve=false){
  const q=search.value.toLowerCase().trim();
  try{sessionStorage.setItem(storage+'-query',search.value)}catch(error){}
  if(preserve!==true)closeAsk();
  const chosen=filters.filter(select=>select.value);
  const n=chosen.length+Number(failures.checked);
  extra.querySelector('[data-filter-count]').textContent=n||'';
  const match=fields=>fields&&fields.text.includes(q)&&(!failures.checked||fields.failed)&&
    chosen.every(select=>values(fields,select.dataset.facet).includes(select.value));
  const records=episodes?new Map(catalog.map(r=>[r.key,r])):null;
  let hits=episodes?filterSeasons(match,!!q||!!n):0;
  for(const row of rows){
    row.hidden=!match(episodes?records.get(row.dataset.key):rowFields(row));
    if(!episodes&&!row.hidden)hits++;
    markSelectable(row);
  }
  const total=episodes?catalog.length:rows.length;
  const empty=extra.querySelector('[data-extra-empty]');
  empty.hidden=hits!==0;
  empty.textContent=total?words.no_match:panel.dataset.show==='all'?words.no_video:
    panel.dataset.show==='missing'&&kind!=='media'?words.noneMissing:words.empty;
  extra.querySelector('.library-list').hidden=hits===0;
  extra.querySelector('.extra-bulk').hidden=hits===0;
  hitsLabel.hidden=!q&&!n;
  hitsLabel.textContent=hits+' / '+total;
  if(episodes&&preserve!==true&&ready)scheduleEpisodes();
  syncGroups();
  refresh();
}
extra.querySelector('[data-clear]').addEventListener('click',()=>{
  filters.forEach(select=>select.value='');
  failures.checked=false;
  search.value='';
  filterExtra();
});
extra.querySelector('.extra-filters').addEventListener('change',filterExtra);
search.addEventListener('input',filterExtra);
let ready=false;
// extra_views
try{search.value=sessionStorage.getItem(storage+'-query')||''}catch{}
const previousView=readLocal(lastView);
apply(previousView||{layout:kind==='media'&&readLocal('extra-compact')===1?'compact':'list'});
let restoreLater=episodes&&seasons.some(s=>isExpanded(s)&&!s.querySelector('tr[data-key]'));
function restorePositionOnce(){
  if(restoreLater){restoreLater=false;restorePosition()}
}
if(!restoreLater)restorePosition();
// artwork
// extra_visible

// Measure real batches/windows, never queue time or percentages across unequal stages.
function estimates(){
  const current=new Set();
  for(const label of tbody.querySelectorAll('.live-eta')){
    label.hidden=true;
    const {stage,done,total,at}=label.dataset;
    const sample={done:Number(done),t:Date.parse(at)};
    const age=(Date.now()+clockOffset-sample.t)/1000;
    if(!Number.isFinite(age)||age< -5||age>120||sample.done>=Number(total))continue;
    current.add(stage);
    let history=timing.get(stage)||[];
    const last=history.at(-1);
    if(last&&(sample.t<last.t||sample.done<last.done))history=[];
    if(!history.length||(sample.t>last.t&&sample.done>last.done))history.push(sample);
    history=history.slice(-4);
    timing.set(stage,history);
    if(history.length<3||sample.t-history[0].t<10000)continue;
    const rates=history.slice(1).map((s,i)=>(s.t-history[i].t)/1000/(s.done-history[i].done));
    const lo=Math.min(...rates),hi=Math.max(...rates);
    if(!lo||hi>lo*1.6||age>Math.max(20,2*hi))continue;
    const left=Number(total)-sample.done;
    const low=Math.max(1,Math.floor((left*lo*.85-age)/60));
    const high=Math.ceil((left*hi*1.15-age)/60);
    if(high<=0)continue;
    label.textContent='≈ '+(high===low?high:low+'–'+high)+' min '+words.eta;
    label.hidden=false;
  }
  for(const key of timing.keys())if(!current.has(key))timing.delete(key);
}
function replaceOne(old,row){
  if(!old)return;
  const prev=old.querySelector('.bulk-check'),next=row.querySelector('.bulk-check');
  if(prev&&next&&['start','delete','recreate'].every(k=>prev.dataset[k]===next.dataset[k]))
    next.checked=prev.checked;
  const pick=old.querySelector('select[name=audio_track]');
  const target=row.querySelector('select[name=audio_track]');
  if(pick&&target&&[...target.options].some(o=>o.value===pick.value))target.value=pick.value;
  row.querySelector('.extra-more').open=old.querySelector('.extra-more').open;
  const before=old.querySelector('progress'),after=row.querySelector('progress');
  if(before&&after&&old.dataset.job===row.dataset.job){
    const value=after.value;
    after.value=before.value;
    requestAnimationFrame(()=>requestAnimationFrame(()=>{after.value=value;}));
  }
  if(old.dataset.stamp===row.dataset.stamp){
    const image=old.querySelector('.extra-preview img');
    if(image){
      const host=hostOf(row);
      host.append(image);
      host.title=hostOf(old).title;
      host.dataset.source=hostOf(old).dataset.source||'none';
    }
  }
  forget(old);
  if(old.dataset.status!==row.dataset.status)row.classList.add('updated');
  old.replaceWith(row);
}
const stale=panel.querySelector('[data-stale]');
stale.onclick=()=>autoReload('extra',storePosition);
let versionTag,clockOffset=0;
async function readRows(keys){
  const url=new URL('/api/extra/rows',location.origin);
  url.searchParams.set('show',panel.dataset.show);
  url.searchParams.set('kind',kind);
  if(episodes){
    url.searchParams.set('stamp',panel.dataset.stamp);
    if(!keys.length){
      const ids=new Set(rows.map(r=>r.dataset.key));
      for(const season of seasons){
        if(!season.hidden&&isExpanded(season))for(const r of season.records)ids.add(r.key);
      }
      if(ids.size<=160)url.searchParams.set('watch',[...ids].join(',')||'-');
    }
  }
  if(keys.length)url.searchParams.set('ids',keys.join(','));
  const headers=!keys.length&&versionTag?{'If-None-Match':versionTag}:{};
  const response=await fetch(url,{headers,cache:'no-store',signal:AbortSignal.timeout(12000)});
  const serverTime=Date.parse(response.headers.get('Date'));
  if(Number.isFinite(serverTime))clockOffset=serverTime-Date.now();
  if(response.status===304)return null;
  if(!response.ok)throw Error('Extra');
  const data=await response.json();
  if(data.context!==panel.dataset.context){
    closeAsk();
    stale.hidden=false;
    for(const control of panel.querySelectorAll('form[method="post"] :is(button,input,select)'))control.disabled=true;
    if(!drawer.open&&!views.open&&!extra.querySelector('.bulk-check:checked,.extra-more[open],.scan-menu[open]'))
      autoReload('extra',storePosition);
    return null;
  }
  data.tag=response.headers.get('ETag');
  return data;
}
async function updateRows(){
  const revision=folderRevision;
  const data=await readRows([]);
  if(!data){panel.querySelector('[data-offline]').hidden=true;estimates();return}
  const before=document.activeElement;
  const rebuild=episodes&&typeof data.tree==='string';
  if(rebuild){replaceTree(data.tree);panel.dataset.stamp=data.stamp}
  const existing=new Map(rows.map(row=>[row.dataset.key,row]));
  const keys=Object.keys(data.versions).filter(id=>!episodes||existing.has(id)||
    (owners.has(id)&&isExpanded(owners.get(id))&&!owners.get(id).hidden));
  const changed=keys.filter(key=>existing.get(key)?.dataset.rev!==data.versions[key]);
  const pending=new Map();
  for(let i=0;i<changed.length;i+=60){
    const batch=changed.slice(i,i+60);
    const fresh=await readRows(batch);
    if(!fresh)return;
    if(episodes&&fresh.stamp!==data.stamp){versionTag=null;return false}
    for(const id of batch){
      const template=document.createElement('template');
      template.innerHTML=fresh.rows[id]||'';
      const row=template.content.querySelector('tr');
      if(!row||row.dataset.key!==id){versionTag=null;return false}
      if(row.dataset.rev!==data.versions[id])data.tag=null;
      pending.set(id,row);
    }
  }
  for(const [key,count] of Object.entries(data.counts))
    extra.querySelector('.extra-stat.'+key+' strong').textContent=count;
  panel.querySelector('[data-file-count]').textContent=(panel.dataset.show==='all'?words.files:words.count)
    .replace('{shown}',data.counts[panel.dataset.show]).replace('{total}',data.counts.all);
  const share=Math.round(100*data.coverage/(data.counts.all||1));
  panel.querySelector('[data-share]').textContent=share+'%';
  panel.querySelector('meter').value=share;
  panel.querySelector('[data-offline]').hidden=true;
  if(episodes&&revision!==folderRevision){versionTag=null;return false}
  if(rebuild||pending.size||keys.length!==rows.length){
    const focused=rebuild&&document.activeElement===document.body?before:document.activeElement;
    const focusedKey=focused.closest('tr')?.dataset.key;
    const control=['.extra-title','.extra-more>summary','.bulk-check','select[name=audio_track]','.extra-primary a',
      '.extra-primary form button'].find(s=>focused.matches(s));
    for(const [key,row] of existing){
      const removed=!Object.hasOwn(data.versions,key);
      if((removed||pending.has(key))&&row.querySelector('.bulk-check:checked'))closeAsk();
      if(removed){forget(row);row.remove()}
    }
    const oldOpen=existing.get(openKey);
    for(const [key,row] of pending)replaceOne(existing.get(key),row);
    rows=keys.map(key=>pending.get(key)||existing.get(key));
    rebuildFilters();
    sortExtra();
    filterExtra(true);
    for(const row of pending.values())visibility.observe(row);
    syncDrawer();
    const updated=pending.get(openKey);
    if(updated&&drawer.open&&(updated.dataset.job!==oldOpen?.dataset.job||updated.dataset.status!==oldOpen?.dataset.status))
      loadHistory();
    if(focusedKey&&control){
      const focusRow=rows.find(row=>row.dataset.key===focusedKey&&!row.hidden);
      if(focusRow)focusRow.querySelector(control)?.focus({preventScroll:true});
    }
  }
  if(episodes){
    for(const season of seasons)season.querySelector('[data-loading]').hidden=true;
    if(pending.size){document.dispatchEvent(new CustomEvent('subsynq:rows'));restorePositionOnce()}
  }
  versionTag=data.tag;
  estimates();
}
let failuresInRow=0,folderRevision=0,updating=false,again=false,timer;
function requestUpdate(){
  folderRevision++;
  if(updating){again=true;return}
  clearTimeout(timer);
  timer=setTimeout(poll,45);
}
async function poll(){
  updating=true;
  let retry=false;
  try{
    if(!document.hidden&&stale.hidden){retry=(await updateRows())===false;failuresInRow=0}
  }catch(error){
    panel.querySelector('[data-offline]').hidden=false;
    failuresInRow++;versionTag=null;
    for(const waiting of list.querySelectorAll('[data-loading]:not([hidden])')){
      waiting.hidden=true;
      waiting.parentElement.querySelector('[data-load-retry]').hidden=false;
    }
    timing.clear();
    estimates();
  }
  const working=Number(extra.querySelector('.extra-stat.working strong').textContent);
  const base=working?5000:15000;
  updating=false;
  if(again){again=false;versionTag=null;requestUpdate();return}
  timer=setTimeout(poll,retry?1500:Math.min(60000,base*2**Math.min(4,failuresInRow)));
}
estimates();
timer=setTimeout(poll,Number(extra.querySelector('.extra-stat.working strong').textContent)?5000:15000);
ready=true;
installFolders();
