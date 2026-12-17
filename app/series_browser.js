// A closed season needs only searchable fields. Forms, tracks and pictures can wait.
const episodes=kind==='episode';
const list=panel.querySelector('.library-list');
const owners=new Map();
let seasons=[],catalog=[];
const expandedKey=storage+'-expanded';
function isExpanded(season){
  return !!season&&season.open&&season.closest('.series-group').open;
}
function rememberFolders(){
  if(!episodes)return;
  try{
    sessionStorage.setItem(expandedKey,JSON.stringify(
      [...list.querySelectorAll('details[data-series][open],details[data-season][open]')]
        .map(n=>n.dataset.season?'e'+n.dataset.season:'s'+n.dataset.series)));
  }catch{}
}
function indexSeasons(){
  if(!episodes)return;
  owners.clear();
  seasons=[...list.querySelectorAll('.season-group')];
  let expanded=new Set();
  try{expanded=new Set(JSON.parse(sessionStorage.getItem(expandedKey)||'[]'))}catch{}
  for(const series of list.querySelectorAll('.series-group')){
    if(expanded.has('s'+series.dataset.series))series.open=true;
  }
  catalog=[];
  for(const season of seasons){
    if(expanded.has('e'+season.dataset.season))season.open=true;
    const prefix=season.dataset.season.toLowerCase().replace('␟',' ')+' ';
    season.records=JSON.parse(season.dataset.index).map(([key,name,code,quality,language,format,source,unknown,failed])=>{
      const record={key,quality,language,format,source,unknown,failed,
        text:prefix+code.toLowerCase()+' '+name.toLowerCase()+' '+name.toLowerCase().replace(/[._-]+/g,' ')};
      owners.set(key,season);
      catalog.push(record);
      return record;
    });
    season.removeAttribute('data-index');
  }
}
function filterSeasons(match,filtered){
  let total=0;
  const counts=new Map();
  for(const season of seasons){
    const hits=season.records.filter(match).length;
    season.hidden=!hits;
    const series=season.closest('.series-group');
    counts.set(series,(counts.get(series)||0)+hits);
    counts.set(season,hits);
    total+=hits;
  }
  for(const [folder,n] of counts){
    folder.hidden=!n;
    const summary=folder.querySelector(':scope > summary small');
    if(!summary.dataset.summary)summary.dataset.summary=summary.textContent;
    summary.textContent=filtered?n+' '+words.matches:summary.dataset.summary;
  }
  return total;
}
function markSelectable(row){
  const box=row.querySelector('.bulk-check');
  if(!box)return;
  box.disabled=row.hidden||(episodes&&!isExpanded(owners.get(row.dataset.key)));
  if(box.disabled&&box.checked){box.checked=false;closeAsk()}
}
function replaceTree(html){
  rememberFolders();
  const summary=document.activeElement.closest('.series-group>summary,.season-group>summary');
  const folder=summary?.parentElement.dataset;
  for(const header of list.querySelectorAll('.art-group'))forget(header);
  list.innerHTML=html;
  observeHeaders();
  indexSeasons();
  for(const row of rows){
    const season=owners.get(row.dataset.key);
    if(season)season.querySelector('tbody').append(row);
    else{
      if(row.querySelector('.bulk-check:checked'))closeAsk();
      forget(row);
    }
  }
  rows=rows.filter(row=>owners.has(row.dataset.key));
  if(folder){
    const target=folder.season?seasons.find(s=>s.dataset.season===folder.season):
      [...list.querySelectorAll('.series-group')].find(s=>s.dataset.series===folder.series);
    target?.querySelector('summary').focus({preventScroll:true});
  }
  for(const node of list.querySelectorAll('.series-group[open],.season-group[open]'))node.restoring=true;
}
function syncFolders(){
  rememberFolders();
  closeAsk();
  const unloaded=[];
  for(const row of rows){
    markSelectable(row);
    if(!isExpanded(owners.get(row.dataset.key))){
      forget(row);
      row.remove();
      unloaded.push(row);
    }
  }
  if(unloaded.length)rows=rows.filter(row=>row.isConnected);
  refresh();
  scheduleEpisodes();
}
function scheduleEpisodes(){
  const existing=new Set(rows.map(r=>r.dataset.key));
  let needsRows=false;
  for(const season of seasons){
    const waiting=isExpanded(season)&&!season.hidden&&season.records.some(r=>!existing.has(r.key));
    season.querySelector('[data-loading]').hidden=!waiting;
    season.querySelector('[data-load-retry]').hidden=true;
    needsRows=needsRows||waiting;
  }
  if(needsRows){
    versionTag=null;
    requestUpdate();
  }
}
function installFolders(){
  if(!episodes)return;
  list.addEventListener('toggle',event=>{
    if(event.target.restoring&&event.target.open){delete event.target.restoring;return}
    if(event.target.matches('.season-group,.series-group'))syncFolders();
  },true);
  list.addEventListener('click',event=>{
    if(event.target.matches('[data-load-retry]'))scheduleEpisodes();
  });
  scheduleEpisodes();
}
indexSeasons();
