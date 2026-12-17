// Visible rows and visible group headers share a single, cancellable request queue.
const visibleRows=new Set(), artItems=new Set(), artRequests=new Map();
const protectedEpisodes=episodes&&panel.dataset.shield==='1';
const artText=(sv,en)=>locale==='en'?en:sv;
const names={local:artText('Lokal bild','Local image'),video:artText('Videobild','Video frame'),
  hidden:artText('Spoilerskydd','Spoiler protection'),none:artText('Ingen säker bild','No verified image'),
  emby:'Emby',sonarr:'Sonarr',radarr:'Radarr',tmdb:'TMDB',
  busy:artText('Väntar på bild','Waiting for image')};
const levelOf=r=>r.dataset.level||({episode:'episode',media:'extra',movie:'movie'})[kind];
const hostOf=r=>r.matches('.art-group')?r:r.querySelector('.extra-preview');
const blocked=r=>protectedEpisodes&&levelOf(r)==='episode';
let fetching=false,reviewing=false,busyDelay=3000;
function releasePreview(row){
  artRequests.get(row)?.abort();
  const host=hostOf(row),image=host?.querySelector('img');
  if(image){URL.revokeObjectURL(image.src);image.remove()}
  if(host){delete host.dataset.source;host.removeAttribute('title')}
  delete row.dataset.unavailable;
}
function forget(row){
  visibility.unobserve(row);
  visibleRows.delete(row);
  artItems.delete(row);
  releasePreview(row);
}
function credit(source){
  return source?.startsWith('series-')?artText('Serieomslag','Series poster')+' · '+names[source.slice(7)]:
    names[source]||names.none;
}
function updateCredit(row,source){
  const host=hostOf(row);
  host.dataset.source=source;
  host.title=credit(source);
  if(drawer.open&&row.dataset.key===openKey)drawer.querySelector('[data-art-credit]').textContent=credit(source);
  if(row.dataset.art)row.closest('details').querySelector('[data-group-credit]').textContent=credit(source);
}
async function requestArt(row,refresh=false){
  if(blocked(row)){updateCredit(row,'hidden');return}
  const controller=new AbortController();
  artRequests.set(row,controller);
  const params=new URLSearchParams({kind,id:row.dataset.art||row.dataset.key,level:levelOf(row),
    size:layout==='cards'?'card':'small'});
  const options={signal:AbortSignal.any([controller.signal,AbortSignal.timeout(8500)]),cache:'no-store'};
  if(refresh){
    params.set('token',bulkBar.querySelector('[name=token]').value);
    options.method='POST';options.body=params;
  }
  try{
    const response=await fetch(refresh?'/api/art/refresh':'/api/art?'+params,options);
    if(!row.isConnected||controller.signal.aborted)return;
    if(response.status===503){updateCredit(row,'busy');return 'busy'}
    const source=response.headers.get('X-Art-Source')||'none';
    updateCredit(row,source);
    if(!response.ok||response.headers.get('Content-Type')!=='image/jpeg'){
      row.dataset.unavailable='1';return;
    }
    const blob=await response.blob();
    if(controller.signal.aborted||layout==='compact'||!row.isConnected||!artItems.has(row))return;
    const img=new Image();
    img.alt='';img.decoding='async';img.src=URL.createObjectURL(blob);
    img.onerror=()=>{URL.revokeObjectURL(img.src);img.remove();row.dataset.unavailable='1'};
    hostOf(row).append(img);
  }catch(error){if(!controller.signal.aborted)return 'busy'}
  finally{if(artRequests.get(row)===controller)artRequests.delete(row)}
}
async function previews(){
  if(fetching||document.hidden||layout==='compact')return;
  fetching=true;
  let delay=0;
  try{
    while(!document.hidden&&layout!=='compact'){
      const row=[...artItems].find(r=>r.isConnected&&!r.hidden&&!blocked(r)&&!r.dataset.unavailable&&
        !artRequests.has(r)&&!hostOf(r).querySelector('img'));
      if(!row)break;
      if(await requestArt(row)==='busy'){delay=busyDelay;busyDelay=Math.min(60000,busyDelay*2);break}
      busyDelay=3000;
    }
  }finally{
    if(delay)setTimeout(()=>{fetching=false;previews()},delay);
    else fetching=false;
  }
}
function reloadArt(row){
  if(!row||blocked(row))return;
  releasePreview(row);
  updateCredit(row,'busy');
  requestArt(row,true).then(result=>{
    if(result==='busy')setTimeout(previews,6000);
    else previews();
  });
}
function artInfo(row){
  const content=node('div','','art-info'),note=node('span','','muted');
  note.setAttribute('aria-live','polite');
  const reload=node('button',artText('Hämta om bild','Refresh picture'),'small-button');
  reload.type='button';
  reload.hidden=blocked(row)||layout==='compact';
  if(row.dataset.art){
    note.dataset.groupCredit='';
    reload.onclick=()=>reloadArt(row);
  }else{
    note.dataset.artCredit='';
    reload.onclick=()=>reloadArt(rows.find(r=>r.dataset.key===openKey));
  }
  content.append(note,reload);
  return content;
}
function drawerArt(row){
  const area=drawer.querySelector('[data-art-info]');
  area.replaceChildren(artInfo(row));
  area.querySelector('[data-art-credit]').textContent=blocked(row)?names.hidden:layout==='compact'?
    artText('Bilder dolda i kompakt vy','Images hidden in compact view'):
    credit(hostOf(row).dataset.source||'busy');
}
function observeHeaders(){
  if(!episodes)return;
  for(const header of list.querySelectorAll('.art-group')){
    const summary=header.closest('summary');
    summary.after(artInfo(header));
    visibility.observe(header);
  }
}
function artModeChanged(){
  for(const item of artItems)releasePreview(item);
  for(const button of list.querySelectorAll('.art-info button'))button.hidden=layout==='compact';
  previews();
}
