// Visible rows only. Release decoded pictures when they leave the viewport.
const visibleRows=new Set();
let fetching=false,reviewing=false,busyDelay=3000;
function releasePreview(row){
  const image=row.querySelector('.extra-preview img');
  if(image){URL.revokeObjectURL(image.src);image.remove()}
}
function forget(row){
  visibility.unobserve(row);
  visibleRows.delete(row);
  releasePreview(row);
}
async function previews(){
  if(fetching||document.hidden||layout==='compact')return;
  fetching=true;
  let delay=0;
  try{
    while(!document.hidden&&layout!=='compact'){
      const row=[...visibleRows].find(r=>!r.hidden&&!r.dataset.unavailable&&!r.querySelector('.extra-preview img'));
      if(!row)break;
      try{
        const response=await fetch(api('thumb',{ids:row.dataset.key}),{signal:AbortSignal.timeout(9000)});
        if(response.status===503){delay=busyDelay=Math.min(60000,busyDelay*2);break}
        busyDelay=3000;
        if(!response.ok||response.headers.get('Content-Type')!=='image/jpeg'){
          row.dataset.unavailable='1';continue;
        }
        const blob=await response.blob();
        if(!visibleRows.has(row)||row.hidden||layout==='compact'||!row.isConnected)continue;
        const img=new Image();
        img.alt='';img.decoding='async';
        img.src=URL.createObjectURL(blob);
        img.onerror=()=>{row.dataset.unavailable='1';releasePreview(row)};
        row.querySelector('.extra-preview').append(img);
      }catch{delay=12000;break}
    }
  }finally{
    if(delay)setTimeout(()=>{fetching=false;previews()},delay);
    else fetching=false;
  }
}
async function reviews(){
  if(reviewing||document.hidden)return;
  reviewing=true;
  let delay=0;
  try{
    while(!document.hidden){
      const batch=[...visibleRows].filter(r=>!r.hidden&&r.querySelector('.review-label[hidden]')).slice(0,24);
      if(!batch.length)break;
      const response=await fetch(api('reviews',{ids:batch.map(r=>r.dataset.key).join(',')}),
        {signal:AbortSignal.timeout(10000)});
      if(!response.ok)throw Error();
      const data=await response.json();
      for(const row of batch){
        const result=data[row.dataset.key];
        const label=row.querySelector('.review-label');
        const state=result&&String(result.job)===row.dataset.job&&['approved','uncertain'].includes(result.state)
          ?result.state:'unrated';
        label.dataset.review=state;
        label.textContent=words[state];
        label.hidden=false;
        if(row.dataset.key===openKey)describe(row);
      }
    }
  }catch{delay=15000}
  finally{
    if(delay)setTimeout(()=>{reviewing=false;reviews()},delay);
    else reviewing=false;
  }
}
const visibility=new IntersectionObserver(entries=>{
  for(const entry of entries){
    const row=entry.target;
    if(entry.isIntersecting&&row.isConnected&&!row.hidden)visibleRows.add(row);
    else{visibleRows.delete(row);releasePreview(row)}
  }
  previews();reviews();
});
document.addEventListener('visibilitychange',()=>{previews();reviews()});
for(const button of modes)button.addEventListener('click',()=>{
  if(layout==='compact')visibleRows.forEach(releasePreview);
  else previews();
});
for(const row of rows)visibility.observe(row);
