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
    if(entry.isIntersecting&&row.isConnected&&!row.hidden){
      if(!row.dataset.art)visibleRows.add(row);
      artItems.add(row);
    }else{
      visibleRows.delete(row);artItems.delete(row);releasePreview(row);
    }
  }
  previews();reviews();
});
document.addEventListener('visibilitychange',()=>{previews();reviews()});
observeHeaders();
for(const row of rows)visibility.observe(row);
