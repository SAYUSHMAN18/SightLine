"use strict";
const el=id=>document.getElementById(id);
function field(parent, label, type) {
  const wrap=document.createElement("label"), input=document.createElement("input");
  wrap.textContent=label;input.type=type;input.required=true;
  if(type==="file") input.accept="image/png,image/jpeg,image/webp";else input.maxLength=200;
  wrap.append(input);parent.append(wrap);return input;
}
const packs=Array.from({length:4},(_,i)=>{
  const box=document.createElement("fieldset"),legend=document.createElement("legend");
  legend.textContent=i===0?"Target package":"Competitor "+i;box.append(legend);el("packs").append(box);
  return {name:field(box,"Product name","text"),brand:field(box,"Brand","text"),file:field(box,"Package artwork","file")};
});
async function api(path,method="GET",data) {
  const binary=data instanceof Uint8Array;
  const res=await fetch("/v2/shelf/organizations/"+encodeURIComponent(el("org").value.trim())+path,{method,
    headers:{Authorization:"Bearer "+el("token").value.trim(),"Content-Type":binary?"application/octet-stream":"application/json"},
    body:binary?data:JSON.stringify(data)});
  const obj=await res.json(); if(!res.ok) throw Error(typeof obj.detail==="string"?obj.detail:JSON.stringify(obj.detail));
  return obj;
}
async function artwork(file) {
  if(file.size>10000000) throw Error("Choose artwork under 10 MB.");
  const bitmap=await createImageBitmap(file),scale=Math.min(1,512/Math.max(bitmap.width,bitmap.height));
  const c=document.createElement("canvas");c.width=Math.max(1,Math.round(bitmap.width*scale));c.height=Math.max(1,Math.round(bitmap.height*scale));
  const ctx=c.getContext("2d");ctx.fillStyle="white";ctx.fillRect(0,0,c.width,c.height);ctx.drawImage(bitmap,0,0,c.width,c.height);bitmap.close();
  const rgba=ctx.getImageData(0,0,c.width,c.height).data,rgb=new Uint8Array(c.width*c.height*3);
  for(let i=0,j=0;i<rgba.length;i+=4,j+=3)rgb.set(rgba.subarray(i,i+3),j);
  return api("/pack-assets?width="+c.width+"&height="+c.height,"POST",rgb);
}
let busy=false;
async function run(fn) {
  if(busy)return;busy=true;el("status").textContent="Working…";
  try{el("status").textContent=await fn();}catch(e){el("status").textContent=e.message;}finally{busy=false;}
}
el("create").onsubmit=e=>{e.preventDefault();run(async()=>{
  const ids=[];
  for(const pack of packs){
    const asset=await artwork(pack.file.files[0]);
    const p=await api("/products","POST",{name:pack.name.value,brand:pack.brand.value,...asset});ids.push(p.id);
  }
  const study=await api("/studies","POST",{name:el("title").value,quality_policy:{policy_version:"behavior-only-1",minimum_confidence:1,maximum_uncertainty_x:0,maximum_uncertainty_y:0, maximum_gap_ms:1,minimum_visit_ms:1}});
  el("study").value=study.id;el("target").value=ids[0];
  for(let i=0;i<4;i++)await api("/studies/"+study.id+"/products","POST",{product_id:ids[i],position:i+1});
  await api("/studies/"+study.id,"PATCH",{status:"active"});return "Published. Create one invitation per participant.";
});};
el("invite").onclick=()=>run(async()=>{
  const file=el("redesign").files[0];
  const redesign=file?(await artwork(file)).image_sha256:null;
  const i=await api("/studies/"+encodeURIComponent(el("study").value)+"/invitations","POST",{target:el("target").value,redesign});
  el("link").href=i.link;el("link").textContent=new URL(i.link,location.origin).href;return "Private invitation ready.";
});
el("report").onclick=()=>run(async()=>{
  const r=await api("/studies/"+encodeURIComponent(el("study").value)+"/behavior-report");el("results").replaceChildren();
  for(const s of r.revisions){
    const h=document.createElement("h3"),p=document.createElement("p");
    h.textContent=s.products.find(x=>x.id===s.target).name+" · "+s.arm+" · "+(s.experiment||s.revision).slice(0,8);
    p.textContent=s.correct_selections+" of "+s.completed+" participants selected the target. Median correct search time: "+(s.median_correct_search_ms===null?"unavailable":(s.median_correct_search_ms/1000).toFixed(2)+" s")+". Exact target brand recalls: "+(s.exact_target_brand_recall??"unavailable")+".";
    el("results").append(h,p);
    for(const product of s.products){const row=document.createElement("div");row.textContent=product.name+" — "+(s.selection_counts[product.id]||0)+" selections";el("results").append(row);}
  }
  if(!r.revisions.length)el("results").textContent="No completed responses.";
  for(const a of r.participation){
    const row=document.createElement("p");
    row.textContent=a.arm+" · "+a.revision.slice(0,8)+" · "+a.issued+" invited, "+a.consented+" consented, "+a.completed+" completed, "+a.withdrawn+" withdrawn.";
    el("results").append(row);
  }
  for(const comparison of r.comparisons){
    const row=document.createElement("p"),pct=v=>(100*v).toFixed(1);
    row.textContent="Redesign minus original · "+comparison.experiment.slice(0,8)+": "+pct(comparison.correct_selection_difference)+
      " percentage points for correct selections among completers (95% interval "+comparison.newcombe_95.map(pct).join(" to ")+"). "+
      comparison.completed_by_arm.original+" original and "+comparison.completed_by_arm.redesign+" redesign completions across all shelf positions.";
    el("results").append(row);
  }
  return "Report refreshed.";
});
el("print").onclick=()=>window.print();
async function directory(method,body){
  const res=await fetch("/v2/shelf/organizations",{method,headers:{Authorization:"Bearer "+el("token").value.trim(),"Content-Type":"application/json"},body:JSON.stringify(body)});
  const obj=await res.json();if(!res.ok)throw Error(typeof obj.detail==="string"?obj.detail:"Check your workspace settings.");return obj;
}
el("newOrg").onclick=()=>run(async()=>{
  const org=await directory("POST",{name:el("orgName").value,slug:el("slug").value});el("org").value=org.id;return "Workspace created.";
});
el("list").onclick=()=>run(async()=>{
  const result=await directory("GET");const options=result.organizations.map(o=>{const opt=document.createElement("option");opt.value=o.id;opt.label=o.name;return opt;});
  el("organizations").replaceChildren(...options);
  if(options.length===1)el("org").value=options[0].value;
  return options.length+" workspace(s) available.";
});
