"use strict";

const el = id => document.getElementById(id);
const root = "/api/creative/v1/organizations";
let token = "", busy = false, revisionData, videoUrl, refreshTimer;
const status = (message, kind="") => {
  el("status").textContent = message;
  el("status").className = "toast" + (kind ? " "+kind : "");
};
const orgPath = () => root + "/" + el("org").value + "/campaigns";
const campaignPath = () => orgPath() + "/" + el("campaign").value;

async function request(path, options = {}) {
  const headers = new Headers(options.headers);
  headers.set("Authorization", "Bearer " + token);
  const response = await fetch(path, {...options, headers});
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = Array.isArray(body.detail) ? body.detail.map(value => value.msg).join(". ") : body.detail;
    throw new Error(detail || "Request failed (" + response.status + ")");
  }
  return response;
}
async function json(path, body) {
  const options = body === undefined ? {} : {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
  };
  return (await request(path,options)).json();
}
function options(id, entries, placeholder) {
  const select = el(id), previous = select.value;
  select.replaceChildren();
  if (placeholder) select.add(new Option(placeholder,""));
  for (const [value,label] of entries) select.add(new Option(label,value));
  if ([...select.options].some(option => option.value === previous) && previous) select.value = previous;
}
const lines = id => el(id).value.split(/\r?\n/).map(value=>value.trim()).filter(Boolean);
function selectedReferences() {
  return [...el("product-reference-selection").querySelectorAll("input:checked")].map(input=>input.value);
}
function renderReferences() {
  const holder=el("references"), selection=el("product-reference-selection");
  const selected=new Set(selectedReferences());
  holder.replaceChildren();selection.replaceChildren();
  const entries=revisionData.product_references||[];
  if(!entries.length) line(holder,"p","No approved product references uploaded.");
  for(const reference of entries) {
    const card=document.createElement("div");
    card.className="reference-card";
    card.innerHTML="<strong></strong><span></span>";
    card.querySelector("strong").textContent=reference.name;
    card.querySelector("span").textContent=(reference.bytes/1024).toFixed(1)+" KiB";
    holder.append(card);
    const label=document.createElement("label");
    const input=document.createElement("input");
    input.type="checkbox";input.value=reference.id;input.checked=selected.has(reference.id);
    label.append(input,document.createTextNode(" "+reference.name));
    selection.append(label);
  }
}
function bind(id, event, callback) {
  el(id).addEventListener(event, async e => {
    e.preventDefault();
    if (busy) return;
    busy = true;
    status("Working…");
    const control = e.submitter || e.target;
    if (control.matches("button")) control.disabled = true;
    try { await callback(); }
    catch (error) { status(error.message,"error"); }
    finally { control.disabled = false; busy = false; }
  });
}
async function organizations() {
  const list = await json(root);
  options("org",list.map(row=>[row.id,row.name]));
  el("workspace").hidden = false;
  await campaigns();
}
async function campaigns() {
  const list = el("org").value ? await json(orgPath()) : [];
  options("campaign",list.map(row=>[row.id,row.name]));
  await loadProject();
}
function clearPreview() {
  if(refreshTimer){clearTimeout(refreshTimer);refreshTimer=undefined;}
  el("preview").hidden = true;
  el("preview").removeAttribute("src");
  if (videoUrl) URL.revokeObjectURL(videoUrl);
  videoUrl = undefined;
  el("evidence").replaceChildren();
  el("result").replaceChildren();
  el("decisions").replaceChildren();
  el("review").hidden = true;
}
async function loadProject() {
  clearPreview();
  const active = Boolean(el("campaign").value);
  for (const id of ["reference-section","brief-section","upload-section","review-section"]) el(id).hidden = !active;
  if (!active) return;
  revisionData = await json(campaignPath());
  renderReferences();
  options("brief-id",revisionData.briefs.map(row=>[row.id,
    short(row.id)+" · "+(row.rules.width ? row.rules.width+" × "+row.rules.height : "Any supported size")]));
  options("prior",revisionData.exports.map(row=>[row.version,row.label+" · "+short(row.version)]),"New export");
  options("jobs",revisionData.jobs.map(row=>[row.id,jobLabel(row)]),"Select a job");
  await loadUsage();
}
async function loadUsage() {
  if(!el("campaign").value) return;
  const usage=await json(campaignPath()+"/usage");
  el("usage").replaceChildren();
  for (const [label,value] of [
    ["Usage · Exports",usage.exports.count],
    ["Media MiB",(usage.exports.bytes/1048576).toFixed(2)],
    ["Jobs",usage.jobs.count],
    ["Sign-offs",usage.review_signoffs.count],
  ]) {
    const card=document.createElement("p");
    card.append(document.createTextNode(label));
    const strong=document.createElement("b");
    strong.textContent=value;
    card.prepend(strong);
    el("usage").append(card);
  }
}
el("download-csv").addEventListener("click",async()=>{
  try {
    const response=await request(campaignPath()+"/reports.csv");
    const blob=await response.blob();
    const url=URL.createObjectURL(blob);
    const anchor=document.createElement("a");
    anchor.href=url;anchor.download="creative-"+el("campaign").value+".csv";
    anchor.click();URL.revokeObjectURL(url);
  } catch(error){status(error.message);}
});
el("print-pdf").addEventListener("click",async()=>{
  try {
    const response=await request(campaignPath()+"/reports.pdf");
    const url=URL.createObjectURL(await response.blob());
    const anchor=document.createElement("a");
    anchor.href=url;anchor.download="creative-"+el("campaign").value+".pdf";
    anchor.click();URL.revokeObjectURL(url);
  } catch(error){status(error.message);}
});
const short = value => value.slice(0,8);
function jobLabel(row) {
  const asset = revisionData.exports.find(item => item.version === row.version);
  return (asset?.label || short(row.version))+" · "+row.state;
}
bind("connect","submit",async () => {
  token=el("token").value.trim();
  await organizations();
  el("connection-state").textContent="Connected";
  el("connection-state").classList.add("connected");
  status("Connected.");
});
bind("org","change",async () => {await campaigns();status("Workspace loaded.");});
bind("campaign","change",async () => {await loadProject();status("Campaign loaded.");});
bind("new-org","submit",async () => {
  const row=await json(root,{name:el("org-name").value,slug:el("slug").value});
  await organizations();el("org").value=row.id;await campaigns();status("Organization created.");
});
bind("new-campaign","submit",async () => {
  if(!el("org").value) throw Error("Select an organization first.");
  const row=await json(orgPath(),{name:el("name").value});
  await campaigns();el("campaign").value=row.id;await loadProject();status("Campaign created.");
});
bind("reference-upload","submit",async () => {
  const file=el("reference-file").files[0];
  if(!file) throw Error("Select a product reference image.");
  if(!["image/png","image/jpeg"].includes(file.type) || file.size>5*1024*1024) throw Error("Upload a PNG or JPEG image no larger than 5 MiB.");
  const query=new URLSearchParams({name:el("reference-name").value.trim()});
  await request(campaignPath()+"/product-references?"+query,
    {method:"POST",headers:{"Content-Type":file.type},body:file});
  el("reference-name").value="";el("reference-file").value="";
  await loadProject();status("Product reference uploaded.");
});
bind("brief","submit",async () => {
  const val=id=>el(id).value===""?null:Number(el(id).value);
  const margin=val("reframe-margin");
  const requiredSpeech=lines("speech-phrases");
  if(requiredSpeech.length && !el("transcribe").checked) throw Error("Enable speech transcription before requiring spoken phrases.");
  const brief=await json(campaignPath()+"/briefs",{width:val("width"),height:val("height"),min_seconds:val("min"),
    max_seconds:val("max"),require_audio:el("audio").checked,audio_stream:val("audio-track")-1,
    product_reference_ids:selectedReferences(),transcribe_speech:el("transcribe").checked,
    speech_language:el("speech-language").value,required_speech_text:requiredSpeech,
    ocr_language:el("ocr-language").value,required_on_screen_text:lines("screen-required"),
    forbidden_on_screen_text:lines("screen-forbidden"),
    check_lip_sync:el("lip-sync").checked,
    minimum_product_reveal_seconds:val("reveal-seconds"),
    reframe_safe_margin:margin===null?null:margin/100,
    max_caption_overlap_seconds:val("caption-overlap"),
    caption_region_top:val("caption-region-top")/100});
  await loadProject();el("brief-id").value=brief.id;status("Brief version saved.");
});
bind("upload","submit",async () => {
  const files=[...el("files").files];
  if (!el("brief-id").value) throw Error("Save a technical brief first.");
  if (files.length>20 || files.some(file=>file.size>52428800)) throw Error("Submit up to 20 MP4s per batch, each at most 50 MiB.");
  if(el("prior").value && files.length!==1) throw Error("Submit one replacement file per revision.");
  let job;
  for(const file of files) {
    const query=new URLSearchParams({label:file.name.slice(0,120)});
    if(el("prior").value) query.set("revision_of",el("prior").value);
    const asset=await (await request(campaignPath()+"/exports?"+query,
      {method:"POST",headers:{"Content-Type":"video/mp4"},body:file})).json();
    job=await json(campaignPath()+"/jobs",{brief:el("brief-id").value,version:asset.version});
  }
  await loadProject();
  if(job) el("jobs").value=job.id;
  status(files.length+" export(s) queued. Refresh results to check progress.");
});
const titles={black:"Black frames",freeze:"Frozen image",silence:"Silence",audio_track:"Audio track",duration:"Duration",dimensions:"Dimensions",
  product_identity:"Product identity",speech_transcription:"Speech transcription",speech_script:"Required spoken phrases",on_screen_text:"On-screen text",
  product_reveal:"Product reveal",reframe_integrity:"Reframe integrity",caption_overlap:"Caption overlap",
  av_timeline:"Audio/video timeline",lip_sync:"Lip-sync review cue"};
function line(parent,tag,text) {
  const node=document.createElement(tag);node.textContent=text;parent.append(node);return node;
}
async function showResult() {
  const job=el("jobs").value;
  clearPreview();
  if(!job) throw Error("Select an analysis job.");
  await loadUsage();
  const row=await json(campaignPath()+"/jobs/"+job);
  if(!row.result) {
    status(row.error_code?"Analysis error · "+row.error_code:"Analysis "+row.state+".");
    if(row.state==="queued"||row.state==="running"){
      refreshTimer=setTimeout(()=>showResult().catch(error=>status(error.message,"error")),3000);
    }
    return;
  }
  line(el("result"),"h3","Technical result · "+row.result.decision);
  line(el("result"),"p","Rule bundle "+row.bundle+" · Brief "+short(row.brief));
  const clock=row.result.timeline;
  if(clock.audio_start_minus_video_ms!==null) line(el("result"),"p",
    "Audio track starts "+clock.audio_start_minus_video_ms+" ms relative to video. This measures file timing.");
  const media=campaignPath()+"/exports/"+row.version+"/media";
  async function seek(ms) {
    const video=el("preview");
    if(!videoUrl){
      const link=await json(campaignPath()+"/exports/"+row.version+"/evidence-link");
      videoUrl=URL.createObjectURL(await (await fetch(link.url)).blob());
      video.src=videoUrl;video.hidden=false;
      if (video.readyState<1) await new Promise((resolve,reject)=>{
        video.addEventListener("loadedmetadata",resolve,{once:true});
        video.addEventListener("error",reject,{once:true});
      });
    }
    video.currentTime=ms/1000;
  }
  if(row.comparison) {
    line(el("result"),"h4","Revision comparison");
    for(const check of row.comparison) line(el("result"),"p",(titles[check.rule]||check.rule)+" · "+check.before+" → "+check.after);
  }
  for(const check of row.result.checks) {
    const item=document.createElement("article");
    item.className="check-card";
    const header=document.createElement("div");
    header.className="check-card-header";
    line(header,"strong",(titles[check.rule]||check.rule)+" · "+check.status.replaceAll("_"," "));
    const badge=document.createElement("span");
    badge.className="check-status "+check.status.replaceAll("_","-");
    badge.textContent=check.status.replaceAll("_"," ");
    header.append(badge);
    item.append(header);
    line(item,"p","Expected "+JSON.stringify(check.expected)+" · Observed "+JSON.stringify(check.observed));
    if(check.reason) line(item,"p",check.reason);
    const evidenceList=document.createElement("div");
    evidenceList.className="evidence-list";
    for(const hit of check.evidence||check.intervals||[]) {
      if(hit.text) line(item,"p",hit.phrase ? hit.phrase+": "+hit.text : hit.text);
      if(Number.isFinite(hit.start_ms)) {
        const button=document.createElement("button");
        button.textContent=(hit.start_ms/1000).toFixed(2)+" s"+(hit.product ? " · "+hit.product : "");
        button.onclick=()=>seek(hit.start_ms).catch(()=>status("Could not load evidence video."));
        evidenceList.append(button);
      }
    }
    if(evidenceList.childElementCount) item.append(evidenceList);
    el("evidence").append(item);
  }
  el("review").hidden=false;
  el("decision").querySelector('[value="approved"]').disabled=row.result.decision==="fail";
  if(row.result.decision==="fail")el("decision").value="changes_requested";
  for(const review of row.reviews) line(el("decisions"),"p",review.decision.replaceAll("_"," ")+" · "+review.note);
  status("Results loaded.");
}
bind("refresh","click",showResult);
bind("jobs","change",showResult);
bind("review","submit",async ()=>{
  await json(campaignPath()+"/jobs/"+el("jobs").value+"/reviews",{decision:el("decision").value,note:el("note").value});
  el("note").value="";await showResult();status("Review decision saved.");
});
