"use strict";
const $ = id => document.getElementById(id);
const text = (id, value) => { const node=$(id);if(node.textContent!==String(value))node.textContent=String(value); };
let token="", caps=null, session=0, webcamRunning=false, webcamLastFrameSeq=null;
let socket=null, timer=0, fileURL="", samples=[], lastSent=-1;
let demo=null, activeId="", frames=[], zoneCount={};
const video=$("video"), canvas=document.createElement("canvas");
let sceneRows=[];
const sceneMode=()=>$("analysis").value!=="direction";
const pixels=canvas.getContext("2d",{willReadFrequently:true});
function message(value,error=false){
  text("message",value);
  $("message").classList.toggle("error",error);
}
function H(){
  if(!token) throw new Error("Connect with your bearer token first.");
  return {Authorization:"Bearer "+token,"Content-Type":"application/json"};
}
async function api(method,url,body){
  const response=await fetch(url,{method,headers:H(),body:body?JSON.stringify(body):undefined,signal:AbortSignal.timeout(30000)});
  const data=await response.text();
  if(!response.ok){
    let info;
    try{info=JSON.parse(data).detail;}catch{}
    if(response.status===401) disconnect();
    throw new Error(response.status===401?"Token invalid or expired. Connect again.":info||"Request failed ("+response.status+")");
  }
  return url.endsWith("/export")?data:JSON.parse(data);
}
function connectSocket(path){
  return new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+path,["sightline.v1","bearer."+token]);
}
function save(name,body,type="text/csv"){
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([body],{type}));
  a.download=name;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
let starting=false, tick=0, stopAt=0, pendingSince=0, checkTimer=0, sessionStats=null;
function newStats(analysis){
  sessionStats={analysis,first:0,last:0,frames:0,good:0,multiple:0,missing:0,other:0,delays:[],recent:[],size:""};
  $("sessionReport").hidden=true;$("empty").hidden=false;
  text("reportCoverage","");text("reportHint","");text("reportData","");text("resolution","");
  text("count",0);
  for(const id of ["device","rate","angles","lat"]) text(id,"—");
}
function recordStats(data,now,angles){
  const s=sessionStats;
  s.frames++;s.first ||= now;s.last=now;
  s.size=data.frame_size_px.join(" × ");
  s.recent.push(now);
  if(s.recent.length>24)s.recent.shift();
  if(angles)s.good++;
  else if(data.faces.length>1)s.multiple++;
  else if(!data.faces.length)s.missing++;
  else s.other++;
  s.delays.push(data.processing_ms);
  if(s.delays.length>1000)s.delays.shift();
  const span=now-s.recent[0];
  if(span>0)text("rate",((s.recent.length-1)*1000/span).toFixed(1)+" fps");
}
function showReport(){
  const s=sessionStats;
  if(!s?.frames)return;
  const ordered=s.delays.slice().sort((a,b)=>a-b);
  const p95=ordered[Math.ceil(ordered.length*.95)-1];
  const duration=s.last-s.first;
  const rate=duration>0?((s.frames-1)*1000/duration).toFixed(1)+" fps":"—";
  text("rate",rate);text("lat",Math.round(p95)+" ms p95");text("angles","—");
  text("resolution",s.size);
  text("reportTitle","Session summary");
  const metrics=s.frames+" frames received · "+rate+" · "+Math.round(p95)+" ms p95 processing"+(s.frames>1000?" (latest 1,000)":"");
  const direction=s.analysis==="direction"&&caps?.browser_input.gaze;
  text("reportData",metrics);
  text("reportCoverage",direction?s.good+"/"+s.frames+" gaze estimates":"");
  const notes=[];
  if(direction){
    if(s.missing)notes.push(s.missing+" without a face");
    if(s.multiple)notes.push(s.multiple+" with multiple faces");
    if(s.other)notes.push(s.other+" without a usable eye estimate");
  }
  text("reportHint",notes.length?notes.join(" · ")+". Missing angles are left blank.":"");
  $("empty").hidden=true;$("sessionReport").hidden=false;
}
function updateProgress(){
  const now=performance.now();
  if(stopAt)text("signal","Camera check · "+Math.max(0,Math.ceil((stopAt-now)/1000))+" s");
  const waiting=pendingSince?(now-pendingSince)/1000:0;
  $("processing").hidden=waiting<.6;
  if(waiting>=.6)text("processing",($("processed").hidden?"Analyzing":"Previous result · analyzing next frame")+" · "+waiting.toFixed(1)+" s");
}
function captureError(error){
  return ({
    NotAllowedError:"Camera access was denied. Allow camera access for this site in the browser and try again.",
    NotFoundError:"No camera found. Connect a camera and try again.",
    NotReadableError:"Camera unavailable. Close other apps using it and try again.",
    OverconstrainedError:"Camera settings unsupported. Try another camera.",
    AbortError:"Camera startup was interrupted. Please retry."
  })[error.name]||error.message||"Camera unavailable.";
}
function controls(){
  const busy=starting||!!socket||webcamRunning;
  $("stopPreview").hidden=!busy;
  $("quickCheck").hidden=busy||sceneMode();
  $("quickHelp").hidden=sceneMode()||busy;
  $("pointerTools").hidden=sceneMode()||!!stopAt;
  $("modes").hidden=!caps?.scene_analysis?.enabled;
  $("analysis").disabled=busy;
  $("open").hidden=busy||$("analysis").value==="calibrated";
  $("boardHelp").hidden=$("analysis").value!=="calibrated";
  $("sceneHelp").hidden=!sceneMode();
  const allowed=caps?.browser_input.enabled && $("notice").checked;
  $("quickCheck").disabled=$("webcamStart").disabled=$("open").disabled=!allowed||busy;
  $("webcamStop").hidden=!busy;
  $("webcamStart").hidden=busy;
  $("notice").disabled=busy||!caps?.browser_input.enabled;
  $("logout").hidden=!caps;
  $("login").hidden=!!caps;
  $("env").classList.toggle("active",!!caps);
  text("env",caps?.environment||"Signed out");
  for(const id of ["startbtn","batch","sim","creg","crev"]) $(id).disabled=!caps?.stream_pipeline.enabled;
  if(activeId)$("startbtn").disabled=true;
  if(caps&&!caps.stream_pipeline.enabled)text("calout","Simulation is disabled in this environment.");
  text("model",sceneMode()?"RF-DETR · DWPose · Depth Anything · DINOv2 · Gaze-LLE · "+(caps?.scene_analysis?.eye_model||"Intel gaze")+". Experimental estimates only.":!caps?"Model status will appear after you connect.":!caps.browser_input.enabled?
    "Browser input is disabled on this server.":caps.browser_input.gaze?
    "OpenVINO · Experimental camera-relative direction. Multiple detected faces pause gaze estimation.":
    "Face presence only. Install the model bundle and restart to enable gaze.");
}
$("login").onsubmit=async e=>{
  e.preventDefault();
  token=$("tok").value.trim(); $("tok").value="";
  try{
    caps=await api("GET","/v2/system/capabilities");
    controls();
    message(caps.browser_input.enabled?"Connected. Confirm permission to enable the source controls.":"Connected to the control plane. Live input is disabled.");
  }catch(error){token="";message(error.message,true);}
};
$("notice").onchange=()=>{
  controls();message($("notice").checked?"Ready. Choose a source to begin.":"Confirm permission to enable the source controls.");
};
$("analysis").onchange=()=>{$("notice").checked=false; controls();message("Confirm permission for this mode to start.");};
$("saveScene").onclick=()=>save("scene.json",JSON.stringify(sceneRows),"application/json");
function disconnect(){
  stopLive();
  stopDemo();
  $("analysis").value="direction";sceneRows=[];$("scenePanel").hidden=true;text("measurements","");text("sceneInfo","");
  sessionStats=null;$("sessionReport").hidden=true;$("empty").hidden=false;
  for(const id of ["reportData","reportCoverage","reportHint","resolution","rate","lat","device","angles"])text(id,"");
  caps=null; token=""; samples=[]; frames=[]; zoneCount={};
  $("notice").checked=false;
  for(const id of ["pout","json","health","calout","tok","zones","tl","hud"]) text(id,"");
  for(const id of ["cv","plot"]) $(id).getContext("2d").clearRect(0,0,$(id).width,$(id).height);
  $("csv").disabled=$("exportLive").disabled=true;
  text("count",0); text("tier","Idle"); controls(); message("Disconnected. Session data cleared.");
}
$("logout").onclick=disconnect;
const tabs=[...document.querySelectorAll("nav button")];
tabs.forEach((button,index)=>button.onclick=()=>{
  tabs.forEach(item=>{
    $(item.dataset.page).hidden=item!==button;
    item.setAttribute("aria-current",item===button?"page":"false");
  });
  if(button.dataset.page!=="live" && (socket||starting)) stopLive("Session stopped when you left Live view.");
  if(button.dataset.page!=="privacy") hideSecret();
  text("title",button.textContent);text("kicker","WORKSPACE / 0"+(index+1));
  if(button.dataset.page==="system"&&caps) $("refresh").click();
});
function stopLive(status="Session stopped."){
  session++; starting=false;webcamRunning=false;
  clearInterval(tick);clearTimeout(checkTimer);stopAt=pendingSince=0;
  $("stage").classList.remove("review");$("previewLabel").hidden=$("processing").hidden=true; webcamLastFrameSeq=null;
  clearTimeout(timer);
  const closing=socket;socket=null;
  if(closing){
    closing.onclose=closing.onmessage=closing.onopen=null;
    closing.close();
  }
  video.srcObject?.getTracks().forEach(track=>{track.onended=null;track.stop();});
  video.pause(); video.srcObject=null; video.removeAttribute("src"); video.load();
  if(fileURL)URL.revokeObjectURL(fileURL);
  fileURL=""; $("file").value="";
  canvas.width=0; $("overlay").width=0;$("processed").width=0;$("processed").hidden=true;
  $("stage").hidden=true; $("empty").hidden=false;
  $("calibratePointer").disabled=true; clearGazeCalibration();
  text("gazeCalibrationStatus","Use the camera and follow nine targets to calibrate the page pointer.");
  $("signal").classList.remove("active");
  text("signal","Standby");text("webcamStatus",status);
  if(caps)message(status,!/^(Session stopped|Video complete|Camera check complete|Stopped while)/.test(status));
  if(sessionStats?.frames)plot();
  showReport();
  controls();
}
async function startLive(file,quick=false){
  if(!$("notice").checked||!caps?.browser_input.enabled||socket||starting||document.hidden)return;
  const current=++session;
  const analysis=$("analysis").value;
  const isScene=analysis!=="direction";
  $("scenePanel").hidden=!isScene;$("saveScene").disabled=true;
  sceneRows=[]; text("measurements","");text("sceneInfo","Waiting for a frame…");
  const source=file?"video":"camera";
  starting=true;
  newStats(analysis);
  samples=[];plot();$("exportLive").disabled=true;
  const wsPath="/v2/live/gaze";
  const fail=why=>{if(session===current)stopLive(why);};
  const finishCheck=()=>fail(webcamLastFrameSeq===null?
    "No camera frames received in 15 seconds. Check the camera and retry.":
    "Camera check complete. Capture stopped automatically.");
  controls();
  if(!file){
    text("webcamStatus","Waiting for camera permission…");
    message("Allow camera access in your browser. You can stop the request at any time.");
    timer=setTimeout(()=>fail("Camera did not start within 60 seconds. Check camera permission and retry."),60000);
    try{
      if(!navigator.mediaDevices)throw new Error("Use localhost or HTTPS for camera access.");
      const stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480}},audio:false});
      if(current!==session){stream.getTracks().forEach(track=>track.stop());return;}
      clearTimeout(timer);
      video.srcObject=stream;
      stream.getVideoTracks()[0].onended=()=>fail("Camera disconnected.");
      if(quick){
        stopAt=performance.now()+15000;
        checkTimer=setTimeout(finishCheck,15000);
        controls();
      }
    }catch(error){fail(captureError(error));return;}
  }
  let ws;
  try{ws=socket=connectSocket(wsPath);}
  catch{fail("Connection failed. Check the service and reconnect.");return;}
  starting=false;
  text("webcamStatus","Connecting to the inference service…");message("Connecting to the inference service…");
  tick=setInterval(updateProgress,250);
  timer=setTimeout(()=>fail("Connection timed out."),30000);
  ws.onclose=e=>fail(({4401:"Token expired or missing read/write scope.",4408:"Session timed out.",4403:"Live input unavailable.",4429:"Both live sessions are in use. Stop one and retry.",1011:"Inference service error. Check server health and retry."})[e.code]||"Connection closed. Check your access and retry.");
  ws.onopen=()=>{if(current===session)ws.send(JSON.stringify({source,adult_notice:true,analysis}));};
  ws.onmessage=async event=>{
    if(current!==session)return;
    clearTimeout(timer);
    try{
      const data=JSON.parse(event.data);
      if(data.ready){
        text("webcamStatus",file?"Opening local video…":"Starting camera preview…");
        if(file){fileURL=URL.createObjectURL(file);video.src=fileURL;}
        timer=setTimeout(()=>fail("Source playback timed out. Check your camera or video file."),15000);
        await video.play();
        if(current!==session)return;
        clearTimeout(timer);
        if(file&&isScene)video.pause();
        message(file?"Analyzing sampled frames from local playback.":"Camera active. Leave Live view to end capture.");
        webcamRunning=true; lastSent=-1;
        $("exportLive").disabled=true;
        $("stage").classList.toggle("mirror",!file);
        $("stage").hidden=false; $("empty").hidden=true;
        $("signal").classList.add("active");text("signal",file?"Video · sampled":"Camera · live");
        text("device",data.device||"CPU");
        $("calibratePointer").disabled=quick||!!file||isScene||!caps.browser_input.gaze;
      }else{
        pendingSince=0;updateProgress();renderFrame(data);
        if(isScene&&file){
          if(lastSent+.5>=video.duration){fail("Video complete. Export the scene measurements below.");return;}
          video.currentTime=lastSent+.5;
        }
      }
      send();
    }catch(error){fail(error.message);}
  };
  let stalledAt=0,packet=null;
  function send(){
    if(current!==session||ws.readyState!==1)return;
    if(document.hidden){fail("Stopped while the tab was hidden.");return;}
    if(quick&&performance.now()>=stopAt){finishCheck();return;}
    if(quick&&sessionStats.frames&&stopAt-performance.now()<Math.min(250,sessionStats.delays.at(-1)+30))return;
    if(video.ended){fail("Video complete. Export the sampled directions below.");return;}
    if(video.seeking||video.readyState<2||lastSent===video.currentTime){
      stalledAt ||= performance.now();
      if(performance.now()-stalledAt>6000){fail("Source stopped delivering frames. Check the camera or video and retry.");return;}
      timer=setTimeout(send,20);return;
    }
    stalledAt=0;
    const scale=Math.min(640/video.videoWidth,480/video.videoHeight,1);
    const w=Math.round(video.videoWidth*scale),h=Math.round(video.videoHeight*scale);
    if(w<32||h<32){fail("Video dimensions are too small.");return;}
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
    pixels.drawImage(video,0,0,w,h);
    if(!packet||packet.length!==4+w*h*4)packet=new Uint8Array(4+w*h*4);
    const header=new DataView(packet.buffer);
    header.setUint16(0,w); header.setUint16(2,h);
    packet.set(pixels.getImageData(0,0,w,h).data,4);
    lastSent=video.currentTime;pendingSince=performance.now();ws.send(packet);
    timer=setTimeout(()=>fail("Inference timed out."),isScene?90000:15000);
  }
}
function renderFrame(data){
  const [w,h]=data.frame_size_px, overlay=$("overlay"), ctx=overlay.getContext("2d");
  if(overlay.width!==w||overlay.height!==h){overlay.width=w;overlay.height=h;}
  else ctx.clearRect(0,0,w,h);
  for(const face of data.faces){
    const [x,y,bw,bh]=face.box_px;
    ctx.strokeStyle="#52f1bf";ctx.lineWidth=2;ctx.strokeRect(x,y,bw,bh);
    if(face.gaze_status==="estimated"){
      const ray=gazeOverlayRay(face,w);
      ctx.beginPath();ctx.moveTo(w-ray.originX,ray.originY);ctx.lineTo(w-ray.tipX,ray.tipY);
      ctx.strokeStyle="#37d5ff";ctx.lineWidth=4;ctx.stroke();
      ctx.fillStyle="white";ctx.beginPath();ctx.arc(w-ray.tipX,ray.tipY,4,0,Math.PI*2);ctx.fill();
    }
  }
  const face=data.faces[0], angles=data.faces.length===1?face?.gaze_angles_deg:null;
  const now=performance.now();
  recordStats(data,now,angles);
  text("count",data.frame_seq);text("lat",data.processing_ms.toFixed(1)+" ms");
  text("angles",angles?angles.map(v=>Math.round(v)+"°").join(" / "):"—");
  text("webcamStatus",data.faces.length>1?"Multiple faces · gaze paused":!face?"No face detected":angles?"Direction estimated":face.gaze_status?"Keep both eyes in view.":"Face detected");
  webcamLastFrameSeq=data.frame_seq;
  if(!data.board&&!data.scene&&!face&&sessionStats.frames>=10&&caps?.browser_input.gaze){
    text("webcamStatus","No face detected · face the camera and check the lighting");
  }
  if(data.board||data.scene){
    const still=$("processed");
    still.hidden=false;still.width=w;still.height=h;still.getContext("2d").drawImage(canvas,0,0);
    const inset=!!data.scene&&data.source==="camera";
    $("stage").classList.toggle("review",inset);
    $("previewLabel").hidden=!inset;
    if(data.board){
      text("webcamStatus","Calibrating camera");
      text("sceneInfo",data.board.note+" · "+data.board.views+" views"+(data.board.ready?" · "+data.board.error_px+" px RMS":""));
    }else{
      const scene=data.scene;
      sceneRows.push({frame:data.frame_seq,media_seconds:lastSent,processing_ms:data.processing_ms,...scene});
      if(sceneRows.length>500)sceneRows.shift();
      $("saveScene").disabled=false;
      const estimates=data.faces.filter(f=>f.gaze_status==="estimated").length;
      text("webcamStatus",scene.people.length+" person detections · "+estimates+" eye estimates");
      text("sceneInfo",scene.calibrated?"Calibrated 3D · experimental":"Estimated depth and gaze target · 3D hits require lens calibration");
      $("measurements").replaceChildren();
      scene.people.forEach((person,i)=>{
        const [l,t,r,b]=person.box_xyxy;
        ctx.strokeStyle="#ffcb69";ctx.lineWidth=2;ctx.strokeRect(l,t,r-l,b-t);
        if(person.target_xy){
          ctx.fillStyle="#10bfff";ctx.beginPath();ctx.arc(person.target_xy[0]*w,person.target_xy[1]*h,7,0,Math.PI*2);ctx.fill();ctx.strokeStyle="white";ctx.stroke();
        }
        const row=document.createElement("div");
        const target=person.in_frame_probability===null?"No head prompt":person.target_xy?"In-frame target":"Likely outside frame";
        row.textContent="Detection "+(i+1)+" · "+(person.depth_m===null?"No depth":person.depth_m+" m")+" · "+person.landmarks+" landmarks · "+target;
        $("measurements").append(row);
      });
      for(const subject of scene.telemetry?.subjects||[]){
        const row=document.createElement("div");
        row.textContent="Track "+subject.person_id+" · "+subject.eye_state+" · "+(subject.hit?.body_part_zone||"No zone");
        $("measurements").append(row);
      }
    }
  }
  if(angles)updateGazePointer(data);else $("gazePointer").classList.remove("visible");
  collectCalibrationFrame(data);collectValidationFrame(data);
  samples.push([data.frame_seq,lastSent.toFixed(3),data.processing_ms,...(angles||["",""])]);
  if(samples.length>10000)samples.shift();
  $("exportLive").disabled=false;
  if(!sessionStats.plotted||now-sessionStats.plotted>=100){sessionStats.plotted=now;plot();}
}
function plot(){
  const ctx=$("plot").getContext("2d");
  ctx.clearRect(0,0,600,120);
  ["#05887c","#5e69cd"].forEach((color,i)=>{
    ctx.beginPath();ctx.lineWidth=3;ctx.strokeStyle=color;
    let gap=true;
    samples.slice(-90).forEach((row,n)=>{
      const v=row[i+3];if(v===""){gap=true;return;}
      ctx[gap?"moveTo":"lineTo"](n*6.7,60-v*2/3);gap=false;
    });
    ctx.stroke();
  });
}
$("webcamStart").onclick=()=>startLive();
$("quickCheck").onclick=()=>startLive(null,true);
$("stopPreview").onclick=$("webcamStop").onclick=()=>stopLive();
$("open").onclick=()=>$("file").click();
$("file").onchange=()=>{const file=$("file").files[0];if(file)startLive(file);};
$("exportLive").onclick=()=>save("directions.csv","frame,media_seconds,processing_ms,yaw_deg,pitch_deg\n"+samples.map(row=>row.join(",")).join("\n"));
$("cancel").onclick=()=>cancelGazeCalibration("Cancelled.");
window.addEventListener("keydown",e=>{if(e.key==="Escape"&&!$("gazeCalibrationOverlay").hidden)$("cancel").click();});
window.addEventListener("resize",()=>{if(webcamRunning)clearGazeCalibration();});
document.addEventListener("visibilitychange",()=>{if(document.hidden&&(socket||starting))stopLive("Stopped while the tab was hidden.");});
window.addEventListener("pagehide",disconnect);
controls();

const COL={fixation:"#2fbf71",smooth_pursuit:"#27c1d9",saccade:"#6c8cff",blink:"#e0a526",occluded_abstain:"#e5484d",out_of_frame:"#444"};
function onFrame(f){frames.push(f);if(frames.length>240)frames.shift();$("tier").textContent=f.degradation_level;$("tier").className= "badge "+f.degradation_level;
 $("hud").textContent=`SIMULATION · ${f.stream_id} · seq ${f.frame_seq} · ${f.latency_ms} ms · ${f.consent_context.policy_tag}`;$("json").textContent=JSON.stringify(f,null,1);
 f.subjects.forEach(s=>{if(s.eye_state==="fixation"&&s.hit&&s.hit.zone_id){const k=s.hit.zone_id+" "+(s.hit.body_part_zone||"");zoneCount[k]=(zoneCount[k]||0)+1}});draw(f);if(frames.length===1||f.frame_seq%6===0)timeline()}
function draw(f){const c=$("cv"),x=c.getContext("2d");x.clearRect(0,0,c.width,c.height);const sx=z=>c.width/2+z[0]*90,sz=z=>c.height-30-z[2]*80;
 x.strokeStyle="#223654";for(let m=0;m<=5;m++){x.beginPath();x.moveTo(0,c.height-30-m*80);x.lineTo(c.width,c.height-30-m*80);x.stroke();x.fillStyle="#6b7f9c";x.fillText(m+" m",4,c.height-34-m*80)}
 f.subjects.forEach(s=>{const o=s.eye_origin_3d_m;x.fillStyle="#fff";x.beginPath();x.arc(sx(o),sz(o),5,0,7);x.fill();
  if(s.gaze_unit_vec_3d){const v=s.gaze_unit_vec_3d,L=6,u=s.angular_uncertainty_deg*Math.PI/180,a=Math.atan2(v[0],v[2]);const solid=["fixation","smooth_pursuit"].includes(s.eye_state)&&["L0","L1"].includes(f.degradation_level);
   x.fillStyle=COL[s.eye_state]+"33";x.beginPath();x.moveTo(sx(o),sz(o));for(const d of[-u,u]){x.lineTo(sx(o)+Math.sin(a+d)*L*90,sz(o)-Math.cos(a+d)*L*80)}x.closePath();x.fill();
   x.strokeStyle=COL[s.eye_state];x.setLineDash(solid?[]:[6,5]);x.lineWidth=solid?2.5:1.2;x.beginPath();x.moveTo(sx(o),sz(o));x.lineTo(sx(o)+v[0]*L*90,sz(o)-v[2]*L*80);x.stroke();x.setLineDash([])}
  if(s.hit&&s.hit.hit_point_3d_m){const p=s.hit.hit_point_3d_m;x.fillStyle="#fff";x.fillRect(sx(p)-4,sz(p)-4,8,8);x.fillText((s.hit.body_part_zone||"?")+" "+s.hit.zone_id,sx(p)+8,sz(p)-6)}
  x.fillStyle=COL[s.eye_state];x.fillText(s.eye_state+" "+s.dwell_ms+" ms",sx(o)+8,sz(o)+14)})}

function timeline(){
  $("tl").replaceChildren();
  for(const person of frames[0]?.subjects||[]){
    const label=document.createElement("div"), strip=document.createElement("div");
    label.textContent="Person "+person.person_id;strip.className="strip";
    for(const f of frames){
      const state=f.subjects.find(s=>s.person_id===person.person_id)?.eye_state||"out_of_frame";
      const el=document.createElement("i");el.style.background=COL[state];el.title=state;
      strip.append(el);
    }
    $("tl").append(label,strip);
  }
  $("zones").replaceChildren();
  const max=Math.max(1,...Object.values(zoneCount));
  for(const [key,count] of Object.entries(zoneCount).sort()){
    const bar=document.createElement("div");
    bar.className="zone";bar.style.width=count/max*100+"%";
    $("zones").append(key+" · "+count,bar);
  }
  $("csv").disabled=!Object.keys(zoneCount).length;
}
for(const [name,color] of Object.entries(COL)){
  const item=document.createElement("span");
  item.style.borderColor=color;item.textContent=name.replaceAll("_"," ");$("key").append(item);
}
$("csv").onclick=()=>save("simulation.csv","zone,fixation_frames\n"+Object.entries(zoneCount).map(([k,v])=>k+","+v).join("\n"));
function setDemo(active){
  for(const id of ["startbtn","sid","minor","fx","rp"]) $(id).disabled=active;
  $("stopbtn").disabled=!active;
}
function stopDemo(){
  const id=activeId;
  activeId="";
  const old=demo;demo=null;old?.close();
  if(id&&token){
    fetch("/v2/streams/"+id+"/stop",{method:"POST",headers:H(),keepalive:true})
      .then(r=>{if(!r.ok)throw new Error();}).catch(()=>text("hud","Stop could not be confirmed. Check System."));
    text("hud","Simulation disconnected.");timeline();
  }
  setDemo(false);
}
$("startbtn").onclick=async()=>{
  const id=$("sid").value, minor=$("minor").checked;
  if(!/^[a-zA-Z0-9_-]{1,64}$/.test(id)){text("calout","Use letters, digits, underscores or hyphens.");return;}
  setDemo(true);$("stopbtn").disabled=true;
  try{
    const cfg={stream_id:id,age_context_minor:minor,consent_ref_id:minor?$("cref").value:null};
    const info=await api("POST","/v2/streams",cfg);
    const focal=$("fx").valueAsNumber;
    const calibration=await api("POST","/v2/calibration",{stream_id:id,image_size:[1920,1080],
      K:[[focal,0,960],[0,focal,540],[0,0,1]],reproj_error_px:$("rp").valueAsNumber});
    if(!calibration.unlocks_stream)throw new Error("Calibration failed. Error must be below 0.5 px.");
    await api("POST","/v2/streams/"+info.stream_id+"/start");
    activeId=id;frames=[];zoneCount={};timeline();
    const ws=demo=connectSocket("/v2/streams/"+id+"/gaze");
    ws.onmessage=e=>{if(demo===ws)onFrame(JSON.parse(e.data));};
    ws.onclose=()=>{if(demo===ws)stopDemo();};
    text("calout","Simulation running.");$("stopbtn").disabled=false;
  }catch(e){stopDemo();text("calout",e.message);}
};
$("stopbtn").onclick=()=>{stopDemo();text("calout","");};
function action(id,target,operation){
  $(id).onclick=async()=>{
    if(!caps){message("Connect with your bearer token first.",true);return;}
    const access=token;
    $(id).disabled=true;text(target,"Working…");
    try{
      const result=await operation();
      if(access===token)text(target,typeof result==="string"?result:JSON.stringify(result,null,2));
    }catch(error){text(target,error.message);}
    finally{$(id).disabled=false;}
  };
}
action("sim","calout",async()=>{
  if(!activeId)throw new Error("Run a simulation first.");
  await api("POST","/v2/dev/degradation/"+activeId,{gpu_util_pct:+$("g").value,temp_c:+$("t").value,latency_ms:+$("l").value});
  return "Applied simulated load.";
});
action("batch","calout",async()=>{
  const job=await api("POST","/v2/batch/jobs",{source:"synthetic",targets:3});
  const data=await api("GET","/v2/batch/jobs/"+job.job_id);
  save("synthetic-batch.json",JSON.stringify(data),"application/json");
  return "Exported "+data.frames+" simulated frames.";
});
action("att","pout",()=>api("GET","/v2/privacy/attestation"));
action("ver","pout",()=>api("GET","/v2/privacy/audit/verify"));
action("export","pout",async()=>{
  save("sightline-audit.jsonl",await api("GET","/v2/privacy/audit/export"),"application/x-ndjson");
  return "Audit log exported.";
});
action("creg","pout",()=>api("POST","/v2/consent",{ref_id:$("cref").value,stream_id:$("sid").value}));
action("crev","pout",()=>api("DELETE","/v2/consent/"+encodeURIComponent($("cref").value)));
function hideSecret(){
  if(!$("hideSecret").hidden){text("pout","");$("hideSecret").hidden=true;}
}
$("hideSecret").onclick=hideSecret;
action("rot","pout",async()=>{
  if(!confirm("Rotate the current webhook signing key?"))return "Cancelled.";
  const result=await api("POST","/v2/webhooks/rotate");
  $("hideSecret").hidden=false;setTimeout(hideSecret,60000);
  return result;
});
action("refresh","health",()=>api("GET","/v2/system/health"));
