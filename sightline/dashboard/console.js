"use strict";
const $ = id => document.getElementById(id);
const text = (id, value) => { const node=$(id);if(node.textContent!==String(value))node.textContent=String(value); };
let token="", caps=null, session=0, webcamRunning=false, webcamLastFrameSeq=null;
let socket=null, timer=0, fileURL="", samples=[], lastSent=-1;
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
let starting=false, tick=0, stopAt=0, pendingSince=0, checkTimer=0, sessionStats=null, timelineLastRender=0;
let sceneExplainInFlight=false;
const setupHints={
  eyes_closed:"Eyes closed",
  eyes_uncertain:"Keep both eyes visible or move closer",
  low_light:"Add light in front of your face",
  overexposed:"Reduce glare or move away from direct light",
  low_detail:"Hold still and check camera focus",
  face_too_small:"Move closer to the camera",
  multiple_faces:"Keep only one face in view",
  eyes_out_of_frame:"Keep both eyes in view",
  invalid_model_output:"Face the camera and retry",
  no_face:"Face the camera and check the lighting"
};
const activityNames={
  eyes_closed:"Eyes appear closed",
  blink:"Blink detected",
  gaze_left:"Gaze toward image-left",
  gaze_right:"Gaze toward image-right",
  head_moving:"Head is moving"
};
const sceneCells=[
  "top-left","top-center","top-right",
  "middle-left","center","middle-right",
  "bottom-left","bottom-center","bottom-right"
];
function frameStatus(data){
  if(!data.faces.length)return "no_face";
  if(data.faces.length>1)return data.scene?"multiple_subjects":"multiple_faces";
  return data.faces[0].gaze_status||"face_only";
}
function renderLiveTimeline(force=false){
  const now=performance.now();
  if(!force&&now-timelineLastRender<500)return;
  timelineLastRender=now;
  const list=$("liveTimeline"), entries=sessionStats?.timeline||[];
  list.replaceChildren();
  text("timelineStatus",!sessionStats
    ?"Start a live camera or local video session to populate this timeline."
    :entries.length
      ?`${entries.length} real frame summaries from the current session.`
      :"Waiting for live frame summaries.");
  for(const entry of entries.slice().reverse()){
    const item=document.createElement("li");
    const time=document.createElement("time");
    time.dateTime=entry.recordedAt;
    time.textContent=new Date(entry.recordedAt).toLocaleTimeString();
    const detail=document.createElement("span");
    const status=entry.status==="estimated"?"Direction estimated":
      entry.status==="face_only"?"Face detected":
      setupHints[entry.status]||activityNames[entry.status]||entry.status.replaceAll("_"," ");
    const parts=["Frame "+entry.frameSeq,status];
    if(entry.angles)parts.push(`Yaw ${entry.angles[0]}° · pitch ${entry.angles[1]}°`);
    else parts.push("No gaze estimate");
    if(entry.activity.length)parts.push(entry.activity.map(kind=>activityNames[kind]).join(", "));
    detail.textContent=parts.join(" · ");
    item.append(time,detail);
    list.append(item);
  }
  $("timelineCsv").disabled=!entries.length;
}
function newStats(analysis){
  sessionStats={analysis,first:0,last:0,frames:0,good:0,issues:new Map(),delays:[],recent:[],size:"",timeline:[],
                roundTrips:[],detail:false,eyeSamplingGap:false,blinks:0,activity:new Set(),events:[],explaining:false};
  sceneExplainInFlight=false;
  $("eyePanel").hidden=true;
  text("eyeState","—");text("pupilCount","—");text("blinkCount","0");
  text("activityNow","Waiting for a camera session.");
  $("activityHistory").replaceChildren();
  $("shareActivity").checked=false;
  text("activityExplanation","");
  $("sceneImageConsent").checked=false;
  text("localSceneCaption","Waiting for a camera frame.");
  renderLocalSceneGrid(null);
  text("sceneExplainStatus","");
  text("sceneSummary","");
  $("sceneExplainOutput").hidden=true;
  $("sceneRegionGrid").replaceChildren();
  resetScreenMap();
  $("sessionReport").hidden=true;$("empty").hidden=false;
  text("reportCoverage","");text("reportHint","");text("reportData","");text("resolution","");
  text("count",0);
  renderLiveTimeline(true);
  for(const id of ["device","rate","angles","lat"]) text(id,"—");
}
function presentEyeDetail(data){
  const face=data.faces.length===1?data.faces[0]:null;
  const eyes=face?.eyes;
  const valid=Array.isArray(eyes)&&eyes.length===2&&eyes.every(eye=>
    Number.isFinite(eye?.openness)&&eye.openness>=0&&eye.openness<=.68);
  const closed=face?.gaze_status==="eyes_closed";
  text("eyeState",sessionStats?.eyeSamplingGap?"Low sample rate":!face?"Face unavailable":!valid?"Uncertain":
    closed?"Closed":face.gaze_status==="estimated"?"Open":"Uncertain");
  text("blinkCount",sessionStats?.blinks||0);
  text("pupilCount",valid&&!closed?eyes.filter(eye=>eye.pupil_px).length+" / 2":"—");
}
function addActivityEvent(s,kind,at){
  if(!activityNames[kind])return;
  if(kind==="blink"){
    s.blinks++;
    text("blinkCount",s.blinks);
  }
  s.events.push({kind,atMs:at});
  s.events=s.events.filter(event=>at-event.atMs<=60000).slice(-20);
  renderLiveTimeline();
  const history=$("activityHistory");
  history.replaceChildren();
  for(const event of s.events.slice().reverse()){
    const item=document.createElement("li");
    const age=Math.max(0,at-event.atMs);
    const relative=age<1000?"just now":age<60000?"<"+(Math.floor(age/1000)+1)+" s ago":Math.floor(age/60000)+" min ago";
    item.textContent=activityNames[event.kind]+" · "+relative;
    history.append(item);
  }
  updateActivityExplainControl();
}
function updateActivityExplainControl(){
  const recent=sessionStats?.events.some(event=>performance.now()-event.atMs<=60000);
  $("explainActivity").disabled=!caps?.activity_explanation?.enabled||
    !$("shareActivity").checked||!recent||sessionStats?.explaining;
}
function presentActivity(data,now){
  const s=sessionStats;
  const kinds=Array.isArray(data.activity)?data.activity.filter(kind=>activityNames[kind]):[];
  const current=new Set(kinds);
  for(const kind of current)if(!s.activity.has(kind))addActivityEvent(s,kind,now);
  s.activity=current;
  if(current.size){
    text("activityNow",[...current].map(kind=>activityNames[kind]).join(" · "));
  }else if(data.faces.length===1&&data.faces[0].gaze_status==="estimated"){
    text("activityNow","No clear gaze or head movement detected");
  }else if(data.faces.length===1){
    text("activityNow",setupHints[data.faces[0].gaze_status]||"Eye and head estimates unavailable");
  }else{
    text("activityNow",data.faces.length?"Keep one face in view":"No face detected");
  }
}
function renderLocalSceneGrid(data){
  const detections=data?.scene?.people?.map(person=>({
    box:person.box_xyxy,
    label:"Person detected"+(Number.isFinite(person.depth_m)?` · estimated depth ${person.depth_m} m`:"")
  }))||data?.faces?.map(face=>({
    box:[face.box_px[0],face.box_px[1],face.box_px[0]+face.box_px[2],face.box_px[1]+face.box_px[3]],
    label:"Face detected"
  }))||[];
  const [width,height]=data?.frame_size_px||[0,0];
  const cells=sceneCells.map(()=>[]);
  if(width>0&&height>0){
    for(const detection of detections){
      const [left,top,right,bottom]=detection.box;
      sceneCells.forEach((_,index)=>{
        const row=Math.floor(index/3),column=index%3;
        const cellLeft=column*width/3,cellRight=(column+1)*width/3;
        const cellTop=row*height/3,cellBottom=(row+1)*height/3;
        if(right>cellLeft&&left<cellRight&&bottom>cellTop&&top<cellBottom)
          cells[index].push(detection.label);
      });
    }
  }
  const grid=$("localSceneGrid");
  grid.replaceChildren();
  sceneCells.forEach((name,index)=>{
    const cell=document.createElement("div");
    cell.setAttribute("role","gridcell");
    const heading=document.createElement("strong");
    heading.textContent=name.replaceAll("-"," ");
    const detail=document.createElement("span");
    detail.textContent=width&&height
      ?cells[index].join(" · ")||"No local person detection"
      :"Waiting for a live frame";
    cell.append(heading,detail);grid.append(cell);
  });
  if(!data){
    text("localSceneCaption","Local detections will appear here. A missing detection does not prove a region is empty.");
    return;
  }
  if(data.board){
    text("localSceneCaption","Local grid is paused during camera calibration.");
    return;
  }
  text("localSceneCaption",data.scene
    ?`Local scene model: ${detections.length} person detection${detections.length===1?"":"s"} across the current frame.`
    :`Local face model: ${detections.length} face detection${detections.length===1?"":"s"} across the current frame.`);
}
function updateSceneExplainControl(){
  $("sceneImageConsent").disabled=!caps?.scene_explanation?.enabled||!webcamRunning;
  $("describeScene").disabled=!caps?.scene_explanation?.enabled||!webcamRunning||
    !$("sceneImageConsent").checked||sceneExplainInFlight||canvas.width<32;
}
function presentSceneExplanation(result){
  text("sceneSummary",result.summary);
  const grid=$("sceneRegionGrid");
  grid.replaceChildren();
  for(const region of result.regions){
    const cell=document.createElement("div");
    cell.setAttribute("role","gridcell");
    const heading=document.createElement("strong");
    heading.textContent=region.cell.replaceAll("-"," ");
    const detail=document.createElement("span");
    detail.textContent=region.description;
    cell.append(heading,detail);grid.append(cell);
  }
  $("sceneExplainOutput").hidden=false;
}
function recordStats(data,now,angles,capturedAt){
  const s=sessionStats;
  s.frames++;s.first ||= now;s.last=now;
  s.size=data.frame_size_px.join(" × ");
  if(s.detail&&s.recent.length&&now-s.recent.at(-1)>450)s.eyeSamplingGap=true;
  if(Number.isFinite(capturedAt))s.roundTrips.push(Math.max(0,now-capturedAt));
  if(s.roundTrips.length>1000)s.roundTrips.shift();
  s.recent.push(now);
  if(s.recent.length>24)s.recent.shift();
  if(angles)s.good++;
  else {
    const reason=frameStatus(data);
    s.issues.set(reason,(s.issues.get(reason)||0)+1);
  }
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
  const roundTrips=s.roundTrips.slice().sort((a,b)=>a-b);
  const roundTripP95=roundTrips.length?roundTrips[Math.ceil(roundTrips.length*.95)-1]:null;
  const duration=s.last-s.first;
  const rate=duration>0?((s.frames-1)*1000/duration).toFixed(1)+" fps":"—";
  text("rate",rate);
  text("lat",Math.round(p95)+" ms server · "+(roundTripP95===null?"—":Math.round(roundTripP95)+" ms end-to-end")+" p95");
  text("angles","—");
  text("resolution",s.size);
  text("reportTitle","Session summary");
  const metrics=s.frames+" frames received · "+rate+" · "+Math.round(p95)+" ms server p95 · "+
    (roundTripP95===null?"—":Math.round(roundTripP95)+" ms end-to-end p95")+(s.frames>1000?" (latest 1,000)":"");
  const direction=s.analysis==="direction"&&caps?.browser_input.gaze;
  text("reportData",metrics);
  text("reportCoverage",direction?s.good+"/"+s.frames+" gaze estimates · "+Math.round(100*s.good/s.frames)+"% coverage"+(s.detail?" · "+s.blinks+" reported blink events":""):"");
  const notes=[];
  if(direction){
    for(const [reason,count] of [...s.issues].sort((a,b)=>b[1]-a[1])){
      notes.push(count+" × "+(setupHints[reason]||"No eye estimate"));
    }
  }
  text("reportHint",notes.length?notes.join(" · ")+". Missing angles are left blank.":"");
  $("empty").hidden=true;$("sessionReport").hidden=false;
}
function updateProgress(){
  const now=performance.now();
  if(gazePointerLastTime&&now-gazePointerLastTime>500)hideGazePointer();
  if(screenMap&&$("autoDrift").checked&&now>=screenMap.nextCheck&&webcamRunning&&$("gazeCalibrationOverlay").hidden)startDriftCheck();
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
  $("eyeOption").hidden=sceneMode()||!caps?.browser_input.iris;
  $("eyeDetail").disabled=busy;
  $("stopPreview").hidden=!busy;
  $("quickCheck").hidden=busy||sceneMode();
  $("quickHelp").hidden=sceneMode()||busy;
  $("pointerTools").hidden=sceneMode()||!!stopAt;
  $("modes").hidden=!caps?.scene_analysis?.enabled;
  $("analysis").disabled=busy;
  $("open").hidden=busy||$("analysis").value==="calibrated";
  $("boardHelp").hidden=$("analysis").value!=="calibrated";
  $("sceneHelp").hidden=!sceneMode();
  $("activityPanel").hidden=!caps?.browser_input.enabled||sceneMode();
  $("sarvamControls").hidden=!caps?.activity_explanation?.enabled;
  $("liveScenePanel").hidden=!caps?.browser_input.enabled;
  $("sceneExplainPanel").hidden=!caps?.scene_explanation?.enabled;
  $("sceneExplainUnavailable").hidden=!caps?.browser_input.enabled||!!caps?.scene_explanation?.enabled;
  text("sceneExplainUnavailable",caps?.scene_explanation?.reason||"");
  updateActivityExplainControl();
  updateSceneExplainControl();
  const allowed=caps?.browser_input.enabled && $("notice").checked;
  $("quickCheck").disabled=$("webcamStart").disabled=$("open").disabled=!allowed||busy;
  $("webcamStop").hidden=!busy;
  $("webcamStart").hidden=busy;
  $("notice").disabled=busy||!caps?.browser_input.enabled;
  $("logout").hidden=!caps;
  $("login").hidden=!!caps;
  $("env").classList.toggle("active",!!caps);
  text("env",caps?.environment||"Signed out");
  text("model",sceneMode()?"RF-DETR · DWPose · Depth Anything · DINOv2 · Gaze-LLE · "+(caps?.scene_analysis?.eye_model||"Intel gaze")+". Experimental estimates only.":!caps?"Model status will appear after you connect.":!caps.browser_input.enabled?
    "Browser input is disabled on this server.":caps.browser_input.gaze?
    "OpenVINO · Live direction. Keep one face in view. Dim, blurred or small faces can pause tracking.":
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
  $("autoDrift").checked=false;
  text("eyeState","—");text("pupilCount","—");text("blinkCount","0");
  resetScreenMap();
  $("analysis").value="direction";sceneRows=[];$("scenePanel").hidden=true;text("measurements","");text("sceneInfo","");
  sessionStats=null;$("sessionReport").hidden=true;$("empty").hidden=false;
  for(const id of ["reportData","reportCoverage","reportHint","resolution","rate","lat","device","angles"])text(id,"");
  caps=null; token=""; samples=[];
  $("shareActivity").checked=false;
  text("activityNow","Waiting for a camera session.");
  $("activityHistory").replaceChildren();text("activityExplanation","");
  $("sceneImageConsent").checked=false;
  text("localSceneCaption","Waiting for a camera frame.");
  renderLocalSceneGrid(null);
  text("sceneExplainStatus","");text("sceneSummary","");
  $("sceneExplainOutput").hidden=true;$("sceneRegionGrid").replaceChildren();
  $("notice").checked=false;
  for(const id of ["pout","health","tok"]) text(id,"");
  $("plot").getContext("2d").clearRect(0,0,$("plot").width,$("plot").height);
  $("timelineCsv").disabled=true;$("exportLive").disabled=true;
  text("count",0); controls(); message("Disconnected. Session data cleared.");
  renderLiveTimeline(true);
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
  $("eyePanel").hidden=true;
  session++; starting=false;webcamRunning=false;
  closeSnapshot();
  $("snapshotTools").hidden=true;
  $("snapshotFrame").width=0;$("snapshotFrame").hidden=true;
  if(sessionStats?.analysis==="direction"&&!sceneRows.length)$("scenePanel").hidden=true;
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
  $("calibratePointer").disabled=true; clearGazeCalibration(true);
  text("gazeCalibrationStatus","Start the camera, calibrate and validate to enable the page pointer.");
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
  ws.onopen=()=>{
    const setup={source,adult_notice:true,analysis};
    if(!isScene&&caps?.browser_input.iris)setup.eye_detail=$("eyeDetail").checked;
    if(current===session)ws.send(JSON.stringify(setup));
  };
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
        updateSceneExplainControl();
        sessionStats.detail=Boolean(data.eye_detail);
        $("eyePanel").hidden=!sessionStats.detail;
        $("exportLive").disabled=true;
        $("stage").classList.toggle("mirror",!file);
        $("stage").hidden=false; $("empty").hidden=true;
        $("signal").classList.add("active");text("signal",file?"Video · sampled":"Camera · live");
        text("device",data.device||"CPU");
        $("calibratePointer").disabled=quick||!!file||isScene||!caps.browser_input.gaze;
        syncGazeCalibrationControls();
        $("snapshotTools").hidden=quick||!!file||isScene||!caps.scene_analysis?.enabled;
        $("snapshot").disabled=true;
      }else{
        const capturedAt=pendingSince;
        pendingSince=0;updateProgress();renderFrame(data,capturedAt);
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
    packet=framePacket(packet);
    lastSent=video.currentTime;pendingSince=performance.now();ws.send(packet);
    timer=setTimeout(()=>fail("Inference timed out."),isScene?90000:15000);
  }
}
function framePacket(packet){
  const {width:w,height:h}=canvas;
  if(!packet||packet.length!==4+w*h*4)packet=new Uint8Array(4+w*h*4);
  const header=new DataView(packet.buffer);
  header.setUint16(0,w);header.setUint16(2,h);
  packet.set(pixels.getImageData(0,0,w,h).data,4);
  return packet;
}
// The optional scene analysis uses a second, one-frame connection. Its
// response must never overwrite the live overlay or affect direction stats.
let snapshotSocket=null,snapshotTimer=0;
function closeSnapshot(note){
  clearTimeout(snapshotTimer);
  if(snapshotSocket){
    snapshotSocket.onmessage=snapshotSocket.onopen=snapshotSocket.onclose=null;
    snapshotSocket.close();
    snapshotSocket=null;
    text("sceneInfo",note||"Snapshot cancelled.");
  }
  $("snapshot").disabled=false;
}
$("snapshot").onclick=()=>{
  if(!webcamRunning||snapshotSocket||$("snapshotTools").hidden||document.hidden||!canvas.width)return;
  const at=lastSent, still=$("snapshotFrame");
  still.width=canvas.width;still.height=canvas.height;
  const ctx=still.getContext("2d");
  ctx.drawImage(canvas,0,0);
  still.hidden=false;$("scenePanel").hidden=false;$("snapshot").disabled=true;
  $("measurements").replaceChildren();
  text("sceneInfo","Analyzing snapshot at "+at.toFixed(1)+" s. Live direction continues.");
  const packet=framePacket();
  let ws;
  try{ws=snapshotSocket=connectSocket("/v2/live/gaze");}
  catch{ $("snapshot").disabled=false;text("sceneInfo","Scene connection unavailable.");return; }
  snapshotTimer=setTimeout(()=>closeSnapshot("Snapshot timed out. Try again."),90000);
  ws.onopen=()=>ws.send(JSON.stringify({source:"camera",adult_notice:true,analysis:"scene"}));
  ws.onclose=e=>closeSnapshot(e.code===4429?"Both live slots are busy. Retry later.":"Snapshot unavailable. Check the scene service.");
  ws.onmessage=event=>{
    if(ws!==snapshotSocket||document.hidden)return;
    try{
      const data=JSON.parse(event.data);
      if(data.ready){ws.send(packet);return;}
      if(!data.scene)throw Error();
      const frame=(sceneRows.at(-1)?.frame||0)+1;
      presentScene({...data,frame},ctx,at);
      closeSnapshot("Snapshot at "+at.toFixed(1)+" s · "+data.scene.people.length+" person detections · "+(data.processing_ms/1000).toFixed(1)+" s processing");
    }catch{closeSnapshot("Could not read the scene response. Retry.")}
  };
};
function renderFrame(data,capturedAt){
  const [w,h]=data.frame_size_px, overlay=$("overlay"), ctx=overlay.getContext("2d");
  if(overlay.width!==w||overlay.height!==h){overlay.width=w;overlay.height=h;}
  else ctx.clearRect(0,0,w,h);
  for(const face of data.faces){
    const [x,y,bw,bh]=face.box_px;
    ctx.strokeStyle=setupHints[face.gaze_status]?"#ffcb69":"#52f1bf";ctx.lineWidth=2;ctx.strokeRect(x,y,bw,bh);
    for(const eye of face.eyes||[]){
      if(eye.iris_px){
        ctx.beginPath();ctx.arc(...eye.iris_px,Math.max(4,bw*.03),0,Math.PI*2);
        ctx.strokeStyle="#52f1bf";ctx.lineWidth=1.5;ctx.stroke();
      }
      if(eye.pupil_px){
        ctx.beginPath();ctx.arc(...eye.pupil_px,2,0,Math.PI*2);
        ctx.fillStyle="#ffcb69";ctx.fill();
      }
    }
    if(face.gaze_status==="estimated"){
      const ray=gazeOverlayRay(face,w);
      ctx.beginPath();ctx.moveTo(w-ray.originX,ray.originY);ctx.lineTo(w-ray.tipX,ray.tipY);
      ctx.strokeStyle="#37d5ff";ctx.lineWidth=4;ctx.stroke();
      ctx.fillStyle="white";ctx.beginPath();ctx.arc(w-ray.tipX,ray.tipY,4,0,Math.PI*2);ctx.fill();
    }
  }
  const face=data.faces[0], angles=data.faces.length===1?face?.gaze_angles_deg:null;
  const now=performance.now();
  recordStats(data,now,angles,capturedAt);
  presentActivity(data,now);
  presentEyeDetail(data);
  renderLocalSceneGrid(data);
  updateSceneExplainControl();
  const roundTrip=Number.isFinite(capturedAt)?Math.max(0,now-capturedAt):null;
  text("count",data.frame_seq);
  text("lat",data.processing_ms.toFixed(0)+" ms server · "+(roundTrip===null?"—":Math.round(roundTrip)+" ms total"));
  text("angles",angles?angles.map(v=>Math.round(v)+"°").join(" / "):"—");
  const status=frameStatus(data);
  sessionStats.timeline.push({
    recordedAt:new Date().toISOString(),
    frameSeq:data.frame_seq,
    status:angles?"estimated":status,
    angles:angles?.map(value=>Number(value.toFixed(2)))||null,
    activity:(Array.isArray(data.activity)?data.activity:[]).filter(kind=>activityNames[kind])
  });
  if(sessionStats.timeline.length>240)sessionStats.timeline.shift();
  renderLiveTimeline();
  text("webcamStatus",angles?"Direction estimated":!face?"No face detected":setupHints[status]||"Face detected");
  webcamLastFrameSeq=data.frame_seq;
  if(!snapshotSocket)$("snapshot").disabled=false;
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
      presentScene(data,ctx,lastSent);
      const estimates=data.faces.filter(f=>f.gaze_status==="estimated").length;
      text("webcamStatus",scene.people.length+" person detections · "+estimates+" eye estimates");
      text("sceneInfo",scene.calibrated?"Calibrated 3D · experimental":"Estimated depth and gaze target · 3D hits require lens calibration");
    }
  }
  if(angles)updateGazePointer(data,capturedAt);else hideGazePointer();
  collectCalibrationFrame(data,capturedAt);collectValidationFrame(data,capturedAt);
  const pose=data.faces.length===1?face.head_pose_deg:null;
  const single=data.faces.length===1?face:null;
  const blink=sessionStats.detail?Number(Array.isArray(data.activity)&&data.activity.includes("blink")):"";
  const eyeFields=[0,1].flatMap(i=>{
    const eye=single?.eyes?.[i];
    return [eye?.openness??"",...(eye?.iris_px||["",""]),...(eye?.pupil_px||["",""])];
  });
  samples.push([data.frame_seq,lastSent.toFixed(3),data.processing_ms,...(angles||["",""]),status,...(pose||["","",""]),blink,...eyeFields]);
  if(samples.length>10000)samples.shift();
  $("exportLive").disabled=false;
  if(!sessionStats.plotted||now-sessionStats.plotted>=100){sessionStats.plotted=now;plot();}
}
function presentScene(data,ctx,at){
  const {scene,frame_size_px:[w,h]}=data;
  sceneRows.push({frame:data.frame??data.frame_seq,media_seconds:at,processing_ms:data.processing_ms,...scene});
  if(sceneRows.length>500)sceneRows.shift();
  $("saveScene").disabled=false;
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
$("shareActivity").onchange=updateActivityExplainControl;
$("sceneImageConsent").onchange=updateSceneExplainControl;
$("describeScene").onclick=async()=>{
  if(!caps?.scene_explanation?.enabled||!webcamRunning||!$("sceneImageConsent").checked||canvas.width<32)return;
  sceneExplainInFlight=true;updateSceneExplainControl();
  text("sceneExplainStatus","Sending one current still image to Sarvam. SightLine does not store the image.");
  try{
    const result=await api("POST","/v2/scene/explain",{
      external_processing_confirmed:true,
      image_data_url:canvas.toDataURL("image/jpeg",0.65)
    });
    presentSceneExplanation(result);
    text("sceneExplainStatus","One still image was analyzed. Sarvam may process it under its provider terms.");
  }catch(error){text("sceneExplainStatus",error.message);}
  finally{sceneExplainInFlight=false;updateSceneExplainControl();}
};
$("explainActivity").onclick=async()=>{
  const now=performance.now();
  const events=(sessionStats?.events||[])
    .filter(event=>now-event.atMs<=60000)
    .slice(-20)
    .map(event=>({kind:event.kind,at_seconds:Math.min(60,Math.floor((now-event.atMs)/1000))}));
  if(!caps?.activity_explanation?.enabled||!$("shareActivity").checked)return;
  if(!events.length){
    updateActivityExplainControl();
    text("activityExplanation","No movement labels from the last minute to explain.");
    return;
  }
  sessionStats.explaining=true;updateActivityExplainControl();
  text("activityExplanation","Asking Sarvam to explain recent local event labels. No frames are sent.");
  try{
    const result=await api("POST","/v2/activity/explain",{external_processing_confirmed:true,events});
    text("activityExplanation",result.summary);
  }catch(error){text("activityExplanation",error.message);}
  finally{
    if(sessionStats)sessionStats.explaining=false;
    updateActivityExplainControl();
  }
};
$("exportLive").onclick=()=>{
  const eyes=["image_left","image_right"].flatMap(side=>["openness","iris_x","iris_y","pupil_x","pupil_y"].map(key=>side+"_"+key));
  save("directions.csv","frame,media_seconds,processing_ms,yaw_deg,pitch_deg,status,head_yaw_deg,head_pitch_deg,head_roll_deg,blink_event,"+eyes.join(",")+"\n"+samples.map(row=>row.join(",")).join("\n"));
};
$("cancel").onclick=()=>cancelGazeCalibration("Cancelled.");
window.addEventListener("keydown",e=>{if(e.key==="Escape"&&!$("gazeCalibrationOverlay").hidden)$("cancel").click();});
window.addEventListener("resize",()=>{if(webcamRunning)clearGazeCalibration();});
document.addEventListener("visibilitychange",()=>{if(document.hidden&&(socket||starting))stopLive("Stopped while the tab was hidden.");});
window.addEventListener("pagehide",disconnect);
controls();

function csvCell(value){return '"'+String(value??"").replaceAll('"','""')+'"';}
$("timelineCsv").onclick=()=>{
  const entries=sessionStats?.timeline||[];
  if(!entries.length)return;
  const rows=[["recorded_at","frame","status","yaw_deg","pitch_deg","activity"],
    ...entries.map(entry=>[
      entry.recordedAt,entry.frameSeq,entry.status,entry.angles?.[0]??"",entry.angles?.[1]??"",entry.activity.join("|")
    ])];
  save("sightline-live-timeline.csv",rows.map(row=>row.map(csvCell).join(",")).join("\r\n"));
};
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
action("att","pout",()=>api("GET","/v2/privacy/attestation"));
action("ver","pout",()=>api("GET","/v2/privacy/audit/verify"));
action("export","pout",async()=>{
  save("sightline-audit.jsonl",await api("GET","/v2/privacy/audit/export"),"application/x-ndjson");
  return "Audit log exported.";
});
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
