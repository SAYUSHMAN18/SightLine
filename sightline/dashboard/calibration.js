"use strict";
let gazeCalibration=null,gazeCalibrationRun=null,gazeValidationRun=null,gazePointerPoint=null,gazePointerLastTime=0,gazeKalmanState=null,gazeKalmanEmaPoint=null,gazeKdePoints=[],gazeKdeSpread=[0,0],pointerFilter="ema",lissajousAnimation=0,overlaySocket=null,overlayHeartbeat=0,lastOverlayUpdate="",lastOverlayUrl="";
const calibrationTargetSets={
 "5":[[.5,.5],[.08,.12],[.92,.12],[.08,.88],[.92,.88]],
 "9":[[.08,.12],[.5,.12],[.92,.12],[.08,.5],[.5,.5],[.92,.5],[.08,.88],[.5,.88],[.92,.88]],
 "16":[[.1,.1],[.37,.1],[.63,.1],[.9,.1],[.1,.37],[.37,.37],[.63,.37],[.9,.37],[.1,.63],[.37,.63],[.63,.63],[.9,.63],[.1,.9],[.37,.9],[.63,.9],[.9,.9]],
 "25":Array.from({length:25},(_,index)=>{
  const row=Math.floor(index/5),column=row%2?4-index%5:index%5;
  return [.1+.2*column,.1+.2*row];
 })
};
const calibrationModelTypes={"5":"linear","9":"quadratic","16":"quadratic","25":"quadratic",lissajous:"quadratic"};
let calibrationTargets=calibrationTargetSets["25"];
const validationTargets=[[.25,.25],[.75,.25],[.25,.75],[.75,.75],[.5,.25]];
const calibrationSamplesPerTarget=9,validationSamplesPerTarget=6;
const lissajousDurationMs=18000,lissajousSampleIntervalMs=200,lissajousMinimumSamples=50,lissajousMaximumSamples=90;
$("calibratePointer").onclick=startGazeCalibration;
$("validatePointer").onclick=startGazeValidation;
$("clearPointer").onclick=()=>clearGazeCalibration();
$("checkCenter").onclick=startDriftCheck;
$("autoDrift").onchange=()=>{if(screenMap)screenMap.nextCheck=performance.now()+180000;};
$("displayMode").disabled=!document.fullscreenEnabled;
$("displayMode").onclick=async()=>{
 if(!document.fullscreenEnabled){
  text("gazeCalibrationStatus","Full-screen mode is not supported by this browser.");
  return;
 }
 if(!$("gazeCalibrationOverlay").hidden){
  text("gazeCalibrationStatus","Cancel the active calibration before changing display mode.");
  return;
 }
 try{
  if(document.fullscreenElement)await document.exitFullscreen();
  else await document.documentElement.requestFullscreen();
 }catch(error){
  text("gazeCalibrationStatus","Full-screen mode failed: "+error.message);
 }
};
document.addEventListener("fullscreenchange",()=>{
 const active=document.fullscreenElement===document.documentElement;
 $("displayMode").textContent=active?"Exit full screen":"Full-screen calibration";
 $("displayMode").setAttribute("aria-pressed",String(active));
 if(active)text("gazeCalibrationStatus","Full-screen display active. Calibrate and validate here; exiting changes the viewport and clears the mapping.");
});
$("calibrationDensity").addEventListener("change",()=>{
 const mode=$("calibrationDensity").value;
 if(mode!=="lissajous")calibrationTargets=calibrationTargetSets[mode];
 const label=mode==="lissajous"?"continuous Lissajous path for 18 seconds":`${calibrationTargets.length}-point pattern`;
 $("gazeCalibrationStatus").textContent=`Start the camera and follow the ${label}. Validate with five more targets to enable the page pointer and screen map.`;
});
$("pointerFilter").addEventListener("change",()=>{
 pointerFilter=$("pointerFilter").value;
 hideGazePointer();
});
if(window.sightlineDesktop){
 $("desktopOverlayTools").hidden=false;
 window.sightlineDesktop.getDisplays().then(displays=>{
  $("desktopDisplay").replaceChildren(...displays.map(display=>{
   const option=document.createElement("option");
   option.value=display.id;
   option.textContent=`${display.label} · ${display.bounds.width} × ${display.bounds.height}`;
   return option;
  }));
 }).catch(error=>text("gazeCalibrationStatus","Could not list desktop displays: "+error.message));
}
$("exportProfile").onclick=()=>{
 if(!gazeCalibration)return;
 save("sightline-gaze-profile.json",JSON.stringify(serializeCalibrationProfile(),null,2),"application/json");
 text("gazeCalibrationStatus","Calibration profile exported. It contains your screen mapping, not camera images.");
};
$("importProfile").onclick=()=>$("profileFile").click();
$("profileFile").addEventListener("change",async()=>{
 const file=$("profileFile").files?.[0];
 if(!file)return;
 try{
  if(file.size>32768)throw new Error("Profile file is larger than 32 KB.");
  importCalibrationProfile(JSON.parse(await file.text()));
 }catch(error){
  text("gazeCalibrationStatus","Profile import failed: "+error.message);
 }finally{
  $("profileFile").value="";
 }
});
$("createOverlay").onclick=async()=>{
 if(!screenMap||!gazeCalibration)return;
 stopObsOverlay();
 try{
  const response=await api("POST","/v2/webcam/obs-overlay");
  const url=new URL(response.url,location.href);
  lastOverlayUrl=url.href;
  $("overlayUrl").value=url.href;
  $("overlayTools").hidden=false;
  const ws=overlaySocket=connectSocket("/v2/live/obs-overlay/control");
  ws.onopen=()=>{
   ws.send(JSON.stringify({code: url.searchParams.get("key")}));
   overlayHeartbeat=setInterval(()=>{if(ws.readyState===1)ws.send(JSON.stringify({type:"ping"}));},5000);
  };
  ws.onmessage=event=>{
   const message=JSON.parse(event.data);
   if(message.ready){
    lastOverlayUpdate="";
    if(gazePointerPoint)publishOverlayUpdate({type:"point",x:gazePointerPoint[0],y:gazePointerPoint[1]});
    else publishOverlayUpdate({type:"hidden"});
    text("gazeCalibrationStatus","OBS overlay ready. Copy the URL into an OBS Browser Source; the link expires in 10 minutes.");
   }
  };
  ws.onclose=()=>{
   if(overlaySocket!==ws)return;
   overlaySocket=null;lastOverlayUpdate="";clearInterval(overlayHeartbeat);overlayHeartbeat=0;
   text("gazeCalibrationStatus","OBS overlay disconnected or expired. Create a new URL to reconnect.");
  };
  $("overlayUrl").focus();$("overlayUrl").select();
 }catch(error){
  stopObsOverlay();
  text("gazeCalibrationStatus","OBS overlay failed: "+error.message);
 }
};
$("closeOverlay").onclick=()=>stopObsOverlay();
$("launchDesktopOverlay").onclick=async()=>{
 if(!window.sightlineDesktop||!lastOverlayUrl)return;
 try{
  const opened=await window.sightlineDesktop.openOverlay(lastOverlayUrl,$("desktopDisplay").value);
  text("gazeCalibrationStatus",`Native pointer overlay active on display ${opened.displayId}.`);
 }catch(error){
  text("gazeCalibrationStatus","Native overlay failed: "+error.message);
 }
};
$("closeDesktopOverlay").onclick=async()=>{
 try{
  await window.sightlineDesktop?.closeOverlay();
  text("gazeCalibrationStatus","Native desktop overlay closed.");
 }catch(error){
  text("gazeCalibrationStatus","Could not close the native overlay: "+error.message);
 }
};

let fitGeneration=0,screenMap=null;
const regions=["Top left","Top","Top right","Left","Center","Right","Bottom left","Bottom","Bottom right"];
function hideGazePointer(){
 gazePointerPoint=null;gazePointerLastTime=0;gazeKalmanState=null;gazeKalmanEmaPoint=null;gazeKdePoints=[];
 $("gazePointer").classList.remove("visible");
 publishOverlayUpdate({type:"hidden"});
 if(screenMap?.visit){
  screenMap.visit=null;
  text("regionLabel","Waiting for gaze");
  paintDwell();
 }
}
function resetScreenMap(){
 screenMap=null;
 text("regionLabel","Waiting for gaze");
 $("screenMap").hidden=true;
 $("dwellGrid").replaceChildren();
 text("mapStatus","");
 hideGazePointer();
}
function beginScreenMap(medianPx,worstPx){
 screenMap={ms:Array(9).fill(0),visit:null,medianPx,worstPx,width:innerWidth,height:innerHeight,nextCheck:performance.now()+180000};
 text("driftNote","Look at the center target during the check. A correction starts a new map after validation.");
 $("autoDrift").disabled=false;
 $("dwellGrid").replaceChildren(...regions.map(name=>{
  const cell=document.createElement("div");
  cell.append(name,document.createElement("strong"));
  return cell;
 }));
 $("screenMap").hidden=false;
 paintDwell();
}
function paintDwell(){
 const {ms,visit,medianPx}=screenMap;
 const peak=Math.max(1000,...ms);
 [...$("dwellGrid").children].forEach((cell,i)=>{
  cell.classList.toggle("current",i===visit?.index);
  cell.style.backgroundColor="hsl(170 55% "+(96-28*ms[i]/peak)+"%)";
  cell.lastChild.textContent=(ms[i]/1000).toFixed(1)+" s";
 });
 text("mapStatus",(ms.reduce((a,b)=>a+b,0)/1000).toFixed(1)+" s counted · "+Math.round(medianPx)+" px median validation error");
}
function recordDwell(x,y,at){
 const index=Math.min(2,Math.floor(x*3))+3*Math.min(2,Math.floor(y*3));
 const visit=screenMap.visit;
 if(!visit||index!==visit.index||at<=visit.last||at-visit.last>350){
  screenMap.visit={index,start:at,last:at};
  text("regionLabel","Settling");
 }else{
  if(at-visit.start>=250){
   if(visit.last-visit.start<250){
    text("regionLabel",regions[index]);
    window.dispatchEvent(new CustomEvent("sightline:region",{detail:{region:regions[index],index}}));
   }
   screenMap.ms[index]+=at-(visit.last-visit.start<250?visit.start:visit.last);
  }
  visit.last=at;
 }
 paintDwell();
}
$("exportMap").onclick=()=>{
 if(!screenMap)return;
 const {ms,width,height,medianPx,worstPx}=screenMap;
 const rows=regions.map((name,i)=>[name,Math.round(ms[i]),width,height,medianPx.toFixed(1),worstPx.toFixed(1)].join(","));
 save("screen-dwell.csv","region,dwell_ms,width_css_px,height_css_px,median_error_px,worst_error_px\n"+rows.join("\n"));
};

function median(values){const sorted=[...values].sort((a,b)=>a-b),mid=Math.floor(sorted.length/2);return sorted.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2}
function setGazePointer(x,y){
 const pointer=$("gazePointer");
 pointer.style.left=`${x*window.innerWidth}px`;pointer.style.top=`${y*window.innerHeight}px`;
 pointer.classList.add("visible");
 publishOverlayUpdate({type:"point",x,y});
}
function gazeInputAvailable(){
 return webcamRunning&&!fileURL&&!sceneMode()&&!stopAt&&Boolean(caps?.browser_input.gaze);
}
function syncGazeCalibrationControls(){
 const available=gazeInputAvailable();
 const state=$("pointerStatus");
 if(state){
  state.textContent=screenMap?"Validated":gazeCalibration?"Calibration ready":"Not calibrated";
  state.classList.toggle("active",Boolean(screenMap));
 }
 $("checkCenter").disabled=!available||!screenMap||!!gazeValidationRun;
 $("calibratePointer").disabled=!available||Boolean(gazeCalibrationRun||gazeValidationRun);
 $("validatePointer").disabled=!available||!gazeCalibration||Boolean(gazeCalibrationRun||gazeValidationRun);
 $("importProfile").disabled=!available||Boolean(gazeCalibrationRun||gazeValidationRun);
 $("exportProfile").disabled=!gazeCalibration;
 $("createOverlay").disabled=!available||!gazeCalibration||!screenMap||Boolean(gazeCalibrationRun||gazeValidationRun)||!caps?.obs_overlay;
}
function stopObsOverlay(){
 const closing=overlaySocket;overlaySocket=null;lastOverlayUpdate="";
 clearInterval(overlayHeartbeat);overlayHeartbeat=0;
 if(closing){closing.onclose=closing.onmessage=closing.onopen=null;closing.close();}
 lastOverlayUrl="";
 if(window.sightlineDesktop)window.sightlineDesktop.closeOverlay().catch(error=>text("gazeCalibrationStatus","Could not close the native overlay: "+error.message));
 $("overlayTools").hidden=true;$("overlayUrl").value="";
}
function publishOverlayUpdate(update){
 if(!overlaySocket||overlaySocket.readyState!==1)return;
 const message=update.type==="point"
  ?{type:"point",x:Number(update.x.toFixed(4)),y:Number(update.y.toFixed(4))}
  :{type:"hidden"};
 const serialized=JSON.stringify(message);
 if(serialized===lastOverlayUpdate)return;
 overlaySocket.send(serialized);lastOverlayUpdate=serialized;
}
function serializeCalibrationProfile(){
 if(!gazeCalibration)throw new Error("Calibrate before exporting a profile.");
 return {
  format:"sightline-gaze-calibration",
  version:2,
  mapping:gazeCalibration
 };
}
function importCalibrationProfile(profile){
 if(!gazeInputAvailable())throw new Error("Start a live camera session before importing a profile.");
 if(gazeCalibrationRun||gazeValidationRun)throw new Error("Cancel the active calibration before importing a profile.");
 gazeCalibration=readCalibrationProfile(profile);
 if(overlaySocket||lastOverlayUrl)stopObsOverlay();
 resetScreenMap();
 gazePointerPoint=null;gazePointerLastTime=0;gazeKalmanState=null;
 pointerFilter="ema";$("pointerFilter").value="ema";$("pointerFilter").disabled=true;
 $("clearPointer").disabled=false;
 $("calibrationDensity").disabled=true;
 syncGazeCalibrationControls();
 text("gazeCalibrationStatus","Profile imported. Follow five fresh validation targets before the pointer can be enabled.");
}
function readCalibrationProfile(profile){
 if(!profile||typeof profile!=="object"||profile.format!=="sightline-gaze-calibration"||![1,2].includes(profile.version)){
  throw new Error("Unsupported SightLine calibration profile.");
 }
 const mapping=profile.mapping;
 const modelType=profile.version===1?"quadratic":mapping?.model_type;
 const coefficientCount=modelType==="linear"?3:modelType==="quadratic"?6:0;
 const validPair=value=>Array.isArray(value)&&value.length===2&&value.every(Number.isFinite);
 if(!mapping||!validPair(mapping.angle_center_deg)||!validPair(mapping.angle_scale_deg)||
  !Array.isArray(mapping.coefficients_xy)||mapping.coefficients_xy.length!==2||
  !mapping.coefficients_xy.every(row=>Array.isArray(row)&&row.length===coefficientCount&&row.every(Number.isFinite))){
  throw new Error("Profile mapping has an invalid shape or non-finite values.");
 }
 if(mapping.angle_center_deg.some(value=>Math.abs(value)>180)||
  mapping.angle_scale_deg.some(value=>value<.5||value>180)||
  mapping.coefficients_xy.some(row=>row.some(value=>Math.abs(value)>100))){
  throw new Error("Profile mapping values are outside supported bounds.");
 }
 return {
  angle_center_deg:[...mapping.angle_center_deg],
  angle_scale_deg:[...mapping.angle_scale_deg],
  coefficients_xy:mapping.coefficients_xy.map(row=>[...row]),
  model_type:modelType
 };
}
function kalmanAxisStep(state,measurement,dt){
 const measurementVariance=.0025,accelerationVariance=.5;
 const dt2=dt*dt,dt3=dt2*dt;
 const p00=state.p00+2*dt*state.p01+dt2*state.p11+accelerationVariance*dt3/3;
 const p01=state.p01+dt*state.p11+accelerationVariance*dt2/2;
 const p11=state.p11+accelerationVariance*dt;
 const gainDenominator=p00+measurementVariance;
 const gainPosition=p00/gainDenominator,gainVelocity=p01/gainDenominator;
 const residual=measurement-(state.position+dt*state.velocity);
 return {
  position:state.position+dt*state.velocity+gainPosition*residual,
  velocity:state.velocity+gainVelocity*residual,
  p00:(1-gainPosition)*p00,
  p01:(1-gainPosition)*p01,
  p11:p11-gainVelocity*p01
 };
}
function smoothKalmanPoint(point,dtMs){
 const dt=dtMs/1000;
 if(!gazeKalmanState||dt<=0||dt>.35){
  gazeKalmanState=point.map(position=>({position,velocity:0,p00:.0025,p01:0,p11:.25}));
 }else{
  gazeKalmanState=gazeKalmanState.map((state,index)=>kalmanAxisStep(state,point[index],dt));
 }
 const filtered=gazeKalmanState.map(state=>state.position);
 if(!filtered.every(value=>Number.isFinite(value)&&value>=0&&value<=1)){
  gazeKalmanState=point.map(position=>({position,velocity:0,p00:.0025,p01:0,p11:.25}));
  return point;
 }
 return filtered;
}
function smoothKdePoint(point,at,dtMs){
 if(dtMs<=0||dtMs>350)gazeKdePoints=[];
 gazeKdePoints.push({at,point});
 while(gazeKdePoints.length&&at-gazeKdePoints[0].at>500)gazeKdePoints.shift();
 if(gazeKdePoints.length>60)gazeKdePoints.shift();
 const bandwidth=.08,bandwidthSquared=bandwidth*bandwidth;
 const densityAt=estimate=>gazeKdePoints.reduce((sum,sample)=>{
  const dx=sample.point[0]-estimate[0],dy=sample.point[1]-estimate[1];
  return sum+Math.exp(-(dx*dx+dy*dy)/(2*bandwidthSquared));
 },0);
 let bestPoint=point,bestDensity=-1;
 for(const sample of gazeKdePoints){
  let estimate=sample.point;
  for(let iteration=0;iteration<12;iteration++){
   let weightSum=0,x=0,y=0;
   for(const candidate of gazeKdePoints){
    const dx=candidate.point[0]-estimate[0],dy=candidate.point[1]-estimate[1];
    const weight=Math.exp(-(dx*dx+dy*dy)/(2*bandwidthSquared));
    weightSum+=weight;x+=weight*candidate.point[0];y+=weight*candidate.point[1];
   }
   const next=[x/weightSum,y/weightSum];
   if(Math.hypot(next[0]-estimate[0],next[1]-estimate[1])<.0001){estimate=next;break}
   estimate=next;
  }
  const density=densityAt(estimate);
  const closerToCurrent=Math.hypot(estimate[0]-point[0],estimate[1]-point[1])<
   Math.hypot(bestPoint[0]-point[0],bestPoint[1]-point[1]);
  if(density>bestDensity+1e-9||Math.abs(density-bestDensity)<=1e-9&&closerToCurrent){bestPoint=estimate;bestDensity=density}
 }
 const weightSum=gazeKdePoints.reduce((sum,sample)=>{
  const dx=sample.point[0]-bestPoint[0],dy=sample.point[1]-bestPoint[1];
  return sum+Math.exp(-(dx*dx+dy*dy)/(2*bandwidthSquared));
 },0);
 gazeKdeSpread=[0,1].map(axis=>{
  const variance=gazeKdePoints.reduce((sum,sample)=>{
   const delta=sample.point[axis]-bestPoint[axis],dx=sample.point[0]-bestPoint[0],dy=sample.point[1]-bestPoint[1];
   return sum+Math.exp(-(dx*dx+dy*dy)/(2*bandwidthSquared))*delta*delta;
  },0)/weightSum;
  return 2*Math.sqrt(variance);
 });
 return bestPoint;
}
function filterGazePoint(point,at){
 const dt=at-gazePointerLastTime;
 if(pointerFilter==="none")return point;
 if(pointerFilter==="kalman")return smoothKalmanPoint(point,dt);
 if(pointerFilter==="kde")return smoothKdePoint(point,at,dt);
 if(pointerFilter==="kalman_ema"){
  const filtered=smoothKalmanPoint(point,dt);
  if(!gazeKalmanEmaPoint||dt<=0||dt>350)gazeKalmanEmaPoint=filtered;
  else{
   const previousWeight=Math.pow(.25,dt/33);
   gazeKalmanEmaPoint=filtered.map((value,index)=>gazeKalmanEmaPoint[index]*previousWeight+value*(1-previousWeight));
  }
  return gazeKalmanEmaPoint;
 }
 const alpha=dt<=0||dt>350?1:1-Math.exp(-dt/90);
 gazePointerPoint=gazePointerPoint?point.map((value,index)=>gazePointerPoint[index]+alpha*(value-gazePointerPoint[index])):point;
 return gazePointerPoint;
}
function predictGazePoint(yawDeg,pitchDeg){
 const center=gazeCalibration.angle_center_deg,scale=gazeCalibration.angle_scale_deg;
 const yaw=(yawDeg-center[0])/scale[0],pitch=(pitchDeg-center[1])/scale[1];
 const features=gazeCalibration.model_type==="linear"?[1,yaw,pitch]:[1,yaw,pitch,yaw*yaw,yaw*pitch,pitch*pitch];
 const [coeffX,coeffY]=gazeCalibration.coefficients_xy;
 const x=coeffX.reduce((sum,value,index)=>sum+value*features[index],0);
 const y=coeffY.reduce((sum,value,index)=>sum+value*features[index],0);
 return Number.isFinite(x)&&Number.isFinite(y)?[x,y]:null;
}
function updateGazePointer(result,at=performance.now()){
 if(!gazeCalibration||!screenMap||!$("gazeCalibrationOverlay").hidden)return;
 const face=result.faces.find(item=>item.gaze_status==="estimated"&&Array.isArray(item.gaze_angles_deg)&&item.gaze_angles_deg.length===2);
 if(!face||result.faces.length!==1||performance.now()-at>500)return hideGazePointer();
 if(screenMap.pose&&face.head_pose_deg?.some((v,i)=>Math.abs(v-screenMap.pose[i])>[18,15,15][i])){
  text("webcamStatus","Head position changed · return to your validation pose");
  return hideGazePointer();
 }
 const [mappedX,mappedY]=predictGazePoint(...face.gaze_angles_deg)||[];
 if(![mappedX,mappedY].every(v=>Number.isFinite(v)&&v>=0&&v<=1))return hideGazePointer();
 const raw=[mappedX,mappedY];
 gazePointerPoint=filterGazePoint(raw,at);
 gazePointerLastTime=at;
 const pointer=$("gazePointer");
 if(pointerFilter==="kde"){
  pointer.style.setProperty("--kde-width",`${Math.max(12,Math.min(240,gazeKdeSpread[0]*innerWidth))}px`);
  pointer.style.setProperty("--kde-height",`${Math.max(12,Math.min(240,gazeKdeSpread[1]*innerHeight))}px`);
 }else{
  pointer.style.setProperty("--kde-width","0px");
  pointer.style.setProperty("--kde-height","0px");
 }
 setGazePointer(...gazePointerPoint);
 // Count raw in-window regions. A smoothed point may cross an unvisited cell.
 recordDwell(mappedX,mappedY,at);
}
function gazeOverlayRay(face,frameWidth){
 const [x,y,w,h]=face.box_px,mirroredX=frameWidth-x-w;
 let originX=mirroredX+w/2,originY=y+h/2;
 const eyes=face.eye_boxes_px;
 if(Array.isArray(eyes)&&eyes.length===2&&eyes.every(box=>Array.isArray(box)&&box.length===4&&box.every(Number.isFinite))){
  originX=frameWidth-eyes.reduce((sum,box)=>sum+box[0]+box[2]/2,0)/2;
  originY=eyes.reduce((sum,box)=>sum+box[1]+box[3]/2,0)/2;
 }
 const [gx,gy]=face.gaze_vector_model_xyz,length=Math.max(24,Math.min(w,h)*.7);
 return {originX,originY,tipX:originX-gx*length,tipY:originY-gy*length};
}
function showGazeTarget(run,targets,stage){
 const [x,y]=targets[run.targetIndex];
 $("gazePointer").classList.remove("visible");
 $("gazeCalibrationNote").style.top=y<.35?"75%":"6%";
 run.targetSamples=[];run.lastSampleSeq=null;run.minimumFrameSeq=webcamLastFrameSeq??-1;run.targetStartedAt=performance.now();
 $("gazeCalibrationTarget").style.left=`${x*100}%`;$("gazeCalibrationTarget").style.top=`${y*100}%`;
 $("gazeCalibrationNote").textContent=`Look at the dot and keep your head still · ${stage} target ${run.targetIndex+1} of ${targets.length}`;
 const needed=stage==="Calibration"?calibrationSamplesPerTarget:validationSamplesPerTarget;
 $("gazeCalibrationStatus").textContent=`${stage} target ${run.targetIndex+1}/${targets.length}: hold your gaze until ${needed} valid frames are collected.`;
}
function lissajousTarget(elapsedMs){
 const phase=2*Math.PI*Math.max(0,Math.min(elapsedMs,lissajousDurationMs))/lissajousDurationMs;
 return [.5+.4*Math.sin(3*phase),.5+.4*Math.sin(2*phase)].map(value=>Math.max(.1,Math.min(.9,value)));
}
function animateLissajousTarget(run){
 if(gazeCalibrationRun!==run)return;
 const elapsed=performance.now()-run.startedAt;
 const [x,y]=lissajousTarget(elapsed);
 $("gazeCalibrationTarget").style.left=`${x*100}%`;
 $("gazeCalibrationTarget").style.top=`${y*100}%`;
 if(elapsed<lissajousDurationMs)lissajousAnimation=requestAnimationFrame(()=>animateLissajousTarget(run));
 else lissajousAnimation=0;
}
function startLissajousCalibration(run){
 run.startedAt=performance.now();
 run.minimumFrameSeq=webcamLastFrameSeq??-1;
 run.lastSampleAt=-Infinity;
 run.lastSampleSeq=null;
 run.lastValidAt=run.startedAt;
 run.recentAngles=[];
 $("gazeCalibrationOverlay").hidden=false;
 $("gazeCalibrationOverlay").setAttribute("aria-hidden","false");
 $("gazeCalibrationNote").textContent="Follow the moving dot smoothly; keep your head still.";
 $("gazeCalibrationStatus").textContent="Continuous Lissajous calibration: follow the moving dot for 18 seconds.";
 animateLissajousTarget(run);
}
function startGazeCalibration(){
 if(!webcamRunning){$("gazeCalibrationStatus").textContent="Start the webcam before calibration.";return}
 if(webcamLastFrameSeq===null){$("gazeCalibrationStatus").textContent="Waiting for the first camera frame…";return}
 clearGazeCalibration();
 $("calibrationDensity").disabled=true;
 gazeValidationRun=null;
 syncGazeCalibrationControls();
 const mode=$("calibrationDensity").value;
 gazeCalibrationRun={targetIndex:0,samples:[],mode};
 if(mode==="lissajous")startLissajousCalibration(gazeCalibrationRun);
 else{
  $("gazeCalibrationOverlay").hidden=false;$("gazeCalibrationOverlay").setAttribute("aria-hidden","false");
  showGazeTarget(gazeCalibrationRun,calibrationTargets,"Calibration");
 }
}
function startDriftCheck(){
 if(!gazeInputAvailable()||!screenMap||!gazeCalibration||gazeValidationRun||gazeCalibrationRun)return;
 screenMap.nextCheck=performance.now()+180000;
 hideGazePointer();
 gazeValidationRun={drift:true,targetIndex:0};
 syncGazeCalibrationControls();
 $("gazeCalibrationOverlay").hidden=false;$("gazeCalibrationOverlay").setAttribute("aria-hidden","false");
 showGazeTarget(gazeValidationRun,[[.5,.5]],"Drift check");
}
function finishDriftCheck(angles){
 const center=predictGazePoint(...angles);
 const delta=center?.map(v=>.5-v);
 const error=delta?Math.max(...delta.map(Math.abs)):Infinity;
 if(error<=.03){
  gazeValidationRun=null;
  $("gazeCalibrationOverlay").hidden=true;$("gazeCalibrationOverlay").setAttribute("aria-hidden","true");
  syncGazeCalibrationControls();
  text("driftNote","Center check passed. Mapping unchanged.");
  text("gazeCalibrationStatus","Validated mapping active.");
  return;
 }
 if(error>.12){
  resetScreenMap();
  $("pointerFilter").disabled=true;
  cancelGazeCalibration("Large center shift. Pointer paused. Check your position and recalibrate.");
  return;
 }
 // Keep the previous profile intact until this candidate passes new validation.
 startGazeValidation(delta);
}
function startGazeValidation(correction=null){
 if(!webcamRunning||!gazeCalibration){$("gazeCalibrationStatus").textContent="Start the webcam and complete calibration before validation.";return}
 resetScreenMap();
 stopObsOverlay();
 gazeValidationRun={targetIndex:0,errors:[],offsets:[],poses:[],correction:Array.isArray(correction)?correction:null};
 gazeCalibrationRun=null;
 syncGazeCalibrationControls();
 $("gazeCalibrationOverlay").hidden=false;$("gazeCalibrationOverlay").setAttribute("aria-hidden","false");
 showGazeTarget(gazeValidationRun,validationTargets,"Validation");
 if(gazeValidationRun.correction)text("gazeCalibrationNote","Small center shift detected. Follow five targets to confirm the correction.");
}
function cancelGazeCalibration(message){
 fitGeneration++;
 if(lissajousAnimation){cancelAnimationFrame(lissajousAnimation);lissajousAnimation=0;}
 stopObsOverlay();
 gazeCalibrationRun=null;gazeValidationRun=null;$("gazeCalibrationOverlay").hidden=true;$("gazeCalibrationOverlay").setAttribute("aria-hidden","true");
 $("calibrationDensity").disabled=Boolean(gazeCalibration);
 syncGazeCalibrationControls();
 if(message)$("gazeCalibrationStatus").textContent=message;
}
async function finishGazeCalibration(){
 const run=gazeCalibrationRun;gazeCalibrationRun=null;const generation=++fitGeneration;
 if(lissajousAnimation){cancelAnimationFrame(lissajousAnimation);lissajousAnimation=0;}
 if(run.mode==="lissajous"&&run.samples.length<lissajousMinimumSamples){
  cancelGazeCalibration(`Calibration stopped: collected ${run.samples.length} usable moving-target samples; at least ${lissajousMinimumSamples} are required. Improve lighting or camera stability and retry.`);
  return;
 }
 $("gazeCalibrationNote").textContent="Fitting your personal gaze mapping…";
 const modelType=calibrationModelTypes[$("calibrationDensity").value];
 const calibrationLabel=$("calibrationDensity").value==="lissajous"?"continuous Lissajous":`${calibrationTargets.length}-point`;
 $("gazeCalibrationStatus").textContent=`Fitting the ${calibrationLabel} calibration…`;
 try{
  const mapping=await api("POST","/v2/webcam/calibration",{points:run.samples,model_type:modelType});
  if(generation!==fitGeneration || $("gazeCalibrationOverlay").hidden)return;
  gazeCalibration=mapping;gazePointerPoint=null;$("clearPointer").disabled=false;
  syncGazeCalibrationControls();
  text("gazeCalibrationStatus","Fit ready · "+mapping.fit_method+". Select Validate and follow five new targets.");
  cancelGazeCalibration();
 }catch(error){
  if(generation!==fitGeneration)return;
  cancelGazeCalibration(`Calibration failed: ${error.message}`);
 }
}
function collectGazeAngles(result,run,needed,stage,total,at=performance.now()){
 if(!run||at-run.targetStartedAt<400)return null;
 if(performance.now()-run.targetStartedAt>15000){cancelGazeCalibration("No stable estimate. Check the lighting and try again.");return null;}
 if(!Number.isFinite(result.frame_seq)||result.frame_seq<=run.minimumFrameSeq||result.frame_seq===run.lastSampleSeq)return null;
 run.lastSampleSeq=result.frame_seq;
 const face=result.faces.find(item=>item.gaze_status==="estimated"&&Array.isArray(item.gaze_angles_deg)&&item.gaze_angles_deg.length===2);
 const label=stage+" "+(run.targetIndex+1)+"/"+total+" · ";
 if(!face||result.faces.length!==1||performance.now()-at>500){
  run.targetSamples=[];
  text("gazeCalibrationNote",label+(setupHints[frameStatus(result)]||"Waiting for a fresh eye estimate"));
  return null;
 }
 const [yawDeg,pitchDeg]=face.gaze_angles_deg;
 if(!Number.isFinite(yawDeg)||!Number.isFinite(pitchDeg))return null;
 if(at-run.lastAt>350)run.targetSamples=[];
 run.lastAt=at;
 run.targetSamples.push([yawDeg,pitchDeg]);
 if(run.targetSamples.length>needed)run.targetSamples.shift();
 text("gazeCalibrationNote",label+"Hold still · "+run.targetSamples.length+"/"+needed);
 $("gazeCalibrationStatus").textContent=`${stage} target ${run.targetIndex+1}/${total}: ${run.targetSamples.length}/${needed} valid frames.`;
 if(run.targetSamples.length<needed)return null;
 const center=[0,1].map(i=>median(run.targetSamples.map(sample=>sample[i])));
 const deviations=run.targetSamples.map(([x,y])=>Math.hypot(x-center[0],y-center[1]));
 if(median(deviations)>2.5||deviations.filter(d=>d>5).length>1){
  text("gazeCalibrationNote",label+"Gaze moved. Keep looking at this dot.");
  return null;
 }
 return center;
}
function collectCalibrationFrame(result,at){
 const run=gazeCalibrationRun;if(!run)return;
 if(run.mode==="lissajous"){
  collectLissajousFrame(result,at,run);
  return;
 }
 const angles=collectGazeAngles(result,run,calibrationSamplesPerTarget,"Calibration",calibrationTargets.length,at);
 if(!angles)return;
 const [targetX,targetY]=calibrationTargets[run.targetIndex];
 run.samples.push({
  yaw_deg:angles[0],pitch_deg:angles[1],
  target_x:targetX,target_y:targetY
 });
 if(run.targetIndex+1<calibrationTargets.length){run.targetIndex++;showGazeTarget(run,calibrationTargets,"Calibration")}
 else finishGazeCalibration();
}
function collectLissajousFrame(result,at,run){
 if(!Number.isFinite(result.frame_seq)||result.frame_seq<=run.minimumFrameSeq||result.frame_seq===run.lastSampleSeq)return;
 run.lastSampleSeq=result.frame_seq;
 const elapsed=at-run.startedAt;
 if(elapsed>=lissajousDurationMs){finishGazeCalibration();return}
 if(elapsed<1000||at-run.lastSampleAt<lissajousSampleIntervalMs)return;
 const face=result.faces.find(item=>item.gaze_status==="estimated"&&Array.isArray(item.gaze_angles_deg)&&item.gaze_angles_deg.length===2);
 if(!face||result.faces.length!==1||performance.now()-at>500){
  run.recentAngles=[];
  text("gazeCalibrationNote","Follow the moving dot; waiting for a fresh single-face estimate.");
  return;
 }
 const [yaw,pitch]=face.gaze_angles_deg;
 if(!Number.isFinite(yaw)||!Number.isFinite(pitch))return;
 if(at-run.lastValidAt>350)run.recentAngles=[];
 run.lastValidAt=at;
 run.recentAngles.push([yaw,pitch]);
 if(run.recentAngles.length>3)run.recentAngles.shift();
 const angles=[0,1].map(axis=>median(run.recentAngles.map(sample=>sample[axis])));
 const [targetX,targetY]=lissajousTarget(elapsed);
 run.samples.push({
  yaw_deg:angles[0],pitch_deg:angles[1],
  target_x:targetX,target_y:targetY
 });
 if(run.samples.length>lissajousMaximumSamples)run.samples.shift();
 run.lastSampleAt=at;
 text("gazeCalibrationNote",`Follow smoothly · ${Math.floor(elapsed/1000)} s · ${run.samples.length} samples`);
 $("gazeCalibrationStatus").textContent=`Continuous Lissajous calibration: ${Math.floor(elapsed/1000)} of 18 seconds · ${run.samples.length} valid samples.`;
}
function finishGazeValidation(){
 const run=gazeValidationRun;gazeValidationRun=null;
 const errors=[...run.errors].sort((a,b)=>a-b);
 const mean=errors.reduce((sum,value)=>sum+value,0)/errors.length;
 const medianError=median(errors),maximum=errors[errors.length-1];
 const passed=median(run.offsets)<=.10&&Math.max(...run.offsets)<=.20;
 if(passed){
  if(run.correction)gazeCalibration.coefficients_xy.forEach((row,i)=>{row[0]+=run.correction[i];});
  beginScreenMap(medianError,maximum);
  if(run.poses?.length>=3)screenMap.pose=[0,1,2].map(i=>median(run.poses.map(p=>p[i])));
  if(run.correction)text("driftNote","Center correction validated and applied. New map started.");
 }
 $("pointerFilter").disabled=!passed;
 cancelGazeCalibration();
 $("gazeCalibrationNote").textContent="Held-out check complete";
 const advice=passed?"Pointer enabled for broad regions.":"Pointer paused. Adjust lighting, hold still and recalibrate.";
 text("gazeCalibrationStatus",`Validation error · median ${medianError.toFixed(0)} CSS px, mean ${mean.toFixed(0)} px, worst ${maximum.toFixed(0)} px. ${advice}`);
}
function collectValidationFrame(result,at){
 const run=gazeValidationRun;if(!run)return;
 if(run.drift){
  const center=collectGazeAngles(result,run,validationSamplesPerTarget,"Drift check",1,at);
  if(center)finishDriftCheck(center);
  return;
 }
 const angles=collectGazeAngles(result,run,validationSamplesPerTarget,"Validation",validationTargets.length,at);
 if(!angles)return;
 const predicted=predictGazePoint(...angles),[targetX,targetY]=validationTargets[run.targetIndex];
 if(!predicted){cancelGazeCalibration("Validation failed: gaze mapping returned non-finite coordinates.");return}
 if(run.correction)predicted.forEach((v,i)=>{predicted[i]=v+run.correction[i];});
 const pose=result.faces[0].head_pose_deg;
 if(pose?.length===3&&pose.every(Number.isFinite))run.poses.push(pose);
 run.errors.push(Math.hypot((predicted[0]-targetX)*window.innerWidth,(predicted[1]-targetY)*window.innerHeight));
 run.offsets.push(Math.max(Math.abs(predicted[0]-targetX),Math.abs(predicted[1]-targetY)));
 if(run.targetIndex+1<validationTargets.length){run.targetIndex++;showGazeTarget(run,validationTargets,"Validation")}
 else finishGazeValidation();
}
function clearGazeCalibration(keepReport=false){
 cancelGazeCalibration();
 if(keepReport)hideGazePointer();else resetScreenMap();
 gazeCalibration=null;gazePointerPoint=null;gazePointerLastTime=0;$("gazePointer").classList.remove("visible");
 $("calibrationDensity").disabled=false;
 $("autoDrift").disabled=true;
 gazeKalmanState=null;gazeKalmanEmaPoint=null;gazeKdePoints=[];pointerFilter="ema";$("pointerFilter").value="ema";$("pointerFilter").disabled=true;
 $("clearPointer").disabled=true;$("validatePointer").disabled=true;
 syncGazeCalibrationControls();
 $("gazeCalibrationStatus").textContent="Calibration cleared. Calibrate and validate to show the pointer.";
}
