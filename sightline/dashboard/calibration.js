"use strict";
let gazeCalibration=null,gazeCalibrationRun=null,gazeValidationRun=null,gazePointerPoint=null,gazePointerLastTime=0;
const calibrationTargets=[[.08,.12],[.5,.12],[.92,.12],[.08,.5],[.5,.5],[.92,.5],[.08,.88],[.5,.88],[.92,.88]];
const validationTargets=[[.25,.25],[.75,.25],[.25,.75],[.75,.75],[.5,.25]];
const calibrationSamplesPerTarget=9,validationSamplesPerTarget=6;
$("calibratePointer").onclick=startGazeCalibration;
$("validatePointer").onclick=startGazeValidation;
$("clearPointer").onclick=clearGazeCalibration;

function median(values){const sorted=[...values].sort((a,b)=>a-b),mid=Math.floor(sorted.length/2);return sorted.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2}
function setGazePointer(x,y){
 const pointer=$("gazePointer");
 pointer.style.left=`${x*window.innerWidth}px`;pointer.style.top=`${y*window.innerHeight}px`;
 pointer.classList.add("visible");
}
function predictGazePoint(yawDeg,pitchDeg){
 const center=gazeCalibration.angle_center_deg,scale=gazeCalibration.angle_scale_deg;
 const yaw=(yawDeg-center[0])/scale[0],pitch=(pitchDeg-center[1])/scale[1];
 const features=[1,yaw,pitch,yaw*yaw,yaw*pitch,pitch*pitch];
 const [coeffX,coeffY]=gazeCalibration.coefficients_xy;
 const x=coeffX.reduce((sum,value,index)=>sum+value*features[index],0);
 const y=coeffY.reduce((sum,value,index)=>sum+value*features[index],0);
 return Number.isFinite(x)&&Number.isFinite(y)?[x,y]:null;
}
function updateGazePointer(result){
 if(!gazeCalibration||!$("gazeCalibrationOverlay").hidden)return;
 const face=result.faces.find(item=>item.gaze_status==="estimated"&&Array.isArray(item.gaze_angles_deg)&&item.gaze_angles_deg.length===2);
 if(!face)return;
 const [mappedX,mappedY]=predictGazePoint(...face.gaze_angles_deg)||[];
 if(!Number.isFinite(mappedX)||!Number.isFinite(mappedY))return;
 const target=[Math.max(.015,Math.min(.985,mappedX)),Math.max(.015,Math.min(.985,mappedY))];
 gazePointerPoint=gazePointerPoint?[
  gazePointerPoint[0]+.4*(target[0]-gazePointerPoint[0]),
  gazePointerPoint[1]+.4*(target[1]-gazePointerPoint[1])
 ]:target;
 gazePointerLastTime=performance.now();setGazePointer(...gazePointerPoint);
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
function startGazeCalibration(){
 if(!webcamRunning){$("gazeCalibrationStatus").textContent="Start the webcam before calibration.";return}
 if(webcamLastFrameSeq===null){$("gazeCalibrationStatus").textContent="Waiting for the first camera frame…";return}
 gazeCalibrationRun={targetIndex:0,samples:[]};
 gazeValidationRun=null;
 $("gazeCalibrationOverlay").hidden=false;$("gazeCalibrationOverlay").setAttribute("aria-hidden","false");
 showGazeTarget(gazeCalibrationRun,calibrationTargets,"Calibration");
}
function startGazeValidation(){
 if(!webcamRunning||!gazeCalibration){$("gazeCalibrationStatus").textContent="Start the webcam and complete calibration before validation.";return}
 gazeValidationRun={targetIndex:0,errors:[]};
 gazeCalibrationRun=null;
 $("gazeCalibrationOverlay").hidden=false;$("gazeCalibrationOverlay").setAttribute("aria-hidden","false");
 showGazeTarget(gazeValidationRun,validationTargets,"Validation");
}
function cancelGazeCalibration(message){
 gazeCalibrationRun=null;gazeValidationRun=null;$("gazeCalibrationOverlay").hidden=true;$("gazeCalibrationOverlay").setAttribute("aria-hidden","true");
 if(message)$("gazeCalibrationStatus").textContent=message;
}
async function finishGazeCalibration(){
 const run=gazeCalibrationRun;gazeCalibrationRun=null;const generation=session;
 $("gazeCalibrationNote").textContent="Fitting your personal gaze mapping…";
 $("gazeCalibrationStatus").textContent="Fitting the nine-point calibration…";
 try{
  const response=await fetch("/v2/webcam/calibration",{method:"POST",headers:H(),body:JSON.stringify({points:run.samples})});
  const body=await response.text();if(!response.ok)throw new Error(`${response.status} ${body}`);
  if(generation!==session || $("gazeCalibrationOverlay").hidden)return;
  gazeCalibration=JSON.parse(body);gazePointerPoint=null;$("clearPointer").disabled=false;$("validatePointer").disabled=false;
  $("gazeCalibrationStatus").textContent="Calibration ready. Run the five held-out targets to measure your personal mapping error.";
  cancelGazeCalibration();
 }catch(error){
  if(generation!==session)return;
  cancelGazeCalibration(`Calibration failed: ${error.message}`);
 }
}
function collectGazeAngles(result,run,needed,stage,total){
 if(!run||performance.now()-run.targetStartedAt<400)return null;
 if(performance.now()-run.targetStartedAt>15000){cancelGazeCalibration("No stable estimate. Check the lighting and try again.");return null;}
 if(!Number.isFinite(result.frame_seq)||result.frame_seq<=run.minimumFrameSeq||result.frame_seq===run.lastSampleSeq)return null;
 run.lastSampleSeq=result.frame_seq;
 const face=result.faces.find(item=>item.gaze_status==="estimated"&&Array.isArray(item.gaze_angles_deg)&&item.gaze_angles_deg.length===2);
 if(!face)return null;
 const [yawDeg,pitchDeg]=face.gaze_angles_deg;
 if(!Number.isFinite(yawDeg)||!Number.isFinite(pitchDeg))return null;
 run.targetSamples.push([yawDeg,pitchDeg]);
 $("gazeCalibrationStatus").textContent=`${stage} target ${run.targetIndex+1}/${total}: ${run.targetSamples.length}/${needed} valid frames.`;
 if(run.targetSamples.length<needed)return null;
 return [median(run.targetSamples.map(sample=>sample[0])),median(run.targetSamples.map(sample=>sample[1]))];
}
function collectCalibrationFrame(result){
 const run=gazeCalibrationRun;if(!run)return;
 const angles=collectGazeAngles(result,run,calibrationSamplesPerTarget,"Calibration",calibrationTargets.length);
 if(!angles)return;
 const [targetX,targetY]=calibrationTargets[run.targetIndex];
 run.samples.push({
  yaw_deg:angles[0],pitch_deg:angles[1],
  target_x:targetX,target_y:targetY
 });
 if(run.targetIndex+1<calibrationTargets.length){run.targetIndex++;showGazeTarget(run,calibrationTargets,"Calibration")}
 else finishGazeCalibration();
}
function finishGazeValidation(){
 const run=gazeValidationRun;gazeValidationRun=null;
 const errors=[...run.errors].sort((a,b)=>a-b);
 const mean=errors.reduce((sum,value)=>sum+value,0)/errors.length;
 const medianError=median(errors),maximum=errors[errors.length-1];
 cancelGazeCalibration();
 $("gazeCalibrationNote").textContent="Held-out check complete";
 $("gazeCalibrationStatus").textContent=`Held-out mapping error: median ${medianError.toFixed(0)} CSS px, mean ${mean.toFixed(0)} px, worst ${maximum.toFixed(0)} px. Personal check only; not a population accuracy result.`;
}
function collectValidationFrame(result){
 const run=gazeValidationRun;if(!run)return;
 const angles=collectGazeAngles(result,run,validationSamplesPerTarget,"Validation",validationTargets.length);
 if(!angles)return;
 const predicted=predictGazePoint(...angles),[targetX,targetY]=validationTargets[run.targetIndex];
 if(!predicted){cancelGazeCalibration("Validation failed: gaze mapping returned non-finite coordinates.");return}
 run.errors.push(Math.hypot((predicted[0]-targetX)*window.innerWidth,(predicted[1]-targetY)*window.innerHeight));
 if(run.targetIndex+1<validationTargets.length){run.targetIndex++;showGazeTarget(run,validationTargets,"Validation")}
 else finishGazeValidation();
}
function clearGazeCalibration(){
 cancelGazeCalibration();
 gazeCalibration=null;gazePointerPoint=null;gazePointerLastTime=0;$("gazePointer").classList.remove("visible");
 $("clearPointer").disabled=true;$("validatePointer").disabled=true;
 $("gazeCalibrationStatus").textContent="Calibration cleared from this page. Run the nine-point calibration again to show a pointer.";
}
