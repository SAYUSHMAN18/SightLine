"use strict";
const el=id=>document.getElementById(id),video=el("preview"),board=el("board");
fetch("/v2/shelf/browser-runtime/status",{cache:"no-store"})
  .then(response=>response.ok?response.json():null)
  .then(status=>{
    if(status?.available){
      el("state").textContent="Cleared browser runtime: "+status.model_id+" "+status.model_version;
    }else{
      el("state").textContent="Experimental local calibration only. No cleared browser/WASM gaze runtime is configured.";
    }
  })
  .catch(()=>{el("state").textContent="Experimental local calibration only. Runtime status unavailable.";});
const sleep=ms=>new Promise(done=>setTimeout(done,ms));
const stops=[[.12,.12],[.5,.12],[.88,.12],[.88,.5],[.5,.5],[.12,.5],[.12,.88],[.5,.88],[.88,.88]];
const checks=[[.23,.25],[.74,.26],[.72,.77],[.25,.73],[.54,.43]];
let generation=0,eyes=[],stream;
function stop(message="Stopped. Session data discarded."){
  generation++;if(stream)stream.getTracks().forEach(t=>t.stop());
  stream=null;video.srcObject=null;eyes=[];board.hidden=true;video.hidden=false;el("dot").hidden=false;
  el("run").hidden=true;el("camera").disabled=false;el("state").textContent=message;
}
el("stop").onclick=()=>stop();
window.addEventListener("pagehide",()=>stop());
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop();});
window.addEventListener("resize",()=>{if(stream)stop("Display changed. Start a fresh calibration.");});
el("camera").onclick=async()=>{
  stop();const current=generation;el("camera").disabled=true;
  try{
    const s=await navigator.mediaDevices.getUserMedia({audio:false,video:{width:{ideal:640},height:{ideal:480},facingMode:"user"}});
    if(generation!==current){s.getTracks().forEach(t=>t.stop());return;}
    stream=s;video.srcObject=s;
    s.getVideoTracks()[0].onended=()=>{if(current===generation)stop("Camera disconnected.");};
    await video.play();if(current===generation)el("state").textContent="Tap the center of each eye in the camera preview.";
  }catch(e){if(current===generation)stop(e.message);}
};
video.onclick=e=>{
  if(!stream||eyes.length>=2)return;
  const r=video.getBoundingClientRect();
  eyes.push([(e.clientX-r.left)*video.videoWidth/r.width,(e.clientY-r.top)*video.videoHeight/r.height]);
  if(eyes.length===2){
    const [a,b]=eyes,dist=Math.hypot(a[0]-b[0],a[1]-b[1]);
    if(dist<25||dist>video.videoWidth*.55||Math.abs(a[1]-b[1])>dist*.4){eyes=[];el("state").textContent="Select both eye centers again.";return;}
    el("run").hidden=false;el("state").textContent="Look at each dot until it moves.";
  }
};
const tile=document.createElement("canvas");tile.width=24;tile.height=6;
const ctx=tile.getContext("2d",{willReadFrequently:true});
function sample(){
  const w=Math.abs(eyes[0][0]-eyes[1][0])*.6;
  eyes.forEach(([x,y],i)=>ctx.drawImage(video,x-w/2,y-w/4,w,w/2,i*12,0,12,6));
  const rgb=ctx.getImageData(0,0,24,6).data;
  return features(Array.from({length:144},(_,i)=>(rgb[4*i]+rgb[4*i+1]+rgb[4*i+2])/3));
}
function dot(x,y){el("dot").style.left=(100*x)+"%";el("dot").style.top=(100*y)+"%";}
el("run").onclick=async()=>{
  el("run").hidden=true;video.hidden=true;board.hidden=false;
  const current=generation, samples=[],errors=[];let predict;
  try{
    for(const [index,target] of [...stops,...checks].entries()){
      if(current!==generation)return;
      dot(...target);el("state").textContent=(index<9?"Calibration ":"Validation ")+(index<9?index+1:index-8)+(index<9?" / 9":" / 5");
      await sleep(800);const frames=[];
      for(let j=0;j<5;j++){if(current!==generation)return;frames.push(sample());await sleep(85);}
      if(current!==generation)return;
      const avg=frames[0].map((_,k)=>frames.reduce((s,f)=>s+f[k],0)/frames.length);
      if(index<9){samples.push(avg);if(index===8)predict=ridge(samples,stops);}
      else {const p=predict(avg);errors.push(Math.max(...p.map((v,k)=>Math.abs(v-target[k]))));}
    }
    const sorted=errors.sort((a,b)=>a-b);
    const stats="Held-out median axis error "+(sorted[2]*100).toFixed(1)+"%, worst "+(sorted[4]*100).toFixed(1)+"%. ";
    if(sorted[2]>.10||sorted[4]>.20){stop(stats+"Reposition and retry.");return;}
    el("state").textContent=stats+"Local preview. Stop when finished.";
    while(current===generation){
      const p=predict(sample());el("dot").hidden=!p.every(v=>v>=0&&v<=1);dot(...p);await sleep(80);
    }
  }catch(e){if(current===generation)stop(e.message);}
};
