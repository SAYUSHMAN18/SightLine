"use strict";
const marker=document.getElementById("marker"),status=document.getElementById("status");
const key=new URLSearchParams(location.search).get("key");
if(!key){
 status.textContent="Missing OBS overlay key.";
}else{
 const scheme=location.protocol==="https:"?"wss:":"ws:";
 const socket=new WebSocket(`${scheme}//${location.host}/v2/live/obs-overlay/view?key=${encodeURIComponent(key)}`);
 socket.onopen=()=>{status.textContent="Waiting for validated gaze…";};
 socket.onmessage=event=>{
  let message;
  try{message=JSON.parse(event.data);}catch{status.textContent="Invalid SightLine update.";return;}
  if(message.type==="hidden"){
   marker.style.display="none";
   status.textContent="Waiting for validated gaze…";
  }else if(message.type==="point"&&Number.isFinite(message.x)&&Number.isFinite(message.y)){
   marker.style.left=`${message.x*100}%`;
   marker.style.top=`${message.y*100}%`;
   marker.style.display="block";
   status.textContent="SightLine gaze marker · browser overlay only";
  }
 };
 socket.onclose=()=>{marker.style.display="none";status.textContent="SightLine overlay disconnected or expired.";};
 socket.onerror=()=>{status.textContent="Cannot connect to SightLine overlay.";};
 setInterval(()=>{if(socket.readyState===WebSocket.OPEN)socket.send("ping");},5000);
}
