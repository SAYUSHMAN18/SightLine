/* Small CPU ridge regressor for the local camera experiment. */
"use strict";
function features(bytes) {
  const mean=bytes.reduce((a,b)=>a+b,0)/bytes.length;
  const variance=bytes.reduce((s,b)=>s+(b-mean)**2,0)/bytes.length;
  if(mean<18||mean>240||variance<16) throw Error("Improve the lighting on your eyes.");
  return Array.from(bytes,b=>(b-mean)/Math.sqrt(variance*bytes.length));
}
function ridge(samples,targets,lambda=.025) {
  // Solve the small dual system. The constant kernel component supplies a bias.
  const kernel=(a,b)=>1+a.reduce((s,x,i)=>s+x*b[i],0);
  const n=samples.length;
  const m=samples.map((a,i)=>[...samples.map((b,j)=>kernel(a,b)+(i===j?lambda:0)),...targets[i]]);
  for(let i=0;i<n;i++){
    const pivot=m[i][i];
    if(!(pivot>1e-12))throw Error("Calibration is unstable");
    for(let j=i;j<n+2;j++)m[i][j]/=pivot;
    for(let k=0;k<n;k++)if(k!==i){
      const scale=m[k][i];
      for(let j=i;j<n+2;j++)m[k][j]-=scale*m[i][j];
    }
  }
  return input=>[0,1].map(axis=>samples.reduce((v,s,i)=>v+kernel(input,s)*m[i][n+axis],0));
}
async function browserRuntimeStatus() {
  const response=await fetch("/v2/shelf/browser-runtime/status",{cache:"no-store"});
  if(!response.ok)throw Error("Could not verify browser runtime status");
  return response.json();
}
if(typeof module!=="undefined")module.exports={features,ridge,browserRuntimeStatus};
