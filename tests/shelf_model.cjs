const assert=require("node:assert/strict");
const {ridge,features}=require("../sightline/dashboard/shelf-model.js");
assert.throws(()=>features(Array(20).fill(120)),/lighting/);
const inputs=[],targets=[];
for(const x of [-1,0,1])for(const y of [-1,0,1]){
  inputs.push([x,y]);targets.push([.5+.3*x,.5+.3*y]);
}
const p=ridge(inputs,targets)([.25,-.5]);
assert.ok(Math.abs(p[0]-.575)<.005 && Math.abs(p[1]-.35)<.005);
console.log("CPU regression and low-contrast rejection passed.");
