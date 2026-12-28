"use strict";
const el = id => document.getElementById(id);
const parts = location.hash.slice(1).split("/");
const valid = parts.length === 3 && parts.slice(0,2).every(v => /^[a-f0-9-]{36}$/.test(v)) && /^[\w-]{43}$/.test(parts[2]);
const base = "/v2/shelf/participate/" + parts.slice(0,2).join("/");
let started, response, active = false;
async function request(path, method, body) {
  const res = await fetch(base + path, {method, headers: {"X-Invitation":parts[2],"Content-Type":"application/json"},
    body: body === undefined ? undefined : JSON.stringify(body)});
  if (!res.ok) throw Error((await res.json()).detail || "Request failed");
  return res;
}
function action(id, fn) {
  el(id).onclick = async () => {
    if (active) return;
    active = true;
    try { await fn(); } catch(e) { el("status").textContent = e.message; }
    finally { active = false; }
  };
}
function finish(message) {
  for (const id of ["intro","task","survey"]) el(id).hidden = true;
  el("status").textContent = message;
}
action("start", async () => {
  if (!el("adult").checked) throw Error("Confirm adult consent to begin.");
  const study = await (await request("/consent","POST",{adult_and_consents:true})).json();
  const buttons = await Promise.all(study.products.map(async p => {
    const file = await (await request("/artwork/"+p.asset,"GET")).blob();
    const url = URL.createObjectURL(file), img = new Image();
    img.alt = p.name; img.src = url;
    try {await img.decode();} finally { URL.revokeObjectURL(url); }
    const button = document.createElement("button");
    button.append(img);
    button.onclick = () => {
      response = {selected:p.id, elapsed_ms:Math.round(performance.now()-started)};
      el("task").hidden = true; el("survey").hidden = false; el("recall").focus();
    };
    return button;
  }));
  el("prompt").textContent = "Find and select " + study.products.find(p=>p.id===study.target).name;
  el("grid").replaceChildren(...buttons); el("intro").hidden=true; el("status").textContent="";
  el("task").hidden=false; started=performance.now();
});
action("submit",async ()=>{
  await request("/complete","POST",{...response,recall:el("recall").value});
  finish("Response recorded. Thank you for taking part.");
});
action("withdraw",async ()=>{
  await request("","DELETE"); finish("Withdrawn. Your answers are excluded from results."); el("withdraw").hidden=true;
});
if (!valid) {finish("Open the complete private invitation supplied by the researcher.");el("withdraw").hidden=true;}
