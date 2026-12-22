// Run from repository root with Playwright and Chromium installed. Uses a fake camera.
const { chromium } = require("playwright");
const { spawn } = require("node:child_process");
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), os = require("node:os");
const work = fs.mkdtempSync(path.join(os.tmpdir(),"sl-browser-"));
const server = spawn(process.env.TEST_PYTHON || "python",["-u","-m","scripts.serve"],{
  env:{...process.env,SIGHTLINE_ENV:"development",HOST:"127.0.0.1",PORT:"18873",
    SIGHTLINE_JWT_SECRET:"", SIGHTLINE_WEBHOOK_SECRET:"",
    SIGHTLINE_AUDIT:path.join(work,"audit.jsonl"), SIGHTLINE_MODEL_CACHE:process.env.TEST_CACHE||path.join(work,"cache")},
  stdio:["ignore","pipe","pipe"], windowsHide:true
});
let bearer="", boot="";
server.stdout.on("data",chunk=>{bearer+=chunk.toString();});
server.stderr.on("data",chunk=>{boot+=chunk.toString();});
async function test(){
  let browser;
  try{
    for(let n=0;n<900&&!boot.includes("Uvicorn running");n++){
      if(server.exitCode!==null)break;
      await new Promise(r=>setTimeout(r,200));
    }
    assert.match(boot,/Uvicorn running/);
    browser=await chromium.launch({headless:true,executablePath:process.env.TEST_CHROMIUM,
      args:["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream"]});
    const page=await browser.newPage({viewport:{width:1380,height:900}});
    page.setDefaultTimeout(10000);
    const errors=[];
    page.on("pageerror",err=>errors.push(err.message));
    page.on("console",msg=>{if(msg.type()==="error")console.error(msg.text().slice(0,160));});
    const click=id=>page.locator("#"+id).click();
    const tab=name=>page.getByRole("button",{name,exact:true}).click();
    await page.goto("http://127.0.0.1:18873");
    await page.fill("#tok",bearer.trim().split(/\s+/).at(-1));
    await click("login button");
    await page.waitForSelector("#logout:visible");
    if(process.env.TEST_SHOTS)await page.screenshot({path:path.join(process.env.TEST_SHOTS,"live.png"),fullPage:true});
    await page.check("#notice");
    await click("webcamStart");
    await page.waitForFunction(()=>Number(document.querySelector("#count").textContent)>=3);
    if(await page.isEnabled("#calibratePointer")){
      // Exercise the real fitting API with synthetic angle samples, never a human camera.
      await click("calibratePointer");
      await page.evaluate(()=>{
        let seq=1e6;
        for(const [x,y] of calibrationTargets){
          gazeCalibrationRun.targetStartedAt=performance.now()-600;
          for(let i=0;i<calibrationSamplesPerTarget;i++){
            collectCalibrationFrame({frame_seq:seq++,faces:[{gaze_status:"estimated",gaze_angles_deg:[(x-.5)*36,(y-.5)*24]}]});
          }
        }
      });
      await page.waitForFunction(()=>!document.querySelector("#validatePointer").disabled);
      await click("validatePointer");
      await page.evaluate(()=>{
        let seq=2e6;
        for(const [x,y] of validationTargets){
          gazeValidationRun.targetStartedAt=performance.now()-600;
          for(let i=0;i<validationSamplesPerTarget;i++){
            collectValidationFrame({frame_seq:seq++,faces:[{gaze_status:"estimated",gaze_angles_deg:[(x-.5)*36,(y-.5)*24]}]});
          }
        }
      });
      assert.match(await page.textContent("#gazeCalibrationStatus"),/median 0 CSS px/);
      await click("clearPointer");
      console.log("Synthetic pointer mapping and five-point validation passed.");
    }
    await click("webcamStop");
    assert.equal(await page.locator("#video").evaluate(v=>v.srcObject),null);
    assert.match(await page.textContent("#reportData"),/frames .*fps .*p95/);
    console.log("Camera frames received, tracks released");
    // Permission denial and an abandoned request must never leave a capture track alive.
    await page.evaluate(()=>{
      window.originalCapture=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
      navigator.mediaDevices.getUserMedia=()=>Promise.reject(new DOMException("test","NotAllowedError"));
    });
    await click("webcamStart");
    await page.waitForFunction(()=>document.querySelector("#message").textContent.includes("denied"));
    assert.equal(await page.isVisible("#sessionReport"),false);
    await page.evaluate(()=>{
      navigator.mediaDevices.getUserMedia=()=>new Promise(resolve=>{window.deliverLate=resolve;});
    });
    await click("webcamStart");
    assert.equal(await page.evaluate(()=>socket===null&&starting),true);
    await click("stopPreview");
    await page.evaluate(async()=>{
      const stream=await window.originalCapture({video:true,audio:false});
      window.lateTrack=stream.getVideoTracks()[0];
      window.deliverLate(stream);
      navigator.mediaDevices.getUserMedia=window.originalCapture;
    });
    await page.waitForFunction(()=>window.lateTrack.readyState==="ended");
    await click("quickCheck");
    await page.waitForFunction(()=>Number(document.querySelector("#count").textContent)>1);
    assert.equal(await page.isVisible("#pointerTools"),false);
    await page.evaluate(()=>{window.checkTrack=document.getElementById("video").srcObject.getVideoTracks()[0];});
    await page.waitForFunction(()=>document.querySelector("#message").textContent.includes("stopped automatically"),null,{timeout:23000});
    assert.equal(await page.evaluate(()=>window.checkTrack.readyState),"ended");
    assert.equal(await page.isVisible("#sessionReport"),true);
    assert.equal(await page.isVisible("#stopPreview"),false);
    assert.equal(await page.isVisible("#empty"),false);
    assert.equal(await page.isVisible("#stage"),false);
    assert.equal(await page.evaluate(()=>document.querySelector("#monitor").contains(document.querySelector("#sessionReport"))),true);
    assert.equal(await page.evaluate(()=>document.querySelector("#reportData").textContent.startsWith(document.querySelector("#count").textContent+" frames received")),true);
    assert.match(await page.textContent("#reportData"),/p95 processing/);
    console.log("Permission failure, late stream cleanup and 15-second camera check passed.");
    await page.evaluate(async()=>{
      const source=document.createElement("canvas");
      source.width=320; source.height=240;
      const ctx=source.getContext("2d"), stream=source.captureStream(12);
      const recorder=new MediaRecorder(stream,{mimeType:"video/webm"});
      const parts=[];
      recorder.ondataavailable=e=>parts.push(e.data);
      const done=new Promise(resolve=>recorder.onstop=resolve);
      recorder.start();
      for(let i=0;i<18;i++){
        ctx.fillStyle=i%2?"#225577":"#235577";
        ctx.fillRect(0,0,320,240);
        await new Promise(resolve=>setTimeout(resolve,90));
      }
      recorder.stop();await done;stream.getTracks().forEach(t=>t.stop());
      const dt=new DataTransfer();
      dt.items.add(new File(parts,"generated.webm",{type:"video/webm"}));
      const input=document.getElementById("file");
      input.files=dt.files;input.dispatchEvent(new Event("change"));
    });
    await page.waitForFunction(()=>document.querySelector("#webcamStatus").textContent.includes("Video complete"));
    const liveDownload=page.waitForEvent("download");await click("exportLive");
    assert.equal((await liveDownload).suggestedFilename(),"directions.csv");
    console.log("Local video and directions export passed.");
    if(await page.isVisible("#modes")){
      await page.selectOption("#analysis","scene");
      await page.check("#notice");
      await click("webcamStart");
      await page.waitForFunction(()=>!document.querySelector("#saveScene").disabled,null,{timeout:90000});
      assert.equal(await page.isVisible("#previewLabel"),true);
      assert.equal(await page.isVisible("#processed"),true);
      assert.equal(await page.isVisible("#quickCheck"),false);
      const sceneDownload=page.waitForEvent("download"); await click("saveScene");
      assert.equal((await sceneDownload).suggestedFilename(),"scene.json");
      await click("webcamStop");
      await page.selectOption("#analysis","calibrated");
      await page.check("#notice");
      assert.equal(await page.isVisible("#open"),false);
      await click("webcamStart");
      await page.waitForFunction(()=>document.querySelector("#sceneInfo").textContent.includes("views"),null,{timeout:30000});
      await click("webcamStop");
      console.log("Scene WebSocket, JSON export, ChArUco capture controls passed.");
    }
    await tab("Simulator");
    await click("startbtn");
    await page.waitForFunction(()=>document.querySelector("#hud").textContent.includes("seq"));
    await page.waitForSelector(".zone",{state:"attached"});
    await click("stopbtn");
    await tab("Timeline");
    const download=page.waitForEvent("download");await click("csv");
    assert.equal((await download).suggestedFilename(),"simulation.csv");
    await tab("Privacy");await click("ver");
    await page.waitForFunction(()=>document.querySelector("#pout").textContent.includes('"ok": true'));
    await tab("System");await page.waitForFunction(()=>document.querySelector("#health").textContent.includes("live_frames"));
    await page.setViewportSize({width:375,height:812});
    for(const name of ["System","Privacy","Timeline","Simulator","Live view"]){
      await tab(name);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),375,name);
    }
    if(process.env.TEST_SHOTS)await page.screenshot({path:path.join(process.env.TEST_SHOTS,"mobile.png"),fullPage:true});
    await click("logout");
    assert.equal(await page.isVisible("#sessionReport"),false);
    assert.equal(await page.textContent("#reportData"),"");
    assert.equal(await page.textContent("#reportCoverage"),"");
    assert.equal(await page.isVisible("#empty"),true);
    assert.equal(await page.inputValue("#tok"),"");
    assert.deepEqual(errors,[]);
    console.log("Simulation, timeline, CSV, audit, system, mobile and logout passed.");
  } finally {
    if(browser)await browser.close();
    server.kill();
  }
}
test().catch(error=>{console.error(error);process.exitCode=1;});
