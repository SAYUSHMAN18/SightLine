// Run from repository root with Playwright and Chromium installed. Uses a fake camera.
const { chromium } = require("playwright");
const { spawn } = require("node:child_process");
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), os = require("node:os");
const work = fs.mkdtempSync(path.join(os.tmpdir(),"sl-browser-"));
const venvPython=path.join(__dirname,"..",".venv",process.platform==="win32"?"Scripts":"bin",process.platform==="win32"?"python.exe":"python");
const server = spawn(process.env.TEST_PYTHON || (fs.existsSync(venvPython)?venvPython:"python"),["-u","-m","scripts.serve"],{
  env:{...process.env,SIGHTLINE_ENV:"development",HOST:"127.0.0.1",PORT:process.env.TEST_PORT||"18873",
    SIGHTLINE_JWT_SECRET:"", SIGHTLINE_WEBHOOK_SECRET:"", SARVAM_API_KEY:"",
    SIGHTLINE_AUDIT:path.join(work,"audit.jsonl"), SIGHTLINE_MODEL_CACHE:process.env.TEST_CACHE||path.join(work,"cache")},
  stdio:["ignore","pipe","pipe"], windowsHide:true
});
let bearer="", boot="";
server.stdout.on("data",chunk=>{bearer+=chunk.toString();});
server.stderr.on("data",chunk=>{boot+=chunk.toString();});
async function test(){
  let browser;
  try{
    for(let n=0;n<1800&&!boot.includes("Uvicorn running");n++){
      if(server.exitCode!==null)break;
      await new Promise(r=>setTimeout(r,200));
    }
    assert.match(boot,/Uvicorn running/);
    browser=await chromium.launch({headless:true,executablePath:process.env.TEST_CHROMIUM,
      args:["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream"]});
    const page=await browser.newPage({viewport:{width:1380,height:900}});
    page.setDefaultTimeout(10000);
    const errors=[];
    page.on("pageerror",err=>{errors.push(err.stack||err.message);console.error("PAGE ERROR",err.stack||err.message);});
    page.on("console",msg=>{if(msg.type()==="error")console.error(msg.text().slice(0,160));});
    const click=id=>page.locator("#"+id).click();
    const tab=name=>page.getByRole("button",{name,exact:true}).click();
    await page.goto("http://127.0.0.1:"+(process.env.TEST_PORT||"18873"));
    assert.equal(await page.getByRole("button",{name:"Simulator",exact:true}).count(),0);
    await page.fill("#tok",bearer.trim().split(/\s+/).at(-1));
    await click("login button");
    await page.waitForSelector("#logout:visible");
    assert.equal(await page.isVisible("#sceneExplainUnavailable"),true);
    assert.match(await page.textContent("#sceneExplainUnavailable"),/SARVAM_API_KEY is not configured/);
    if(process.env.TEST_SHOTS)await page.screenshot({path:path.join(process.env.TEST_SHOTS,"live.png"),fullPage:true});
    await page.check("#notice");
    await click("webcamStart");
    await page.waitForFunction(()=>Number(document.querySelector("#count").textContent)>=3);
    assert.equal(await page.isVisible("#activityPanel"),true);
    const activityLabel=await page.evaluate(()=>{
      presentActivity({
        activity:["gaze_left","head_moving"],
        faces:[{gaze_status:"estimated"}]
      },performance.now());
      window.activityCapabilityBeforeTest=caps.activity_explanation;
      caps.activity_explanation={enabled:true};
      controls();
      return $("activityNow").textContent;
    });
    assert.match(activityLabel,/Gaze toward image-left.*Head is moving/);
    assert.match(await page.textContent("#activityHistory"),/Gaze toward image-left/);
    const frameActivities=await page.evaluate(()=>{
      const previousTimeline=sessionStats.timeline;
      const previousEvents=sessionStats.events;
      const now=new Date().toISOString();
      sessionStats.events=[{kind:"blink",atMs:performance.now()}];
      sessionStats.timeline=[
        {recordedAt:now,frameSeq:21,status:"estimated",angles:[0,0],activity:["blink"]},
        {recordedAt:now,frameSeq:22,status:"estimated",angles:[0,0],activity:[]}
      ];
      renderLiveTimeline(true);
      const rows=[...$("liveTimeline").children].map(row=>row.textContent);
      sessionStats.timeline=previousTimeline;
      sessionStats.events=previousEvents;
      renderLiveTimeline(true);
      return rows;
    });
    assert.doesNotMatch(frameActivities[0],/Blink detected/);
    assert.match(frameActivities[1],/Blink detected/);
    await page.check("#shareActivity");
    assert.equal(await page.isEnabled("#explainActivity"),true);
    let explanationPayload;
    await page.route("**/v2/activity/explain",async route=>{
      explanationPayload=route.request().postDataJSON();
      await route.fulfill({status:200,contentType:"application/json",
        body:JSON.stringify({summary:"The local labels indicate gaze toward image-left."})});
    });
    await click("explainActivity");
    await page.waitForFunction(()=>document.querySelector("#activityExplanation").textContent.includes("gaze toward image-left"));
    assert.match(await page.textContent("#activityExplanation"),/gaze toward image-left/);
    assert.deepEqual(Object.keys(explanationPayload).sort(),["events","external_processing_confirmed"]);
    assert.ok(explanationPayload.external_processing_confirmed);
    assert.ok(explanationPayload.events.every(event=>
      ["eyes_closed","blink","gaze_left","gaze_right","head_moving"].includes(event.kind)&&
      Number.isInteger(event.at_seconds)&&event.at_seconds>=0&&event.at_seconds<=60&&
      Object.keys(event).length===2));
    await page.evaluate(async()=>{
      sessionStats.events.forEach(event=>event.atMs-=61000);
      updateActivityExplainControl();
      await $("explainActivity").onclick();
    });
    assert.equal(await page.isDisabled("#explainActivity"),true);
    assert.match(await page.textContent("#activityExplanation"),/No movement labels from the last minute/);
    await page.unroute("**/v2/activity/explain");
    const liveGrid=await page.evaluate(()=>{
      renderLocalSceneGrid({
        frame_size_px:[640,480],
        faces:[{box_px:[0,0,160,120]},{box_px:[480,360,160,120]}]
      });
      window.sceneCapabilityBeforeTest=caps.scene_explanation;
      caps.scene_explanation={enabled:true};
      controls();
      return [...$("localSceneGrid").children].map(cell=>[
        cell.firstElementChild.textContent,cell.lastElementChild.textContent
      ]);
    });
    assert.match(liveGrid[0][1],/Face detected/);
    assert.match(liveGrid[8][1],/Face detected/);
    assert.match(liveGrid[4][1],/No local person detection/);
    assert.equal(await page.isDisabled("#describeScene"),true);
    await page.check("#sceneImageConsent");
    assert.equal(await page.isEnabled("#describeScene"),true);
    let scenePayload;
    const sceneCells=["top-left","top-center","top-right","middle-left","center","middle-right","bottom-left","bottom-center","bottom-right"];
    await page.route("**/v2/scene/explain",async route=>{
      scenePayload=route.request().postDataJSON();
      await route.fulfill({status:200,contentType:"application/json",body:JSON.stringify({
        summary:"A room with a person near a table.",
        regions:sceneCells.map(cell=>({cell,description:"A visible region detail."}))
      })});
    });
    await click("describeScene");
    await page.waitForFunction(()=>document.querySelector("#sceneSummary").textContent.includes("person near a table"));
    assert.deepEqual(Object.keys(scenePayload).sort(),["external_processing_confirmed","image_data_url"]);
    assert.ok(scenePayload.external_processing_confirmed);
    assert.match(scenePayload.image_data_url,/^data:image\/jpeg;base64,/);
    assert.ok(scenePayload.image_data_url.length<=700000);
    assert.equal(await page.locator("#sceneRegionGrid [role=gridcell]").count(),9);
    assert.match(await page.textContent("#sceneRegionGrid"),/A visible region detail/);
    await page.unroute("**/v2/scene/explain");
    await page.route("**/v2/scene/explain",route=>route.fulfill({
      status:503,contentType:"application/json",
      body:JSON.stringify({detail:"Sarvam authentication failed (HTTP 401); verify the configured key and account"})
    }));
    await click("describeScene");
    await page.waitForFunction(()=>document.querySelector("#sceneExplainStatus").textContent.includes("HTTP 401"));
    assert.match(await page.textContent("#sceneExplainStatus"),/verify the configured key and account/);
    await page.unroute("**/v2/scene/explain");
    await page.evaluate(()=>{
      $("sceneImageConsent").checked=false;
      caps.scene_explanation=window.sceneCapabilityBeforeTest;
      delete window.sceneCapabilityBeforeTest;
      caps.activity_explanation=window.activityCapabilityBeforeTest;
      delete window.activityCapabilityBeforeTest;
      controls();
    });
    assert.equal(await page.isVisible("#sarvamControls"),false);
    assert.equal(await page.isVisible("#sceneExplainPanel"),false);
    if(await page.isEnabled("#calibratePointer")){
      if(await page.isVisible("#eyeOption")){
        assert.equal(await page.isVisible("#eyePanel"),true);
        assert.equal(await page.isDisabled("#eyeDetail"),true);
        const blinkCounts=await page.evaluate(()=>{
          const before=sessionStats.blinks;
          const sample={activity:["blink"],faces:[{gaze_status:"estimated",gaze_angles_deg:[0,0]}]};
          presentActivity(sample,performance.now());
          const once=sessionStats.blinks;
          presentActivity(sample,performance.now()+10);
          return [once-before,sessionStats.blinks-before];
        });
        assert.deepEqual(blinkCounts,[1,1]);
        const eyeSampleWarning=await page.evaluate(()=>{
          const previous=sessionStats,rate=$("rate").textContent,now=performance.now();
          sessionStats={detail:true,recent:[now-500],frames:0,first:0,last:0,size:"",
            roundTrips:[],delays:[],good:0,issues:new Map()};
          recordStats({frame_size_px:[640,480],processing_ms:20,faces:[]},now,null,now-100);
          presentEyeDetail({faces:[{gaze_status:"estimated",eyes:[{openness:.3},{openness:.25}]}]});
          const status=$("eyeState").textContent;
          sessionStats=previous;
          text("rate",rate);
          presentEyeDetail({faces:[]});
          return status;
        });
        assert.equal(eyeSampleWarning,"Low sample rate");
      }
      if(await page.evaluate(()=>document.fullscreenEnabled)){
        await click("displayMode");
        await page.waitForFunction(()=>document.fullscreenElement===document.documentElement);
        assert.equal(await page.textContent("#displayMode"),"Exit full screen");
        await click("displayMode");
        await page.waitForFunction(()=>document.fullscreenElement===null);
      }
      // Exercise the real fitting API with synthetic angle samples, never a human camera.
      await page.selectOption("#calibrationDensity","5");
      assert.equal(await page.evaluate(()=>calibrationTargets.length),5);
      assert.equal(await page.evaluate(()=>calibrationModelTypes["5"]),"linear");
      await page.selectOption("#calibrationDensity","9");
      assert.equal(await page.evaluate(()=>calibrationTargets.length),9);
      await page.selectOption("#calibrationDensity","lissajous");
      const lissajousPath=await page.evaluate(()=>[lissajousTarget(0),lissajousTarget(4500),lissajousTarget(9000)]);
      assert.deepEqual(lissajousPath[0],[0.5,0.5]);
      assert.ok(lissajousPath.flat().every(value=>value>=0.1&&value<=0.9));
      assert.notDeepEqual(lissajousPath[0],lissajousPath[1]);
      await page.selectOption("#calibrationDensity","16");
      assert.equal(await page.evaluate(()=>calibrationTargets.length),16);
      await page.selectOption("#calibrationDensity","25");
      await click("calibratePointer");
      await page.evaluate(()=>{
        if(calibrationTargets.length!==25)throw Error("Expected dense 5 x 5 calibration grid");
        let seq=1e6;
        const run=gazeCalibrationRun;
        run.targetStartedAt=performance.now()-600;
        const frame=(yaw)=>({frame_seq:seq++,faces:[{gaze_status:"estimated",gaze_angles_deg:[yaw,0]}]});
        collectCalibrationFrame(frame(10),run.targetStartedAt+100);
        if(run.targetSamples.length)throw Error("Accepted an old frame");
        for(let i=0;i<12;i++)collectCalibrationFrame(frame(i%2?10:-10));
        if(run.targetIndex)throw Error("Accepted moving target samples");
        collectCalibrationFrame({frame_seq:seq++,faces:[{gaze_status:"low_light"}]});
        if(run.targetSamples.length)throw Error("Mixed samples across a gap");
        for(const [x,y] of calibrationTargets){
          gazeCalibrationRun.targetStartedAt=performance.now()-600;
          for(let i=0;i<calibrationSamplesPerTarget;i++){
            collectCalibrationFrame({frame_seq:seq++,faces:[{gaze_status:"estimated",gaze_angles_deg:[(x-.5)*36,(y-.5)*24]}]});
          }
        }
      });
      await page.waitForFunction(()=>!document.querySelector("#validatePointer").disabled);
      assert.equal(await page.isVisible("#screenMap"),false);
      const profileDownload=page.waitForEvent("download");
      await click("exportProfile");
      const exportedProfile=await profileDownload;
      const profilePath=await exportedProfile.path();
      const profileData=JSON.parse(fs.readFileSync(profilePath,"utf8"));
      assert.equal(profileData.format,"sightline-gaze-calibration");
      assert.equal(profileData.version,2);
      await click("clearPointer");
      await page.locator("#profileFile").setInputFiles(profilePath);
      await page.waitForFunction(()=>document.querySelector("#gazeCalibrationStatus").textContent.includes("Profile imported"));
      assert.equal(await page.isEnabled("#validatePointer"),true);
      assert.equal(await page.isVisible("#screenMap"),false);
      await click("validatePointer");
      await page.evaluate(()=>{
        let seq=1.5e6;
        for(const _ of validationTargets){
          gazeValidationRun.targetStartedAt=performance.now()-600;
          for(let i=0;i<validationSamplesPerTarget;i++)
            collectValidationFrame({frame_seq:seq++,faces:[{gaze_status:"estimated",gaze_angles_deg:[0,0]}]});
        }
      });
      assert.match(await page.textContent("#gazeCalibrationStatus"),/Pointer paused/);
      assert.equal(await page.isVisible("#screenMap"),false);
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
      assert.equal(await page.isVisible("#screenMap"),true);
      await page.evaluate(()=>{
        const face={gaze_status:"estimated",gaze_angles_deg:[0,0]};
        const t=performance.now();
        for(const delta of [-300,-200,-100,0])updateGazePointer({faces:[face]},t+delta);
        if(screenMap.ms[4]!==300)throw Error("Bad center dwell");
        face.gaze_angles_deg=[70,0];
        updateGazePointer({faces:[face]},t);
        if(screenMap.visit||$("gazePointer").classList.contains("visible"))throw Error("Clamped offscreen position");
        for(const at of [1,201,701,801])recordDwell(.1,.1,at);
        if(screenMap.ms[0])throw Error("Counted time across tracking gap");
      });
      assert.equal(await page.inputValue("#pointerFilter"),"ema");
      await page.selectOption("#pointerFilter","kalman");
      const filterResult=await page.evaluate(()=>{
        const measurements=[.5,.65,.35,.62,.4,.55,.48],outputs=[],start=performance.now();
        for(let i=0;i<measurements.length;i++){
          const x=measurements[i];
          updateGazePointer({faces:[{gaze_status:"estimated",gaze_angles_deg:[(x-.5)*36,0]}]},start+i*33);
          outputs.push(gazePointerPoint[0]);
        }
        const variance=values=>values.reduce((sum,value)=>sum+(value-.5)**2,0)/values.length;
        updateGazePointer({faces:[{gaze_status:"estimated",gaze_angles_deg:[0,0]}]},start+600);
        return {rawVariance:variance(measurements),filteredVariance:variance(outputs),reset:Math.abs(gazePointerPoint[0]-.5)<1e-8};
      });
      assert.ok(filterResult.filteredVariance<filterResult.rawVariance);
      assert.equal(filterResult.reset,true);
      const mapDownload=page.waitForEvent("download");
      await click("exportMap");
      const csv=await mapDownload;
      assert.match(fs.readFileSync(await csv.path(),"utf8"),/Center,300,/);
      await page.evaluate(()=>{
        let seq=3e6;
        function feed(x,y){
          gazeValidationRun.targetStartedAt=performance.now()-700;
          for(let i=0;i<validationSamplesPerTarget;i++){
            collectValidationFrame({frame_seq:seq++,faces:[{gaze_status:"estimated",gaze_angles_deg:[(x-.5)*36,(y-.5)*24]}]});
          }
        }
        let regionsSeen=0;
        window.addEventListener("sightline:region",()=>regionsSeen++);
        for(const t of [1000,1150,1280,1360])recordDwell(.9,.9,t);
        if(regionsSeen!==1)throw Error("Repeated or missing dwell event");
        startDriftCheck();feed(.5,.5);
        if(!screenMap||gazeValidationRun)throw Error("Good center should preserve map");
        startDriftCheck();feed(.56,.5);
        if(screenMap||!gazeValidationRun.correction)throw Error("Correction was not gated");
        const before=gazeCalibration.coefficients_xy[0][0];
        for(const [x,y] of validationTargets)feed(x+.06,y);
        if(!screenMap||Math.abs(gazeCalibration.coefficients_xy[0][0]-before+.06)>1e-6)throw Error("Bad correction");
        startDriftCheck();feed(.91,.5);
        if(screenMap||gazeValidationRun)throw Error("Large shift must pause");
      });
      console.log("Blink gaps, region events and bounded drift correction passed.");
      await click("clearPointer");
      assert.equal(await page.isVisible("#screenMap"),false);
      console.log("Synthetic pointer mapping and five-point validation passed.");
    }
    if(await page.isVisible("#snapshotTools")){
      const before=Number(await page.textContent("#count"));
      await click("snapshot");
      await page.waitForFunction(()=>document.querySelector("#sceneInfo").textContent.includes("person detections"),null,{timeout:90000});
      await page.waitForFunction(n=>Number(document.querySelector("#count").textContent)>n,before);
      assert.equal(await page.isVisible("#snapshotFrame"),true);
      assert.equal(await page.evaluate(()=>sceneRows.length===1&&sessionStats.analysis==="direction"),true);
      console.log("On-demand snapshot and concurrent direction passed.");
    }
    await click("webcamStop");
    assert.equal(await page.evaluate(()=>document.getElementById("snapshotFrame").width),0);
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
      const stream=await Promise.race([window.originalCapture({video:true,audio:false}),
        new Promise((_,reject)=>setTimeout(()=>reject(Error("Synthetic camera timed out")),15000))]);
      window.lateTrack=stream.getVideoTracks()[0];
      window.deliverLate(stream);
      navigator.mediaDevices.getUserMedia=window.originalCapture;
    });
    await page.waitForFunction(()=>window.lateTrack.readyState==="ended");
    if(await page.isVisible("#eyeOption"))await page.uncheck("#eyeDetail");
    await click("quickCheck");
    await page.waitForFunction(()=>Number(document.querySelector("#count").textContent)>1);
    assert.equal(await page.isVisible("#pointerTools"),false);
    assert.equal(await page.isVisible("#eyePanel"),false);
    await page.evaluate(()=>{window.checkTrack=document.getElementById("video").srcObject.getVideoTracks()[0];});
    await page.waitForFunction(()=>document.querySelector("#message").textContent.includes("stopped automatically"),null,{timeout:23000});
    assert.equal(await page.evaluate(()=>window.checkTrack.readyState),"ended");
    assert.equal(await page.isVisible("#sessionReport"),true);
    assert.equal(await page.isVisible("#stopPreview"),false);
    assert.equal(await page.isVisible("#empty"),false);
    assert.equal(await page.isVisible("#stage"),false);
    assert.equal(await page.evaluate(()=>document.querySelector("#monitor").contains(document.querySelector("#sessionReport"))),true);
    assert.equal(await page.evaluate(()=>document.querySelector("#reportData").textContent.startsWith(document.querySelector("#count").textContent+" frames received")),true);
    assert.match(await page.textContent("#reportData"),/server p95 · .* end-to-end p95/);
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
    const directions=await liveDownload;
    assert.equal(directions.suggestedFilename(),"directions.csv");
    assert.match(fs.readFileSync(await directions.path(),"utf8"),/blink_event,image_left_openness,image_left_iris_x/);
    assert.match(fs.readFileSync(await directions.path(),"utf8"),/,,,no_face,,,/);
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
    await tab("Timeline");
    await page.waitForFunction(()=>document.querySelectorAll("#liveTimeline li").length>0);
    assert.ok(await page.locator("#liveTimeline li").count()<=240);
    assert.match(await page.textContent("#timeline"),/What the activity labels mean/);
    assert.match(await page.textContent("#liveTimeline"),/Face the camera and check the lighting/);
    const timelineDownload=page.waitForEvent("download");await click("timelineCsv");
    const timelineCsv=await timelineDownload;
    assert.equal(timelineCsv.suggestedFilename(),"sightline-live-timeline.csv");
    assert.match(fs.readFileSync(await timelineCsv.path(),"utf8"),/"recorded_at","frame","status","yaw_deg","pitch_deg","activity"/);
    await tab("Privacy");await click("ver");
    await page.waitForFunction(()=>document.querySelector("#pout").textContent.includes('"ok": true'));
    await tab("System");await page.waitForFunction(()=>document.querySelector("#health").textContent.includes("live_frames"));
    await page.setViewportSize({width:375,height:812});
    for(const name of ["System","Privacy","Timeline","Live view"]){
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
    console.log("Real-session timeline, CSV, audit, system, mobile and logout passed.");
  } finally {
    try{
      if(browser)await browser.close();
    }finally{
      server.kill();
      if(server.exitCode===null)
        await Promise.race([new Promise(resolve=>server.once("exit",resolve)),new Promise(resolve=>setTimeout(resolve,5000))]);
      fs.rmSync(work,{recursive:true,force:true});
    }
  }
}
test().catch(error=>{console.error(error);process.exitCode=1;});
