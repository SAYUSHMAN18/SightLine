const { chromium } = require("playwright");
const assert = require("node:assert/strict");

async function main(){
  const browser=await chromium.launch({headless:true,executablePath:process.env.TEST_CHROMIUM || undefined,
    args:["--disable-gpu","--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream"]});
  try{
    const page=await browser.newPage();
    const errors=[];page.on("pageerror",e=>errors.push(e.message));
    await page.goto(process.env.SHELF_TEST_ORIGIN+"/shelf");
    await page.locator("#token").fill(process.env.SHELF_TEST_TOKEN);
    await page.locator("#org").fill(process.env.SHELF_TEST_ORG);
    await page.locator("#title").fill("Packaging comparison");
    const image=await page.evaluate(()=>{
      const c=document.createElement("canvas");c.width=c.height=16;
      c.getContext("2d").fillRect(0,0,16,16);return c.toDataURL().split(",")[1];
    });
    for(let i=0;i<4;i++){
      const box=page.locator("fieldset").nth(i);
      await box.getByLabel("Product name").fill("Package "+i);
      await box.getByLabel("Brand",{exact:true}).fill("Oak");
      await box.locator("input[type=file]").setInputFiles({name:"art.png",mimeType:"image/png",buffer:Buffer.from(image,"base64")});
    }
    await page.getByText("Publish study",{exact:true}).click();
    await page.getByText("Published. Create one invitation per participant.").waitFor();
    await page.locator("#invite").click();await page.locator("#link[href]").waitFor();
    const participant=await browser.newPage();participant.on("pageerror",e=>errors.push(e.message));
    await participant.goto(new URL(await page.locator("#link").getAttribute("href"),page.url()).href);
    await participant.locator("#adult").check();await participant.locator("#start").click();
    await participant.getByRole("button",{name:"Package 0"}).click();
    await participant.locator("#recall").fill("Oak");await participant.locator("#submit").click();
    await participant.getByText("Response recorded. Thank you for taking part.").waitFor();
    await page.locator("#report").click();await page.getByText(/1 of 1 participants selected/).waitFor();
    await participant.locator("#withdraw").click();await participant.getByText(/Withdrawn\./).waitFor();
    await page.locator("#report").click();await page.getByText(/1 withdrawn/).waitFor();
    await page.getByText("Open local CPU gaze experiment").click();
    await page.locator("#camera").click();await page.getByText(/Tap the center/).waitFor();
    const box=await page.locator("video").boundingBox();
    for(const x of [.38,.62])await page.mouse.click(box.x+box.width*x,box.y+box.height*.45);
    await page.locator("#run").click();await page.getByText("Calibration 1 / 9").waitFor();
    await page.locator("#stop").click();
    assert.equal(await page.locator("video").evaluate(v=>v.srcObject),null);
    assert.deepEqual(errors,[]);
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e.message);process.exitCode=1;});
