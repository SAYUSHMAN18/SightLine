const { chromium } = require("playwright");
const assert = require("node:assert/strict");

async function main() {
  const executablePath = process.env.CREATIVE_TEST_CHROMIUM === "playwright" ? undefined : process.env.CREATIVE_TEST_CHROMIUM;
  const browser = await chromium.launch({headless:true, executablePath,
    args:["--disable-gpu"]});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", err => errors.push(err.message));
    page.setDefaultTimeout(12000);
    await page.goto(process.env.CREATIVE_TEST_ORIGIN + "/creative");
    await page.locator("#token").fill(process.env.CREATIVE_TEST_TOKEN);
    await page.getByRole("button",{name:"Connect",exact:true}).click();
    await page.getByText("Connected.",{exact:true}).waitFor();
    await page.locator("#org-name").fill("Creative browser");
    await page.locator("#slug").fill(process.env.CREATIVE_TEST_SLUG);
    await page.getByRole("button",{name:"Create organization"}).click();
    await page.getByText("Organization created.",{exact:true}).waitFor();
    await page.locator("#name").fill("Test release");
    await page.getByRole("button",{name:"Create campaign"}).click();
    await page.getByText("Campaign created.",{exact:true}).waitFor();
    await page.locator("#reference-name").fill("SKU 42");
    await page.locator("#reference-file").setInputFiles(process.env.CREATIVE_TEST_REFERENCE);
    await page.getByRole("button",{name:"Upload product reference"}).click();
    await page.getByText("Product reference uploaded.",{exact:true}).waitFor();
    await page.locator("#product-reference-selection input").check();
    await page.locator("#width").fill("640");
    await page.locator("#height").fill("360");
    await page.locator("#transcribe").check();
    await page.locator("#speech-phrases").fill("Keep your skin hydrated");
    await page.locator("#screen-required").fill("SPECIAL OFFER\n50 ML");
    await page.locator("#reveal-seconds").fill("1.5");
    await page.locator("#reframe-margin").fill("5");
    await page.locator("#caption-overlap").fill("0.5");
    await page.locator("#caption-region-top").fill("0");
    await page.locator("#lip-sync").check();
    await page.getByRole("button",{name:"Save a new brief version"}).click();
    await page.getByText("Brief version saved.",{exact:true}).waitFor();
    await page.locator("#files").setInputFiles(process.env.CREATIVE_TEST_CLIP);
    await page.getByRole("button",{name:"Upload and check"}).click();
    await page.getByText(/1 export\(s\) queued/).waitFor();
    await page.getByRole("button",{name:"Refresh results"}).click();
    for (let i=0; i<30 && !await page.getByText("Technical result · review").count(); i++) {
      await new Promise(done=>setTimeout(done,300));
      await page.getByRole("button",{name:"Refresh results"}).click();
    }
    await page.getByText("Technical result · review").waitFor();
    await page.getByText("Product identity · review").waitFor();
    await page.getByText("Speech transcription · review").waitFor();
    await page.getByText("Required spoken phrases · pass").waitFor();
    await page.getByText("On-screen text · pass").waitFor();
    await page.getByText("Product reveal · review").waitFor();
    await page.getByText("Reframe integrity · review").waitFor();
    await page.getByText("Caption overlap · review").waitFor();
    await page.getByText("Lip-sync review cue · not assessable").waitFor();
    await page.getByText(/Usage · /).waitFor();
    await page.getByRole("button",{name:"Download CSV report"}).waitFor();
    await page.getByRole("button",{name:"Print to PDF"}).waitFor();
    const response = page.waitForResponse(value=>value.url().endsWith("/media"));
    await page.locator("#evidence article").filter({hasText:"Product identity"}).getByRole("button").first().click();
    assert.equal((await response).status(),200);
    await page.locator("#preview").waitFor();
    await page.waitForFunction(() => document.getElementById("preview").readyState >= 1);
    await page.locator("#note").fill("Confirm the product and transcript against the source.");
    await page.getByRole("button",{name:"Record decision"}).click();
    await page.getByText("Review decision saved.",{exact:true}).waitFor();
    await page.getByText("changes requested · Confirm the product and transcript against the source.").waitFor();
    assert.deepEqual(errors,[]);
  } finally {await browser.close();}
}
main().catch(error=>{console.error(error.message);process.exitCode=1;});
