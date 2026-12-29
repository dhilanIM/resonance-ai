// Optional Playwright smoke test. All page requests are intercepted locally.
const {chromium} = require("playwright");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const sample = fs.readFileSync("data/piano_rock.csv","utf8").trim().split(/\r?\n/).slice(1)
  .map(line => {
    const [track,artist,seconds,g,i,m] = line.split(",");
    return {track,artist,seconds,genres:g.split("|"),instruments:i.split("|"),moods:m?m.split("|"):[]};
  }).sort((a,b)=>Number(b.genres.includes("alternativerock"))-Number(a.genres.includes("alternativerock")));

(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROME_PATH});
  try {
    const p=await browser.newPage();
    p.setDefaultTimeout(3500);
    p.on("pageerror",err=>{console.error(err);process.exitCode=1});
    let calls=0;
    await p.route("**/*", async r=>{
      if(!r.request().url().startsWith("http://resonance.test/"))return r.abort();
      if(r.request().method()==="GET")return r.fulfill({contentType:"text/html",body:fs.readFileSync("resonance_app/index.html")});
      const b=r.request().postDataJSON();
      calls++;
      const data=b.action==="profile"
        ? {action:"profile",profile:{tracks:29,piano:3,genres:[{genre:"alternative",tag_count:24},{genre:"rock",tag_count:17},{genre:"alternativerock",tag_count:12}]}}
        : {action:"search",filters:{genre:"alternativerock",instrument:"piano",mood:"any"},tracks:sample.slice(0,10)};
      return r.fulfill({json:data});
    });
    await p.goto("http://resonance.test/");
    for(const [width,height] of [[1320,840],[390,844]]){
      await p.setViewportSize({width,height});
      if(process.env.PREVIEW)await p.screenshot({path:"imports/home"+width+".png",fullPage:true});
      await p.getByText("Piano rock",{exact:true}).click();
      await p.locator("#profile").click();
      await p.locator("#profileText").getByText(/29 catalog/).waitFor();
      if(process.env.PREVIEW)await p.screenshot({path:"imports/result"+width+".png",fullPage:true});
      assert.equal(await p.locator("#track").textContent(),"track_1279792");
      assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);
      await p.locator("#next").click();
      assert.match(await p.locator("#rank").textContent(),/2 \/ 10/);
      await p.locator("#reset").click();
      await p.locator("#intro").waitFor();
    }
    assert.equal(calls,4);
    console.log("Desktop and mobile checks passed.");
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
