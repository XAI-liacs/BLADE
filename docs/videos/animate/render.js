// Render the animated scenes to MP4 (Playwright + ffmpeg).
// Every frame is set to its exact time and captured, so the video is smooth
// and reproducible, whatever the speed of the machine.
// Usage (from the repository root, after generating the stills):
//   NODE_PATH=$(npm root -g) node docs/videos/animate/render.js [prefix ...]
//     [--fps 60] [--speed 1] [--jobs 4] [--at 3.5]   (--at: one PNG, no video)
const fs = require("fs");
const os = require("os");
const path = require("path");
const { spawn } = require("child_process");
const { once } = require("events");
const { parseArgs } = require("util");
const { chromium } = require("playwright");

const { values: opt, positionals: only } = parseArgs({
  allowPositionals: true,
  options: {
    fps: { type: "string", default: "60" },
    speed: { type: "string", default: "1" },
    jobs: { type: "string", default: String(Math.min(4, os.cpus().length)) },
    at: { type: "string" },
  },
});
const FPS = +opt.fps, SPEED = +opt.speed;
const VIDEOS = path.join(__dirname, "..");
const OUT = path.join(__dirname, "out");
const INTRO = path.join(VIDEOS, "intro-outro", "frames");
const CUTS = path.join(VIDEOS, "cutscenes", "frames");

/** Scene name -> [still, still to start from]. */
function scenes() {
  const all = {
    intro: [path.join(INTRO, "intro-last.svg")],
    outro: [path.join(INTRO, "outro-last.svg"), path.join(INTRO, "intro-last.svg")],
  };
  if (fs.existsSync(CUTS))
    for (const f of fs.readdirSync(CUTS).sort())
      if (f.endsWith(".svg") && !f.startsWith("lower"))
        all[f.slice(0, -4)] = [path.join(CUTS, f)];
  return Object.entries(all).filter(
    ([name]) => !only.length || only.some((o) => name.startsWith(o))
  );
}

async function open(browser, name, [still, from]) {
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  page.on("pageerror", (e) => { throw e; });
  await page.setContent(
    `<style>body{margin:0;background:#0b0d12;overflow:hidden}svg{display:block}</style>` +
      fs.readFileSync(still, "utf8")
  );
  for (const f of ["stage.js", "scenes.js"])
    await page.addScriptTag({ path: path.join(__dirname, f) });
  const length = await page.evaluate(
    async ([name, from]) => {
      await document.fonts.ready;
      await Promise.all([...document.querySelectorAll("image")].map((e) => {
        const i = new Image();
        i.src = e.getAttribute("href");
        return i.decode();
      }));
      const start = from && new DOMParser().parseFromString(from, "image/svg+xml").documentElement;
      window.stage = new Stage(document.querySelector("svg"));
      const [, scene] = SCENES.find(([prefix]) => name.startsWith(prefix));
      const length = scene(stage, start) ?? stage.end + 2;
      stage.breathe(length);
      stage.seek(0);
      return length;
    },
    [name, from ? fs.readFileSync(from, "utf8") : null]
  );
  const cdp = await page.context().newCDPSession(page);
  const shot = async (t) => {
    await page.evaluate((t) => stage.seek(t), t);
    const { data } = await cdp.send("Page.captureScreenshot", { format: "png", optimizeForSpeed: true });
    return Buffer.from(data, "base64");
  };
  return { page, length, shot };
}

function encoder(file) {
  const args = `-y -loglevel error -f image2pipe -c:v png -r ${FPS} -i - ` +
    `-vf scale=out_color_matrix=bt709:out_range=tv,format=yuv420p ` +
    `-c:v libx264 -preset medium -crf 14 -colorspace bt709 -color_primaries bt709 ` +
    `-color_trc bt709 -movflags +faststart`;
  return spawn("ffmpeg", [...args.split(" "), file], { stdio: ["pipe", "inherit", "inherit"] });
}

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  // one browser per job: tabs of one browser are captured one at a time
  const jobs = opt.at === undefined ? +opt.jobs : 1;
  const browsers = await Promise.all(Array.from({ length: jobs }, () => chromium.launch()));
  for (const [name, stills] of scenes()) {
    if (opt.at !== undefined) {
      const { page, length, shot } = await open(browsers[0], name, stills);
      const t = Math.min(+opt.at, length);
      const png = path.join(OUT, `${name}@${t.toFixed(2)}.png`);
      fs.writeFileSync(png, await shot(t));
      console.log("wrote", path.relative(process.cwd(), png));
      await page.close();
      continue;
    }
    const pages = await Promise.all(browsers.map((b) => open(b, name, stills)));
    const { length } = pages[0];
    const n = Math.round((length / SPEED) * FPS);
    const file = path.join(OUT, `${name}.mp4`);
    const ff = encoder(file), done = once(ff, "close");
    for (let k = 0; k < n; k += pages.length) {
      const frames = await Promise.all(
        pages.map((p, j) => (k + j < n ? p.shot(((k + j) / (n - 1)) * length) : null))
      );
      for (const f of frames) if (f && !ff.stdin.write(f)) await once(ff.stdin, "drain");
    }
    ff.stdin.end();
    const [code] = await done;
    if (code) throw new Error(`ffmpeg failed on ${name}`);
    await Promise.all(pages.map((p) => p.page.close()));
    console.log("wrote", path.relative(process.cwd(), file), `${(n / FPS).toFixed(1)} s`);
  }
  await Promise.all(browsers.map((b) => b.close()));
})().catch((e) => { console.error(e); process.exit(1); });
