// Scripted screen recordings of the BLADE web app for episode 6 (and 1).
// A cursor moves, clicks and scrolls; every video frame is captured on its
// own and waiting time (Streamlit reruns) is left out, so the video is
// smooth on any machine. The web app must be running, see README.md:
//   NODE_PATH=$(npm root -g) node docs/videos/webapp/record.js [scene ...]
//     [--url http://localhost:8501] [--fps 60] [--speed 1] [--experiment NAME] [--out DIR]
const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");
const { once } = require("events");
const { parseArgs } = require("util");
const { chromium } = require("playwright");

const { values: opt, positionals: only } = parseArgs({
  allowPositionals: true,
  options: {
    url: { type: "string", default: "http://localhost:8501" },
    fps: { type: "string", default: "60" },
    speed: { type: "string", default: "1" },
    experiment: { type: "string" },
    out: { type: "string", default: path.join(__dirname, "out") },
  },
});
const FPS = +opt.fps, SPEED = +opt.speed;
const OUT = path.resolve(opt.out);
const VIEW = { width: 1600, height: 900 }; // x 1.2 = 1920x1080
const ease = (p) => (p < 0.5 ? 4 * p ** 3 : 1 - (-2 * p + 2) ** 3 / 2);

const CURSOR = `<svg xmlns="http://www.w3.org/2000/svg" width="30" height="36" viewBox="0 0 20 24">
<path d="M2 1 L2 18 L6.5 14 L9.5 21 L12.5 19.7 L9.6 13 L15.5 13 Z" fill="#fff" stroke="#0b0d12" stroke-width="1.4" stroke-linejoin="round"/></svg>`;

/** Runs in every page before the app: the cursor, and no auto-refresh. */
function prepare(svg) {
  // The app reruns itself every 60 s, which would hide the evolution graph.
  for (const f of ["setInterval", "setTimeout"]) {
    const original = window[f].bind(window);
    window[f] = (fn, ms, ...rest) => (ms >= 30000 ? 0 : original(fn, ms, ...rest));
  }
  window.__cursor = (x, y, click) => {
    let c = document.getElementById("rec-cursor");
    if (!c) {
      document.body.insertAdjacentHTML("beforeend",
        `<div id="rec-cursor" style="position:fixed;left:0;top:0;z-index:2147483647;pointer-events:none">
         <div style="position:absolute;border-radius:50%;background:#7c5cff"></div>${svg}</div>`);
      c = document.getElementById("rec-cursor");
      c.lastElementChild.style.position = "absolute";
    }
    c.style.transform = `translate(${x - 3}px,${y - 2}px)`;
    const r = 10 + 24 * click, ring = c.firstElementChild.style;
    ring.width = ring.height = `${2 * r}px`;
    ring.left = ring.top = `${3 - r}px`;
    ring.opacity = click > 0 && click < 1 ? 0.6 * (1 - click) : 0;
  };
}

class Recorder {
  constructor(name) {
    this.name = name;
    this.file = path.join(OUT, `${name}.mp4`);
    this.frames = 0;
    this.mouse = { x: 900, y: 520 };
  }
  async open() {
    this.browser = await chromium.launch();
    this.context = await this.browser.newContext({
      viewport: VIEW, deviceScaleFactor: 1.2, colorScheme: "dark",
    });
    await this.context.addInitScript(prepare, CURSOR);
    await this.use(await this.context.newPage());
    await this.page.goto(opt.url);
    await this.page.getByText("Run Logs").waitFor({ state: "attached", timeout: 60000 });
    if (opt.experiment)
      await this.page.getByTestId("stSidebar").getByRole("button", { name: opt.experiment }).click();
    await this.settle();
    const args = `-y -loglevel error -f image2pipe -c:v png -r ${FPS} -i - ` +
      `-vf scale=1920:1080:out_color_matrix=bt709:out_range=tv,format=yuv420p -c:v libx264 ` +
      `-preset medium -crf 14 -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart`;
    this.ff = spawn("ffmpeg", [...args.split(" "), this.file], { stdio: ["pipe", "inherit", "inherit"] });
  }
  async use(page) {
    this.page = page;
    this.cdp = await this.context.newCDPSession(page);
  }
  async close() {
    const done = once(this.ff, "close");
    this.ff.stdin.end();
    const [code] = await done;
    await this.browser.close();
    if (code) throw new Error(`ffmpeg failed on ${this.name}`);
    console.log("wrote", path.relative(process.cwd(), this.file), `${(this.frames / FPS).toFixed(1)} s`);
  }

  // ---------------------------------------------------------- capture ---
  async grab(click = 0) {
    await this.page.evaluate(([x, y, c]) => window.__cursor(x, y, c), [this.mouse.x, this.mouse.y, click]);
    const { data } = await this.cdp.send("Page.captureScreenshot", { format: "png", optimizeForSpeed: true });
    return Buffer.from(data, "base64");
  }
  async write(png) {
    this.frames++;
    if (!this.ff.stdin.write(png)) await once(this.ff.stdin, "drain");
  }
  steps(seconds) {
    return Math.max(1, Math.round((seconds / SPEED) * FPS));
  }
  /** Wait, off camera, until the app has finished and the page is still. */
  async settle() {
    await this.page.waitForFunction(() => {
      const app = document.querySelector("[data-testid=stApp]");
      return app && app.dataset.testScriptState !== "running";
    }, null, { timeout: 180000 });
    let last = null;
    for (let k = 0, same = 0; k < 40 && same < 3; k++) {
      await this.page.waitForTimeout(150);
      const png = await this.grab();
      same = last && last.equals(png) ? same + 1 : 0;
      last = png;
    }
  }

  // ---------------------------------------------------------- actions ---
  async hold(seconds) {
    const png = await this.grab();
    for (let n = this.steps(seconds); n; n--) await this.write(png);
  }
  async glide(x, y, seconds) {
    const { x: x0, y: y0 } = this.mouse, n = this.steps(seconds);
    for (let k = 1; k <= n; k++) {
      const p = ease(k / n);
      this.mouse = { x: x0 + (x - x0) * p, y: y0 + (y - y0) * p };
      await this.page.mouse.move(this.mouse.x, this.mouse.y);
      await this.write(await this.grab());
    }
  }
  /** Move the cursor onto an element (`at`: relative position in its box). */
  async point(target, { at = [0.5, 0.5], seconds } = {}) {
    let b = await target.boundingBox();
    if (b && (b.y < 20 || b.y + b.height * at[1] > VIEW.height - 40)) {
      await this.scroll(target, 300);
      b = await target.boundingBox();
    }
    if (!b) throw new Error(`${this.name}: nothing to point at: ${target}`);
    const x = b.x + b.width * at[0], y = b.y + b.height * at[1];
    const d = Math.hypot(x - this.mouse.x, y - this.mouse.y);
    await this.glide(x, y, seconds ?? 0.35 + d / 1400);
  }
  async click(target, options) {
    await this.point(target, options);
    await this.hold(0.15);
    await this.page.mouse.down();
    await this.page.mouse.up();
    for (let n = this.steps(0.3), k = 1; k <= n; k++) await this.write(await this.grab(k / n));
    await this.settle();
  }
  /** Scroll the page until the element is `top` pixels from the top. */
  async scroll(target, top = 90, seconds) {
    const main = this.page.getByTestId("stMain");
    const from = await main.evaluate((e) => e.scrollTop);
    const max = await main.evaluate((e) => e.scrollHeight - e.clientHeight);
    const to = Math.min(max, Math.max(0, from + (await target.boundingBox()).y - top));
    const n = this.steps(seconds ?? Math.min(2, 0.6 + Math.abs(to - from) / 900));
    for (let k = 1; k <= n; k++) {
      await main.evaluate((e, y) => { e.scrollTop = y; }, from + (to - from) * ease(k / n));
      await this.write(await this.grab());
    }
    await this.settle();
  }
  /** Choose an option of a select box, typing `filter` to find it. */
  async select(label, option, filter) {
    const box = this.page.getByRole("combobox", { name: label, exact: true }).first();
    await this.click(box, { at: [0.3, 0.5] });
    await this.page.keyboard.press("Control+A");
    for (const key of filter) {
      await this.page.keyboard.type(key);
      await this.hold(0.09);
    }
    await this.settle();
    await this.hold(0.3);
    await this.click(this.page.getByRole("option", { name: option, exact: true }), { at: [0.12, 0.5] });
  }
  heading(text) {
    return this.page.getByRole("heading", { name: text }).first();
  }
  expander(text) {
    return this.page.getByTestId("stExpander").filter({ hasText: text }).first();
  }
}

// ------------------------------------------------------------- scenes ---
const SCENES = {
  /** Episode 6, scene 2: the runs, the configuration and the log. */
  async "runs"(r) {
    await r.hold(1.2);
    await r.click(r.page.getByTestId("stSidebar").getByTestId("stButton").first(), { at: [0.4, 0.5] });
    const table = r.page.getByTestId("stDataFrame").first();
    await r.point(table, { at: [0.12, 0.2] });
    await r.point(table, { at: [0.12, 0.85], seconds: 1.4 });
    await r.point(table, { at: [0.55, 0.85], seconds: 1.4 });
    await r.hold(0.8);
    const config = r.expander("Configuration"), log = r.expander("Experiment log");
    await r.click(config.locator("summary"), { at: [0.08, 0.5] });
    await r.scroll(config, 80);
    await r.hold(2.5);
    await r.click(config.locator("summary"), { at: [0.08, 0.5] });
    await r.click(log.locator("summary"), { at: [0.12, 0.5] });
    await r.scroll(log, 80);
    await r.hold(2);
  },

  /** Episode 6, scene 3 (and episode 1, scene 8): comparing methods. */
  async "convergence"(r) {
    await r.hold(0.6);
    await r.scroll(r.heading("Convergence"), 80);
    const plots = r.page.getByTestId("stPlotlyChart");
    await r.point(plots.first(), { at: [0.3, 0.6] });
    await r.point(plots.first(), { at: [0.68, 0.35], seconds: 2.2 });
    await r.hold(0.8);
    const aggregate = r.page.getByTestId("stCheckbox").filter({ hasText: "Aggregate runs" }).locator("label");
    await r.click(aggregate, { at: [0.09, 0.5] });
    await r.hold(2.2);
    await r.click(aggregate, { at: [0.09, 0.5] });
    await r.hold(1);
    // one problem only
    const problems = r.page.getByTestId("stMultiSelect").filter({ hasText: "Problems" });
    const remove = problems.getByRole("button", { name: /^Remove/ });
    if ((await remove.count()) > 1) {
      await r.click(remove.last());
      await r.hold(1.8);
    }
    await r.scroll(plots.nth(1), 200);
    await r.point(plots.nth(1), { at: [0.3, 0.45] });
    await r.hold(2);
  },

  /** Episode 6, scene 4: the code evolution graph. */
  async "evolution"(r) {
    await r.scroll(r.heading("Code Evolution Graph"), 80);
    await r.hold(0.5);
    await r.select("Feature", "Total Token Count", "total tok");
    await r.click(r.page.getByRole("button", { name: "Plot Evolution Graph" }));
    const graph = r.page.getByTestId("stPlotlyChart").last();
    await r.scroll(graph, 200);
    await r.hold(1.5);
    // hover over dots, from the first algorithms to the last
    const dots = await graph.locator(".scatterlayer .point").evaluateAll((els) =>
      els.map((e) => e.getBoundingClientRect()).filter((b) => b.width > 5)
        .map((b) => [b.x + b.width / 2, b.y + b.height / 2]).sort((a, b) => a[0] - b[0]));
    if (!dots.length) throw new Error("evolution: no dots found in the graph");
    for (const q of [0.05, 0.3, 0.6, 0.95]) {
      const [x, y] = dots[Math.floor(q * (dots.length - 1))];
      await r.glide(x, y, 1);
      await r.settle();
      await r.hold(1.1);
    }
  },

  /** Episode 6, scene 5: the best algorithms and the conversations. */
  async "solutions"(r) {
    await r.scroll(r.heading("Top Solutions"), 80);
    await r.hold(0.5);
    const top = r.page.getByTestId("stExpander").filter({ has: r.page.getByTestId("stDownloadButton") });
    const all = r.page.getByTestId("stExpander");
    const methods = (await all.count() - 2) / 2; // after Configuration and the log
    await r.click(all.nth(2).locator("summary"), { at: [0.06, 0.5] });
    await r.hold(0.6);
    await r.point(top.first().getByTestId("stDownloadButton").first().locator("button"));
    await r.hold(1.4);
    const logs = all.nth(2 + methods);
    await r.scroll(r.heading("Run Logs"), 420);
    await r.click(logs.locator("summary"), { at: [0.06, 0.5] });
    await r.scroll(r.heading("Run Logs"), 300);
    const [popup] = await Promise.all([
      r.context.waitForEvent("page"),
      r.click(logs.getByRole("link", { name: "Conversation Log" }).first()),
    ]);
    await r.use(popup);
    await popup.getByTestId("stChatMessage").nth(1).waitFor();
    await r.settle();
    await r.hold(1.5);
    await r.scroll(popup.getByTestId("stChatMessage").nth(1), 60, 2);
    await r.hold(2);
  },
};

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const names = Object.keys(SCENES).filter((n) => !only.length || only.includes(n));
  await Promise.all(names.map(async (name) => {
    const r = new Recorder(name);
    await r.open();
    await SCENES[name](r);
    await r.hold(1);
    await r.close();
  }));
})().catch((e) => { console.error(e); process.exit(1); });
