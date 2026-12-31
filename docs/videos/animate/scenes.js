// The timelines, one function per scene; it builds tracks on the stage `s`
// and may return the total length in seconds (default: last track + 2 s hold).
// Times are in seconds. Coordinates are those of the still (1920x1080).
(() => {
  const num = (e, a) => +e.getAttribute(a);
  const VIOLET = "#7c5cff", PINK = "#ff7ab6", AMBER = "#ffb547", MINT = "#8ee6c0",
    SOFT = "#b8a9ff", MUTED = "#9aa0b4";

  const header = (s, y = 225) =>
    s.show(s.in(0, 0, 1919, y, "text"), 0.1, 0.7, { dy: 24, stagger: 0.2 });

  /** Curves of M.plot_frame: 4 x (blurred path, path, halo, dot). */
  function curves(s, start, dur) {
    const paths = s.tag("path").slice(0, 8), dots = s.tag("circle").slice(0, 8);
    paths.forEach((p, k) => {
      const i = k >> 1;
      s.sweep(p, k % 2 ? dots.slice(2 * i, 2 * i + 2) : [], start, dur);
    });
    return start + dur;
  }

  // ------------------------------------------------- intro and outro ---
  function intro(s) {
    const [leaf] = s.tag("image"), halo = s.tag("circle")[8];
    const meet = curves(s, 0.2, 3.8);
    const flash = s.overlay("circle", { cx: 1420, cy: 420, r: 60, fill: "url(#dot)" });
    const fs = s.state(flash);
    s.track(meet - 0.25, 1.1, (p) => {
      fs.o = 0.8 * Math.sin(Math.PI * p); fs.attrs.r = 60 + 340 * p;
    }, "out");
    s.show(halo, meet - 0.1, 1.2);
    s.pop(leaf, meet - 0.05, 0.9);
    s.show(s.text("BLADE"), meet + 0.4, 0.8, { dx: -50 });
    s.show(s.text("Benchmarking"), meet + 0.8, 0.8, { dx: -50 });
    return 7;
  }

  /** From the last frame of the intro to the end card. */
  function outro(s, from) {
    // The end card's own (dimmed) curves are the same shapes: cross-fade.
    const old = [...from.children].filter((e) => !["defs", "rect"].includes(e.tagName));
    const leaf = s.tag("image")[0], mark = s.text("BLADE"), tag = s.text("Benchmarking");
    const move = (e, sel) => {
      const src = old.find(sel), a = s.box.get(e), st = s.state(e);
      s.svg.append(src);
      const b = src.getBoundingClientRect();
      src.remove();
      const k = b.width / a.w;
      s.track(0.6, 1.8, (p) => {
        st.s *= k + (1 - k) * p;
        st.dx += (b.x + b.width / 2 - a.cx) * (1 - p);
        st.dy += (b.y + b.height / 2 - a.cy) * (1 - p);
      }, "inOut");
    };
    const has = (t) => (e) => e.tagName === "text" && e.textContent.startsWith(t);
    move(leaf, (e) => e.tagName === "image");
    move(mark, has("BLADE"));
    move(tag, has("Benchmarking"));
    const dim = s.all.filter((e) => ["path", "circle", "line"].includes(e.tagName));
    s.show(dim, 0.4, 1.8);
    for (const e of old.filter((e) => ["path", "circle", "line"].includes(e.tagName))) {
      s.svg.insertBefore(e, s.all[0]);
      s.box.set(e, { cx: 0, cy: 0 });
      s.hide(e, 0.4, 1.8);
    }
    s.show(["github", "pip", "xai"].map((t) => s.text(t)), 2.3, 0.7, { dy: 24, stagger: 0.35 });
    return 8;
  }

  // ------------------------------------------------------- how it works ---
  function aadLoop(s) {
    header(s);
    const box = (cx, cy) => s.in(cx - 185, cy - 70, cx + 185, cy + 70)
      .filter((e) => ["rect", "text"].includes(e.tagName));
    const N = {
      prompt: box(330, 300), llm: box(790, 300), pop: box(1230, 300),
      score: box(1590, 600), select: box(1230, 900), mutate: box(870, 600),
    };
    const lines = s.tag("line"), arcs = s.tag("path");
    const cards = s.in(1080, 510, 1380, 690, "rect");
    const node = (n, t) => { s.show(n, t, 0.5, { dy: 20 }); s.glow(n[0], t + 0.1, 1); };
    node(N.prompt, 1.2);
    s.grow(lines[0], 1.9, 0.4);
    node(N.llm, 2.2);
    s.grow(lines[1], 2.9, 0.4);
    node(N.pop, 3.2);
    const [left, mid, right] = [0, 6, 12].map((k) => cards.slice(k, k + 6));
    [left, right, mid].forEach((c, k) => s.show(c, 3.8 + 0.2 * k, 0.5, { dy: -60 }));
    ["score", "select", "mutate"].forEach((n, k) => {
      s.grow(arcs[k], 4.7 + 0.9 * k, 0.6);
      node(N[n], 5.1 + 0.9 * k);
    });
    s.grow(arcs[3], 7.4, 0.6);
    s.show(s.text("repeat"), 7.9, 0.6);
    // laps: a light runs round the loop, each step glows as it arrives
    const colors = [AMBER, MINT, PINK, VIOLET], next = [N.score, N.select, N.mutate, N.pop];
    let t = 8.4;
    for (let lap = 0; lap < 2; lap++) {
      arcs.forEach((a, k) => {
        t = s.pulse(a, t, 0.7, colors[k]);
        s.glow(next[k][0], t - 0.1, 0.8);
        t += 0.15;
      });
      // the best card hops up as the improved code joins the population
      for (const e of mid) {
        const st = s.state(e);
        s.track(t - 0.2, 0.7, (p) => (st.dy -= 26 * Math.sin(Math.PI * p)), "linear");
      }
    }
    return t + 1.6;
  }

  function isolation(s) {
    header(s);
    const [editorBox, box, ...rest] = s.tag("rect");
    const code = s.in(120, 380, 680, 750, "text");
    s.show(s.in(120, 330, 680, 750).filter((e) => !code.includes(e)), 0.9, 0.5);
    let t = 1.4;
    for (const line of code) t = s.type(line, t, 75) + 0.04;
    const feed = s.tag("line")[0];
    s.show([box, s.text("Sandbox")], t, 0.6);
    const rows = rest.filter((e) => num(e, "x") === 840);
    rows.forEach((r, k) => {
      const y = num(r, "y");
      s.show(s.in(840, y, 1290, y + 60), t + 0.4 + k * 0.25, 0.45, { dx: -30 });
    });
    t += 0.8 + 0.25 * rows.length;
    s.grow(feed, t, 0.4);
    t += 0.5;
    s.tag("path").forEach((p, k) => {
      const out = s.in(1420, 330 + 150 * k, 1820, 430 + 150 * k);
      s.pulse(feed, t, 0.45, MUTED);
      s.glow(box, t + 0.35, 0.8);
      s.grow(p, t + 0.8, 0.5);
      s.show(out, t + 1.15, 0.45, { dx: -30 });
      s.glow(out[0], t + 1.25, 0.9);
      t += 1.5;
    });
    s.show(s.text("Errors go back"), t + 0.4, 0.7, { dy: 16 });
  }

  function yamlTerminal(s) {
    header(s, 235);
    const inside = (e, x0, x1) => { const b = s.box.get(e); return b.x >= x0 && b.x < x1; };
    const body = s.in(0, 370, 1919, 900, "text");
    const yaml = body.filter((e) => inside(e, 90, 950));
    const term = body.filter((e) => inside(e, 1010, 1830));
    const chrome = (x0, x1) => s.in(x0, 290, x1, 910).filter((e) => !body.includes(e) && e.tagName !== "line");
    s.show(chrome(90, 950), 0.8, 0.5, { dy: 20 });
    let t = 1.3;
    for (const line of yaml) t = s.type(line, t, 85) + 0.05;
    s.grow(s.tag("line")[0], t, 0.3);
    s.show(chrome(1010, 1830), t + 0.1, 0.5, { dy: 20 });
    t += 0.8;
    for (const line of term) {
      if (line.textContent.startsWith("$")) t = s.type(line, t + 0.35, 38) + 0.35;
      else { s.show(line, t, 0.15); t += 0.18; }
    }
  }

  /** Five stages from left to right, then a light along the arrows. */
  function framework(s) {
    header(s, 200);
    s.show(s.in(0, 0, 400, 200, "image"), 0.1, 0.7);
    const cols = s.tag("rect").filter((r) => num(r, "height") === 640);
    const arrows = s.tag("line");
    cols.forEach((c, k) => {
      const x = num(c, "x"), t = 0.9 + 1.1 * k;
      const [frame, circle, no, name, ...items] = s.in(x, 270, x + 312, 910);
      s.show([frame, circle, no, name], t, 0.5, { dy: 24 });
      for (let j = 0; j < 4; j++)
        s.show(items.slice(3 * j, 3 * j + 3), t + 0.35 + 0.15 * j, 0.4, { dx: -20 });
      s.glow(frame, t + 0.2, 1.2);
      if (arrows[k]) s.grow(arrows[k], t + 0.85, 0.3);
    });
    s.show(s.text("One fair harness"), 6.6, 0.7, { dy: 16 });
  }

  function figure(s) {
    header(s, 200);
    s.show(s.in(0, 0, 400, 200, "image"), 0.1, 0.7);
    s.show(s.tag("image")[1], 0.7, 1.2, { dy: 30 });
    return 5;
  }

  function methods(s) {
    header(s, 300);
    const boxes = s.tag("rect");
    boxes.forEach((r, k) => {
      const x = num(r, "x"), y = num(r, "y"), own = k === boxes.length - 1;
      const t = 1 + 0.28 * k + (own ? 0.4 : 0); // a pause before "+ your own"
      s.show(s.in(x, y, x + num(r, "width"), y + num(r, "height")), t, 0.5, { s: 0.85 });
      s.glow(r, t + 0.1, 0.9);
    });
  }

  function llms(s) {
    header(s, 260);
    const [a, b, chip] = s.tag("rect");
    [a, b].forEach((r, g) => {
      const x = num(r, "x"), t = 1 + 1.6 * g;
      s.show([r, ...s.in(x, 340, x + 500, 420, "text")], t, 0.5, { dy: 24 });
      for (let k = 0; k < 4; k++)
        s.pop(s.in(x + 195 * k, 430, x + 195 * (k + 1), 700).filter((e) => e !== r),
          t + 0.4 + 0.22 * k, 0.5);
    });
    s.show([chip, ...s.in(0, 830, 1919, 900, "text")], 4.4, 0.6, { dy: 16 });
  }

  // ---------------------------------------------------------- analysis ---
  function ceg(s) {
    header(s);
    const label = s.text("best algorithm");
    const edges = s.tag("path");
    // circles: per node a halo and a dot (or one hollow circle if it
    // failed), then the ring around the best and the legend's circle
    const circles = s.tag("circle"), nodes = [];
    while (nodes.length < edges.length + 1) {
      const c = circles.shift();
      nodes.push(c.getAttribute("fill") === "none" ? [c] : [c, circles.shift()]);
    }
    const ring = circles[0];
    const t0 = 1.1, span = 6, at = (i) => t0 + (span * i) / nodes.length;
    const lineage = [];
    nodes.forEach((n, i) => s.pop(n, at(i), 0.4));
    edges.forEach((e, k) => {
      s.grow(e, at(k + 1) - 0.15, 0.35);
      if (e.getAttribute("stroke") === PINK) lineage.push(e);
    });
    // the line of descent looks like the others until the end
    let t = t0 + span + 0.7;
    const step = Math.min(0.3, 2.4 / lineage.length);
    for (const e of lineage) {
      const st = s.state(e);
      s.track(t, 0.45, (p) => {
        if (p >= 1) return;
        const mix = (a, b) => a + (b - a) * p;
        st.attrs["stroke-width"] = mix(1.3, 4);
        st.o *= mix(0.3 / 0.95, 1);
        if (p < 0.02) st.attrs.stroke = SOFT;
      });
      s.pulse(e, t, step + 0.1, PINK, { r: 7, easing: "linear" });
      t += step;
    }
    s.show(ring, t, 0.6, { s: 3 });
    s.show(label, t + 0.3, 0.5, { dx: -20 });
  }

  function convergence(s) {
    header(s);
    const paths = s.tag("path"), dots = s.tag("circle");
    const keys = s.in(1570, 300, 1919, 640);
    for (let k = 0; k < 4; k++) {
      const [band, blur, line] = paths.slice(3 * k, 3 * k + 3);
      const pair = dots.slice(2 * k, 2 * k + 2);
      s.show([...pair, ...keys.slice(2 * k, 2 * k + 2)], 0.9 + 0.12 * k, 0.4);
      s.sweep(band, [], 1.2, 5.5, { band: true });
      s.sweep(blur, [], 1.2, 5.5);
      s.sweep(line, pair, 1.2, 5.5);
    }
    return 9;
  }

  // -------------------------------------------------------- benchmarks ---
  /** Illustration element by element (unless `dur` is 0) and the text column. */
  function bench(s, dur = 3.6) {
    const [halo, tile, ...rest] = s.all;
    const right = rest.filter((e) => s.box.get(e).x >= 900 && s.box.get(e).cy < 930);
    const art = rest.filter((e) => s.box.get(e).x < 900);
    s.show([halo, tile], 0, 0.6);
    const step = dur / art.length;
    if (dur) art.forEach((e, k) => {
      const t = 0.5 + k * step, b = s.box.get(e);
      const open = e.tagName === "line" || (e.tagName === "path" && e.getAttribute("fill") === "none");
      if (open && !e.hasAttribute("stroke-dasharray")) s.grow(e, t, Math.max(0.4, Math.min(1.2, 2 * step)));
      else if (e.tagName === "text" || e.tagName === "path" || b.w > 560) s.show(e, t, 0.45);
      else s.pop(e, t, 0.45);
    });
    s.show(right, 0.4, 0.6, { dx: 40, stagger: 0.12 });
    return Math.max(6.5, s.end + 2);
  }

  /** Customers appear, then a vehicle drives and draws each route. */
  function routing(s) {
    const routes = s.tag("path"), art = s.in(150, 190, 850, 890);
    bench(s, 0);
    const [depot] = s.in(490, 530, 510, 550, "rect").filter((e) => num(e, "width") === 44);
    const label = s.text("depot"), stops = art.filter((e) => e.tagName === "circle" && num(e, "r") < 100);
    s.pop(depot, 0.5); s.show(label, 0.6);
    s.pop(stops, 0.8, 0.4, 0.03);
    routes.forEach((r, k) => {
      const t = 2.2 + 0.25 * k, color = r.getAttribute("stroke");
      s.grow(r, t, 2.4);
      s.pulse(r, t, 2.4, color);
      s.pulse(r, t + 2.9, 2.6, color);
    });
    // the depot stays on top of the vehicles
    s.svg.append(depot, label);
    return 9.5;
  }

  // ------------------------------------------------------------- cards ---
  function card(s) {
    curves(s, 0, 4);
    s.show(s.in(0, 300, 1919, 480, "image"), 0.1, 0.7, { dy: 24 });
    s.show(s.in(0, 300, 1919, 800, "text"), 0.25, 0.7, { dx: -40, stagger: 0.18 });
    return 5;
  }

  const blank = () => 12;

  window.SCENES = [
    ["intro", intro], ["outro", outro], ["00-blank", blank],
    ["bench-11-routing", routing], ["bench-", (s) => bench(s)],
    ["ceg", ceg], ["convergence", convergence],
    ["framework-detailed", figure], ["framework", framework],
    ["aad-loop", aadLoop], ["isolation", isolation], ["methods", methods],
    ["llms", llms], ["yaml-terminal", yamlTerminal],
    ["episode-", card], ["next-", card],
  ];
})();
