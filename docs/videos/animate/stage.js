// Animation engine, runs in the page. A scene is a set of tracks over the
// elements of a still (SVG). `seek(t)` is a pure function of the time t, so
// frames can be rendered in any order. Every track ends at the original
// attributes: the last frame is exactly the still.
(() => {
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const ease = {
    linear: (p) => p,
    out: (p) => 1 - (1 - p) ** 3,
    inOut: (p) => (p < 0.5 ? 4 * p ** 3 : 1 - (-2 * p + 2) ** 3 / 2),
    back: (p) => 1 + 2.2 * (p - 1) ** 3 + 1.2 * (p - 1) ** 2,
  };

  class Stage {
    constructor(svg) {
      this.svg = svg;
      this.tracks = [];
      this.states = new Map();
      this.end = 0;
      const leaves = "text,path,rect,circle,ellipse,line,image";
      this.all = [...svg.querySelectorAll(leaves)].filter(
        (e) => !e.closest("defs,clipPath,marker")
      );
      // like the stills' blur8, with room for the blur around small shapes
      svg.insertAdjacentHTML("afterbegin",
        `<defs><filter id="soft" x="-100%" y="-100%" width="300%" height="300%">` +
        `<feGaussianBlur stdDeviation="8"/></filter></defs>`);
      this.background = this.all.splice(0, 3); // colour and two glows
      this.box = new Map(
        this.all.map((e) => {
          const b = e.getBoundingClientRect();
          const cx = b.x + b.width / 2, cy = b.y + b.height / 2;
          return [e, { x: b.x, y: b.y, w: b.width, h: b.height, cx, cy }];
        })
      );
    }

    // ------------------------------------------------------- selection ---
    /** Elements whose centre lies in the rectangle, in drawing order. */
    in(x0, y0, x1, y1, tag) {
      return this.all.filter((e) => {
        const b = this.box.get(e);
        return b.cx >= x0 && b.cx <= x1 && b.cy >= y0 && b.cy <= y1 &&
          (!tag || e.tagName === tag);
      });
    }
    tag(name) {
      return this.all.filter((e) => e.tagName === name);
    }
    text(s) {
      const e = this.tag("text").find((e) => e.textContent.trim().startsWith(s));
      if (!e) throw new Error(`no text starts with "${s}"`);
      return e;
    }

    // ----------------------------------------------------------- state ---
    state(e) {
      if (!this.states.has(e)) {
        const orig = {};
        for (const a of e.attributes) orig[a.name] = a.value;
        this.states.set(e, { orig, content: e.textContent, touched: new Set() });
        this.reset(this.states.get(e));
      }
      return this.states.get(e);
    }
    reset(s) {
      Object.assign(s, { o: 1, dx: 0, dy: 0, s: 1, attrs: {}, chars: null });
    }
    apply(e, s) {
      const set = (name, v) => {
        if (v === undefined || v === null) e.removeAttribute(name);
        else if (e.getAttribute(name) !== String(v)) e.setAttribute(name, v);
      };
      const { orig } = s;
      set("opacity", s.o === 1 ? orig.opacity : (orig.opacity ?? 1) * s.o);
      if (s.dx || s.dy || s.s !== 1) {
        const { cx, cy } = this.box.get(e);
        set("transform",
          `translate(${cx + s.dx} ${cy + s.dy}) scale(${s.s}) ` +
          `translate(${-cx} ${-cy}) ${orig.transform ?? ""}`);
      } else set("transform", orig.transform);
      for (const a of Object.keys(s.attrs)) s.touched.add(a);
      for (const a of s.touched) set(a, a in s.attrs ? s.attrs[a] : orig[a]);
      if (e.tagName === "text") {
        const c = s.chars === null ? s.content : s.content.slice(0, s.chars);
        if (e.textContent !== c) e.textContent = c;
      }
    }
    seek(t) {
      for (const s of this.states.values()) this.reset(s);
      for (const k of this.tracks)
        k.fn(k.ease(clamp((t - k.start) / k.dur)), t);
      for (const [e, s] of this.states) this.apply(e, s);
    }

    // ---------------------------------------------------------- tracks ---
    track(start, dur, fn, easing = "out") {
      this.tracks.push({ start, dur, fn, ease: ease[easing] });
      this.end = Math.max(this.end, start + dur);
      return start + dur;
    }
    /** Fade in, optionally from an offset or a scale. */
    show(els, start, dur = 0.5, { dx = 0, dy = 0, s = 1, stagger = 0, easing = "out" } = {}) {
      let end = start;
      [els].flat().forEach((e, k) => {
        const st = this.state(e);
        end = this.track(start + k * stagger, dur, (p) => {
          st.o *= clamp(p * (s === 1 ? 1 : 2));
          st.dx += dx * (1 - p);
          st.dy += dy * (1 - p);
          st.s *= s + (1 - s) * p;
        }, easing);
      });
      return end;
    }
    pop(els, start, dur = 0.45, stagger = 0) {
      return this.show(els, start, dur, { s: 0.3, stagger, easing: "back" });
    }
    hide(els, start, dur = 0.5) {
      for (const e of [els].flat()) {
        const st = this.state(e);
        this.track(start, dur, (p) => (st.o *= 1 - p));
      }
      return start + dur;
    }
    /** Draw a line or path from its start; an arrowhead travels along. */
    grow(e, start, dur = 0.6, easing = "inOut") {
      const st = this.state(e), length = e.getTotalLength();
      const n = Math.min(160, Math.max(2, Math.ceil(length / 6)));
      const at = Array.from({ length: n + 1 }, (_, i) =>
        e.getPointAtLength((i / n) * length));
      return this.track(start, dur, (p) => {
        if (p <= 0) return void (st.o = 0);
        if (p >= 1) return;
        const u = p * n, i = Math.floor(u), a = at[i], b = at[i + 1], f = u - i;
        const x = a.x + f * (b.x - a.x), y = a.y + f * (b.y - a.y);
        if (e.tagName === "line") Object.assign(st.attrs, { x2: x, y2: y });
        else
          st.attrs.d = "M" + at.slice(0, i + 1).map((q) => `${q.x},${q.y}`)
            .concat(`${x},${y}`).join(" L");
      }, easing);
    }
    /** Reveal polylines from left to right at the same x; heads follow. */
    sweep(path, heads, start, dur, { band = false, easing = "inOut" } = {}) {
      const st = this.state(path);
      const pts = path.getAttribute("d").match(/-?[\d.]+,-?[\d.]+/g)
        .map((s) => s.split(",").map(Number));
      const cut = (ps, x) => {
        const i = ps.findIndex((q) => q[0] > x);
        if (i <= 0) return i ? ps : ps.slice(0, 1);
        const [a, b] = [ps[i - 1], ps[i]], f = (x - a[0]) / (b[0] - a[0]);
        return [...ps.slice(0, i), [x, a[1] + f * (b[1] - a[1])]];
      };
      const top = band ? pts.slice(0, pts.length / 2) : pts;
      const low = band ? pts.slice(pts.length / 2).reverse() : [];
      const [x0] = top[0], [x1, y1] = top[top.length - 1];
      const hs = heads.map((h) => this.state(h));
      return this.track(start, dur, (p) => {
        if (p >= 1) return;
        const x = x0 + p * (x1 - x0), head = cut(top, x);
        const shape = band ? head.concat(cut(low, x).slice().reverse()) : head;
        st.attrs.d = "M" + shape.map((q) => q.join(",")).join(" L") + (band ? " Z" : "");
        const [hx, hy] = head[head.length - 1];
        for (const h of hs) { h.dx += hx - x1; h.dy += hy - y1; }
      }, easing);
    }
    /** Type a monospaced line with a block cursor. */
    type(e, start, cps = 40) {
      const st = this.state(e), s = e.textContent;
      const lead = s.length - s.trimStart().length, n = s.length - lead;
      const size = +e.getAttribute("font-size");
      const cw = e.getComputedTextLength() / s.length;
      const cursor = this.overlay("rect", {
        y: +e.getAttribute("y") - size * 0.82, width: cw * 0.9, height: size * 1.05,
        fill: e.getAttribute("fill"),
      });
      const cs = this.state(cursor), x = +e.getAttribute("x");
      return this.track(start, n / cps, (p) => {
        const c = p >= 1 ? s.length : lead + Math.floor(p * n);
        if (p < 1) st.chars = c;
        if (p > 0 && p < 1) { cs.o = 0.8; cs.attrs.x = x + c * cw; }
        else cs.o = 0;
      }, "linear");
    }
    /** A light running along a line or path (or several, back to back). */
    pulse(e, start, dur, color, { r = 11, easing = "inOut" } = {}) {
      // sampled now: `grow` may shorten the path while the light runs
      const L = e.getTotalLength(), n = Math.max(2, Math.ceil(L / 2));
      const at = Array.from({ length: n + 1 }, (_, i) => e.getPointAtLength((i / n) * L));
      const halo = this.overlay("circle", { r: r * 2.4, fill: color, filter: "url(#soft)" });
      const dot = this.overlay("circle", { r, fill: "#ffffff" });
      const [hs, ds] = [halo, dot].map((o) => this.state(o));
      return this.track(start, dur, (p) => {
        const on = p > 0 && p < 1 ? clamp(Math.min(p, 1 - p) * 12) : 0;
        hs.o = 0.9 * on; ds.o = on;
        const q = at[Math.round(p * n)];
        for (const s of [hs, ds]) Object.assign(s.attrs, { cx: q.x, cy: q.y });
      }, easing);
    }
    /** A glow around a box that swells and fades. */
    glow(e, start, dur = 0.9) {
      const color = e.getAttribute("stroke");
      const attrs = {};
      for (const a of e.attributes) attrs[a.name] = a.value;
      const g = this.overlay(e.tagName, {
        ...attrs, fill: color, "fill-opacity": 0.12, "stroke-width": 12, filter: "url(#soft)",
      });
      const st = this.state(g);
      return this.track(start, dur, (p) => (st.o = Math.sin(Math.PI * p)), "linear");
    }
    bump(els, start, dur = 0.6, amount = 0.12) {
      for (const e of [els].flat()) {
        const st = this.state(e);
        this.track(start, dur, (p) => (st.s *= 1 + amount * Math.sin(Math.PI * p)), "linear");
      }
      return start + dur;
    }
    /** An extra element, invisible unless a track shows it. */
    overlay(tag, attrs) {
      const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
      this.svg.append(e);
      this.box.set(e, { cx: 0, cy: 0 });
      this.state(e);
      return e;
    }
    /** Background glows breathe; back at full strength on the last frame. */
    breathe(total) {
      const n = Math.max(1, Math.round(total / 6));
      this.background.slice(1).forEach((e, k) => {
        const st = this.state(e);
        this.track(0, total, (p) =>
          (st.o *= 1 - (0.25 - 0.1 * k) * Math.sin(Math.PI * n * p) ** 2), "linear");
      });
    }
  }
  window.Stage = Stage;
})();
