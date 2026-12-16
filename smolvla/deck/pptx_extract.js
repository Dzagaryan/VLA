// Runs inside a rendered slide page (1920x1080). Walks the slide and writes a JSON layout into
// document.body[data-layout]: text blocks with styled runs, images and videos, filled boxes, border
// lines and tables, all in slide pixels. make_pptx_native.py turns it into editable PowerPoint shapes.
(function () {
  const sec = document.querySelector("section");
  const S = sec.getBoundingClientRect();
  const out = [];
  const vis = (el) => {
    for (let e = el; e && e !== sec.parentElement; e = e.parentElement) {
      const cs = getComputedStyle(e);
      if (cs.display === "none" || cs.visibility === "hidden" || e.hasAttribute("hidden")) return false;
      if (e.tagName === "ASIDE") return false;
    }
    return true;
  };
  const box = (r) => ({ x: r.left - S.left, y: r.top - S.top, w: r.width, h: r.height });
  const rgb = (c) => {
    const m = c.match(/rgba?\(([^)]+)\)/);
    if (!m) return null;
    const v = m[1].split(",").map((s) => parseFloat(s));
    if (v.length === 4 && v[3] === 0) return null;
    return v.slice(0, 3).map((n) => Math.round(n).toString(16).padStart(2, "0")).join("").toUpperCase();
  };
  const INLINE = new Set(["inline", "contents"]);
  const isLeaf = (el) => {
    let txt = false;
    for (const n of el.childNodes) {
      if (n.nodeType === 3 && n.textContent.trim()) txt = true;
      if (n.nodeType === 1) {
        if (n.tagName === "BR") continue;
        const d = getComputedStyle(n).display;
        if (!INLINE.has(d) || n.tagName === "IMG") return false;
        if (!isLeaf(n) && n.textContent.trim() === "") continue;
        if (n.textContent.trim()) txt = true;
      }
    }
    return txt;
  };
  const runs = (el) => {
    const rs = [];
    const walk = (node) => {
      for (const n of node.childNodes) {
        if (n.nodeType === 3) {
          const t = n.textContent.replace(/\s+/g, " ");
          if (!t) continue;
          const cs = getComputedStyle(n.parentElement);
          let sup = false;
          for (let e = n.parentElement; e && e !== el.parentElement; e = e.parentElement) if (e.tagName === "SUP" || getComputedStyle(e).verticalAlign === "super") sup = true;
          rs.push({ t, b: parseInt(cs.fontWeight) >= 600, i: cs.fontStyle === "italic", c: rgb(cs.color) || "1B2430", s: parseFloat(cs.fontSize), sup });
        } else if (n.nodeType === 1) {
          if (n.tagName === "BR") rs.push({ br: true });
          else if (vis(n)) walk(n);
        }
      }
    };
    walk(el);
    // trim leading/trailing spaces
    while (rs.length && rs[0].t !== undefined && !rs[0].t.trim()) rs.shift();
    if (rs.length && rs[0].t) rs[0].t = rs[0].t.replace(/^ /, "");
    for (let i = 0; i < rs.length; i++) if (rs[i].br && rs[i + 1] && rs[i + 1].t) rs[i + 1].t = rs[i + 1].t.replace(/^ /, "");
    if (rs.length && rs[rs.length - 1].t) rs[rs.length - 1].t = rs[rs.length - 1].t.replace(/ $/, "");
    return rs;
  };
  const textBlock = (el) => {
    const cs = getComputedStyle(el);
    const r = box(el.getBoundingClientRect());
    const pl = parseFloat(cs.paddingLeft), pr = parseFloat(cs.paddingRight), pt = parseFloat(cs.paddingTop);
    let lh = parseFloat(cs.lineHeight);
    if (isNaN(lh)) lh = parseFloat(cs.fontSize) * 1.2;
    const o = { k: "text", x: r.x + pl, y: r.y + pt, w: r.w - pl - pr, h: r.h, align: cs.textAlign, lh, runs: runs(el) };
    if (el.tagName === "LI") { o.bullet = el.parentElement.tagName === "OL" ? "num" : "dot"; o.ind = 30; }
    return o;
  };
  const borders = (el, cs, r) => {
    const sides = [["Top", r.x, r.y, r.x + r.w, r.y], ["Bottom", r.x, r.y + r.h, r.x + r.w, r.y + r.h], ["Left", r.x, r.y, r.x, r.y + r.h], ["Right", r.x + r.w, r.y, r.x + r.w, r.y + r.h]];
    const ws = sides.map(([s]) => (cs["border" + s + "Style"] !== "none" ? parseFloat(cs["border" + s + "Width"]) : 0));
    if (ws.every((w) => w > 0) && new Set(ws).size === 1) return { all: ws[0], c: rgb(cs.borderTopColor) };
    sides.forEach(([s, x1, y1, x2, y2], i) => { if (ws[i] > 0) out.push({ k: "line", x1, y1, x2, y2, w: ws[i], c: rgb(cs["border" + s + "Color"]) || "DDE1E6" }); });
    return null;
  };
  const table = (el) => {
    const rows = [];
    for (const tr of el.querySelectorAll("tr")) {
      const cells = [];
      for (const td of tr.children) {
        const cs = getComputedStyle(td);
        const r = box(td.getBoundingClientRect());
        cells.push({ x: r.x, w: r.w, header: td.tagName === "TH", align: cs.textAlign, runs: runs(td), lh: parseFloat(cs.lineHeight) || parseFloat(cs.fontSize) * 1.3,
          pl: parseFloat(cs.paddingLeft), pr: parseFloat(cs.paddingRight), pt: parseFloat(cs.paddingTop), pb: parseFloat(cs.paddingBottom),
          bb: cs.borderBottomStyle !== "none" ? parseFloat(cs.borderBottomWidth) : 0, bbc: rgb(cs.borderBottomColor), bt: cs.borderTopStyle !== "none" ? parseFloat(cs.borderTopWidth) : 0, btc: rgb(cs.borderTopColor),
          span: td.colSpan || 1, valign: cs.verticalAlign });
      }
      const r = box(tr.getBoundingClientRect());
      rows.push({ y: r.y, h: r.h, cells });
    }
    const r = box(el.getBoundingClientRect());
    out.push({ k: "table", x: r.x, y: r.y, w: r.w, h: r.h, rows });
  };
  const visit = (el) => {
    if (!vis(el)) return;
    const cs = getComputedStyle(el);
    const r = box(el.getBoundingClientRect());
    if (r.w <= 0 || r.h <= 0) return;
    if (el.tagName === "TABLE") { table(el); return; }
    if (el.tagName === "IMG") {
      out.push({ k: "img", x: r.x, y: r.y, w: r.w, h: r.h, src: el.getAttribute("src"), video: el.dataset.video || null, alt: el.getAttribute("alt") || "", fit: cs.objectFit });
      return;
    }
    if (el !== sec) {
      const bg = rgb(cs.backgroundColor);
      const b = borders(el, cs, r);
      if (bg || b) out.push({ k: "rect", x: r.x, y: r.y, w: r.w, h: r.h, fill: bg, line: b, rad: parseFloat(cs.borderTopLeftRadius) || 0 });
    }
    if (el.classList.contains("nav")) {
      const on = el.querySelector("span.on");
      if (on) out.push(textBlock(on));
      return;
    }
    if (el.classList.contains("foot")) {
      const sp = el.querySelectorAll("span");
      if (sp.length) out.push(Object.assign(textBlock(sp[sp.length - 1]), { align: "right", footer: true }));
      return;
    }
    if (el !== sec && isLeaf(el)) { out.push(textBlock(el)); return; }
    for (const c of el.children) visit(c);
  };
  visit(sec);
  document.body.setAttribute("data-layout", JSON.stringify(out));
})();
