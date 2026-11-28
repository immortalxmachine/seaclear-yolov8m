/* SeaClear web app: dependency-free UI and SVG charts. */
(function () {
  "use strict";
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const G = ["plastic", "metal", "foam", "other"];
  const gcol = (g) => css("--g-" + g);
  const ALT = { a: "#9085e9", b: "#d55181", mute: "#6f8396" };   // non-group series (validated pair)
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const NS = "http://www.w3.org/2000/svg";
  const fmt = (v, d = 0) => (typeof v === "number" ? v.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }) : v);

  function el(tag, attrs = {}, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  /* ---------------- tooltip ---------------- */
  const tip = () => $("#tip");
  function showTip(html, ev) {
    const t = tip(); t.innerHTML = html; t.hidden = false;
    const pad = 14, w = t.offsetWidth, h = t.offsetHeight;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + w > innerWidth - 8) x = ev.clientX - w - pad;
    if (y + h > innerHeight - 8) y = ev.clientY - h - pad;
    t.style.left = x + "px"; t.style.top = y + "px";
  }
  const hideTip = () => { tip().hidden = true; };
  const sw = (c) => `<span class="sw" style="background:${c}"></span>`;

  /* ---------------- range binding ---------------- */
  function bindRange(id, outId, dec = 2) {
    const r = document.getElementById(id), o = document.getElementById(outId);
    if (!r || !o) return;
    const u = () => (o.textContent = Number(r.value).toFixed(dec));
    r.addEventListener("input", u); u();
  }

  /* ---------------- column chart (grouped / stacked) ---------------- */
  /* smallest "nice" tick step >= v (1, 2, 2.5, 5 × 10^k); whole numbers for count data */
  function niceStep(v, integer) {
    if (!(v > 0)) return integer ? 1 : 0.25;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 2, 2.5, 3, 4, 5, 6, 8, 10]) {
      const s = m * p;
      if (s >= v && (!integer || Number.isInteger(s))) return Math.max(s, integer ? 1 : 0);
    }
    return 10 * p;
  }

  function columns(host, o) {
    // o: {cats, series:[{name,color,values}], stacked, yMax, yFmt, valFmt, directLabels, legend, catFmt}
    host.innerHTML = "";
    if (!host.dataset.h) host.dataset.h = host.clientHeight || 220;   // plot height; legend goes below
    host.style.height = "auto";
    const W = host.clientWidth || 600, H = +host.dataset.h;
    const m = { t: 18, r: 10, b: 30, l: 44 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", class: "svgchart" }, host);
    const totals = o.cats.map((_, i) => o.stacked ? o.series.reduce((s, se) => s + (se.values[i] || 0), 0)
      : Math.max(...o.series.map((se) => se.values[i] || 0)));
    const isInt = o.series.every((s) => s.values.every((v) => Number.isInteger(v || 0)));
    const ymax = o.yMax ?? 4 * niceStep(Math.max(...totals) * 1.06 / 4, isInt);
    const y = (v) => m.t + ih - (v / ymax) * ih;
    const yf = o.yFmt || ((v) => fmt(v));
    for (let k = 0; k <= 4; k++) {
      const v = (ymax * k) / 4, yy = y(v);
      el("line", { x1: m.l, x2: W - m.r, y1: yy, y2: yy, class: k ? "grid" : "axis" }, svg);
      el("text", { x: m.l - 6, y: yy + 4, class: "tick", "text-anchor": "end" }, svg).textContent = yf(v);
    }
    const band = iw / o.cats.length, nS = o.stacked ? 1 : o.series.length;
    const bw = Math.max(2, Math.min(64, (band - Math.min(18, band * 0.22)) / nS - (nS > 1 ? 2 : 0)));
    const gap = band - (bw + (nS > 1 ? 2 : 0)) * nS;   // centres capped-width bars in their band
    const labelEvery = Math.ceil(o.cats.length / Math.max(1, Math.floor(iw / 46)));
    o.cats.forEach((c, i) => {
      const x0 = m.l + i * band + gap / 2;
      if (i % labelEvery === 0)
        el("text", { x: x0 + (band - gap) / 2, y: H - 10, class: "tick", "text-anchor": "middle" }, svg).textContent = o.catFmt ? o.catFmt(c) : c;
      let acc = 0;
      o.series.forEach((se, j) => {
        const v = se.values[i] || 0;
        if (!v && o.stacked) return;
        const x = o.stacked ? x0 : x0 + j * (bw + 2);
        const yTop = y(acc + v), yBot = y(acc);
        const h = Math.max(v ? 1.5 : 0, yBot - yTop - (o.stacked && acc ? 2 : 0));
        const r = o.stacked && acc ? 0 : Math.min(4, bw / 2, h);
        const path = roundTop(x, yBot - (o.stacked && acc ? 2 : 0) - h, bw, h, r);
        const p = el("path", { d: path, fill: se.color, class: "mark" + (se.hatch ? " hatch" : "") }, svg);
        if (se.hatch) p.setAttribute("fill", "url(#hatch)");
        p.addEventListener("mousemove", (ev) => showTip(
          `<b>${o.catFmt ? o.catFmt(c) : c}</b>` + o.series.map((s2) =>
            `<div class="tiprow">${sw(s2.color)}${s2.name}<b>${(o.valFmt || yf)(s2.values[i] || 0)}</b></div>`).join(""), ev));
        p.addEventListener("mouseleave", hideTip);
        if (o.directLabels && v) el("text", { x: x + bw / 2, y: yTop - 5, class: "dlabel", "text-anchor": "middle" }, svg).textContent = (o.valFmt || yf)(v);
        acc += o.stacked ? v : 0;
      });
    });
    if (o.series.some((s) => s.hatch)) {
      const defs = el("defs", {}, svg), pat = el("pattern", { id: "hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
      el("rect", { width: 6, height: 6, fill: ALT.mute }, pat);
      el("line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: "#152634", "stroke-width": 2 }, pat);
    }
    if (o.legend !== false && o.series.length > 1) legend(host, o.series);
  }

  function roundTop(x, y, w, h, r) {
    if (h <= 0) return "";
    r = Math.max(0, Math.min(r, h));
    return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
  }

  function legend(host, series) {
    const lg = document.createElement("div");
    lg.className = "chartlegend";
    lg.innerHTML = series.map((s) => `<span class="chip">${s.hatch ? '<span class="sw hatch"></span>' : sw(s.color)}${s.name}</span>`).join("");
    host.appendChild(lg);
  }

  /* horizontal 100% share bar with direct labels */
  function shareBar(host, items) {
    const tot = items.reduce((s, i) => s + i.value, 0) || 1;
    host.innerHTML = `<div class="sharebar">${items.map((i) => i.value ? `<span style="flex:${i.value};background:${i.color}" data-n="${i.name}" data-v="${i.value}"></span>` : "").join("")}</div>
      <ul class="sharelist">${items.map((i) => `<li>${sw(i.color)}<span>${i.name}</span><b>${(100 * i.value / tot).toFixed(1)}%</b><span class="muted">${fmt(i.value)}</span></li>`).join("")}</ul>`;
    $$(".sharebar span", host).forEach((s) => {
      s.addEventListener("mousemove", (ev) => showTip(`<b>${s.dataset.n}</b><div>${fmt(+s.dataset.v)} objects · ${(100 * s.dataset.v / tot).toFixed(1)}%</div>`, ev));
      s.addEventListener("mouseleave", hideTip);
    });
  }

  /* horizontal bars per group with a reference tick */
  function hbars(host, rows, o = {}) {
    host.innerHTML = "";
    const W = host.clientWidth || 500, rowH = 34, H = rows.length * rowH + 26;
    const m = { l: 74, r: 54 };
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "svgchart" }, host);
    const iw = W - m.l - m.r, x = (v) => m.l + v * iw;
    for (let k = 0; k <= 4; k++) {
      const xx = x(k / 4);
      el("line", { x1: xx, x2: xx, y1: 0, y2: H - 20, class: k ? "grid" : "axis" }, svg);
      el("text", { x: xx, y: H - 6, class: "tick", "text-anchor": "middle" }, svg).textContent = (k / 4).toFixed(2);
    }
    rows.forEach((r, i) => {
      const yy = i * rowH + 8;
      el("text", { x: m.l - 8, y: yy + 13, class: "tick strong", "text-anchor": "end" }, svg).textContent = r.name;
      const b = el("path", { d: roundRight(m.l, yy, Math.max(2, x(r.value) - m.l), 18, 4), fill: r.color, class: "mark" }, svg);
      el("text", { x: x(r.value) + 6, y: yy + 13, class: "dlabel" }, svg).textContent = r.value.toFixed(3);
      if (r.ref != null) {
        const t = el("line", { x1: x(r.ref), x2: x(r.ref), y1: yy - 3, y2: yy + 21, class: "reftick" }, svg);
        t.addEventListener("mousemove", (ev) => showTip(`<b>${r.name}</b><div>${o.refName || "reference"}: ${r.ref.toFixed(3)}</div>`, ev));
        t.addEventListener("mouseleave", hideTip);
      }
      b.addEventListener("mousemove", (ev) => showTip(`<b>${r.name}</b><div>${o.valName || "value"}: ${r.value.toFixed(3)}</div>${r.ref != null ? `<div>${o.refName}: ${r.ref.toFixed(3)}</div>` : ""}${r.extra || ""}`, ev));
      b.addEventListener("mouseleave", hideTip);
    });
    if (o.note) { const n = document.createElement("p"); n.className = "hint"; n.innerHTML = o.note; host.appendChild(n); }
  }
  const roundRight = (x, y, w, h, r) => `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;

  /* ---------------- detect form ---------------- */
  function initDetectForm() {
    const input = $("#fileInput"), dz = $("#dropzone"), list = $("#fileList"), items = $("#fileItems");
    const btn = $("#runBtn"), hint = $("#runHint"), form = $("#detectForm");
    let files = [];
    bindRange("conf", "confOut"); bindRange("iou", "iouOut"); bindRange("frames", "framesOut", 0);

    const isVideo = (f) => f.type.startsWith("video/") || /\.(mp4|mov|avi|mkv|webm)$/i.test(f.name);
    const ok = (f) => f.type.startsWith("image/") || isVideo(f) || /\.(jpe?g|png|bmp|webp)$/i.test(f.name);
    const size = (b) => b > 1e6 ? (b / 1e6).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1e3)) + " KB";

    function sync() {
      const dt = new DataTransfer();
      files.forEach((f) => dt.items.add(f));
      input.files = dt.files;
      list.hidden = !files.length;
      btn.disabled = !files.length;
      const nv = files.filter(isVideo).length, ni = files.length - nv;
      $("#fileCount").textContent = `${files.length} file${files.length === 1 ? "" : "s"} · ${size(files.reduce((s, f) => s + f.size, 0))}`;
      hint.textContent = files.length ? `${ni} image${ni === 1 ? "" : "s"}${nv ? ` + ${nv} video${nv === 1 ? "" : "s"} (×${$("#frames").value} frames)` : ""} ready.` : "Add at least one file to start.";
      items.innerHTML = "";
      files.forEach((f, i) => {
        const li = document.createElement("li");
        const prev = isVideo(f) ? `<span class="fl-thumb vid">▶</span>` : `<img class="fl-thumb" alt="" src="${URL.createObjectURL(f)}">`;
        li.innerHTML = `${prev}<span class="fl-name" title="${f.name}">${f.name}</span><span class="fl-size">${isVideo(f) ? "video · " : ""}${size(f.size)}</span><button type="button" class="iconbtn" aria-label="Remove ${f.name}">✕</button>`;
        $("button", li).onclick = () => { files.splice(i, 1); sync(); };
        items.appendChild(li);
      });
    }
    function add(list) {
      const arr = Array.from(list), good = arr.filter(ok);
      if (good.length < arr.length) flash(`${arr.length - good.length} unsupported file(s) skipped.`);
      const key = (f) => f.name + f.size;
      const have = new Set(files.map(key));
      files = files.concat(good.filter((f) => !have.has(key(f))));
      sync();
    }
    input.addEventListener("change", () => { add(input.files); });
    ["dragenter", "dragover"].forEach((e) => dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.add("over"); }));
    ["dragleave", "drop"].forEach((e) => dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.remove("over"); }));
    dz.addEventListener("drop", (ev) => add(ev.dataTransfer.files));
    dz.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); input.click(); } });
    document.addEventListener("paste", (ev) => { if (ev.clipboardData?.files?.length) add(ev.clipboardData.files); });
    $("#clearFiles").onclick = () => { files = []; sync(); };
    $("#frames").addEventListener("input", sync);
    $$(".presets .pill").forEach((b) => b.addEventListener("click", () => {
      $("#conf").value = b.dataset.conf; $("#iou").value = b.dataset.iou;
      $("#conf").dispatchEvent(new Event("input")); $("#iou").dispatchEvent(new Event("input"));
      $$(".presets .pill").forEach((x) => x.classList.toggle("on", x === b));
    }));
    form.addEventListener("submit", (ev) => {
      if (!$$('input[name="groups"]:checked').length) { ev.preventDefault(); flash("Select at least one group."); return; }
      btn.classList.add("busy"); btn.disabled = true;
      $(".btn-label", btn).textContent = `Processing ${files.length} file${files.length === 1 ? "" : "s"}…`;
      // keep the files attached: re-enable only the input
      setTimeout(() => (btn.disabled = true), 0);
    });
    sync();
  }

  function flash(msg) {
    let f = $("#flash");
    if (!f) { f = document.createElement("div"); f.id = "flash"; f.className = "flash"; f.setAttribute("role", "status"); document.body.appendChild(f); }
    f.textContent = msg; f.classList.add("show");
    clearTimeout(f._t); f._t = setTimeout(() => f.classList.remove("show"), 3200);
  }

  /* ---------------- before / after toggle ---------------- */
  function initBeforeAfter() {
    $$(".result").forEach((card) => {
      $$(".seg button", card).forEach((b) => b.addEventListener("click", () => {
        $$(".seg button", card).forEach((x) => x.classList.toggle("on", x === b));
        $(".ba-annot", card).hidden = b.dataset.show !== "annot";
        $(".ba-orig", card).hidden = b.dataset.show !== "orig";
      }));
    });
  }

  /* ---------------- detail viewer ---------------- */
  function initViewer(dets, W, H) {
    const svg = $("#overlay"), viewer = $("#viewer"), rows = $$("#detTable tbody tr");
    let style = "box", minConf = +$("#vconf").value;
    const on = () => new Set($$("#vgroups input:checked").map((i) => i.value));
    const stroke = Math.max(2, W / 500);

    function render() {
      svg.innerHTML = "";
      const g = on();
      let vis = 0; const counts = { plastic: 0, metal: 0, foam: 0, other: 0 };
      dets.forEach((d, i) => {
        const show = g.has(d.grp) && d.conf >= minConf - 1e-9;
        if (rows[i]) rows[i].classList.toggle("dim", !show);
        if (!show) return;
        vis++; counts[d.grp]++;
        if (style === "none") return;
        const c = gcol(d.grp);
        const r = el("rect", { x: d.x1, y: d.y1, width: d.x2 - d.x1, height: d.y2 - d.y1, stroke: c, "stroke-width": stroke,
          fill: style === "fill" ? c : "transparent", "fill-opacity": style === "fill" ? 0.28 : 0, class: "dbox", "data-i": i, tabindex: 0 }, svg);
        const lab = el("g", { class: "dlab" }, svg);
        const txt = `${d.grp} ${d.conf.toFixed(2)}`, fs = Math.max(16, W / 60);
        const ty = d.y1 - fs * 0.35 > fs ? d.y1 - fs * 0.35 : d.y1 + fs * 1.1;
        el("rect", { x: d.x1, y: ty - fs, width: txt.length * fs * 0.58 + 8, height: fs * 1.3, fill: c, rx: 3 }, lab);
        el("text", { x: d.x1 + 4, y: ty, "font-size": fs, fill: "#0f1720" }, lab).textContent = txt;
        r.addEventListener("mousemove", (ev) => showTip(`${sw(c)}<b>${d.grp}</b> #${i + 1}<div>confidence <b>${d.conf.toFixed(3)}</b></div>
          <div>${Math.round(d.x2 - d.x1)} × ${Math.round(d.y2 - d.y1)} px · ${(100 * (d.x2 - d.x1) * (d.y2 - d.y1) / (W * H)).toFixed(2)}% of frame</div>`, ev));
        r.addEventListener("mouseleave", hideTip);
        r.addEventListener("click", () => highlight(i, true));
      });
      $("#visibleCount").textContent = `· ${vis} shown`;
      G.forEach((gg) => { const s = $(`[data-gcount="${gg}"]`); if (s) s.textContent = `(${counts[gg]})`; });
      const mx = Math.max(1, ...Object.values(counts));
      $("#groupBars").innerHTML = `<div class="countbars">${G.map((gg) => `<div class="cb-row"><span class="cb-label">${sw(gcol(gg))}${gg}</span><span class="cb-track"><span class="cb-fill" style="width:${100 * counts[gg] / mx}%;background:${gcol(gg)}"></span></span><span class="cb-val">${counts[gg]}</span></div>`).join("")}</div>`;
    }
    function highlight(i, scroll) {
      $$(".dbox", svg).forEach((b) => b.classList.toggle("hl", +b.dataset.i === i));
      rows.forEach((r) => r.classList.toggle("hl", +r.dataset.i === i));
      if (scroll && rows[i]) rows[i].scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
    rows.forEach((r) => {
      r.addEventListener("mouseenter", () => highlight(+r.dataset.i));
      r.addEventListener("mouseleave", () => highlight(-1));
    });
    $("#vconf").addEventListener("input", (e) => { minConf = +e.target.value; $("#vconfOut").textContent = minConf.toFixed(2); render(); });
    $$("#vgroups input").forEach((c) => c.addEventListener("change", render));
    $$(".viewer-tools .seg button").forEach((b) => b.addEventListener("click", () => {
      style = b.dataset.style; $$(".viewer-tools .seg button").forEach((x) => x.classList.toggle("on", x === b)); render();
    }));
    document.addEventListener("keydown", (e) => {
      if (/input|textarea|select/i.test(document.activeElement.tagName)) return;
      if (e.key === "f" || e.key === "F") viewer.requestFullscreen?.();
      const nav = $(`[data-key="${e.key}"]`); if (nav) location.href = nav.href;
    });
    render();

    // confidence histogram for this frame
    const lo = Math.floor(+$("#vconf").min * 20) / 20, bins = [];
    for (let b = lo; b < 1; b += 0.05) bins.push(+b.toFixed(2));
    const series = G.map((g) => ({ name: g, color: gcol(g), values: bins.map((b) => dets.filter((d) => d.grp === g && d.conf >= b && d.conf < b + 0.05).length) }))
      .filter((s) => s.values.some((v) => v));
    if (series.length) columns($("#confChart"), { cats: bins, series, stacked: true, catFmt: (c) => c.toFixed(2), legend: false });
    else $("#confChart").innerHTML = '<p class="muted">No detections.</p>';

    // table: sort + filter
    sortable($("#detTable"));
    const f = $("#detFilter");
    if (f) f.addEventListener("input", () => rows.forEach((r) => (r.hidden = f.value && !r.dataset.group.includes(f.value.toLowerCase()))));
  }

  function sortable(table) {
    if (!table) return;
    $$("th[data-sort]", table).forEach((th, ci) => {
      th.tabIndex = 0; th.title = "Sort";
      const go = () => {
        const asc = th.dataset.dir !== "asc"; $$("th", table).forEach((x) => delete x.dataset.dir); th.dataset.dir = asc ? "asc" : "desc";
        const tb = $("tbody", table), num = th.dataset.sort === "num";
        Array.from(tb.rows).sort((a, b) => {
          const A = a.cells[ci].textContent.trim(), B = b.cells[ci].textContent.trim();
          return (num ? parseFloat(A) - parseFloat(B) : A.localeCompare(B)) * (asc ? 1 : -1);
        }).forEach((r) => tb.appendChild(r));
      };
      th.addEventListener("click", go); th.addEventListener("keydown", (e) => e.key === "Enter" && go());
    });
  }

  /* ---------------- dashboard ---------------- */
  function initDashboard(s) {
    const draw = () => {
      columns($("#groupChart"), { cats: G, series: [{ name: "objects", color: ALT.a, values: G.map((g) => s.group_totals[g]) }],
        directLabels: true, legend: false });
      // recolour bars by group (identity = group)
      $$("#groupChart .mark").forEach((p, i) => p.setAttribute("fill", gcol(G[i])));
      shareBar($("#shareChart"), G.map((g) => ({ name: g, value: s.group_totals[g], color: gcol(g) })));
      const days = s.per_day;
      columns($("#dayChart"), { cats: days.map((d) => d.day), series: [{ name: "objects", color: ALT.a, values: days.map((d) => d.det || 0) }],
        directLabels: days.length <= 14, catFmt: (c) => c.slice(5), legend: false });
      columns($("#confChart"), { cats: s.conf_bins, series: G.map((g) => ({ name: g, color: gcol(g), values: s.conf_hist[g] })), stacked: true, catFmt: (c) => c.toFixed(2) });
      columns($("#sizeChart"), { cats: s.size_bins, series: G.map((g) => ({ name: g, color: gcol(g), values: s.size_hist[g] })), stacked: true });
    };
    draw(); addEventListener("resize", debounce(draw, 150));
  }

  /* ---------------- model card ---------------- */
  function initModel(m) {
    const draw = () => {
      const t4 = m.table4 || [];
      if (t4.length) columns($("#stageChart"), {
        cats: t4.map((r) => r.metric), yMax: 1, yFmt: (v) => v.toFixed(2), valFmt: (v) => v.toFixed(3), directLabels: true,
        series: [{ name: "Stage 1 (ours)", color: ALT.a, values: t4.map((r) => +r.stage1) },
                 { name: "Stage 2 (ours, served)", color: ALT.b, values: t4.map((r) => +r.stage2) },
                 { name: "Stage 2 (paper)", color: ALT.mute, hatch: true, values: t4.map((r) => +r["paper stage2"]) }],
      });
      const t5 = (m.table5 || []).filter((r) => G.includes(r.group));
      if (t5.length) hbars($("#groupMetricChart"), t5.map((r) => ({ name: r.group, value: +r.AP50_95, ref: +r.AP50, color: gcol(r.group),
        extra: `<div>F1 ${(+r.F1).toFixed(3)} · P ${(+r.P).toFixed(3)} · R ${(+r.R).toFixed(3)}</div>` })),
        { valName: "AP@0.50:0.95", refName: "AP@0.50", note: "Bars show AP@0.50:0.95. The white tick marks AP@0.50 for the same group." });
      const t3 = m.table3 || [];
      if (t3.length) columns($("#leakChart"), {
        cats: t3.map((r) => r.metric), yMax: 1, yFmt: (v) => v.toFixed(2), valFmt: (v) => v.toFixed(3), directLabels: true,
        series: [{ name: "Contaminated val (2,222)", color: ALT.mute, hatch: true, values: t3.map((r) => +r["contaminated (2,222)"]) },
                 { name: "Clean val (1,722)", color: ALT.a, values: t3.map((r) => +r["clean (1,722)"]) }],
      });
      const nd = m.near_dup || [];
      if (nd.length) columns($("#nearDupChart"), { cats: nd.map((r) => r.site), yMax: 100, yFmt: (v) => v + "%", valFmt: (v) => v.toFixed(1) + "%", directLabels: true,
        series: [{ name: "val frames ≤ 10 bits from a train frame", color: ALT.a, values: nd.map((r) => +r.le10) }], legend: false });
      const sp = m.split || [];
      if (sp.length) columns($("#splitChart"), { cats: sp.map((r) => r.site), stacked: true,
        series: [{ name: "train", color: ALT.a, values: sp.map((r) => +r.train) }, { name: "val", color: ALT.b, values: sp.map((r) => +r.val) }] });
    };
    draw(); addEventListener("resize", debounce(draw, 150));
  }

  /* ---------------- API try-it ---------------- */
  function initApiTry() {
    $$("[data-try]").forEach((b) => b.addEventListener("click", async () => {
      const out = b.nextElementSibling; out.hidden = false; out.textContent = "…";
      try { const r = await fetch(b.dataset.try); out.textContent = JSON.stringify(await r.json(), null, 2).slice(0, 4000); }
      catch (e) { out.textContent = String(e); }
    }));
  }

  function debounce(fn, ms) { let t; return () => { clearTimeout(t); t = setTimeout(fn, ms); }; }

  // close open <details class="menu"> on outside click
  document.addEventListener("click", (e) => $$("details.menu[open]").forEach((d) => { if (!d.contains(e.target)) d.open = false; }));

  window.SC = { initDetectForm, initBeforeAfter, initViewer, initDashboard, initModel, initApiTry, bindRange };
})();
