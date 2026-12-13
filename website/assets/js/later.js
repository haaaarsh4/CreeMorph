/* Charts for the later blocks. Values come from docs/E35_REPORT.md, not computed here. */
(function () {
  "use strict";

  var NS = "http://www.w3.org/2000/svg";
  var INK = "#f3f1ec", MUTED = "#94918a", DIM = "#6a6761";
  var GRID = "rgba(255,255,255,0.08)", RULE = "rgba(255,255,255,0.18)";
  var ACCENT = "#d9a552", CREAM = "#ded8c9", BASE = "#93b2c9";
  var GREEN = "#8fc7a2", RED = "#cf8b7c", BLUE = "#7d93b8";
  var BAND = "rgba(217,165,82,0.10)";

  var UNCAPPED = [
    { name: "Morfessor", capped: 0.3292, uncapped: 0.5490 },
    { name: "Unigram", capped: 0.3629, uncapped: 0.4854 },
    { name: "SAMDS", capped: 0.3475, uncapped: 0.3523 }
  ];

  var VOCAB = {
    sizes: ["4,096", "8,192", "16,384", "32,000"],
    bpe: [2.8949, 2.7761, 2.7152, 2.8219],
    unigram: [2.8546, 2.7408, 2.6484, 2.5899],
    morfessor: 2.5604,
    morfessorPieces: "63,934"
  };

  var PREFIX = [
    { name: "Position class minus BPE", delta: 0.0397 },
    { name: "Character channel minus BPE", delta: -0.0246 },
    { name: "Channel minus unaligned control", delta: 0.0029 },
    { name: "Class minus unaligned control", delta: -0.0045 },
    { name: "Class minus capacity control", delta: -0.0202 }
  ];

  var PRIOR = {
    endpoint: [
      { name: "Interpolated score", delta: 0.0369, ci: [0.0291, 0.0446] },
      { name: "Confirmation seeds", delta: 0.0344, ci: [0.0234, 0.0454] }
    ],
    plain: { name: "Neural score alone", delta: 0.5844, ci: [0.4019, 0.7669] }
  };

  var LATENT = {
    bpc: [
      { name: "Seven latent slots", value: 2.7162, tone: ACCENT },
      { name: "One state", value: 2.7548, tone: CREAM },
      { name: "State order shuffled", value: 2.8189, tone: BLUE },
      { name: "Plain character model", value: 2.7624, tone: BASE }
    ],
    seg: [
      { name: "Seven latent slots", value: 0.1259, tone: ACCENT },
      { name: "State order shuffled", value: 0.1906, tone: BLUE },
      { name: "Morfessor, uncapped", value: 0.5490, tone: CREAM }
    ]
  };

  function el(n, a) {
    var node = document.createElementNS(NS, n);
    for (var k in a) {
      if (Object.prototype.hasOwnProperty.call(a, k) && a[k] !== null && a[k] !== undefined) {
        node.setAttribute(k, a[k]);
      }
    }
    return node;
  }

  function txt(x, y, s, o) {
    o = o || {};
    var t = el("text", {
      x: x, y: y,
      fill: o.fill || MUTED,
      "text-anchor": o.anchor || "start",
      "font-size": o.size || 10,
      "letter-spacing": o.spacing || "0.04em",
      "font-weight": o.weight || 400
    });
    t.textContent = s;
    return t;
  }

  function px(v, lo, hi, x0, x1) {
    return x0 + ((v - lo) / (hi - lo)) * (x1 - x0);
  }

  function fx(v, d) {
    return Number(v).toFixed(d === undefined ? 3 : d);
  }

  function signed(v, d) {
    return (v >= 0 ? "+" : "") + fx(v, d === undefined ? 4 : d);
  }

  function svgFrame(w, h, alt) {
    var svg = el("svg", {
      viewBox: "0 0 " + w + " " + h,
      role: "img",
      "aria-label": alt,
      preserveAspectRatio: "xMidYMid meet"
    });
    svg.style.minWidth = "700px";
    return svg;
  }

  function wrapScroll(svg) {
    var box = document.createElement("div");
    box.className = "chartscroll";
    box.appendChild(svg);
    return box;
  }

  function hnode(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function figureCard(title, unit, body) {
    var card = hnode("div", "data-card");
    var head = hnode("div", "card-head");
    var left = hnode("div", "fx-head-l");
    left.appendChild(hnode("span", "card-title", title));
    head.appendChild(left);
    if (unit) head.appendChild(hnode("span", "card-unit", unit));
    card.appendChild(head);
    card.appendChild(body);
    return card;
  }

  function panelTitle(svg, x, y, s) {
    svg.appendChild(txt(x, y, s, { fill: MUTED, size: 9.5, spacing: "0.14em" }));
  }

  function uncapped() {
    var W = 900, rowH = 66, m = { t: 62, r: 150, b: 58, l: 180 };
    var H = UNCAPPED.length * rowH + m.t + m.b;
    var alt = "Dumbbell chart. Each system has a hollow dot for its capped key F1 and a filled dot for its uncapped score, joined by a line. Morfessor moves from 0.3292 to 0.5490, Unigram from 0.3629 to 0.4854, SAMDS from 0.3475 to 0.3523.";
    var svg = svgFrame(W, H, alt);
    var x = function (v) { return px(v, 0.30, 0.60, m.l, W - m.r); };

    [0.30, 0.40, 0.50, 0.60].forEach(function (v) {
      svg.appendChild(el("line", { x1: x(v), x2: x(v), y1: m.t - 12, y2: m.t + UNCAPPED.length * rowH, stroke: GRID }));
      svg.appendChild(txt(x(v), m.t + UNCAPPED.length * rowH + 20, fx(v, 2), { anchor: "middle", fill: DIM }));
    });
    svg.appendChild(el("line", { x1: m.l, x2: m.l, y1: m.t - 12, y2: m.t + UNCAPPED.length * rowH, stroke: RULE }));

    svg.appendChild(el("circle", { cx: m.l + 8, cy: 24, r: 4.5, fill: "none", stroke: BASE, "stroke-width": 1.5 }));
    svg.appendChild(txt(m.l + 20, 27, "CAPPED AT 1,024 PIECES", { fill: MUTED, size: 9.5, spacing: "0.1em" }));
    svg.appendChild(el("circle", { cx: m.l + 210, cy: 24, r: 5, fill: ACCENT }));
    svg.appendChild(txt(m.l + 222, 27, "UNCAPPED", { fill: MUTED, size: 9.5, spacing: "0.1em" }));

    UNCAPPED.forEach(function (r, i) {
      var cy = m.t + rowH * i + rowH / 2;
      var x0 = x(r.capped), x1 = x(r.uncapped);
      svg.appendChild(txt(m.l - 16, cy + 4, r.name, { anchor: "end", fill: INK, size: 12.5 }));
      svg.appendChild(el("line", { x1: x0, x2: x1, y1: cy, y2: cy, stroke: RULE, "stroke-width": 1.5 }));
      svg.appendChild(el("circle", { cx: x0, cy: cy, r: 4.5, fill: "#0c0c0e", stroke: BASE, "stroke-width": 1.5 }));
      svg.appendChild(el("circle", { cx: x1, cy: cy, r: 5.5, fill: ACCENT }));
      svg.appendChild(txt(x0 - 10, cy + 4, fx(r.capped, 4), { anchor: "end", fill: MUTED, size: 10.5 }));
      if (x1 - x0 < 40) {
        svg.appendChild(txt(x1, cy - 14, fx(r.uncapped, 4), { anchor: "middle", fill: INK, size: 11 }));
        svg.appendChild(txt((x0 + x1) / 2, cy + 18, signed(r.uncapped - r.capped, 4), { anchor: "middle", fill: ACCENT, size: 10 }));
      } else {
        svg.appendChild(txt(x1 + 12, cy + 4, fx(r.uncapped, 4), { fill: INK, size: 11 }));
        svg.appendChild(txt((x0 + x1) / 2, cy - 12, signed(r.uncapped - r.capped, 4), { anchor: "middle", fill: ACCENT, size: 10 }));
      }
    });

    svg.appendChild(txt(m.l, H - 8, "BOUNDARY F1 AGAINST THE KEY (0 TO 1, HIGHER IS BETTER)", { fill: MUTED, size: 9.5, spacing: "0.08em" }));
    return { body: wrapScroll(svg), alt: alt };
  }

  function vocab() {
    var W = 900, H = 440, m = { t: 66, r: 190, b: 76, l: 72 };
    var alt = "Line chart of bits per character against vocabulary size. BPE falls from 2.8949 at 4,096 pieces to 2.7152 at 16,384, then rises to 2.8219 at 32,000. Unigram falls at every size, from 2.8546 to 2.5899. A dashed line marks uncapped Morfessor at 2.5604.";
    var svg = svgFrame(W, H, alt);
    var n = VOCAB.sizes.length;
    var x = function (i) { return px(i, 0, n - 1, m.l + 40, W - m.r); };
    var y = function (v) { return px(v, 2.52, 2.92, H - m.b, m.t); };

    [2.55, 2.65, 2.75, 2.85].forEach(function (v) {
      svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: GRID }));
      svg.appendChild(txt(m.l - 12, y(v) + 3.5, fx(v, 2), { anchor: "end", fill: DIM }));
    });
    svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: RULE }));

    VOCAB.sizes.forEach(function (s, i) {
      svg.appendChild(txt(x(i), H - m.b + 22, s, { anchor: "middle", fill: MUTED, size: 11 }));
    });
    svg.appendChild(txt(m.l, H - 10, "VOCABULARY SIZE IN PIECES", { fill: MUTED, size: 9.5, spacing: "0.08em" }));
    svg.appendChild(txt(m.l, 20, "BITS PER CHARACTER (LOWER IS BETTER)", { fill: MUTED, size: 9.5, spacing: "0.08em" }));

    svg.appendChild(el("line", {
      x1: m.l, x2: W - m.r, y1: y(VOCAB.morfessor), y2: y(VOCAB.morfessor),
      stroke: CREAM, "stroke-width": 1.2, "stroke-dasharray": "5 4", opacity: 0.7
    }));
    svg.appendChild(txt(m.l + 10, y(VOCAB.morfessor) - 8,
      "Morfessor, " + VOCAB.morfessorPieces + " pieces · " + fx(VOCAB.morfessor, 4),
      { fill: CREAM, size: 10.5 }));

    function series(values, colour, shape, label, above) {
      var d = values.map(function (v, i) { return (i ? "L" : "M") + x(i) + " " + y(v); }).join(" ");
      svg.appendChild(el("path", { d: d, fill: "none", stroke: colour, "stroke-width": 1.8 }));
      values.forEach(function (v, i) {
        var cx = x(i), cy = y(v);
        if (shape === "square") {
          svg.appendChild(el("rect", { x: cx - 4, y: cy - 4, width: 8, height: 8, fill: "#0c0c0e", stroke: colour, "stroke-width": 1.6 }));
        } else {
          svg.appendChild(el("circle", { cx: cx, cy: cy, r: 5, fill: colour }));
        }
        svg.appendChild(txt(cx, cy + (above ? -12 : 20), fx(v, 4), {
          anchor: "middle", fill: above ? INK : CREAM, size: 10
        }));
      });
      svg.appendChild(txt(x(n - 1) + 14, y(values[n - 1]) + 4, label, { fill: colour, size: 10.5 }));
    }

    series(VOCAB.bpe, BASE, "square", "BPE", true);
    series(VOCAB.unigram, ACCENT, "circle", "Unigram", false);

    svg.appendChild(txt(x(3) - 6, y(VOCAB.bpe[3]) - 30, "sd 0.135 across seeds", {
      anchor: "end", fill: DIM, size: 9.5
    }));

    return { body: wrapScroll(svg), alt: alt };
  }

  function prefix() {
    var W = 900, rowH = 54, m = { t: 62, r: 130, b: 62, l: 268 };
    var H = PREFIX.length * rowH + m.t + m.b;
    var alt = "Forest plot of five prefix-only comparisons. The position class is 0.0397 bits per character worse than BPE, the character channel is 0.0246 better, and the three control comparisons sit within 0.005 of zero. A shaded band marks the 0.04 minimum effect.";
    var svg = svgFrame(W, H, alt);
    var x = function (v) { return px(v, -0.06, 0.06, m.l, W - m.r); };

    svg.appendChild(el("rect", { x: x(-0.04), y: m.t - 12, width: x(0.04) - x(-0.04), height: PREFIX.length * rowH + 12, fill: BAND }));
    svg.appendChild(txt(x(0), m.t - 20, "MINIMUM EFFECT 0.04", { anchor: "middle", fill: ACCENT, size: 9.5, spacing: "0.1em" }));
    [-0.06, -0.03, 0, 0.03, 0.06].forEach(function (v) {
      svg.appendChild(el("line", { x1: x(v), x2: x(v), y1: m.t - 12, y2: m.t + PREFIX.length * rowH, stroke: v === 0 ? RULE : GRID }));
      svg.appendChild(txt(x(v), m.t + PREFIX.length * rowH + 20, fx(v, 2), { anchor: "middle", fill: DIM }));
    });

    PREFIX.forEach(function (r, i) {
      var cy = m.t + rowH * i + rowH / 2;
      var outside = Math.abs(r.delta) >= 0.04;
      svg.appendChild(txt(m.l - 16, cy + 4, r.name, { anchor: "end", fill: INK, size: 11.5 }));
      if (r.delta < 0) {
        svg.appendChild(el("circle", {
          cx: x(r.delta), cy: cy, r: 5,
          fill: outside ? ACCENT : "#0c0c0e",
          stroke: outside ? ACCENT : INK, "stroke-width": 1.5
        }));
      } else {
        svg.appendChild(el("rect", {
          x: x(r.delta) - 4.5, y: cy - 4.5, width: 9, height: 9,
          fill: outside ? RED : "#0c0c0e",
          stroke: outside ? RED : INK, "stroke-width": 1.5
        }));
      }
      svg.appendChild(txt(W - m.r + 12, cy + 4, signed(r.delta, 4), { fill: INK, size: 10.5 }));
    });

    svg.appendChild(txt(m.l, H - 8, "DIFFERENCE FROM BPE IN BITS PER CHARACTER (NEGATIVE IS BETTER)", { fill: MUTED, size: 9.5, spacing: "0.08em" }));
    return { body: wrapScroll(svg), alt: alt };
  }

  function prior() {
    var W = 900, H = 400;
    var alt = "Two panels. The upper panel shows the registered endpoint and the confirmation seeds, both about 0.035 bits per character worse than BPE, with intervals. The lower panel shows the plain neural score, 0.5844 worse, on its own scale.";
    var svg = svgFrame(W, H, alt);

    function panel(top, title, rows, hi, ticks, digits) {
      panelTitle(svg, 20, top, title);
      var y0 = top + 44, rowH = 52;
      var x = function (v) { return px(v, 0, hi, 200, 820); };
      ticks.forEach(function (v) {
        svg.appendChild(el("line", { x1: x(v), x2: x(v), y1: y0 - 16, y2: y0 + rows.length * rowH - 24, stroke: GRID }));
        svg.appendChild(txt(x(v), y0 + rows.length * rowH - 4, fx(v, digits), { anchor: "middle", fill: DIM }));
      });
      svg.appendChild(el("line", { x1: x(0), x2: x(0), y1: y0 - 16, y2: y0 + rows.length * rowH - 24, stroke: RULE }));
      rows.forEach(function (r, i) {
        var cy = y0 + rowH * i;
        svg.appendChild(txt(190, cy + 4, r.name, { anchor: "end", fill: INK, size: 11.5 }));
        svg.appendChild(el("rect", { x: x(0), y: cy - 8, width: Math.max(1, x(r.delta) - x(0)), height: 16, fill: RED, opacity: 0.85 }));
        if (r.ci) {
          svg.appendChild(el("line", { x1: x(r.ci[0]), x2: x(r.ci[1]), y1: cy, y2: cy, stroke: INK, "stroke-width": 1.4 }));
          svg.appendChild(el("line", { x1: x(r.ci[0]), x2: x(r.ci[0]), y1: cy - 5, y2: cy + 5, stroke: INK, "stroke-width": 1.4 }));
          svg.appendChild(el("line", { x1: x(r.ci[1]), x2: x(r.ci[1]), y1: cy - 5, y2: cy + 5, stroke: INK, "stroke-width": 1.4 }));
        }
        var end = Math.max(r.delta, r.ci ? r.ci[1] : r.delta);
        svg.appendChild(txt(x(end) + 12, cy + 4, signed(r.delta, 4), { fill: INK, size: 10.5 }));
      });
    }

    panel(24, "REGISTERED ENDPOINT AND CONFIRMATION", PRIOR.endpoint, 0.06, [0, 0.02, 0.04, 0.06], 2);
    panel(210, "NEURAL SCORE ALONE", [PRIOR.plain], 0.9, [0, 0.3, 0.6, 0.9], 1);

    svg.appendChild(txt(20, H - 8, "DIFFERENCE FROM BPE IN BITS PER CHARACTER (POSITIVE IS WORSE)", { fill: MUTED, size: 9.5, spacing: "0.08em" }));
    return { body: wrapScroll(svg), alt: alt };
  }

  function latent() {
    var W = 900, H = 520;
    var alt = "Two panels. The upper panel shows bits per character for four character models: seven latent slots 2.7162, one state 2.7548, shuffled 2.8189, plain 2.7624. The lower panel shows boundary F1: latent slots 0.1259, shuffled 0.1906, uncapped Morfessor 0.5490.";
    var svg = svgFrame(W, H, alt);

    function bars(top, title, rows, lo, hi, ticks, digits) {
      panelTitle(svg, 20, top, title);
      var y0 = top + 44, rowH = 52;
      var x = function (v) { return px(v, lo, hi, 200, 820); };
      ticks.forEach(function (v) {
        svg.appendChild(el("line", { x1: x(v), x2: x(v), y1: y0 - 16, y2: y0 + rows.length * rowH - 24, stroke: GRID }));
        svg.appendChild(txt(x(v), y0 + rows.length * rowH - 4, fx(v, digits), { anchor: "middle", fill: DIM }));
      });
      svg.appendChild(el("line", { x1: x(lo), x2: x(lo), y1: y0 - 16, y2: y0 + rows.length * rowH - 24, stroke: RULE }));
      rows.forEach(function (r, i) {
        var cy = y0 + rowH * i;
        svg.appendChild(txt(190, cy + 4, r.name, { anchor: "end", fill: INK, size: 11.5 }));
        svg.appendChild(el("rect", { x: x(lo), y: cy - 8, width: Math.max(1, x(r.value) - x(lo)), height: 16, fill: r.tone, opacity: 0.9 }));
        svg.appendChild(txt(x(r.value) + 10, cy + 4, fx(r.value, 4), { fill: INK, size: 10.5 }));
      });
    }

    bars(24, "BITS PER CHARACTER (LOWER IS BETTER)", LATENT.bpc, 2.68, 2.84, [2.68, 2.72, 2.76, 2.80, 2.84], 2);
    bars(300, "BOUNDARY F1 AGAINST THE KEY", LATENT.seg, 0, 0.6, [0, 0.2, 0.4, 0.6], 1);

    return { body: wrapScroll(svg), alt: alt };
  }

  var BUILD = {
    uncapped: uncapped,
    vocab: vocab,
    prefix: prefix,
    prior: prior,
    latent: latent
  };

  function injectCSS() {
    if (document.getElementById("later-kit")) return;
    var s = document.createElement("style");
    s.id = "later-kit";
    s.textContent = [
      ".fig-body .data-card{margin:0;background:#0c0c0e;border:1px solid rgba(255,255,255,0.09);border-radius:14px;padding:clamp(18px,2vw,26px)}",
      ".fig-body .card-head{display:flex;align-items:baseline;justify-content:space-between;gap:16px;margin-bottom:18px}",
      ".fig-body .card-title{font-size:15px;font-weight:500;letter-spacing:-0.01em;color:#f3f1ec}",
      ".fig-body .card-unit{font-family:var(--mono);font-size:10px;letter-spacing:1px;text-transform:uppercase;color:#6a6761}",
      ".fig-body .card-note{margin-top:16px;font-size:13.5px;line-height:1.6;color:#94918a}",
      ".fig-body .chartscroll{overflow-x:auto;overflow-y:hidden}",
      ".fig-body .chartscroll::-webkit-scrollbar{height:5px}",
      ".fig-body .chartscroll::-webkit-scrollbar-thumb{background:rgba(255,255,255,0.16);border-radius:3px}"
    ].join("");
    document.head.appendChild(s);
  }

  function mount() {
    var nodes = document.querySelectorAll("[data-later]");
    if (!nodes.length) return;
    injectCSS();
    Array.prototype.forEach.call(nodes, function (node) {
      var build = BUILD[node.dataset.later];
      if (!build) return;
      var out = build();
      var holder = node.querySelector(".fig-body");
      var title = node.getAttribute("data-title") || "";
      var noteEl = node.querySelector(".fig-note");
      var note = noteEl ? noteEl.textContent.trim() : "";
      if (noteEl) noteEl.parentNode.removeChild(noteEl);
      if (!holder) return;
      holder.innerHTML = "";
      holder.setAttribute("role", "group");
      holder.setAttribute("aria-label", out.alt);
      var card = figureCard(title, null, out.body);
      if (note) card.appendChild(hnode("p", "card-note", note));
      holder.appendChild(card);
    });
  }

  document.addEventListener("DOMContentLoaded", mount);
})();
