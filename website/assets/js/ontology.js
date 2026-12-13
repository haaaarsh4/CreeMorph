/* Evidence-first ontology reader. */
(function () {
  "use strict";

  var SVGNS = "http://www.w3.org/2000/svg";
  var W = 1000;
  var H = 720;
  var PALETTE = ["#8b9dfb", "#b98cf7", "#ef7fc4", "#f0915e", "#e8c46a",
                 "#6fd0b0", "#5cb8e6", "#a8c95f", "#e2707a"];

  var svg = document.getElementById("onto-graph");
  if (!svg) return;

  var canvas = document.getElementById("onto-canvas");
  var detail = document.getElementById("onto-detail");
  var tooltip = document.getElementById("onto-tooltip");
  var search = document.getElementById("onto-search");
  var view = document.getElementById("onto-view");
  var reset = document.getElementById("onto-reset");

  var data = null;
  var byId = {};
  var adj = {};
  var selected = null;
  var current = null;
  var transform = { x: 0, y: 0, k: 1 };
  var dragging = null;

  function el(name, attrs) {
    var n = document.createElementNS(SVGNS, name);
    for (var k in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, k)) n.setAttribute(k, attrs[k]);
    }
    return n;
  }

  function textEl(x, y, s, cls, anchor) {
    var t = el("text", { x: x, y: y, "text-anchor": anchor || "middle" });
    t.setAttribute("class", cls || "onto-node-label");
    t.textContent = s;
    return t;
  }

  function fmt(n) {
    if (n === null || n === undefined) return "—";
    return Number(n).toLocaleString("en-US");
  }

  function labelOf(s) {
    return s.charAt(0).toUpperCase() + s.slice(1).replace("_", " ");
  }

  function clearChildren(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function narrowCanvas() {
    return (canvas ? canvas.clientWidth : W) < 640;
  }

  /* Fixed seed: the same vocabulary draws the same picture. */
  function mulberry32(a) {
    return function () {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function radius(n) {
    if (n.kind === "surface") return 5.6 + Math.min(0.9, Math.sqrt(Math.max(1, n.degree || 1)) * 0.07);
    if (n.kind === "candidate") return 4;
    return 4.5 + Math.min(0.8, Math.sqrt(Math.max(1, n.degree || 1)) * 0.18);
  }


  function wordMatchesView(n, which) {
    if (n.kind !== "word") return false;
    if (which === "reuse") return n.bucket === "suffix_only";
    if (which === "key") return (n.dataset_labels || []).some(function (x) { return x.indexOf("Human") >= 0; });
    if (which === "benchmark") return (n.dataset_labels || []).some(function (x) { return x.indexOf("FST-validated") >= 0; });
    return true;
  }

  function clusterGraph(which) {
    var words = [];
    Object.keys(byId).forEach(function (id) {
      var n = byId[id];
      if (wordMatchesView(n, which)) words.push(n);
    });

    var degree = {};
    words.forEach(function (w) {
      (adj[w.id] || []).forEach(function (sid) {
        if (byId[sid] && byId[sid].kind === "surface") degree[sid] = (degree[sid] || 0) + 1;
      });
    });

    var ranked = Object.keys(degree).sort(function (a, b) {
      return degree[b] - degree[a] || (byId[a].label || "").localeCompare(byId[b].label || "");
    });

  // The widest surfaces (ê-, kî-, w, ni) would join every group,
  // so the view starts after them.
    var narrow = narrowCanvas();
    var start = ranked.length > 14 ? 4 : 0;
    var surfaces = ranked.slice(start, start + (narrow ? 5 : 9));
    var shown = {};
    surfaces.forEach(function (s) { shown[s] = true; });

  // Each group takes the words that occur with that surface and no other drawn one,
  // plus a budget of words that bridge several groups.
    var exclusive = {};
    var bridges = [];
    surfaces.forEach(function (s) { exclusive[s] = []; });
    words.forEach(function (w) {
      var hits = (adj[w.id] || []).filter(function (sid) { return shown[sid]; });
      if (hits.length === 1) exclusive[hits[0]].push(w);
      else if (hits.length > 1) bridges.push({ id: w.id, hits: hits });
    });

    var members = {};
    surfaces.forEach(function (s) { members[s] = []; });
    var perHub = narrow ? 10 : 16;
    surfaces.forEach(function (s) {
      exclusive[s].sort(function (a, b) { return a.label.localeCompare(b.label); });
      exclusive[s].slice(0, perHub).forEach(function (w) { members[s].push(w.id); });
    });

    bridges.sort(function (a, b) {
      return b.hits.length - a.hits.length || byId[a.id].label.localeCompare(byId[b.id].label);
    });
    bridges.slice(0, narrow ? 14 : 32).forEach(function (b) {
      var options = b.hits.slice().sort(function (x, y) {
        return members[x].length - members[y].length || degree[y] - degree[x];
      });
      members[options[0]].push(b.id);
    });

    var nodes = [];
    var clusters = [];
    surfaces.forEach(function (s, i) {
      var list = members[s];
      clusters.push({
        color: PALETTE[i % PALETTE.length],
        hub: s,
        members: list
      });
      nodes.push(byId[s]);
      list.forEach(function (id) { nodes.push(byId[id]); });
    });

    return { nodes: nodes, clusters: clusters };
  }

  function egoWordGraph(word) {
    var narrow = narrowCanvas();
    var surfaces = (adj[word.id] || []).filter(function (s) {
      return byId[s] && byId[s].kind === "surface";
    }).sort(function (a, b) {
      return (byId[b].degree || 0) - (byId[a].degree || 0);
    }).slice(0, narrow ? 6 : 8);

    var shown = {};
    surfaces.forEach(function (s) { shown[s] = true; });

    var counts = {};
    surfaces.forEach(function (s) {
      (adj[s] || []).forEach(function (x) {
        if (byId[x] && byId[x].kind === "word" && x !== word.id) {
          counts[x] = (counts[x] || 0) + 1;
        }
      });
    });
    var ranked = Object.keys(counts).sort(function (a, b) {
      return counts[b] - counts[a] || byId[a].label.localeCompare(byId[b].label);
    }).slice(0, narrow ? 34 : 72);

    var kept = {};
    ranked.forEach(function (id) { kept[id] = true; });

    var nodes = [word];
    var clusters = [];
    surfaces.forEach(function (s, i) {
      var list = (adj[s] || []).filter(function (x) { return kept[x]; });
      clusters.push({
        color: PALETTE[i % PALETTE.length],
        hub: s,
        members: list.slice()
      });
      nodes.push(byId[s]);
      list.forEach(function (id) { nodes.push(byId[id]); });
    });

    return { nodes: nodes, clusters: clusters, anchor: word.id };
  }

  function egoSurfaceGraph(surface) {
    var narrow = narrowCanvas();
    var words = (adj[surface.id] || []).filter(function (id) {
      return byId[id] && byId[id].kind === "word";
    }).sort(function (a, b) {
      return byId[a].label.localeCompare(byId[b].label);
    }).slice(0, narrow ? 34 : 90);

    return {
      nodes: [surface].concat(words.map(function (id) { return byId[id]; })),
      clusters: [{ color: PALETTE[0], hub: surface.id, members: words.slice() }],
      anchor: surface.id
    };
  }

  function buildGraph(anchor) {
    if (anchor && anchor.kind === "word") return egoWordGraph(anchor);
    if (anchor && anchor.kind === "surface") return egoSurfaceGraph(anchor);
    return clusterGraph(view.value);
  }


  function simulate(graph) {
  // Lay out in canvas pixels so the drawing fills the frame.
    W = Math.max(320, Math.round((canvas && canvas.clientWidth) || 1000));
    H = Math.max(320, Math.round((canvas && canvas.clientHeight) || 720));

    var nodes = graph.nodes;
    var n = nodes.length;
    var rand = mulberry32(20261208);
    var index = {};
    var clusterOf = {};

    graph.clusters.forEach(function (c, ci) {
      if (c.hub) clusterOf[c.hub] = ci;
      (c.members || []).forEach(function (id) { clusterOf[id] = ci; });
    });

    var many = graph.clusters.length > 1;
    var ringX = many ? W * 0.26 : 0;
    var ringY = many ? H * 0.24 : 0;
    graph.clusters.forEach(function (c, ci) {
      var a = -Math.PI / 2 + (ci / graph.clusters.length) * Math.PI * 2;
      c.cx = Math.cos(a) * ringX;
      c.cy = Math.sin(a) * ringY;
    });

    nodes.forEach(function (d) {
      index[d.id] = d;
      d.r = radius(d);
      var ci = clusterOf[d.id];
      var c = ci === undefined ? null : graph.clusters[ci];
      var ang = rand() * Math.PI * 2;
      var dist = c ? 26 + rand() * 64 : rand() * 80;
      d.x = (c ? c.cx : 0) + Math.cos(ang) * dist;
      d.y = (c ? c.cy : 0) + Math.sin(ang) * dist;
      d.vx = 0;
      d.vy = 0;
      d.bias = 0.78 + rand() * 0.62;
      d.cx = c ? c.cx : 0;
      d.cy = c ? c.cy : 0;
    });

    var links = [];
    nodes.forEach(function (d) {
      (adj[d.id] || []).forEach(function (o) {
        if (!index[o] || o <= d.id) return;
        links.push([d, index[o]]);
      });
    });

    var damping = 0.84;
    var iterations = 360;

    for (var it = 0; it < iterations; it++) {
      var i, j;
      for (i = 0; i < n; i++) {
        var a = nodes[i];
        for (j = i + 1; j < n; j++) {
          var b = nodes[j];
          var dx = b.x - a.x;
          var dy = b.y - a.y;
          var d2 = dx * dx + dy * dy;
          if (d2 < 0.0001) {
            dx = rand() - 0.5;
            dy = rand() - 0.5;
            d2 = dx * dx + dy * dy;
          }
          var dist = Math.sqrt(d2);
          var ux = dx / dist;
          var uy = dy / dist;
          var push = (760 * a.r * b.r) / (36 * d2);
          var minD = a.r + b.r + 4;
          if (dist < minD) push += (minD - dist) * 1.5;
          a.vx -= ux * push;
          a.vy -= uy * push;
          b.vx += ux * push;
          b.vy += uy * push;
        }
      }

      for (i = 0; i < links.length; i++) {
        var l = links[i];
        var la = l[0];
        var lb = l[1];
        var ldx = lb.x - la.x;
        var ldy = lb.y - la.y;
        var ld = Math.sqrt(ldx * ldx + ldy * ldy) || 0.001;
        var f = (ld - 40 * (la.bias + lb.bias) / 2) * 0.022;
        la.vx += (ldx / ld) * f;
        la.vy += (ldy / ld) * f;
        lb.vx -= (ldx / ld) * f;
        lb.vy -= (ldy / ld) * f;
      }

      for (i = 0; i < n; i++) {
        var p = nodes[i];
        p.vx += (p.cx - p.x) * 0.03;
        p.vy += (p.cy - p.y) * 0.03;
        p.vx *= damping;
        p.vy *= damping;
        var speed = Math.sqrt(p.vx * p.vx + p.vy * p.vy);
        if (speed > 16) {
          p.vx *= 16 / speed;
          p.vy *= 16 / speed;
        }
        p.x += p.vx;
        p.y += p.vy;
      }
    }

    var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    nodes.forEach(function (d) {
      minX = Math.min(minX, d.x - d.r);
      minY = Math.min(minY, d.y - d.r);
      maxX = Math.max(maxX, d.x + d.r);
      maxY = Math.max(maxY, d.y + d.r);
    });
    var pad = 28;
    var bw = Math.max(1, maxX - minX);
    var bh = Math.max(1, maxY - minY);
    var k = Math.min((W - pad * 2) / bw, (H - pad * 2) / bh);
    k = Math.max(0.45, Math.min(1.75, k));

    graph.fit = { k: k, cx: (minX + maxX) / 2, cy: (minY + maxY) / 2 };
  }


  function applyTransform() {
    var root = document.getElementById("onto-viewport");
    if (root) {
      root.setAttribute("transform", "translate(" + transform.x + " " + transform.y + ") scale(" + transform.k + ")");
    }
  }

  function applyFocus() {
    var lit = null;
    if (selected) {
      lit = {};
      lit[selected.id] = true;
      (adj[selected.id] || []).forEach(function (id) { lit[id] = true; });
    }
    svg.classList.toggle("is-focus", !!lit);

    var nodes = svg.querySelectorAll(".onto-node");
    for (var i = 0; i < nodes.length; i++) {
      var id = nodes[i].getAttribute("data-id");
      nodes[i].classList.toggle("is-lit", !!(lit && lit[id]));
    }
    var edges = svg.querySelectorAll(".onto-edge");
    for (var j = 0; j < edges.length; j++) {
      var a = edges[j].getAttribute("data-a");
      var b = edges[j].getAttribute("data-b");
      edges[j].classList.toggle("is-lit", !!(lit && lit[a] && lit[b]));
    }
  }

  function draw(graph) {
    clearChildren(svg);
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);

    var nodes = graph.nodes;
    var index = {};
    nodes.forEach(function (d) { index[d.id] = d; });

    var colorOf = {};
    graph.clusters.forEach(function (c) {
      if (c.hub) colorOf[c.hub] = c.color;
      (c.members || []).forEach(function (id) { colorOf[id] = c.color; });
    });

    var root = el("g", { id: "onto-viewport" });
    svg.appendChild(root);

    var f = graph.fit;
    var inner = el("g", {
      transform: "translate(" + (W / 2) + " " + (H / 2) + ") scale(" + f.k +
        ") translate(" + (-f.cx) + " " + (-f.cy) + ")"
    });
    root.appendChild(inner);
    applyTransform();

    var edgeG = el("g", { "class": "onto-edges" });
    var nodeG = el("g", { "class": "onto-nodes" });
    var labelG = el("g", { "class": "onto-labels" });
    inner.appendChild(edgeG);
    inner.appendChild(nodeG);
    inner.appendChild(labelG);

    nodes.forEach(function (a) {
      (adj[a.id] || []).forEach(function (o) {
        var b = index[o];
        if (!b || o <= a.id) return;
        var l = el("line", {
          x1: a.x, y1: a.y, x2: b.x, y2: b.y,
          "stroke-width": (a.kind === "surface" || b.kind === "surface") ? 0.9 : 0.6,
          "class": "onto-edge"
        });
        l.setAttribute("data-a", a.id);
        l.setAttribute("data-b", b.id);
        edgeG.appendChild(l);
      });
    });

    var hoverLabel = null;

    function clearHoverLabel() {
      if (hoverLabel && hoverLabel.parentNode) hoverLabel.parentNode.removeChild(hoverLabel);
      hoverLabel = null;
    }

    nodes.forEach(function (d) {
      var c = el("circle", { cx: d.x, cy: d.y, r: d.r });
      c.setAttribute("class", "onto-node" + (d.kind === "surface" ? " onto-node-surface" : " onto-node-word"));
      c.setAttribute("fill", colorOf[d.id] || "#8b9dfb");
      c.setAttribute("data-id", d.id);
      c.setAttribute("tabindex", "0");
      c.setAttribute("role", "button");
      c.setAttribute("aria-label", labelOf(d.kind) + ": " + d.label);
      if (selected && selected.id === d.id) c.classList.add("is-selected");

      c.addEventListener("mouseenter", function (ev) {
        showTip(ev, d);
        clearHoverLabel();
        hoverLabel = textEl(d.x, d.y - d.r - 7, d.label, "onto-node-label is-strong");
        labelG.appendChild(hoverLabel);
      });
      c.addEventListener("mousemove", moveTip);
      c.addEventListener("mouseleave", function () {
        hideTip();
        clearHoverLabel();
      });
      c.addEventListener("focus", function () {
        clearHoverLabel();
        hoverLabel = textEl(d.x, d.y - d.r - 7, d.label, "onto-node-label is-strong");
        labelG.appendChild(hoverLabel);
      });
      c.addEventListener("blur", clearHoverLabel);
      c.addEventListener("click", function (ev) {
        ev.stopPropagation();
        choose(d);
      });
      c.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          choose(d);
        }
      });
      nodeG.appendChild(c);
    });

    applyFocus();
  }


  function showTip(ev, n) {
    tooltip.hidden = false;
    tooltip.textContent = labelOf(n.kind) + " · " + n.label +
      (n.kind === "surface" ? " · " + fmt(n.frequency) + " tokens / " + fmt(n.types) + " types" : "");
    moveTip(ev);
  }

  function moveTip(ev) {
    if (tooltip.hidden) return;
    var r = canvas.getBoundingClientRect();
    var x = ev.clientX - r.left + 12;
    var y = ev.clientY - r.top + 12;
    tooltip.style.left = Math.min(r.width - 220, x) + "px";
    tooltip.style.top = Math.min(r.height - 50, y) + "px";
  }

  function hideTip() {
    tooltip.hidden = true;
  }

  function add(parent, tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    parent.appendChild(e);
    return e;
  }

  function statusClass(s) {
    if (s === "analyser-derived") return "tag";
    if (s === "human-attested") return "tag pass";
    if (s === "contested") return "tag pending";
    if (s === "rejected") return "tag fail";
    return "tag";
  }

  function renderDetail(n) {
    clearChildren(detail);
    add(detail, "p", "onto-detail-kicker", labelOf(n.kind));
    add(detail, "h3", "onto-detail-title", n.label);
    add(detail, "p", "onto-small", n.kind === "word" ?
      ((n.dialect || "unknown") + " · " + ((n.dataset_labels || []).join(" / ") || "released")) :
      "FST inventory surface · not a validated morpheme");

    if (n.kind === "word") {
      if (n.bucket) {
        var bucket = add(detail, "p", "onto-detail-line");
        bucket.textContent = "Composition bucket: ";
        add(bucket, "span", "tag", n.bucket);
      }
      if ((n.pos || []).length) add(detail, "p", "onto-small", "Part of speech: " + n.pos.join(", "));
      if ((n.glosses || []).length) add(detail, "p", "onto-gloss", "“" + n.glosses[0] + "”");
      (n.segments || []).forEach(function (seg) {
        var box = add(detail, "div", "onto-seg");
        var head = add(box, "div", "onto-seg-head");
        add(head, "b", null, seg.method);
        add(head, "span", statusClass(seg.status), seg.status);
        var split = add(box, "div", "onto-split");
        (seg.parts || []).forEach(function (p) {
          var piece = add(split, "span", "onto-piece");
          piece.textContent = p.part;
          piece.title = p.part + " · offsets " + p.start + "–" + p.end + " · " + (p.position || "unknown");
        });
        var meta = [];
        if (seg.audit_status) meta.push("audit: " + seg.audit_status);
        if (seg.confidence) meta.push("confidence: " + seg.confidence);
        if (seg.lineage) meta.push("lineage: " + seg.lineage);
        if (seg.source_id) meta.push("source: " + seg.source_id);
        if (seg.row_id) meta.push("row: " + seg.row_id);
        if (meta.length) add(box, "p", "onto-seg-meta", meta.join(" · "));
      });
      if (!n.segments || !n.segments.length) add(detail, "p", "onto-small", "No released segmentation.");
    } else if (n.kind === "surface") {
      var grid = add(detail, "dl", "kv");
      [["Training tokens", n.frequency], ["Training types", n.types],
        ["Initial", n.positions.initial], ["Medial", n.positions.medial],
        ["Final", n.positions.final], ["Whole word", n.positions.only]].forEach(function (row) {
        add(grid, "dt", null, row[0]);
        add(grid, "dd", null, fmt(row[1]));
      });
      add(detail, "p", "onto-small", "This is a recurring analyser surface. Frequency and position do not establish morpheme status, a role, or a meaning.");
      if (n.candidate) {
        var cand = add(detail, "p", "onto-detail-line");
        cand.textContent = "Candidate: ";
        var c = byId[n.candidate];
        add(cand, "span", "tag pending", c ? c.status : "unvalidated");
        if (c && c.basis) add(detail, "p", "onto-small", c.basis);
      }
      var neighbours = (adj[n.id] || []).map(function (id) { return byId[id]; }).filter(function (x) {
        return x && x.kind === "word";
      });
      if (neighbours.length) {
        add(detail, "p", "onto-detail-kicker", "Released words");
        var list = add(detail, "div", "onto-word-list");
        neighbours.slice(0, 18).forEach(function (w) {
          var b = add(list, "button", "onto-word-link", w.label);
          b.type = "button";
          b.addEventListener("click", function () { pick(w); });
        });
        if (neighbours.length > 18) add(detail, "p", "onto-small", "+ " + (neighbours.length - 18) + " more");
      }
    } else if (n.kind === "candidate") {
      var base = byId[n.surface];
      add(detail, "p", "onto-small", "Candidate status: " + n.status);
      add(detail, "p", "onto-small", n.basis || "No basis recorded.");
      add(detail, "div", "onto-mini-callout", "This is a hypothesis. No validation record supports it, so the graph does not type it as a root, stem, prefix, preverb or suffix.");
      if (base) {
        var btn = add(detail, "button", "onto-word-link", "Inspect recurring surface “" + base.label + "”");
        btn.type = "button";
        btn.addEventListener("click", function () { pick(base); });
      }
    }
  }

  function resetDetail() {
    clearChildren(detail);
    add(detail, "p", "onto-detail-kicker", "Selection");
    add(detail, "h3", "onto-detail-title", "Pick a node");
    add(detail, "p", null, "Choose a surface to inspect its frequency and positions, or a word to compare the FST and human-key analyses without merging them.");
    add(detail, "p", "onto-small", "Scroll to zoom, drag to pan. Hover for a label; click for the evidence.");
  }

  function highlight(n) {
    selected = n;
    var circle = svg.querySelector('.onto-node[data-id="' + String(n.id).replace(/"/g, '\\"') + '"]');
    if (!circle) {
      show(n);
      return;
    }
    var previous = svg.querySelectorAll(".onto-node.is-selected");
    for (var i = 0; i < previous.length; i++) previous[i].classList.remove("is-selected");
    circle.classList.add("is-selected");
    applyFocus();
    renderDetail(n);
  }

  function choose(n) {
    highlight(n);
  }

  /* Rebuild a focused neighbourhood so a node outside the drawing can be shown. */
  function pick(n) {
    if (!svg.querySelector('.onto-node[data-id="' + String(n.id).replace(/"/g, '\\"') + '"]')) {
      selected = n;
      show(n);
      renderDetail(n);
    } else {
      highlight(n);
    }
  }

  function show(anchor) {
    var graph = buildGraph(anchor);
    if (selected && !graph.nodes.some(function (d) { return d.id === selected.id; })) {
      selected = anchor || null;
    }
    simulate(graph);
    current = graph;
    draw(graph);
  }


  function renderTables() {
    var ledger = (data.evidence && data.evidence.ledger) || [];
    var body = document.querySelector("#onto-evidence-table tbody");
    clearChildren(body);
    var ledgerHeads = ["Method", "Status", "Dataset", "Records"];
    ledger.forEach(function (row) {
      var tr = document.createElement("tr");
      [row.method, row.status, row.dataset, fmt(row.records)].forEach(function (v, i) {
        var td = document.createElement("td");
        if (i === 3) td.className = "num";
        td.dataset.label = ledgerHeads[i];
        td.textContent = v;
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
    if (!ledger.length) {
      var tr = document.createElement("tr");
      var td = document.createElement("td");
      td.colSpan = 4;
      td.textContent = "No evidence records found.";
      tr.appendChild(td);
      body.appendChild(tr);
    }

    var sources = data.sources || [];
    var sb = document.querySelector("#onto-sources-table tbody");
    clearChildren(sb);
    sources.forEach(function (s) {
      var tr = document.createElement("tr");
      var td1 = document.createElement("td");
      td1.dataset.label = "Source";
      var a = document.createElement("a");
      a.href = s.url;
      a.textContent = s.label;
      a.rel = "noopener";
      td1.appendChild(a);
      tr.appendChild(td1);
      var td2 = document.createElement("td");
      td2.dataset.label = "Licence";
      td2.textContent = s.licence;
      tr.appendChild(td2);
      var td3 = document.createElement("td");
      td3.dataset.label = "Use";
      td3.textContent = s.note;
      tr.appendChild(td3);
      sb.appendChild(tr);
    });

    var q = document.getElementById("onto-queue-count");
    if (q) q.textContent = fmt((data.meta.review_queue || {}).pending || 0);

    var metrics = data.metrics || {};
    var find = function (id, value) {
      var e = document.getElementById(id);
      if (e) e.textContent = fmt(value);
    };
    find("onto-find-components", metrics.bipartite_components);
    find("onto-find-largest", metrics.largest_component_nodes);
    find("onto-find-positions", metrics.surfaces_with_multiple_positions);
    find("onto-find-overlap", (data.meta.benchmark_surface_overlap || {}).seen_in_training_inventory);

    var topBody = document.querySelector("#onto-top-table tbody");
    if (topBody) {
      clearChildren(topBody);
      (metrics.top_shared_surfaces || []).slice(0, 14).forEach(function (s) {
        var tr = document.createElement("tr");
        [s.surface, fmt(s.degree), fmt(s.type_frequency), fmt(s.surface_frequency)].forEach(function (v, i) {
          var td = document.createElement("td");
          if (i) td.className = "num";
          td.dataset.label = ["Surface", "Released words", "Training types", "Training tokens"][i];
          td.textContent = v;
          tr.appendChild(td);
        });
        topBody.appendChild(tr);
      });
    }

    var hk = data.human_key || {};
    var audits = hk.by_audit_status || {};
    var verified = (audits.verified_exact || 0) + (audits.citation_corrected || 0) +
      (audits.corrected || 0) + (audits.reconstructed_from_table || 0);
    var contested = 0;
    Object.keys(audits).forEach(function (k) { contested += (audits[k] || 0); });
    contested -= verified;
    find("onto-key-plains", (hk.by_dialect || {})["Plains Cree"]);
    find("onto-key-woods", (hk.by_dialect || {})["Woods Cree"]);
    find("onto-key-swampy", (hk.by_dialect || {})["Swampy Cree"]);
    find("onto-key-verified", verified);
    find("onto-key-contested", contested);
  }


  function bindPanZoom() {
    svg.addEventListener("wheel", function (ev) {
      ev.preventDefault();
      var factor = ev.deltaY < 0 ? 1.1 : 0.9;
      transform.k = Math.max(0.45, Math.min(3, transform.k * factor));
      applyTransform();
    }, { passive: false });

    svg.addEventListener("pointerdown", function (ev) {
  // Capturing at pointerdown retargets clicks to the SVG and kills the node handlers.
      if (ev.target.closest && ev.target.closest(".onto-node")) return;
      dragging = { x: ev.clientX, y: ev.clientY, tx: transform.x, ty: transform.y };
      svg.setPointerCapture(ev.pointerId);
    });
    svg.addEventListener("pointermove", function (ev) {
      if (!dragging) return;
      transform.x = dragging.tx + (ev.clientX - dragging.x);
      transform.y = dragging.ty + (ev.clientY - dragging.y);
      applyTransform();
    });
    svg.addEventListener("pointerup", function () { dragging = null; });
    svg.addEventListener("pointercancel", function () { dragging = null; });
    svg.addEventListener("click", function (ev) {
      if (ev.target === svg) {
        selected = null;
        transform = { x: 0, y: 0, k: 1 };
        applyTransform();
        applyFocus();
        resetDetail();
        show(null);
      }
    });
  }


  function findNode(q) {
    q = q.trim().toLowerCase();
    if (!q) return null;
    var exact = Object.keys(byId).filter(function (id) {
      return byId[id].label.toLowerCase() === q;
    });
    if (exact.length) {
      var surfaces = exact.map(function (id) { return byId[id]; }).filter(function (n) {
        return n.kind === "surface";
      });
      return surfaces[0] || byId[exact[0]];
    }
    var starts = Object.keys(byId).filter(function (id) {
      return byId[id].kind !== "candidate" && byId[id].label.toLowerCase().indexOf(q) === 0;
    });
    if (starts.length) return byId[starts[0]];
    var contains = Object.keys(byId).filter(function (id) {
      return byId[id].kind !== "candidate" && byId[id].label.toLowerCase().indexOf(q) >= 0;
    });
    return contains.length ? byId[contains[0]] : null;
  }

  function boot() {
    fetch("assets/data/ontology.json", { cache: "no-cache" })
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (payload) {
        data = payload;
        data.nodes.forEach(function (n) { byId[n.id] = n; });
        data.nodes.forEach(function (n) { adj[n.id] = []; });
        data.edges.forEach(function (e) {
          if (adj[e.source] && adj[e.target]) {
            adj[e.source].push(e.target);
            adj[e.target].push(e.source);
          }
        });
        renderTables();
        resetDetail();
        show(null);
        bindPanZoom();
      })
      .catch(function (err) {
        var body = document.querySelector("#onto-evidence-table tbody");
        if (body) {
          clearChildren(body);
          var tr = document.createElement("tr");
          var td = document.createElement("td");
          td.colSpan = 4;
          td.textContent = "Graph payload unavailable.";
          tr.appendChild(td);
          body.appendChild(tr);
        }
      });
  }

  search.addEventListener("keydown", function (ev) {
    if (ev.key !== "Enter") return;
    var n = findNode(search.value);
    if (n) {
      selected = n;
      show(n);
      renderDetail(n);
      search.blur();
    }
  });
  search.addEventListener("input", function () {
    if (!search.value.trim() && current && current.anchor) {
      selected = null;
      transform = { x: 0, y: 0, k: 1 };
      show(null);
      resetDetail();
    }
  });
  view.addEventListener("change", function () {
    selected = null;
    transform = { x: 0, y: 0, k: 1 };
    show(null);
    resetDetail();
  });
  reset.addEventListener("click", function () {
    selected = null;
    search.value = "";
    transform = { x: 0, y: 0, k: 1 };
    view.value = "shared";
    show(null);
    resetDetail();
  });

  var resizeTimer = null;
  window.addEventListener("resize", function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () {
      if (!data) return;
      show(current && current.anchor ? byId[current.anchor] : null);
    }, 240);
  });

  boot();
})();
