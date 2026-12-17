"use strict";
const $ = id => document.getElementById(id);
const names = {ce: "CE", alm: "ALM", uld_prefix: "ULD · prefix", uld_ordinal: "ULD · ordinal"};
const langs = {en: "English", es: "Spanish", hi: "Hindi", ta: "Tamil", ar: "Arabic",
  ja: "Japanese", ko: "Korean", kn: "Kannada", te: "Telugu", zh: "Chinese"};
const main = ["ce", "alm", "uld_prefix"];
const seeds = [101, 211, 307];
const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length;
const options = (box, entries, initial) => {
  const current = String(initial ?? box.value);
  box.replaceChildren(...entries.map(([id, title]) => new Option(title, id)));
  if (entries.some(([id]) => String(id) === current)) box.value = current;
};
const el = (tag, text = "", cls = "") => {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = cls;
  return node;
};
const count = n => n.toLocaleString("en-US");
const title = key => ({top1:"Top-1 accuracy", top5:"Top-5 accuracy", nll:"Token loss in nats",
  bpb:"Bits per byte", seconds:"Training time"})[key];
const acc = key => key === "top1" || key === "top5";
function format(n, key) {
  if (key === "seconds") return (n / 60).toFixed(1) + " min";
  return acc(key) ? n.toFixed(2) + "%" : n.toFixed(4);
}
function difference(n, key) {
  const unit = acc(key) ? " pp" : key === "seconds" ? " min" : "";
  return (n > 0 ? "+" : n < 0 ? "−" : "") +
    Math.abs(key === "seconds" ? n / 60 : n).toFixed(unit ? 2 : 4) + unit;
}
function cell(tr, val, head = false, method) {
  const c = el(head ? "th" : "td", val, method);
  if (method) c.prepend(el("i"));
  tr.append(c);
  return c;
}
const score = (row, key, lang) => key === "seconds" ? row.seconds :
  (lang ? row.langs[lang] : row.macro)[key];
const complete = rows => main.every(m => seeds.every(s => rows.some(r => r.seed === s && r.method === m)));
function drawCost(rows, set, seed, n, selected, cols) {
  const avg = seed === "all";
  const subset = rows.filter(r => r.adapter === set && (avg || r.seed === +seed));
  const budgets = [...new Set(subset.map(r => r.targets))].sort((a,b) => a-b);
  const points = [];
  for (const t of budgets) {
    const run = subset.filter(r => r.targets === t);
    if (avg && !complete(run)) continue;
    for (const m of main) {
      const part = run.filter(r => r.method === m);
      if (!part.length) continue;
      points.push({t, m, x:mean(part.map(r => r.seconds)) / 60, y:mean(part.map(r => r.macro.top1))});
    }
  }
  const header = el("tr");
  cell(header,"Student tokens",true);
  for (const m of main) cell(header,names[m],true,m);
  $("curve-head").replaceChildren(header);
  $("curve-body").replaceChildren();
  for (const t of budgets) {
    const matching = points.filter(p => p.t === t);
    if (!matching.length) continue;
    const tr = el("tr", "", t === n ? "current" : "");
    cell(tr,count(t),true);
    for (const m of main) {
      const point = matching.find(p => p.m === m);
      cell(tr,point ? format(point.y,"top1") : "—");
    }
    $("curve-body").append(tr);
  }
  $("curve-note").textContent = (set === "lora" ? "Rank-8 LoRA" : "Frozen only") +
    " · " + (avg ? "paired three-seed means" : "seed " + seed) +
    ". Each dot shows top-1 accuracy at an evaluated checkpoint. Rings mark the selected token budget. Lines connect checkpoints for each method. Comparisons at equal time would require additional checkpoints.";
  const svgNode = (tag, attrs, text = "") => {
    const node = document.createElementNS("http://www.w3.org/2000/svg",tag);
    for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
    node.textContent = text;
    return node;
  };
  const small = window.matchMedia("(max-width: 680px)").matches;
  const width = small ? 400 : 820;
  const svg = svgNode("svg", {viewBox:"0 0 " + width + " 310",role:"img","aria-label":"Top-1 accuracy against cumulative training minutes"});
  svg.append(svgNode("desc",{},points.map(p => names[p.m] + ", " + count(p.t) + " tokens, " +
    p.y.toFixed(2) + "% at " + p.x.toFixed(1) + " minutes").join(". ")));
  const xmax = Math.max(1,Math.ceil(Math.max(...points.map(p => p.x)) / 4) * 4);
  const ymax = Math.max(5,Math.ceil(Math.max(...points.map(p => p.y)) / 5) * 5);
  const left = small ? 48 : 65;
  const X = x => left + (width-left-26) * x/xmax;
  const Y = y => 247 - 185 * y/ymax;
  for (let i = 0; i <= 5; i++) {
    const v = ymax*i/5;
    svg.append(svgNode("line",{x1:left,y1:Y(v),x2:X(xmax),y2:Y(v),stroke:"#d7e1dd"}));
    svg.append(svgNode("text",{x:left-10,y:Y(v)+5,"text-anchor":"end"},v + "%"));
  }
  for (let i = 0; i <= 4; i++) {
    const v = xmax*i/4;
    svg.append(svgNode("text",{x:X(v),y:269,"text-anchor":"middle"},v));
  }
  svg.append(svgNode("text",{x:width/2,y:297,"text-anchor":"middle"},"Training time (minutes)"));
  if (!small) svg.append(svgNode("text",{x:20,y:28,"font-weight":600},"Top-1 accuracy"));
  main.forEach((m,i) => {
    const dots = points.filter(p => p.m === m);
    if (!dots.length) return;
    const key = (small ? [53,130,230] : [467,552,649])[i];
    const g = svgNode("g",{class:m});
    g.append(svgNode("rect",{x:key,y:17,width:11,height:11,rx:2,fill:"var(--c)"}));
    g.append(svgNode("text",{x:key+17,y:28},names[m]));
    const coords = dots.map(p => X(p.x) + "," + Y(p.y)).join(" ");
    g.append(svgNode("polyline",{points:coords, fill:"none",stroke:"var(--c)","stroke-width":2.6}));
    for (const p of dots) {
      const pos = {cx:X(p.x),cy:Y(p.y)};
      if (p.t === n) g.append(svgNode("circle",{...pos,r:8.5,fill:"white",stroke:"var(--c)","stroke-width":1.5}));
      const dot = svgNode("circle",{...pos,r:5,fill:"var(--c)"});
      dot.append(svgNode("title",{},names[m] + " · " + count(p.t) + " tokens · " +
        p.y.toFixed(3) + "% · " + p.x.toFixed(2) + " min"));
      g.append(dot);
    }
    svg.append(g);
  });
  $("trajectory").replaceChildren(svg);
  $("efftable").replaceChildren();
  const by = m => selected.filter(r => r.method === m);
  const seconds = m => mean(by(m).map(r => r.seconds));
  for (const m of cols) {
    const tr = el("tr");
    cell(tr,names[m] + (m === "uld_ordinal" ? " *" : ""),true,m);
    cell(tr,by("ce").length ? (seconds(m)/seconds("ce")).toFixed(2)+"×" : "Pending");
    cell(tr,count(Math.round(n/seconds(m))));
    cell(tr,count(+mean(by(m).map(r => r.distinct)).toFixed(1)));
    cell(tr,mean(by(m).map(r => r.modal)).toFixed(2)+"%");
    $("efftable").append(tr);
  }
}
function drawAblation(budgets, group) {
  const paired = budgets.filter(n => complete(group(n,"lora")) && complete(group(n,"fixed")));
  $("ablation").hidden = !paired.length;
  if (!paired.length) return;
  const menu = $("ablation-budget");
  options(menu, paired.map(n => [n,count(n)]), paired[0]);
  function render() {
    const body = $("ablation-scores");
    body.replaceChildren();
    for (const m of main) {
      const tr = el("tr");
      cell(tr,names[m],true,m);
      for (const metric of ["top1","nll"]) {
        const value = mode => mean(group(+menu.value,mode)
          .filter(r => r.method === m).map(r => score(r,metric)));
        const fixed = value("fixed");
        const lora = value("lora");
        cell(tr,format(fixed,metric));
        cell(tr,format(lora,metric));
        cell(tr,difference(lora-fixed,metric));
      }
      body.append(tr);
    }
  }
  menu.onchange = render;
  render();
}
function draw(data) {
  const {rows} = data;
  if (data.schema !== 1 || !rows.length) throw Error("Unknown format");
  const budgets = [...new Set(rows.map(r => r.targets))].sort((a,b) => b-a);
  const group = (n, mode) => rows.filter(r => r.targets === n && r.adapter === mode);
  drawAblation(budgets, group);
  const paired = budgets.find(n => complete(group(n, "lora")));
  options($("budget"), budgets.map(n => [n, count(n)]), paired ?? 500480);
  $("updated").textContent = "Data through " + new Date(data.updated).toLocaleString("en-GB",
    {day:"numeric",month:"short",year:"numeric",hour:"2-digit",minute:"2-digit",timeZone:"UTC"}) + " UTC";
  function adapters() {
    const list = [["lora","Rank-8 LoRA"],["fixed","Frozen only"]];
    options($("adapter"), list.filter(([mode]) => group(+$("budget").value, mode).length));
    seedOptions();
  }
  function seedOptions() {
    const run = group(+$("budget").value, $("adapter").value);
    const list = seeds.filter(s => run.some(r => r.seed === s)).map(s => [s, "Seed " + s]);
    if (complete(run)) list.unshift(["all","3-seed mean"]);
    options($("seed"), list, list[0][0]);
    render();
  }
  function render() {
    const n = +$("budget").value;
    const set = $("adapter").value;
    const seed = $("seed").value;
    const metric = $("metric").value;
    const avg = seed === "all";
    const selected = group(n, set).filter(r => avg ? main.includes(r.method) : r.seed === +seed);
    const by = method => selected.filter(r => r.method === method);
    const methods = main.filter(m => by(m).length);
    const val = (m, k, lang) => mean(by(m).map(r => score(r,k,lang)));
    const delta = (m, k, lang) => val(m,k,lang) - val("ce",k,lang);
    const max = Math.max(...methods.map(m => val(m, metric)), 1e-8);
    const hasCE = methods.includes("ce");
    $("metric-title").textContent = title(metric);
    $("direction").textContent = (acc(metric) ? "Higher" : "Lower") + " is better";
    $("bars").replaceChildren();
    for (const m of methods) {
      const bar = el("div", "", "bar " + m);
      const track = el("div");
      const fill = el("b");
      fill.style.width = 100 * val(m, metric) / max + "%";
      track.append(fill);
      bar.append(el("span", names[m]), track, el("strong",format(val(m,metric),metric)));
      $("bars").append(bar);
    }
    const intervals = avg && data.doc95?.find(d => d.targets === n && d.adapter === set)?.minus_ce;
    const showIntervals = Boolean(intervals && intervals.alm[metric]);
    $("intervals").hidden = !showIntervals;
    $("reading").hidden = showIntervals;
    $("contrasts").replaceChildren();
    const diffs = methods.filter(m => m !== "ce").map(m => {
      if (!hasCE) return "";
      const d = difference(delta(m,metric),metric);
      if (!avg) return names[m] + " " + d;
      const ds = by(m).map(r => score(r,metric) - score(by("ce").find(c => c.seed === r.seed),metric));
      if (showIntervals) {
        const span = pair => pair.map(v => difference(v,metric)).join(" to ");
        const tr = el("tr");
        cell(tr,names[m],true,m);
        cell(tr,d);
        cell(tr,span(intervals[m][metric]));
        cell(tr,span([Math.min(...ds),Math.max(...ds)]));
        $("contrasts").append(tr);
      }
      return names[m] + " " + d + " (seed range " + difference(Math.min(...ds),metric) +
        " to " + difference(Math.max(...ds),metric) + ")";
    });
    $("reading").textContent = !hasCE || !diffs.length ? "Waiting for a matching CE and distillation pair." :
      (avg ? "Mean change from CE  ·  " : "Change from CE  ·  ") + diffs.join("   /   ") +
      (acc(metric) ? ". Values in percentage points." : ".");
    const total = group(n,set).filter(r => main.includes(r.method)).length;
    $("coverage").hidden = complete(group(n,set));
    $("coverage").textContent = n === 101120 ?
      "Initial check with seed 101 only. Three-seed comparisons start at 500,480 tokens." :
      "Incomplete comparison · " + total + " of 9 evaluations finished by the cutoff. Only individual seed results are shown.";
    $("sample").textContent = count(n / 128) + " training passages per run · " + count(n / 640) +
      " updates · " + (avg ? "Paired seeds 101, 211 and 307" : "Seed " + seed + " only") +
      ".";
    $("summary").replaceChildren();
    const ordinal = "uld_ordinal";
    const diag = by(ordinal).length > 0;
    for (const m of (diag ? methods.concat(ordinal) : methods)) {
      const tr = el("tr");
      cell(tr, names[m] + (m === ordinal ? " *" : ""), true, m);
      for (const k of ["top1","top5","nll","bpb","seconds"]) cell(tr, format(val(m,k),k));
      cell(tr, count(by(m)[0].ce));
      $("summary").append(tr);
    }
    const note = $("diagnostic");
    note.replaceChildren();
    const ordinalAt = rows.filter(r => r.method === ordinal).map(r => r.targets);
    if (diag) {
      note.textContent = "* Ordinal ULD is diagnostic only. Token indices can expose later text to Gemma, and truncation reduces the number of CE labels. It is excluded from the chart and paired means.";
    } else if (ordinalAt.length) {
      const budget = ordinalAt.includes(n) ? n : Math.max(...ordinalAt);
      const button = el("button", "See the separate ordinal ULD diagnostic at " + count(budget) + " tokens (seed 101).");
      button.onclick = () => {
        $("budget").value = budget;
        adapters();
        $("adapter").value = "lora";
        seedOptions();
        $("seed").value = "101";
        render();
        $("budget").focus();
      };
      note.append(button);
    }
    const key = metric === "seconds" ? "top1" : metric;
    const cols = diag ? methods.concat(ordinal) : methods;
    $("locale-label").textContent = title(key);
    const head = el("tr");
    cell(head,"Language",true);
    for (const m of cols) cell(head,names[m] + (m === ordinal ? " *" : ""),true);
    $("langhead").replaceChildren(head);
    drawCost(rows, set, seed, n, selected, cols);
    $("langs").replaceChildren();
    const cap = Math.max(1e-8, ...cols.flatMap(m => Object.keys(langs).map(l => Math.abs(delta(m,key,l)))));
    for (const [code,label] of Object.entries(langs)) {
      const tr = el("tr");
      cell(tr,label,true);
      for (const m of cols) {
        const c = cell(tr,format(val(m,key,code),key));
        if (m === "ce" || !hasCE) continue;
        const d = delta(m,key,code);
        const better = (acc(key) ? d : -d) > 0;
        const shade = better ? "0,131,94" : "200,79,31";
        c.style.background = "rgba(" + shade + "," + (0.23*Math.abs(d)/cap) + ")";
        c.title = difference(d,key) + " vs CE";
        c.setAttribute("aria-label",c.textContent + ", " + c.title);
      }
      $("langs").append(tr);
    }
  }
  window.matchMedia("(max-width: 680px)").addEventListener("change", render);
  $("budget").onchange = adapters;
  $("adapter").onchange = seedOptions;
  $("seed").onchange = $("metric").onchange = render;
  adapters();
  $("board").hidden = false;
  $("message").hidden = true;
}
fetch("./results.json").then(res => {
  if (!res.ok) throw Error(res.status);
  return res.json();
}).then(draw).catch(err => {
  $("message").textContent = "Scores could not be displayed. Download the JSON above to inspect the data.";
  console.error(err);
});
