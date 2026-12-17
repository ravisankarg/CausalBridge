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
function draw(data) {
  const {rows} = data;
  if (data.schema !== 1 || !rows.length) throw Error("Unknown format");
  const budgets = [...new Set(rows.map(r => r.targets))].sort((a,b) => b-a);
  const group = (n, mode) => rows.filter(r => r.targets === n && r.adapter === mode);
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
    const diffs = methods.filter(m => m !== "ce").map(m => {
      if (!hasCE) return "";
      const d = difference(delta(m,metric),metric);
      if (!avg) return names[m] + " " + d;
      const ds = by(m).map(r => score(r,metric) - score(by("ce").find(c => c.seed === r.seed),metric));
      return names[m] + " " + d + " (seed range " + difference(Math.min(...ds),metric) +
        " to " + difference(Math.max(...ds),metric) + ")";
    });
    $("reading").textContent = !hasCE || !diffs.length ? "Waiting for a matching CE and distillation pair." :
      (avg ? "Mean change from CE  ·  " : "Change from CE  ·  ") + diffs.join("   /   ") +
      (acc(metric) ? ". Values in percentage points." : ".");
    const pending = main.filter(m => !methods.includes(m));
    $("sample").textContent = count(n / 128) + " training passages per run · " + count(n / 640) +
      " updates · " + (avg ? "Paired seeds 101, 211 and 307" : "Seed " + seed + " only") +
      (pending.length ? ". No score yet for " + pending.map(m => names[m]).join(" or ") + "." : ".");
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
