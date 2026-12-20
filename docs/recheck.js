"use strict";

// Reuse the page's language labels, number formatters and DOM helpers.
(() => {
  const labels = {
    ce: "CE", pkl: "Learned P-KL", pkl_fixed: "Fixed P-KL", hkl: "H-KL",
    sft: "SFT", simple: "SimpleOPD", simct: "SimCT",
    "nemo-release": "NeMo P-KL", "alm-release": "Tokenkit ALM",
    "uld-release": "Ordinal ULD · full CE"
  };
  const pairs = [
    ["pkl", "ce"], ["pkl_fixed", "ce"], ["hkl", "ce"], ["pkl", "pkl_fixed"],
    ["simct", "simple"], ["simct", "sft"], ["simple", "sft"]
  ];
  const budgets = [500480, 1000960, 2501120];
  const pct = value => value.toFixed(3) + "%";

  function display(data) {
    if (data.schema !== 1 || data.split !== "development" || data.new_evaluations !== 56)
      throw Error("Unexpected development snapshot");
    const find = (method, n, seed = "all") =>
      (seed === "all" ? data.means : data.rows).find(r =>
        r.method === method && (r.targets ?? r.updates) === n &&
        (seed === "all" || r.seed === +seed));

    function scoredRow(table, row, label = labels[row.method]) {
      const tr = el("tr");
      cell(tr, label, true);
      cell(tr, pct(row.macro.top1));
      cell(tr, pct(row.macro.top5));
      cell(tr, row.macro.nll.toFixed(4));
      cell(tr, row.seconds.toFixed(1) + " s");
      $(table).append(tr);
    }
    for (const method of ["ce", "pkl", "pkl_fixed", "hkl"]) {
      const tr = el("tr");
      cell(tr, labels[method], true);
      for (const n of budgets) {
        const row = find(method, n);
        const done = data.seeds.filter(seed => find(method, n, seed)).length;
        const td = cell(tr, row ? pct(row.macro.top1) : done ? done + " of 3 seeds" : "Not run");
        if (!row) td.className = "pending";
      }
      $("cold-scores").append(tr);
    }
    for (const method of ["ce", "pkl_fixed", "nemo-release", "alm-release", "uld-release"])
      scoredRow("release-scores", find(method, 500480, 101));
    scoredRow("warm-scores", find("ce", 2501120), "CE checkpoint");
    scoredRow("warm-scores", find("sft", 20), "Supervised warm start");
    for (const method of ["simple", "simct"]) scoredRow("warm-scores", find(method, 20));
    $("warm-table").hidden = false;

    const pair = $("pair"), gate = $("gate"), seed = $("pair-seed"), measure = $("measure");
    options(pair, pairs.map(([a,b]) => [a + "/" + b, labels[a] + " vs. " + labels[b]]));
    const selected = () => pair.value.split("/");
    const warm = () => ["simct", "simple"].includes(selected()[0]);
    const controlGate = n => selected()[1] === "sft" ? 20 : n;
    const paired = (n, s) => find(selected()[0], n, s) && find(selected()[1], controlGate(n), s);

    function change(v, key) {
      if (!warm() || v === 0) return difference(v, key);
      const sign = v < 0 ? "−" : "+";
      return sign + Math.abs(v).toFixed(acc(key) ? 4 : 6) + (acc(key) ? " pp" : "");
    }
    function drawPairs() {
      const [a,b] = selected();
      const n = +gate.value, key = measure.value;
      const arm = find(a, n, seed.value), base = find(b, controlGate(n), seed.value);
      const rows = Object.entries(langs).map(([l, name]) => {
        const left = score(base, key, l), right = score(arm, key, l);
        return {name, left, right, delta: right - left};
      }).sort((x,y) => acc(key) ? y.delta - x.delta : x.delta - y.delta);
      const val = v => acc(key) ? pct(v) : warm() ? v.toFixed(6) : format(v, key);
      const max = Math.max(...rows.map(r => Math.abs(r.delta)), 1e-8);
      const units = acc(key) ? "percentage points" : key === "nll" ? "nats" : "bits / byte";
      $("pair-title").textContent = title(key) + " · " + labels[a] + " minus " + labels[b];
      $("pair-unit").textContent = units + (acc(key) ? " · Higher is better" : " · Lower is better");
      const grid = $("deltas");
      const line = (cells, head = false) => {
        const row = el("div", "", "delta-row" + (head ? " delta-head" : ""));
        row.setAttribute("role", "row");
        cells.forEach((item, i) => {
          item.setAttribute("role", head ? "columnheader" : i ? "cell" : "rowheader");
          row.append(item);
        });
        return row;
      };
      grid.replaceChildren(line(["Language", labels[b], labels[a], "Change from " + labels[b], "Difference"]
        .map(s => el("span", s)), true));
      for (const {name, left, right, delta} of rows) {
        const color = !delta ? "" : (acc(key) ? delta : -delta) > 0 ? "gain" : "loss";
        const track = el("span", "", "delta-track");
        const mark = el("i", "", color);
        mark.style.width = (50 * Math.abs(delta) / max) + "%";
        mark.style[delta < 0 ? "right" : "left"] = "50%";
        track.append(mark);
        track.setAttribute("aria-hidden", "true");
        const row = line([el("strong", name), el("span", val(left)), el("span", val(right)),
          track, el("strong", change(delta, key), color)]);
        row.setAttribute("aria-label", name + ", " + labels[b] + " " + val(left) + ", " +
          labels[a] + " " + val(right) + ", difference " + change(delta, key));
        grid.append(row);
      }
      const meanDelta = arm.macro[key] - base.macro[key];
      const who = seed.value === "all" ? "Three seeds" : "Seed " + seed.value;
      const budget = count(n) + (warm() ? " updates" : " targets");
      $("pair-summary").textContent = who + " · " + budget + " · " + labels[a] + " " + val(arm.macro[key]) +
        " vs. " + labels[b] + " " + val(base.macro[key]) + " (" + change(meanDelta, key) + ")";
      const coverage = paired(n, "all") ? "" : "Only individually matched seeds are available here. ";
      const scope = warm() ? "Each branch starts from the 20-update supervised checkpoint. " :
        "Each fresh decoder starts from matched weights. ";
      $("pair-note").textContent = coverage + scope +
        "Each seed uses the same 48 development passages per language. Green indicates improvement and rust indicates a decline. The center marks zero.";
    }

    function setSeeds() {
      const choices = [["all", "Three-seed mean"], ...data.seeds.map(s => [s, "Seed " + s])];
      options(seed, choices.filter(([s]) => paired(+gate.value, s)));
      drawPairs();
    }
    function setBudgets() {
      $("gate-title").textContent = warm() ? "On-policy updates" : "Student targets";
      const steps = warm() ? [20, 10] : [2501120, 1000960, 500480, 101120];
      const valid = steps.filter(n => data.seeds.some(s => paired(n, s)));
      const preferred = valid.includes(+gate.value) && paired(+gate.value, seed.value)
        ? +gate.value : valid.find(n => paired(n, "all"));
      options(gate, valid.map(n => [n, count(n) + (paired(n, "all") ? "" : " · partial")]), preferred);
      setSeeds();
    }
    pair.onchange = setBudgets;
    gate.onchange = setSeeds;
    seed.onchange = measure.onchange = drawPairs;
    $("compare-warm").onclick = () => {
      pair.value = "simct/simple";
      measure.value = "top1";
      gate.replaceChildren();
      seed.replaceChildren();
      setBudgets();
    };
    setBudgets();
    $("recheck-board").hidden = false;
    $("recheck-status").hidden = true;
  }

  fetch("./recheck.json?v=20261219").then(response => {
    if (!response.ok) throw Error(response.status);
    return response.json();
  }).then(display).catch(error => {
    $("recheck-status").textContent = "The paired scores could not load. Download the JSON above for the full snapshot.";
    console.error(error);
  });
})();
