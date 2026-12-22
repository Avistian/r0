"use strict";
const byId = id => document.getElementById(id);
const source = JSON.parse(byId("evidence").textContent);
const put = (id, value) => { byId(id).textContent = value; };
const integer = n => n.toLocaleString("en-US", {maximumFractionDigits: 0});
const money = n => n.toLocaleString("en-US", {
  style: "currency", currency: "USD", minimumFractionDigits: 2
});
const pct = n => (100 * n).toFixed(2) + "%";
const item = (label, value) => '<div class="stat"><span>' + label + '</span><b>' + value + '</b></div>';
const state = {size: 0, stage: 0, mfu: 0, review: 1};
function picker(id, key, redraw) {
  const buttons = [...byId(id).querySelectorAll("button")];
  buttons.forEach((button, i) => button.addEventListener("click", () => {
    state[key] = i;
    buttons.forEach((b, j) => b.setAttribute("aria-pressed", i === j));
    redraw();
  }));
}
function cost(plan) {
  const reserved = Number(plan.planned_reservations_usd);
  const items = [["Base estimate", plan.base_usd], ["15% slower", plan.stress_usd],
                 ["Max. reservations", reserved]];
  byId("money").innerHTML = items.map(([name, value]) =>
    '<div class="bar' + (value > source.cap ? ' over' : '') + '"><span>' + name +
    '</span><div class="track" aria-hidden="true"><i style="width:' + pct(value / 1600) +
    '"></i></div><strong>' + money(value) + '</strong></div>'
  ).join("") + '<p class="key">Dotted line &nbsp; $900 preference &nbsp; · &nbsp; Solid line &nbsp; $1,250 limit</p>';
  const left = source.cap - reserved;
  byId("verdict").classList.toggle("warn", left < 0);
  put("verdict", (plan.tables / 1e6) + "M needs " + plan.calls + " planned calls. " +
    (left < 0 ? "Maximum reservations exceed the limit by " + money(-left) + "." :
     "Maximum reservations leave " + money(left) + " below the limit.") +
     " No training call has been booked.");
  put("faster", "At 30% compute MFU with the old producer rates, this scenario costs " +
      money(plan.at30_usd) + ". That figure still allows the learner to stall. It does not establish 30% active MFU.");
}
function calendar() {
  const {plan, duration: d} = source.plans[state.size];
  const hours = v => v.toFixed(1) + " h";
  const gap = Number(byId("gap").value);
  const extra = gap * plan.calls / 60;
  const days = value => ((value + d.cpu_h + extra) / 24).toFixed(2);
  byId("worker-hours").innerHTML =
    item("A100 worker", hours(d.worker_h)) +
    item("15% slower", hours(d.slower_h));
  put("phase-time", d.stage_h.map((v, i) => "Stage " + "ABC"[i] + " " + hours(v)).join(" · ") +
    ". Stage C takes " + (100 * d.stage_h[2] / d.worker_h).toFixed(1) + "% of worker time.");
  put("gap-value", gap + " min");
  byId("cpu-hours").innerHTML = item("CPU scoring", hours(d.cpu_h)) +
    item("Added time across " + plan.calls + " calls", hours(extra));
  put("calendar", "Allow " + days(d.worker_h) + " days at base speed or " +
    days(d.slower_h) + " days at lower throughput, including CPU reviews and the selected delays.");
  put("scoring-time", "Use Rising’s entry and exit times, scaled by the measured CPU slowdown for " +
    "the larger pair. The two 60k reviews alone account for " + hours(d.full_h.C) +
    ". Allow up to " + d.fast_checks + " fast checks on the 5,000-update clock. " +
    "These times assume an available CPU host and serial scoring.");
}
function plot() {
  const plan = source.plans[state.size].plan;
  const s = plan.stages[state.stage];
  const cfg = source.ticks[s.stage];
  const i = Number(byId("clock").value);
  const point = cfg.path[i], first = cfg.path[0], last = cfg.path[100];
  const x = t => 37 + 4.23 * t, y = share => 174 - share * 156;
  const increase = p => (p[0] - first[0]) / (last[0] - first[0]);
  for (const [prefix, fn] of [["size", increase], ["lr", p => p[2] / cfg.peak]]) {
    byId(prefix + "-path").setAttribute("d",
      cfg.path.map((p, j) => (j ? "L" : "M") + x(j) + " " + y(fn(p))).join(" "));
    byId(prefix + "-dot").setAttribute("cx", x(i));
    byId(prefix + "-dot").setAttribute("cy", y(fn(point)));
  }
  byId("guide").setAttribute("d", "M" + x(i) + " 18V174");
  put("stage-caption", "Stage " + s.stage + " table clock");
  put("percent", i + "%");
  put("shape", integer(point[0]) + " × " + point[1].toFixed(1));
  put("shape-info", "Target mean rows × features. The stage allows up to " +
      integer(cfg.height) + " × 512. The target has covered " + pct(increase(point)) + " of its increase.");
  put("lr", "Scheduled learning rate " + point[2].toExponential(2) + ". Peak " +
      cfg.peak.toExponential(1) + " after 1% of each specialist’s tables.");
  put("realized", "Across the complete " + s.stage + " inventory the mean is " +
      s.mean_rows.toFixed(1) + " × " + s.mean_features.toFixed(2) + ". " +
      integer(s.cheap) + " tables have at most 1,024 rows and 64 features.");
  put("tradeoff", "Stage " + s.stage + " accounts for " + pct(s.tables / plan.tables) +
    " of tables, " + pct(s.flops / source.plans[state.size].width.flops) + " of model work and " +
    pct(s.base_usd / plan.base_usd) + " of projected cost. It has " +
    integer(s.classification) + " classification and " + integer(s.regression) + " regression tables.");
}
function widths(plan, width) {
  const low = width.hard_256.base_usd, high = width.proportional_256.base_usd;
  put("saving", money(plan.base_usd - high) + "–" + money(plan.base_usd - low));
  put("affected", "Modeled saving with a hard cap. This changes " + integer(width.changed) +
    " tables (" + pct(width.changed / width.tables) + "), saving " +
    pct(width.saved_cells / width.cells) + " of cells and " + pct(width.saved_flops / width.flops) +
    " of model work.");
  put("capcost", "At 256 features the estimate is " + money(low) + "–" + money(high) +
    ". Keeping the 200 maximum examples while clipping other widths costs " +
    money(width.keep_anchors.base_usd) + ".");
  const c = plan.stages[2];
  byId("tails").innerHTML = item("Above 25,000 rows", integer(c.over_25000)) +
    item("Above 50,000 rows", integer(c.over_50000)) +
    item("≥25k rows and ≥256 features", integer(c.long_wide)) +
    item("Exactly 60k × 512", integer(c.exact));
}
function supply() {
  const required = state.mfu ? 0.50 : 0.30;
  byId("rates").innerHTML = '<div class="stat"><span>Stage</span><span>Needed / s</span>' +
    '<span>Prior / s</span><span>Demand ratio</span></div>' +
    source.plans[state.size].plan.stages.map(s => {
      const tps = s.per_second_at_peak * required;
      return '<div class="stat"><b>' + s.stage + '</b><span>' + tps.toFixed(1) +
        '</span><span>' + s.prior_supply.toFixed(1) + '</span><span class="' +
        (tps > s.prior_supply ? 'risk' : 'ok') + '">' + (tps / s.prior_supply).toFixed(2) +
        '×</span></div>';
    }).join("");
  const sum = fn => integer(source.cpu.reduce((n, r) => n + fn(r), 0));
  put("cpu", "In three 40M candidate windows the local generator delivered " +
    sum(r => r.tables) + " unique matrices from " + sum(r => r.counts.fits) +
    " graph fits, " + sum(r => r.counts.additional) + " additional draws and " +
    sum(r => r.counts.equal) + " Equal-weight tables. It recorded " +
    sum(r => r.outcomes.refused) + " refusals.");
}
function sample() {
  const r = source.reviews[state.review];
  byId("review-values").innerHTML =
    [["Skill", r.skill], ["Binary AUC", r.binary_auc],
     ["Multiclass AUC", r.multiclass_auc], ["Regression R²", r.r2]].map(
      ([label, value]) => "<div>" + label + "<b>" + value.toFixed(5) + "</b></div>").join("");
  put("replay-note", "Local replay of final stage C weights at step " + r.step + ". " +
    r.datasets + " datasets × two splits, up to " + integer(r.context_cap) +
    " labels. Relative loss " + r.relative_loss.toFixed(5) + ", minority recall " +
    r.minority_recall.toFixed(5) + ". The two views cover different datasets and contexts.");
}
function draw() {
  const {plan, width} = source.plans[state.size];
  cost(plan);
  calendar();
  [...byId("stages").children].forEach((button, i) => {
    const s = plan.stages[i];
    button.innerHTML = "<span>Stage " + s.stage + " &nbsp; " + Math.round(100 * s.tables / plan.tables) +
      "%</span><b>" + Number((s.tables / 1e6).toFixed(2)) + "M</b><small>" +
      money(s.base_usd) + " modeled</small>";
  });
  plot();
  widths(plan, width);
  supply();
}
picker("sizes", "size", draw);
picker("stages", "stage", plot);
picker("mfu", "mfu", supply);
picker("review-mode", "review", sample);
byId("clock").addEventListener("input", plot);
byId("gap").addEventListener("input", calendar);
draw();
sample();
