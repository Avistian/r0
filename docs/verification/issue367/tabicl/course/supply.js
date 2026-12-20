
;(() => {
  const x = evidence.supply;
  const integer = n => n.toLocaleString("en-US");
  const percent = (n, digits = 2) => n.toFixed(digits) + "%";
  const set = (id, value) => { byId(id).textContent = value; };
  const cell = (row, value, heading = false) => {
    const out = document.createElement(heading ? "th" : "td");
    if (heading) out.scope = "row";
    out.textContent = value;
    row.appendChild(out);
  };

  const a = x.linked;
  set("supplyCount", integer(a.graphs) + " graph fits + " + integer(a.siblings) +
    " additional draws + " + integer(a.equal) + " Equal-weight tables = " + integer(a.tables) + " training tables");
  const pairs = x.parity;
  set("supplyParity", "Of " + integer(pairs.attempts) + " pairs, both versions refused " +
    integer(pairs.both_refused) + ". Among the " + integer(pairs.comparable) + " comparable pairs, " +
    integer(pairs.identical) + " matched exactly. The largest column distance was " +
    pairs.max_ks.toPrecision(4) + ". The largest class gap was " + percent(100 * pairs.max_gap) +
    " and " + pairs.flips + " filter decisions changed.");

  function profile() {
    const rows = Number(byId("supplyRows").value);
    const kind = byId("supplyRegion").value;
    const cases = x.mechanisms.filter(r => r.rows === rows && r.kind === kind);
    const longest = Math.max(...cases.map(r => r.median));
    const timing = byId("supplyTimings");
    timing.replaceChildren();
    for (const r of cases) {
      const row = timing.insertRow();
      cell(row, r.name.replaceAll("-", " "), true);
      cell(row, r.median.toFixed(3));
      const mark = document.createElement("span");
      mark.className = "supply-rule";
      mark.style.width = (100 * r.median / longest) + "%";
      row.cells[1].appendChild(mark);
      cell(row, integer(Math.round(r.peak)));
      cell(row, r.refused + " / " + r.trials);
    }
    const worst = cases.find(r => r.median === longest);
    set("supplyRegionSummary", integer(rows) + " × 512 · " + byId("supplyRegion").selectedOptions[0].text +
      ". The slowest median was " + longest.toFixed(3) + " s for " + worst.name.replaceAll("-", " ") +
      ". Bars share a scale within this view.");
  }

  for (const [i, r] of x.sizes.entries()) {
    const chooser = new Option(integer(r.rows) + " × " + integer(r.width), String(i));
    byId("supplyShape").add(chooser);
    if (r.rows === 4096 && r.width === 512) chooser.selected = true;
  }
  function size() {
    const r = x.sizes[Number(byId("supplyShape").value)];
    set("supplyBatch", integer(r.rows) + " × " + integer(r.width) + " · " + r.batch + " tables");
    set("supplyPeak", r.peak.toFixed(2) + " GiB");
    byId("supplyFill").style.width = (100 * r.peak / 80) + "%";
    const method = r.tiled ? "Tiled recomputation" : r.first ? "First induced block checkpointed" : "No checkpointing";
    set("supplyRecompute", method + ". This step reached " + percent(r.mfu) +
      " MFU. Its memory peak was " + (r.peak < 65 ? "below" : "within") + " the sizing target.");
  }
  set("supplyQueue", "The first " + integer(a.tables) + " variable tables ran at " +
    a.rate.toFixed(2) + " tables/s after " + a.prefill.toFixed(2) +
    " s of initial fill. Including that fill gives " + (a.tables / (a.seconds + a.prefill)).toFixed(2) +
    " tables/s. Longer runs amortize startup only if the workers keep up.");
  const live = x.live;
  for (const s of live.stages) {
    const row = byId("supplyStages").insertRow();
    cell(row, s.stage + " · " + integer(s.rows), true);
    cell(row, (s.tables / s.seconds).toFixed(3));
    cell(row, percent(s.wait, 3));
    cell(row, percent(s.mfu));
  }
  const ceiling = live.mfu * live.seconds / (live.seconds - live.waitSeconds);
  set("supplyGate", "The resident sweep reached " + percent(x.resident.mfu) + " in " +
    x.resident.seconds.toFixed(2) + " s. Live training reached " + percent(live.mfu) + " over " +
    live.seconds.toFixed(2) + " s on " + live.tables + " tables. Removing all " +
    live.waitSeconds.toFixed(3) + " s of input wait would yield " + percent(ceiling, 3) + " MFU.");
  function budget() {
    const stage = live.stages[0];
    const target = Number(byId("supplyTarget").value);
    const limit = 1000 * stage.seconds / stage.tables * stage.mfu / target;
    const attention = 235.7;
    const max = Math.max(limit, attention);
    set("supplyLimit", limit.toFixed(1) + " ms at " + target + "%");
    byId("supplyAllowed").style.width = (100 * limit / max) + "%";
    byId("supplyAttention").style.width = (100 * attention / max) + "%";
    set("supplyGap", limit < attention
      ? "Attention alone exceeds this allowance by " + (attention - limit).toFixed(1) + " ms per table."
      : "That leaves " + (limit - attention).toFixed(1) + " ms for all other operations per table.");
  }
  for (const id of ["supplyRows", "supplyRegion"]) byId(id).addEventListener("change", profile);
  byId("supplyShape").addEventListener("change", size);
  byId("supplyTarget").addEventListener("change", budget);
  profile();
  size();
  budget();
})();
