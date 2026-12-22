if (d.transfer.length) {
    $("gridSection").hidden=false;
    function context() {
      const rows = d.transfer.filter(r=>r.scope===$("gridCap").value);
      $("gridNote").textContent="Of 48 datasets, "+rows[0].datasets_at_cap+
        " reach the selected ceiling. Each row uses the same splits.";
      table("exitGrid","Stage exits at matched context",
        ["Weights","Relative loss","Change from A","At ceiling","Change at ceiling"],
        rows.map(r=>[r.stage,decimal(r.loss,5),decimal(r.vs_a_weights,5),
          decimal(r.at_cap,5),decimal(r.at_cap_vs_a_weights,5)]));
      table("taskGrid","Relative loss by task and regression R²",
        ["Weights","Binary","Multiclass","Regression","R²"],
        rows.map(r=>[r.stage,...["binary","multiclass","regression","regression_r2"].map(k=>decimal(r[k],5))]));
    }
    $("gridCap").onchange=context;
    context();
  }
  if(full && d.requirements.length===3){
    $("capacityNotes").hidden=false;
    table("speeds","Necessary stage throughput and speedup",
      ["Stage","5% wait threshold, tables/s","Supply for 5%","Supply for 30% MFU","Learner for 30% MFU"],
      d.requirements.map(r=>[r.stage,decimal(r.wait_limit_tps,2),
        ...["supply_gain_for_wait","supply_gain_for_mfu30","model_gain_for_mfu30"].map(k=>decimal(r[k],2)+"×")]));
  }
