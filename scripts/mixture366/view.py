"""Create a standalone offline review page from the committed CPU packet."""

import argparse
import csv
import json
from pathlib import Path

TEMPLATE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>r0 / Training mixtures</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1160px;padding:4vw 3vw 8vw;background:#f5f6ef;
color:#172e31;font:16px/1.5 system-ui}h1{font-size:clamp(32px,5vw,60px);letter-spacing:-.05em;
line-height:1;margin:20px 0}h2{margin:36px 0 8px;letter-spacing:-.04em}p{max-width:800px}
small,label{font-size:13px;font-weight:650}b{color:#994122}
nav{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin:15px 0}
select,input,button{font:inherit;background:white;color:inherit;border:1px solid #ccd3cb;
border-radius:6px;padding:6px 12px}button{cursor:pointer}button:hover{background:#deefe9}
section{overflow:auto;background:white;border-radius:12px;border:1px solid #dfe5dd}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:12px;border-bottom:1px solid #e6ece9;text-align:right;font-size:14px}
th:first-child,td:first-child{text-align:left}th{background:#e8eee8}
tr:hover td{background:#f6faf8}td i{display:block;width:100%;height:5px;margin:6px 0;
background:linear-gradient(to right,var(--color) var(--pct),#e6ece9 var(--pct))}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}
details{margin-top:14px}summary{cursor:pointer;font-weight:650}
</style><small>r0 &nbsp; / &nbsp; RESEARCH &nbsp; / &nbsp; 36A &nbsp; • &nbsp; CPU ONLY</small>
<h1>Which training mix is ready?</h1>
<p><b>HOLD for learner comparison.</b> Diverse keeps more reference support than compact.
Neither meets the coverage, predictability and weak-label limits together.</p>
<h2>Support and quality</h2>
<nav><label>Support sample <select id="phase"><option value="after">Accepted</option>
<option value="before">Before filtering</option></select></label>
<small>Teal meets the threshold. Rust misses it.</small></nav>
<section><table><thead><tr><th>Profile</th><th>Scored</th><th>Delivered</th><th>Class ≥85%</th>
<th>Reg ≥80%</th><th>ET ≥90%</th><th>Weak ≤3%</th><th>CC18 subset</th></tr></thead>
<tbody id="results"></tbody></table></section>
<p id="sample"></p>
<p>The switch changes support and CC18 only. ET and weak rates use all scored classification
draws. CC18 is a nine-dataset cache sample. Consumption and transfer are unmeasured.</p>
<p>Reconstructed I2 took a median <b>4.24 s</b> per attempt against 0.75 s.
Only 2 of 11 hard regressions in the 50-table probe survived filtering.</p>
<h2>Family explorer</h2>
<nav><label>Profile <select id="profile"></select></label>
<input id="search" aria-label="Filter family" placeholder="Find a family">
<label>Sort by <select id="sort"><option value="accepted">Accepted count</option>
<option value="worker_s">Worker seconds</option><option value="weak">Weak count</option>
<option value="after">Accepted GBDT lift</option></select></label></nav>
<section><table><thead><tr><th>Family</th><th>Attempts</th><th>Failed</th><th>Accepted</th>
<th>Accepted share</th><th>Weak / clf</th><th>GBDT before → after</th><th>Worker s</th></tr>
</thead><tbody id="families"></tbody></table></section>
<h2>Inspect the draws</h2><p>Compact 8 and 16 share a probe score bin across four models.
That makes them a candidate pair for review. Their features and targets differ.</p>
<div id="cards"></div>
<script>
const data=PACKET, el=id=>document.getElementById(id), profiles=data.summary.profiles;
const pct=v=>(100*v).toFixed(1)+'%';
const bar=(v,ok)=>'<td>'+pct(v)+'<i style="--pct:'+pct(v)+';--color:'+
(ok?'#128071':'#b9512b')+'"></i></td>';
const row=values=>'<tr>'+values.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
el('profile').innerHTML=Object.keys(profiles).map(p=>'<option>'+p+'</option>').join('');
el('profile').value='diverse';
function show(){
 const phase=el('phase').value, q=profiles.reference[phase];
 el('sample').textContent='Matched samples per profile include '+q.classification.n+
 ' classification and '+q.regression.n+' regression tables. Eight context descriptors.';
 el('results').innerHTML=Object.entries(profiles).map(([name,d])=>{
 const c=d.counts,a=d[phase].classification,b=d[phase].regression;
 const et=c.clf_pass/c.clf,w=c.weak/c.clf;
 return '<tr><td>'+name+'</td><td>'+c.scored+'</td><td>'+c.delivered+'</td>'+
 bar(a.coverage,a.coverage>=.85)+bar(b.coverage,b.coverage>=.8)+bar(et,et>=.9)+bar(w,w<=.03)+
 '<td>'+a.cc18_hits.length+'/9</td></tr>'}).join('');
 const p=el('profile').value,k=el('sort').value;
 el('families').innerHTML=data.families.filter(r=>r.profile===p&&
 r.family.includes(el('search').value.toLowerCase())).sort((a,b)=>b[k]-a[k]).map(r=>row([
 r.family,r.attempts,r.failures,r.accepted,pct(r.accepted/profiles[p].counts.accepted),
 r.weak+' / '+r.clf,(+r.gbdt).toFixed(3)+' → '+(r.after?(+r.after).toFixed(3):'—'),
 (+r.worker_s).toFixed(1)])).join('');
}
for(const id of ['profile','sort','search','phase'])el(id).oninput=show;
for(const c of data.cards){
 const d=document.createElement('details'),s=document.createElement('summary');
 s.textContent=c.profile+' / '+c.address+' · '+c.family+' · '+(c.reason||'resource refusal');
 d.append(s);const pre=document.createElement('pre');pre.textContent=JSON.stringify(c,null,2);
 d.append(pre);el('cards').append(d)
}
show()
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    packet = {
        key: json.loads((args.packet / f"{key}.json").read_bytes()) for key in ("summary", "cards")
    }
    with (args.packet / "families.csv").open() as f:
        packet["families"] = list(csv.DictReader(f))
    args.output.write_text(TEMPLATE.replace("PACKET", json.dumps(packet).replace("<", r"\u003c")))
