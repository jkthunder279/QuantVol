const el = id => document.getElementById(id);
const labels = ["Primary comparison · 2024", "Retrospective comparison · early 2026", "Hybrid follow-up · 2024", "Hybrid timing repeat · 2024", "Frozen validation · late 2026"];
const median = values => {
  const a = [...values].sort((x,y)=>x-y);
  return (a[Math.floor((a.length-1)/2)] + a[Math.floor(a.length/2)])/2;
};
async function read(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error("Could not load "+path);
  return response.json();
}
try {
  const [earlier, later] = await Promise.all([read("broad_results.json"), read("later_results.json")]);
  const studies = [...Object.values(earlier.runs), later];
  labels.forEach((label,i)=>el("study").add(new Option(label,i)));
  el("study").value = "4";
  function render() {
    const run = studies[Number(el("study").value)];
    const candidate = el("method").value;
    const days = [...new Set(run.trials.map(r=>r.day))].sort();
    let wins=0;
    el("rows").replaceChildren();
    for (const day of days) {
      const metric = (method,key) => median(run.trials.filter(r=>r.day===day && r.method===method).map(r=>r[key]));
      const base=metric("direct","seconds"), elapsed=metric(candidate,"seconds");
      if (elapsed < base) wins++;
      const change=100*(elapsed/base-1);
      const row=el("rows").insertRow();
      for (const value of [day,metric("direct","rmse").toFixed(4),metric(candidate,"rmse").toFixed(4),(base*1000).toFixed(1),(elapsed*1000).toFixed(1),(change>=0?"+":"")+change.toFixed(1)+"%"]) row.insertCell().textContent=value;
    }
    const m=run.summary.methods[candidate];
    el("error").textContent=m.median_rmse.toFixed(4);
    el("time").textContent=(m.median_seconds*1000).toFixed(1)+" ms";
    el("wins").textContent=wins+" / "+days.length;
    el("status").textContent=run.trials.length+" recorded trials across all methods. "+(m.final_success?"All final stages converged for the selected candidate.":"Some final stages reached their evaluation limit.");
  }
  function changeStudy() {
    el("method").replaceChildren();
    for(const method of Object.keys(studies[Number(el("study").value)].summary.methods).filter(x=>x!=="direct")) el("method").add(new Option(method.replace(/(\D+)(\d+)/,"$1 · seed $2"),method));
    render();
  }
  el("study").onchange=changeStudy; el("method").onchange=render; changeStudy();
} catch(error) { el("status").textContent=error.message; }
