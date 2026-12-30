"""Build docs/dashboard.html: an interactive page (Chart.js) of the benchmark results.
python scripts/dashboard.py   (open the file in a browser; no server needed)"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import load, mean_curve, DOCS


def series(R, key, field, scale=1.0):
    if key not in R:
        return None
    ts, y = mean_curve(R[key]["rows"], field)
    if ts is None:
        return None
    return {"t": ts.tolist(), "y": [round(v * scale, 4) for v in y]}


def bar(R, key, field):
    if key not in R:
        return None
    v = R[key]["summary"].get(field)
    if isinstance(v, dict):
        return {"mean": v["mean"], "sem": v.get("sem")}
    return {"mean": v, "sem": None}


def write_csv(data):
    """Long-format CSVs of the same numbers, for other dashboards and notebooks."""
    import csv
    out = os.path.join(DOCS, "data")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "curves.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chart", "series", "t", "value"])
        for chart in ("team", "team_victims", "comms"):
            for name, s in data[chart].items():
                if s:
                    for t, y in zip(s["t"], s["y"]):
                        w.writerow([chart, name, t, y])
    with open(os.path.join(out, "bars.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chart", "group", "series", "mean", "sem"])
        for chart, groups in (("alloc", data["alloc"]), ("scale", data["scale"]), ("battery", data["battery"])):
            for g, d in groups.items():
                for name, b in d.items():
                    if b:
                        w.writerow([chart, g, name, round(b["mean"], 4), "" if b["sem"] is None else round(b["sem"], 4)])
    print("wrote docs/data/curves.csv, docs/data/bars.csv")


def main():
    R = load()
    data = {
        "team": {f"{n} drone{'s' if n > 1 else ''}": series(R, f"batch-d{n}-perfect", "coverage") for n in (1, 2, 4, 6)},
        "team_victims": {f"{n} drone{'s' if n > 1 else ''}": series(R, f"batch-d{n}-perfect", "victims", 1 / 8) for n in (1, 2, 4, 6)},
        "comms": {lab: series(R, k, "victims_at_base", 1 / 8) for lab, k in (
            ("perfect radio", "batch-d4-perfect"), ("radio", "batch-d4-radio"),
            ("radio + report trips", "batch-d4-radio-report"), ("radio + 2 relay drones (6 drones)", "relay-4e-2r"),
            ("no radio + report trips", "batch-d4-none-report"))},
        "alloc": {n: {lab: bar(R, f"alloc-d{n}-{k}", "t_cov90") for lab, k in (
            ("shared maps only", "nocoord"), ("goal claims", "claims"), ("greedy auction", "auction"))} for n in (2, 4, 6)},
        "scale": {n: {"t90": bar(R, f"scale-d{n}-perfect", "t_cov90"), "radio": bar(R, f"scale-d{n}-perfect", "radio_kB")}
                  for n in (2, 4, 6, 8, 10)},
        "battery": {e: {"turn-back rule": bar(R, f"batch-d4-perfect-batt{e}", "final_coverage"),
                        "no rule": bar(R, f"batch-d4-perfect-batt{e}-nosafe-noswap", "final_coverage"),
                        "deaths_rule": bar(R, f"batch-d4-perfect-batt{e}", "battery_deaths"),
                        "deaths_norule": bar(R, f"batch-d4-perfect-batt{e}-nosafe-noswap", "battery_deaths")}
                    for e in (120, 180, 300)},
    }
    write_csv(data)
    html = TEMPLATE.replace("__DATA__", json.dumps(data))
    open(os.path.join(DOCS, "dashboard.html"), "w").write(html)
    print("wrote docs/dashboard.html")


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Drone swarm search: results</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
 body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1d2430}
 h1{font-size:24px;margin-bottom:4px} p.sub{color:#5b6472;margin-top:0}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:20px}
 .card{border:1px solid #e3e6eb;border-radius:10px;padding:14px 16px}
 .card h2{font-size:15px;margin:0 0 2px} .card p{font-size:13px;color:#5b6472;margin:0 0 10px}
 select{font-size:13px;margin-bottom:8px}
</style></head><body>
<h1>Drone swarm search of collapsed buildings</h1>
<p class="sub">Simulation benchmarks. Each line or bar is a mean over seeded worlds; hover for values.</p>
<div class="grid">
 <div class="card"><h2>Coverage vs time by team size</h2><p>Share of the building's reachable area mapped, perfect radio.</p><canvas id="team"></canvas></div>
 <div class="card"><h2>Victims found vs time</h2><p>Same runs, share of the 8 victims seen by any drone.</p><canvas id="teamv"></canvas></div>
 <div class="card"><h2>Victims the responders actually hear about</h2><p>4 explorers. Radio loses 12 dB per wall crossed.</p><canvas id="comms"></canvas></div>
 <div class="card"><h2>Who goes where: time to 90% coverage</h2><p>24 worlds, mean and standard error.</p>
  <select id="allocn"><option>2</option><option selected>4</option><option>6</option></select> drones<canvas id="alloc"></canvas></div>
 <div class="card"><h2>Scaling on a building twice the size</h2><p>Time to 90% coverage flattens past 8 drones; radio traffic keeps climbing.</p><canvas id="scale"></canvas></div>
 <div class="card"><h2>Battery: coverage and lost drones</h2><p>4 drones; turn-back rule with pack swaps vs flying until empty.</p><canvas id="batt"></canvas></div>
</div>
<script>
const D = __DATA__;
const C = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd"];
function lines(id, obj, ylab){
  const ds = Object.entries(obj).filter(([k,v])=>v).map(([k,v],i)=>({label:k,data:v.t.map((t,j)=>({x:t,y:v.y[j]})),
     borderColor:C[i%5],backgroundColor:C[i%5],pointRadius:0,borderWidth:2,tension:0.2}));
  new Chart(document.getElementById(id),{type:"line",data:{datasets:ds},options:{parsing:false,interaction:{mode:"nearest",intersect:false},
    scales:{x:{type:"linear",title:{display:true,text:"time (s)"}},y:{min:0,max:1,title:{display:true,text:ylab},ticks:{callback:v=>Math.round(v*100)+"%"}}},
    plugins:{tooltip:{callbacks:{label:c=>c.dataset.label+": "+(c.parsed.y*100).toFixed(1)+"%"}}}}});
}
lines("team", D.team, "coverage");
lines("teamv", D.team_victims, "victims found");
lines("comms", D.comms, "victims at base");
let allocChart;
function drawAlloc(n){
  const o = D.alloc[n]||{}; const labs = Object.keys(o).filter(k=>o[k]);
  const data = labs.map(k=>o[k].mean);
  if(allocChart) allocChart.destroy();
  allocChart = new Chart(document.getElementById("alloc"),{type:"bar",data:{labels:labs,datasets:[{label:"seconds to 90% coverage",data,backgroundColor:C.slice(0,3)}]},
   options:{plugins:{legend:{display:false},tooltip:{callbacks:{label:c=>{const s=o[labs[c.dataIndex]].sem;return c.parsed.y.toFixed(0)+" s"+(s!=null?" (+- "+s.toFixed(0)+")":"")}}}},
   scales:{y:{beginAtZero:true,title:{display:true,text:"seconds"}}}}});
}
document.getElementById("allocn").onchange=e=>drawAlloc(e.target.value); drawAlloc("4");
const N = Object.keys(D.scale).filter(n=>D.scale[n].t90);
new Chart(document.getElementById("scale"),{type:"bar",data:{labels:N.map(n=>n+" drones"),datasets:[
  {label:"seconds to 90% coverage",data:N.map(n=>D.scale[n].t90.mean),backgroundColor:C[0],yAxisID:"y"},
  {label:"radio traffic (MB)",data:N.map(n=>D.scale[n].radio.mean/1024),type:"line",borderColor:C[1],backgroundColor:C[1],yAxisID:"y2"}]},
 options:{scales:{y:{beginAtZero:true,title:{display:true,text:"seconds"}},y2:{position:"right",beginAtZero:true,grid:{drawOnChartArea:false},title:{display:true,text:"MB per mission"}}}}});
const E = Object.keys(D.battery);
new Chart(document.getElementById("batt"),{type:"bar",data:{labels:E.map(e=>e+" s pack"),datasets:[
  {label:"coverage, turn-back rule",data:E.map(e=>D.battery[e]["turn-back rule"]?.mean),backgroundColor:C[2],yAxisID:"y"},
  {label:"coverage, no rule",data:E.map(e=>D.battery[e]["no rule"]?.mean),backgroundColor:C[3],yAxisID:"y"},
  {label:"drones lost, turn-back rule",data:E.map(e=>D.battery[e].deaths_rule?.mean),type:"line",borderColor:C[2],yAxisID:"y2"},
  {label:"drones lost, no rule",data:E.map(e=>D.battery[e].deaths_norule?.mean),type:"line",borderColor:C[3],yAxisID:"y2"}]},
 options:{scales:{y:{min:0,max:1,ticks:{callback:v=>Math.round(v*100)+"%"},title:{display:true,text:"coverage"}},
   y2:{position:"right",min:0,max:4,grid:{drawOnChartArea:false},title:{display:true,text:"drones lost of 4"}}}}});
</script></body></html>"""

if __name__ == "__main__":
    main()
