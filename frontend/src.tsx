import React, { useState as state, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";

import katex from "katex";
import "katex/dist/katex.min.css";
import "./style.css";
import lessons from "./lessons.json";

const names = [
  "Research overview",
  "Market explorer",
  "Option pricing",
  "Greeks laboratory",
  "Stochastic paths",
  "Volatility surface",
  "Heston parameters",
  "Model calibration",
  "Neural networks",
  "Hedging & risk",
  "Benchmarks",
  "Mathematics",
];
const fmt = (x: any) =>
  typeof x === "number"
    ? x.toLocaleString("en-US", { maximumFractionDigits: 6 })
    : (x ?? "—");
const line = (name, x, y, type = "scatter") => ({
  name,
  x,
  y,
  type,
  mode: "lines",
  line: { width: 2.3 },
});
function Chart({ title, data, x = "", y = "" }) {
  const ref = useRef(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let disposed = false;
    let cleanup = () => {};
    import("plotly.js-dist-min")
      .then(({ default: Plotly }) => {
        if (disposed) return;
        cleanup = () => Plotly.purge(el);
        return Plotly.react(
          el,
          data,
          {
            autosize: true,
            height: 340,
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            font: { color: "#a1b3c8", size: 11 },
            colorway: ["#52dbc1", "#659ef8", "#e6b86f", "#b5a1fa", "#abe0eb"],
            margin: { l: 68, r: 25, t: 20, b: 68 },
            legend: { orientation: "h", y: -0.24 },
            xaxis: { title: { text: x }, gridcolor: "#233143" },
            yaxis: { title: { text: y }, gridcolor: "#233143" },
            scene: {
              xaxis: { title: { text: "Log strike / forward" } },
              yaxis: { title: { text: "Days" } },
              zaxis: {
                title: {
                  text: title.startsWith("Total") ? "Total variance" : "IV",
                },
              },
            },
          },
          { responsive: true, displaylogo: false, displayModeBar: "hover" },
        );
      })
      .catch(() => {
        if (!disposed) el.textContent = "Chart unavailable. Reload to retry.";
      });
    return () => {
      disposed = true;
      cleanup();
    };
  }, [data]);
  return (
    <section>
      <h2>{title}</h2>
      <div ref={ref} />
    </section>
  );
}
function Stats({ data }) {
  return (
    <div className="stats">
      {Object.entries(data).map(([k, v]) => (
        <section key={k}>
          <small>{k}</small>
          <b>{fmt(v)}</b>
        </section>
      ))}
    </div>
  );
}
function bindingLimits(fit) {
  const [low, high] = fit.bounds;
  return ["v0", "kappa", "theta", "xi", "rho"].filter((_, i) => {
    const fraction = (fit.parameters[i] - low[i]) / (high[i] - low[i]);
    return fraction <= 0.0001 || fraction >= 0.9999;
  });
}
function Table({ cols, rows }) {
  return (
    <section>
      <table>
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((v, j) => (
                <td key={j}>{fmt(v)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
function Select({ label, value, list, set }) {
  return (
    <label>
      {label}
      <select value={value} onChange={(e) => set(e.target.value)}>
        {list.map((v) => (
          <option key={v}>{v}</option>
        ))}
      </select>
    </label>
  );
}
async function api(route, body?) {
  const response = await fetch(
    "/api/" + route,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  const data = await response.json();
  if (!response.ok) throw Error(JSON.stringify(data.detail));
  return data;
}
const defaults = {
  s: 100,
  k: 100,
  t: 1,
  v: 0.2,
  r: 0.05,
  q: 0,
  sign: 1,
  v0: 0.04,
  kappa: 2,
  theta: 0.04,
  xi: 0.3,
  rho: -0.7,
  steps: 20,
  paths: 128,
  seed: 42,
  cost: 0.0002,
  frequency: 1,
  strategy: "bs",
  kind: "mlp",
};
const labels = {
  s: "Spot",
  k: "Strike",
  t: "Years",
  v: "Volatility",
  r: "Rate",
  q: "Yield",
  v0: "Initial variance",
  kappa: "Reversion",
  theta: "Long variance",
  xi: "Vol of vol",
  rho: "Correlation",
  steps: "Steps",
  paths: "Paths",
  seed: "Seed",
  cost: "Cost rate",
  frequency: "Hedge interval",
};
const ranges = {
  v0: [0.003, 0.16, 0.001],
  kappa: [0.5, 5, 0.1],
  theta: [0.005, 0.16, 0.001],
  xi: [0.1, 1, 0.01],
  rho: [-0.95, 0.2, 0.01],
};
function App() {
  const [page, nav] = state(
      Math.max(
        0,
        names.findIndex(
          (n) => encodeURIComponent(n) === location.hash.slice(1),
        ),
      ),
    ),
    [params, update] = state<any>(defaults),
    [day, date] = state("2025-12-15"),
    [days, dates] = state([]),
    [exp, setExp] = state<any>({}),
    [models, setModels] = state<any>({}),
    [quotes, setQuotes] = state<any[]>([]),
    [result, set] = state<any>(),
    [err, error] = state(""),
    [busy, wait] = state(false);
  const [expiry, choose] = state("All"),
    [filter, search] = state(""),
    [greek, sensitivity] = state("delta"),
    [path, process] = state("Heston"),
    [method, optimizer] = state("ls"),
    [obj, objective] = state("price"),
    [lesson, learn] = state("Black"),
    [layer, view] = state("market");
  const [calModel, setCalModel] = state("mlp"),
    [gradient, setGradient] = state("FP32 finite differences");
  const localSeed = calModel.startsWith("Scaled ")
    ? Number(calModel.slice(-2))
    : null;
  const [available, options] = state<string[]>([]),
    [extra, details] = state<any>({}),
    [topic, study] = state(lessons[0].title);
  const unit = lessons.find((item) => item.title === topic)!;
  const heat = extra.diagnostics?.[params.kind];
  useEffect(() => {
    api("diagnostics")
      .then(details)
      .catch((e) => error(e.message));
  }, []);
  const change = (key, value) => update((a) => ({ ...a, [key]: value }));
  useEffect(() => {
    Promise.all([api("market/dates"), api("experiments"), api("models")])
      .then(([d, e, m]) => {
        dates(d);
        setExp(e.results || {});
        setModels(m);
        if (d.length && !d.includes(day)) date(d[0]);
      })
      .catch((e) => error(e.message));
  }, []);
  useEffect(() => {
    let active = true;
    setQuotes([]);
    options([]);
    choose("All");
    if (days.includes(day))
      Promise.all([
        api("market/option-chain?day=" + day),
        api("market/sample-expiries?day=" + day),
      ])
        .then(([q, e]) => {
          if (active) {
            setQuotes(q);
            options(e);
          }
        })
        .catch((e) => {
          if (active) error(e.message);
        });
    return () => {
      active = false;
    };
  }, [day, days]);
  useEffect(() => {
    if (page === 7) choose("All");
  }, [page]);
  const token = useRef(0);
  async function run() {
    const id = ++token.current;
    error("");
    wait(true);
    try {
      let r: any;
      if ([2, 3, 6, 11].includes(page))
        r = await api("lab", page === 11 ? { ...params, sign: 1 } : params);
      if ([4, 6].includes(page)) {
        const a = await api("paths", params);
        r = { ...r, ...a };
      }
      if (page === 5 && days.includes(day))
        r = await api("volatility/surface?day=" + day);
      if (page === 9) r = await api("hedging/simulate", { ...params, sign: 1 });
      if (page === 7) {
        r = [];
        for (const m of ["classical", "neural", "hybrid"]) {
          if (m !== "classical" && !localSeed && !models[calModel]) continue;
          const a = await api("calibration/" + m + "?background=true", {
            day,
            optimizer: method,
            objective: obj,
            kind: localSeed ? "mlp" : calModel,
            local_seed: localSeed,
            autodiff:
              gradient === "FP64 autodiff" &&
              method === "ls" &&
              obj === "price",
            expiries: expiry === "All" ? [] : [expiry],
          });
          let j;
          do {
            await new Promise((ok) => setTimeout(ok, 300));
            if (token.current !== id) return;
            j = await api("jobs/" + a.job);
          } while (["running", "queued"].includes(j.status));
          if (token.current !== id) return;
          if (j.status === "failed")
            throw Error(j.detail || "Calibration failed");
          r.push(j.result);
          set([...r]);
        }
      }
      if (token.current === id) set(r);
    } catch (e: any) {
      if (token.current === id) error(e.message);
    } finally {
      if (token.current === id) wait(false);
    }
  }
  useEffect(() => {
    ++token.current;
    set(null);
    error("");
    wait(false);
    if (![0, 1, 7, 8, 10].includes(page)) {
      const timer = setTimeout(run, 300);
      return () => clearTimeout(timer);
    }
  }, [page, day, params, expiry, method, obj, days, calModel, gradient]);
  const keys =
    page === 4
      ? "s t v r q steps paths seed"
      : page === 9
        ? "s k t v r q steps paths seed cost frequency"
        : page === 6
          ? "s k t r q v0 kappa theta xi rho"
          : [2, 3, 11].includes(page)
            ? "s k t v r q"
            : "";
  const [offset, move] = state(0);
  useEffect(() => move(0), [filter, expiry, day]);
  const filtered = quotes.filter(
    (a) =>
      (expiry === "All" || a.expiry_date?.slice(0, 10) === expiry) &&
      String(a.strike).includes(filter),
  );
  const cols =
    "expiry_date strike option_type closing_price volume open_interest implied_volatility log_moneyness quality_flags".split(
      " ",
    );
  const fits = exp.E10?.result || {},
    bench = exp.E14?.result || {},
    model = models[params.kind],
    r = result;
  const selectExpiry = (
    <Select
      label="Expiry"
      list={[
        "All",
        ...(page === 7
          ? available
          : new Set(quotes.map((a) => a.expiry_date?.slice(0, 10)))),
      ].filter(Boolean)}
      set={choose}
      value={expiry}
    />
  );
  function csv() {
    const blob = new Blob([
      [cols, ...filtered.map((a) => cols.map((c) => a[c]))]
        .map((row) =>
          row
            .map((v) => '"' + String(v ?? "").replaceAll('"', '""') + '"')
            .join(","),
        )
        .join("\n"),
    ]);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "NIFTY-" + day + ".csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  return (
    <>
      <aside>
        <div className="text-2xl font-semibold px-2 mb-7">
          <strong>∿</strong> QuantVol
        </div>
        <nav>
          {names.map((s, i) => (
            <button
              key={s}
              className={page === i ? "active" : ""}
              onClick={() => {
                if (page !== i) {
                  set(null);
                  nav(i);
                  history.replaceState(
                    null,
                    "",
                    "#" + encodeURIComponent(names[i]),
                  );
                  window.scrollTo(0, 0);
                }
              }}
            >
              <span>{String(i + 1).padStart(2, "0")}</span>
              {s}
            </button>
          ))}
        </nav>
        <p className="mt-8 px-3 text-xs">
          Local research environment
          <br />
          European options · ACT/365
        </p>
      </aside>
      <main>
        <div className="row justify-between">
          <small>Derivatives research / NIFTY 50</small>
          {days.length > 0 && (
            <Select label="Market date" value={day} list={days} set={date} />
          )}
        </div>
        <h1>{names[page]}</h1>
        {[1, 5, 7].includes(page) && !days.length && (
          <section>
            No market dates loaded. Import an NSE archive and run python -m
            quantvol data process.
          </section>
        )}
        {page === 11 && (
          <section>
            <Select
              label="Notebook lesson"
              value={topic}
              list={lessons.map((l) => l.title)}
              set={study}
            />
            <p>{unit.body}</p>
            <div
              dangerouslySetInnerHTML={{
                __html: katex.renderToString(unit.formula, {
                  displayMode: true,
                  throwOnError: false,
                }),
              }}
            />
            <pre>{unit.code}</pre>
            <p>{unit.interpretation}</p>
            <strong>Exercise</strong> {unit.exercise}
          </section>
        )}

        {err && <section role="alert">{err}</section>}
        {page === 0 && (
          <>
            <p>
              Can a neural surrogate speed up calibration while preserving
              Heston repricing accuracy?
            </p>
            <Stats
              data={{
                "NIFTY rows": quotes.length,
                "Pass filters": quotes.filter((a) => !a.quality_flags).length,
                "Market dates": days.length,
                Checkpoints: Object.keys(models).length,
              }}
            />
            {extra.annual && (
              <>
                <section>
                  <h2>2025 / retrospective daily fits</h2>
                  <p>
                    The refined Heston fit withholds every fifth strike within
                    each expiry and assumes a 5.5% rate. Prior-day transfer uses
                    the current forward.
                  </p>
                </section>
                <Stats
                  data={{
                    "Dates scored": extra.annual.scored,
                    "Within local training range": extra.annual.eligible,
                    "Solver successes": extra.annual.converged,
                    "Median RMSE": extra.annual.median_rmse,
                    "95th percentile": extra.annual.p95_rmse,
                  }}
                />
                <Table
                  cols={[
                    "Period",
                    "Method",
                    "Dates",
                    "Median QuantLib RMSE",
                    "Converged",
                  ]}
                  rows={extra.annual.local.map((a) => [
                    a.period,
                    a.method,
                    a.dates,
                    a.median_rmse,
                    a.success,
                  ])}
                />
                <p>
                  Monthly uses first sessions. Later uses sessions after 15
                  December. Both require full local coverage.
                </p>
              </>
            )}
            {extra.challenge && (
              <>
                <section>
                  <h2>Low-variance study · {extra.challenge.day}</h2>
                  <p>
                    QuantLib repricing of held-out strikes. Numbers after each
                    method identify training seeds. Timings include refined
                    Fourier diagnostics and exclude network loading and
                    independent QuantLib checks. The two seeds disagree on
                    accuracy. One date cannot establish stability.
                  </p>
                  <small>{extra.challenge.id}</small>
                </section>
                <Table
                  cols={[
                    "Method",
                    "RMSE · points",
                    "Median ms",
                    "p95 ms",
                    "Runs",
                  ]}
                  rows={extra.challenge.rows}
                />
              </>
            )}
            {exp.E10 ? (
              <>
                <div className="grid lg:grid-cols-2 gap-4">
                  <Chart
                    title="V2 holdout · 320-node Heston"
                    data={[
                      line(
                        "RMSE",
                        Object.keys(fits),
                        Object.values(fits).map(
                          (v: any) => v.runs[0].test_rmse,
                        ),
                        "bar",
                      ),
                    ]}
                    y="RMSE · index points"
                  />
                  <Chart
                    title="Calibration latency · median"
                    data={[
                      line(
                        "Time",
                        Object.keys(fits),
                        Object.values(fits).map((v: any) => 1000 * v.median),
                        "bar",
                      ),
                    ]}
                    y="Milliseconds"
                  />
                </div>
                <section>
                  <h2>Experiment record · {exp.E06.result.day}</h2>
                  <p>
                    {
                      Object.values(exp).filter((x: any) => !x.result.pending)
                        .length
                    }{" "}
                    result sets recorded.{" "}
                    {exp.E17.result.pending &&
                      "The original v2 run used a single date."}{" "}
                    Timing includes exact repricing and diagnostics. Every fifth
                    strike is held out. Forwards use the full matched chain.
                  </p>
                </section>
              </>
            ) : (
              <section>
                Run python -m quantvol experiments for measured comparisons.
              </section>
            )}
            <section>
              <h2>Research workflow</h2>
              <p>
                NSE archive → quality checks → parity forward → Black IV →
                calibration → exact repricing
              </p>
              <p>
                Heston simulations → validated labels → PyTorch checkpoints →
                surrogate calibration
              </p>
            </section>
          </>
        )}
        {keys && (
          <section className="row">
            {keys.split(" ").map((k) => (
              <label key={k}>
                {labels[k]} {ranges[k] && fmt(params[k])}
                <input
                  type={ranges[k] ? "range" : "number"}
                  min={ranges[k]?.[0]}
                  max={ranges[k]?.[1]}
                  step={ranges[k]?.[2] || "any"}
                  value={params[k]}
                  onChange={(e) => change(k, Number(e.target.value))}
                />
              </label>
            ))}
            {[2, 3].includes(page) && (
              <Select
                label="Contract"
                list={["Call", "Put"]}
                value={params.sign === 1 ? "Call" : "Put"}
                set={(x) => change("sign", x === "Call" ? 1 : -1)}
              />
            )}
            {page === 9 && (
              <Select
                label="Short call hedge"
                list={["none", "bs", "heston", "neural"]}
                value={params.strategy}
                set={(v) => change("strategy", v)}
              />
            )}
          </section>
        )}
        {[1, 7, 8, 2].includes(page) && (
          <section className="row">
            {[1, 7].includes(page) && selectExpiry}
            {page === 1 ? (
              <>
                <label>
                  Strike contains
                  <input
                    value={filter}
                    onChange={(e) => search(e.target.value)}
                  />
                </label>
                <button
                  className="go"
                  disabled={!filtered.length}
                  onClick={csv}
                >
                  Export {filtered.length} rows
                </button>
              </>
            ) : (
              <Select
                label="Checkpoint"
                value={page === 7 ? calModel : params.kind}
                list={[
                  "mlp",
                  "residual",
                  "constrained",
                  ...(page === 7 && extra.local
                    ? ["Scaled 42", "Scaled 43"]
                    : []),
                ]}
                set={(v) => (page === 7 ? setCalModel(v) : change("kind", v))}
              />
            )}
            {page === 7 && (
              <>
                <Select
                  label="Objective"
                  value={obj}
                  list={["price", "vega", "iv", "huber"]}
                  set={objective}
                />
                <Select
                  label="Optimizer"
                  value={method}
                  list={["ls", "lm", "multi", "lbfgs", "de"]}
                  set={optimizer}
                />
                {obj === "price" && method === "ls" && (
                  <Select
                    label="Neural gradient"
                    value={gradient}
                    list={["FP32 finite differences", "FP64 autodiff"]}
                    set={setGradient}
                  />
                )}
                {localSeed && (
                  <p>
                    {extra.local} / Restricted bounds for all three methods / 8
                    to 21 days / |log(K/F)| &le; 0.04
                  </p>
                )}
                <button
                  disabled={busy || !available.length}
                  className="go"
                  onClick={run}
                >
                  Run comparison
                </button>
                <p>
                  Live fit · 768 Fourier nodes. Sample expiries ·{" "}
                  {available.join(" / ") || "None available"}. Select All for
                  the joint fit.
                </p>
              </>
            )}
          </section>
        )}
        {busy && (
          <p role="status">
            Computing{" "}
            {page === 7 ? (r?.length || 0) + " pipelines complete…" : "…"}
          </p>
        )}
        {page === 1 && filtered.length > 0 && (
          <section className="row">
            <button disabled={!offset} onClick={() => move(offset - 40)}>
              ← Previous
            </button>
            <small>
              {offset + 1}–{Math.min(offset + 40, filtered.length)} of{" "}
              {filtered.length}
            </small>
            <button
              disabled={offset + 40 >= filtered.length}
              onClick={() => move(offset + 40)}
            >
              Next →
            </button>
          </section>
        )}
        {page === 1 && !filtered.length && (
          <section>
            No matching contracts. Check filters and imported dates.
          </section>
        )}
        {page === 1 && (
          <Table
            cols={cols}
            rows={filtered
              .slice(offset, offset + 40)
              .map((a) =>
                cols.map((c) =>
                  c === "expiry_date" ? a[c]?.slice(0, 10) : a[c],
                ),
              )}
          />
        )}
        {page === 2 && r?.bs && (
          <>
            <Stats
              data={{
                Black: r.bs.price,
                Heston: r.heston.price,
                [r.neural?.source || "Network"]: r.neural?.price,
                Intrinsic: r.bs.intrinsic,
                "Time value": r.bs.time_value,
                "Heston − Black": r.heston.price - r.bs.price,
              }}
            />
            <Chart
              title="Model value and expiry payoff"
              x="Spot"
              y="Option value"
              data={[
                line("Black", r.grid, r.prices),
                line("Expiry", r.grid, r.payoff),
              ]}
            />
            <section>
              F = S exp((r − q)T) = {fmt(r.bs.forward)} · D = exp(−rT) ={" "}
              {fmt(r.bs.discount)}
            </section>
          </>
        )}
        {page === 3 && r?.risk && (
          <>
            <Table
              cols={["Greek", "Analytic", "Central difference"]}
              rows={Object.keys(r.risk.analytic).map((k) => [
                k,
                r.risk.analytic[k],
                r.risk.numerical[k],
              ])}
            />
            <Select
              label="Sensitivity"
              list={Object.keys(r.sens)}
              value={greek}
              set={sensitivity}
            />
            <Chart
              title={greek + " by spot"}
              x="Spot"
              data={[line(greek, r.grid, r.sens[greek])]}
            />
            <Chart
              title="Local delta hedge"
              data={[
                line("Price", r.grid, r.prices),
                line(
                  "Tangent",
                  r.grid,
                  r.grid.map(
                    (s) => r.bs.price + r.risk.analytic.delta * (s - params.s),
                  ),
                ),
              ]}
            />
          </>
        )}
        {page === 4 && r?.series && (
          <>
            <Select
              label="Process"
              value={path}
              list={Object.keys(r.series)}
              set={process}
            />
            <Chart
              title="Simulated paths"
              x="Step"
              data={r.series[path].map((y, i) =>
                line(String(i + 1), undefined, y),
              )}
            />
            <Chart
              title="Terminal Heston prices"
              data={[{ type: "histogram", x: r.terminal }]}
            />
            <Stats
              data={{
                "GBM price": r.estimate.price,
                "Standard error": r.estimate.se,
              }}
            />
          </>
        )}
        {page === 5 && Array.isArray(r) && (
          <>
            <Select
              label="Display"
              value={layer}
              set={view}
              list={["market", "svi", "heston", "variance"]}
            />
            <Chart
              title="Observed strike coverage · no extrapolation"
              x="Log moneyness"
              data={r.map((g) => line(g.days + " days", g.k, g[layer]))}
            />
            <Chart
              title="ATM term structure"
              x="Calendar days"
              y="Market IV"
              data={[
                {
                  ...line(
                    "ATM",
                    r.map((g) => g.days),
                    r.map((g) => g.atm),
                  ),
                  mode: "lines+markers",
                },
              ]}
            />
            <Chart
              title={
                layer === "variance"
                  ? "Total variance by maturity"
                  : "Implied volatility by maturity"
              }
              data={r.map((g) => ({
                type: "scatter3d",
                mode: "lines+markers",
                marker: { size: 3 },
                name: g.days + "d",
                x: g.k,
                y: g.k.map(() => g.days),
                z: g[layer],
              }))}
            />
            <Table
              cols={[
                "Days",
                "ATM",
                "Skew",
                "Butterfly flags",
                "Calendar flags",
                "Interpolation MAE",
              ]}
              rows={r.map((g) => [
                g.days,
                g.atm,
                g.skew,
                g.butterfly,
                g.calendar,
                g.interpolation_mae,
              ])}
            />
          </>
        )}
        {page === 6 && r?.series && (
          <>
            <Stats
              data={{
                Heston: r.heston.price,
                Feller: r.heston.feller ? "Satisfied" : "Violated",
              }}
            />
            <Chart
              title="Heston smile"
              x="Strike"
              y="Implied volatility"
              data={[line("IV", r.strikes, r.smile)]}
            />
            <Chart
              title="Variance paths"
              data={r.series.Variance.map((v, i) =>
                line(String(i), undefined, v),
              )}
            />
          </>
        )}
        {page === 7 && Array.isArray(r) && (
          <>
            <Table
              cols={[
                "Method",
                "Fit RMSE",
                "Holdout RMSE",
                "Seconds",
                "v₀",
                "κ",
                "θ",
                "ξ",
                "ρ",
                "All stages converged",
              ]}
              rows={r.map((a) => [
                a.mode,
                a.fit_rmse,
                a.test_rmse,
                a.seconds,
                ...a.parameters,
                String(a.stages.every((stage) => stage.success)),
              ])}
            />
            {r.some((a) => bindingLimits(a).length > 0) && (
              <section role="status">
                <h2>Parameter limits reached</h2>
                <p>
                  These estimates are within 0.01% of a bound. Check held-out
                  errors even when the solver converged.
                </p>
                {r
                  .filter((a) => bindingLimits(a).length > 0)
                  .map((a) => (
                    <p key={a.mode}>
                      {a.mode} / {bindingLimits(a).join(", ")}
                    </p>
                  ))}
              </section>
            )}
            <Chart
              title="Exact residuals"
              x="Contract"
              data={r.map((a) => line(a.mode, undefined, a.residuals))}
            />
            <Chart
              title="Optimizer objective"
              x="Evaluation"
              data={r.map((a) =>
                line(
                  a.mode,
                  undefined,
                  a.stages.flatMap((s) => s.trace),
                ),
              )}
            />
          </>
        )}
        {page === 8 && (
          <>
            <section>
              <h2>How parameter limits affected two 2026 sessions</h2>
              <p>
                Saved sensitivity study / direct Heston calibration. Both fits
                used the same strikes. Raising the upper limits for initial and
                long-run variance from 0.025 and 0.06 to 0.16 each reduced the
                held-out error on these dates. This follow-up used a larger
                solver budget and was designed after inspecting the errors.
              </p>
            </section>
            <Table
              cols={[
                "Date",
                "Restricted RMSE",
                "Broader RMSE",
                "Restricted limits reached",
              ]}
              rows={[
                ["2026-03-04", 87.383814, 12.884088, 4],
                ["2026-04-01", 165.953384, 3.827318, 5],
              ]}
            />
          </>
        )}
        {page === 8 &&
          (model ? (
            <>
              <p>
                7 → 128 → 256 → 256 → 128 → positive IV ·{" "}
                {model.features.join(", ")}
              </p>
              <Stats
                data={{
                  "Training rows": model.train_rows,
                  "IV MAE": model.metrics.test.iv_mae,
                  "Shifted MAE": model.metrics.ood.iv_mae,
                  "Violation rate": model.metrics.test.frequency,
                }}
              />
              <Chart
                title="Mean absolute IV error"
                x="Epoch"
                data={["Train subset", "Validation"].map((k, i) =>
                  line(
                    k,
                    undefined,
                    model.history.map((a) => a[i]),
                  ),
                )}
              />
              <Chart
                title="Synthetic test examples"
                x="Target IV"
                y="Predicted IV"
                data={[
                  {
                    mode: "markers",
                    x: model.metrics.test.pairs.map((a) => a[0]),
                    y: model.metrics.test.pairs.map((a) => a[1]),
                  },
                ]}
              />
            </>
          ) : (
            <section>Checkpoint unavailable</section>
          ))}
        {page === 8 && model && heat && (
          <Chart
            title="V2 synthetic test · mean absolute IV error (decimal)"
            x="Log moneyness"
            y="Maturity (years)"
            data={[
              {
                type: "heatmap",
                x: heat.k,
                y: heat.maturity.map((t) => String(t) + " y"),
                z: heat.error,
                colorscale: "Viridis",
              },
            ]}
          />
        )}
        {page === 9 && (
          <>
            <section>
              <h2>Monthly futures hedges / 2025</h2>
              <p>
                Saved study of one short call per month. Eleven paths passed
                validation. The April 7 parity check excluded one path. Daily
                rebalancing assumes settlement execution, 5.5% funding and no
                rolls. Values are simulated terminal cash in INR.
              </p>
            </section>
            <Table
              cols={[
                "Cost (bp)",
                "Fractional median",
                "Whole-lot median",
                "Worst whole-lot result",
              ]}
              rows={[
                [0, 2137.05, 1226.13, -38669.25],
                [2, 1402.35, 451.15, -40152.46],
                [10, -1536.44, -2648.79, -46085.27],
              ]}
            />
          </>
        )}
        {page === 9 && extra.hedge && (
          <>
            <section>
              <h2>Historical marks / NIFTY {extra.hedge.contract[1]} call</h2>
              <p>
                {extra.hedge.start} to {extra.hedge.contract[0]} / futures
                expiry {extra.hedge.contract[2]}. One simulated short-call hedge
                at settlement marks. Fractional lots are theoretical. Daily
                rebalancing, 5.5% funding, no margin or slippage.
              </p>
            </section>
            <Table
              cols={["Lots", "Cost (bp)", "Fees (INR)", "Terminal cash (INR)"]}
              rows={extra.hedge.rows
                .filter((a) => a.frequency === 1)
                .map((a) => [
                  a.whole_lots ? "Whole" : "Fractional",
                  a.cost * 10000,
                  a.fees,
                  a.pnl,
                ])}
            />
          </>
        )}
        {page === 9 && extra.stress && (
          <Chart
            title="Saved Black hedge stress · 2,048 simulated paths"
            x="Steps between trades"
            y="RMSE"
            data={Array.from(new Set(extra.stress.map((a) => a.cost))).map(
              (c: number) => {
                const g = extra.stress.filter((a) => a.cost === c);
                return line(
                  fmt(c * 10000) + " bp",
                  g.map((a) => a.frequency),
                  g.map((a) => a.rmse),
                );
              },
            )}
          />
        )}
        {page === 9 && r?.ledger && (
          <>
            <p>
              Simulated tradable asset · first path ledger · terminal assets
              include short-call settlement.
            </p>
            <Stats
              data={{
                RMSE: r.rmse,
                "95% VaR": r.var,
                "Expected shortfall": r.es,
                "Mean cost": r.cost,
              }}
            />
            <Chart
              title="Terminal P&L"
              data={[{ type: "histogram", x: r.pnl }]}
            />
            <Chart
              title="Hedge assets and cash"
              data={["assets", "cash"].map((k) =>
                line(
                  k,
                  undefined,
                  r.ledger.map((a) => a[k]),
                ),
              )}
            />
          </>
        )}
        {page === 10 && (
          <>
            {extra.gpu && (
              <>
                <section>
                  <h2>PyTorch / {extra.gpu.gpu}</h2>
                  <p>
                    Resident batch, synchronized FP32 inference plus Black
                    pricing. Excludes transfers and calibration.
                  </p>
                </section>
                <Table
                  cols={[
                    "Batch",
                    "Device",
                    "Median ms",
                    "p95 ms",
                    "Max price gap",
                  ]}
                  rows={extra.gpu.rows.map((a) => [
                    a.size,
                    a.device,
                    a.median_ms,
                    a.p95_ms,
                    a.max_error,
                  ])}
                />
              </>
            )}
            {extra.devices && (
              <>
                <section>
                  <h2>IV inference · ONNX Runtime</h2>
                  <p>
                    Five warmups and 30 timed batches with host inputs and
                    outputs. Differences are measured against PyTorch in
                    millionths of decimal IV. This excludes Black pricing and
                    calibration.
                  </p>
                  <small>{extra.devices.id}</small>
                </section>
                <Table
                  cols={[
                    "Batch",
                    "Provider",
                    "Median ms",
                    "p95 ms",
                    "Max IV gap × 10⁶",
                  ]}
                  rows={extra.devices.rows}
                />
              </>
            )}
            <h2>Pricing kernels</h2>
            <p>
              128 normalized calls · float64 reference · neural CPU uses
              float32. Timings include Python binding overhead.
            </p>
            <Table
              cols={["Engine", "Median ms", "p95 ms", "Max price error"]}
              rows={Object.keys(bench).map((k) => [
                k,
                bench[k].median_ms,
                bench[k].p95_ms,
                bench[k].max_error,
              ])}
            />
            {exp.E02 && (
              <Chart
                title="Monte Carlo absolute error"
                x="Paths"
                data={["plain", "control", "antithetic", "sobol"].map((m) => {
                  const a = exp.E02.result.filter((v) => v.method === m);
                  return line(
                    m,
                    a.map((v) => v.paths),
                    a.map((v) => Math.abs(v.error)),
                  );
                })}
              />
            )}
          </>
        )}
        {page === 11 && r?.bs && (
          <>
            <Select
              label="Worked example"
              value={lesson}
              set={learn}
              list={["Black", "Delta", "Heston", "Carry"]}
            />
            <section>
              <h2>{lesson}</h2>
              {Object.entries({
                Black: [
                  "C=D(FN(d_1)-KN(d_2))",
                  "Discount the expected positive payoff. N is the normal CDF. Constant volatility misses skew. Select a call for this formula.",
                  r.bs.price,
                ],
                Delta: [
                  "\\Delta=\\partial V/\\partial S",
                  "Shares per option for a local hedge. Curvature creates an error between rebalances.",
                  r.risk.analytic.delta,
                ],
                Heston: [
                  "dv=\\kappa(\\theta-v)dt+\\xi\\sqrt{v}dW",
                  "Variance moves toward theta and is shocked by xi. Fourier integration prices the payoff. Check numerical convergence in the wings.",
                  r.heston.price,
                ],
                Carry: [
                  "F=S e^{(r-q)T}",
                  "Finance spot at rate r and subtract dividend yield q. Historical forwards here are estimated from matched options instead.",
                  r.bs.forward,
                ],
              })
                .filter(([k]) => k === lesson)
                .map(([k, [eq, msg, value]]) => (
                  <div key={k}>
                    <div
                      dangerouslySetInnerHTML={{
                        __html: katex.renderToString(String(eq), {
                          displayMode: true,
                        }),
                      }}
                    />
                    <p>{msg}</p>
                    <h1>{fmt(value)}</h1>
                  </div>
                ))}
            </section>
            <p>
              Change the inputs to recompute. The notebooks give the Python
              steps and exercises.
            </p>
          </>
        )}
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
