"use strict";

// Plays back replay.json, written by `cs export-replay`. Bars show each machine's CPU in use;
// the charts show the queue and the mean completion time of finished jobs over the half hour.

const NUMBER = new Intl.NumberFormat("en-US");
const SVG_NS = "http://www.w3.org/2000/svg";
const MARGIN = { top: 10, right: 14, bottom: 24, left: 50 };
const MAX_FRAME_SECONDS = 0.25;

const state = {
  data: null,
  t: 0,
  playing: false,
  speed: 60,
  lastFrame: null,
  hoverMachine: null,
  charts: [],
  panels: [],
};

const $ = (id) => document.getElementById(id);

main();

async function main() {
  let raw;
  try {
    const response = await fetch("replay.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    raw = await response.json();
  } catch (error) {
    showError(error);
    return;
  }
  state.data = prepare(raw);
  writeText();
  buildPanels();
  buildLegend();
  buildCharts();
  buildTable();
  setupControls();
  render();
  // Someone who asked for less motion gets a still page and the Play button.
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) setPlaying(true);
  else setPlaying(false);
}

function prepare(raw) {
  const step = raw.step_seconds;
  const duration = raw.window_minutes * 60;
  for (const panel of raw.schedulers) {
    panel.meanJct = panel.finished.map((n, k) => (n > 0 ? panel.jct_sum[k] / n : null));
    panel.cpuShare = panel.cpu.map((row) => row.reduce((a, b) => a + b, 0) / row.length / 1000);
    // One series per machine, so drawing a frame does not rebuild them.
    panel.cpuByMachine = panel.cpu[0].map((_, m) => panel.cpu.map((row) => row[m]));
    panel.memByMachine = panel.mem[0].map((_, m) => panel.mem.map((row) => row[m]));
  }
  const all = (key) => raw.schedulers.flatMap((p) => p[key]).filter((v) => v !== null);
  return {
    ...raw,
    step,
    duration,
    frames: raw.schedulers[0].cpu.length,
    waitingAxis: niceAxis(Math.max(...all("waiting"), 1)),
    jctAxis: niceAxis(Math.max(...all("meanJct"), 1)),
  };
}

// At most five equal steps of 1, 2, 2.5 or 5 times a power of ten, reaching at least max.
function niceAxis(max) {
  const power = 10 ** Math.floor(Math.log10(max / 5));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => Math.ceil(max / s) <= 5);
  const count = Math.ceil(max / step);
  return { max: step * count, ticks: Array.from({ length: count + 1 }, (_, i) => i * step) };
}

function tickLabel(value, axisMax) {
  if (axisMax >= 10000) return value === 0 ? "0" : `${NUMBER.format(value / 1000)}K`;
  return NUMBER.format(value);
}

function clock(seconds) {
  const s = Math.round(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

// Values at step boundaries (queue, finished jobs) are interpolated between boundaries.
function atBoundary(values, t, step) {
  const x = Math.min(t / step, values.length - 1);
  const k = Math.floor(x);
  if (k >= values.length - 1) return values[values.length - 1];
  return values[k] + (values[k + 1] - values[k]) * (x - k);
}

// Per-step averages belong to the middle of their step.
function atStep(values, t, step) {
  const x = Math.max(0, Math.min(t / step - 0.5, values.length - 1));
  const k = Math.floor(x);
  if (k >= values.length - 1) return values[values.length - 1];
  return values[k] + (values[k + 1] - values[k]) * (x - k);
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function svgElement(tag, attributes) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attributes || {})) node.setAttribute(key, value);
  return node;
}

function seriesClass(panel) {
  return `series-${panel.scheduler}`;
}

function writeText() {
  const d = state.data;
  const end = d.window_start_minutes + d.window_minutes;
  const names = d.schedulers.map((p) => p.name);
  document.title = `Scheduler replay: ${names.join(" vs ")}`;
  $("lede").textContent =
    `${d.machines} machines replaying the Alibaba 2018 batch trace at a target load of ` +
    `${d.target_load}: minutes ${d.window_start_minutes} to ${end} of the simulated run on the ` +
    `slice that starts ${d.slice}. Both clusters get exactly the same jobs at the same times; ` +
    `only the scheduler differs.`;

  const notes = $("notes");
  const whole = d.schedulers.map((p) => `${NUMBER.format(p.run_mean_jct)} s under ${p.name}`);
  const lines = [
    `Each bar is one machine's CPU in use out of ${d.machine_cpu} cores, averaged over ` +
      `${d.step_seconds} s. A job's completion time runs from its arrival to the end of its run.`,
    `The mean counts only jobs that arrived in this half hour and have finished. Jobs still ` +
      `waiting are left out, so the scheduler with the longer queue looks better here than it is.`,
    `Over the whole ${d.measure_hours}-hour measured part of this slice, mean job completion ` +
      `time was ${whole.join(" and ")}.`,
    `Data: replay.json, written by cs export-replay from the sweep's runs (configs/replay.yaml).`,
  ];
  for (const line of lines) notes.append(element("p", null, line));
}

function buildPanels() {
  const d = state.data;
  const container = $("panels");
  for (const [index, panel] of d.schedulers.entries()) {
    const section = element("section", `panel ${seriesClass(panel)}`);
    const title = element("h2");
    title.append(element("span", "key"), element("span", null, panel.name));
    section.append(title);

    const stats = element("div", "stats");
    const values = {};
    for (const [key, label] of [
      ["waiting", "Jobs waiting"],
      ["jct", "Mean JCT, finished"],
      ["finished", "Jobs finished"],
      ["cpu", "CPU in use"],
    ]) {
      const stat = element("div", "stat");
      values[key] = element("div", "value");
      stat.append(element("div", "label", label), values[key]);
      stats.append(stat);
    }
    section.append(stats);

    const machines = element("div", "machines");
    machines.setAttribute("role", "img");
    machines.setAttribute(
      "aria-label",
      `CPU in use on each of ${d.machines} machines under ${panel.name}. ` +
        `The table of numbers by minute lists the averages.`
    );
    const fills = [];
    for (let m = 0; m < d.machines; m += 1) {
      const bar = element("div", "machine");
      bar.dataset.machine = String(m);
      const fill = element("div", "fill");
      bar.append(fill);
      machines.append(bar);
      fills.push(fill);
    }
    machines.addEventListener("pointermove", (event) => {
      const bar = event.target.closest(".machine");
      if (!bar) return;
      setHoverMachine({ panel: index, machine: Number(bar.dataset.machine), x: event.clientX, y: event.clientY });
    });
    machines.addEventListener("pointerleave", () => setHoverMachine(null));
    section.append(machines);
    section.append(element("div", "axis-note", `Each bar: one machine, 0 to ${d.machine_cpu} cores`));
    container.append(section);
    state.panels.push({ values, fills, bars: [...machines.children] });
  }
}

function setHoverMachine(hover) {
  const previous = state.hoverMachine;
  if (previous) state.panels[previous.panel].bars[previous.machine].classList.remove("hover");
  state.hoverMachine = hover;
  if (hover) state.panels[hover.panel].bars[hover.machine].classList.add("hover");
  else hideTooltip();
  render();
}

function buildLegend() {
  const legend = $("legend");
  for (const panel of state.data.schedulers) {
    const item = element("span", seriesClass(panel));
    item.append(element("span", "line-key"), element("span", null, panel.name));
    legend.append(item);
  }
}

function buildCharts() {
  const d = state.data;
  const specs = [
    { svg: $("chart-waiting"), key: "waiting", axis: d.waitingAxis, unit: "jobs" },
    { svg: $("chart-jct"), key: "meanJct", axis: d.jctAxis, unit: "s" },
  ];
  for (const spec of specs) {
    const chart = { ...spec, lines: [], dots: [] };
    chart.background = svgElement("g");
    chart.now = svgElement("line", { class: "now" });
    chart.crosshair = svgElement("line", { class: "crosshair", visibility: "hidden" });
    spec.svg.append(chart.background, chart.crosshair, chart.now);
    for (const panel of d.schedulers) {
      const line = svgElement("path", { class: `line ${seriesClass(panel)}` });
      const dot = svgElement("circle", { class: `dot ${seriesClass(panel)}`, r: 4 });
      spec.svg.append(line);
      chart.lines.push(line);
      chart.dots.push(dot);
    }
    for (const dot of chart.dots) spec.svg.append(dot);
    spec.svg.setAttribute("role", "img");
    spec.svg.setAttribute("aria-label", `${spec.svg.previousElementSibling.textContent}; the table of numbers by minute lists them.`);
    spec.svg.addEventListener("pointermove", (event) => hoverChart(chart, event));
    spec.svg.addEventListener("pointerleave", () => {
      chart.crosshair.setAttribute("visibility", "hidden");
      hideTooltip();
    });
    spec.svg.addEventListener("click", (event) => {
      seek(snapTime(chart, event));
    });
    state.charts.push(chart);
  }
  const resized = new ResizeObserver(() => {
    for (const chart of state.charts) drawAxes(chart);
    render();
  });
  for (const chart of state.charts) resized.observe(chart.svg);
}

function geometry(chart) {
  const width = chart.svg.clientWidth || 400;
  const height = chart.svg.clientHeight || 190;
  const d = state.data;
  return {
    width,
    height,
    x: (t) => MARGIN.left + (t / d.duration) * (width - MARGIN.left - MARGIN.right),
    y: (v) => MARGIN.top + (1 - v / chart.axis.max) * (height - MARGIN.top - MARGIN.bottom),
    invert: (px) => ((px - MARGIN.left) / (width - MARGIN.left - MARGIN.right)) * d.duration,
  };
}

function drawAxes(chart) {
  const g = geometry(chart);
  const group = chart.background;
  group.replaceChildren();
  for (const tick of chart.axis.ticks) {
    const y = g.y(tick);
    group.append(svgElement("line", { class: tick === 0 ? "axis" : "grid", x1: MARGIN.left, x2: g.width - MARGIN.right, y1: y, y2: y }));
    const label = svgElement("text", { class: "tick", x: MARGIN.left - 6, y: y + 4, "text-anchor": "end" });
    label.textContent = tickLabel(tick, chart.axis.max);
    group.append(label);
  }
  const minutes = state.data.window_minutes;
  for (let m = 0; m <= minutes; m += 5) {
    const label = svgElement("text", { class: "tick", x: g.x(m * 60), y: g.height - 6, "text-anchor": "middle" });
    label.textContent = m === minutes ? `${m} min` : String(m);
    group.append(label);
  }
  const top = MARGIN.top;
  const bottom = g.height - MARGIN.bottom;
  for (const line of [chart.now, chart.crosshair]) {
    line.setAttribute("y1", top);
    line.setAttribute("y2", bottom);
  }
}

function linePath(values, t, g, step) {
  const last = Math.min(Math.floor(t / step), values.length - 1);
  let path = "";
  let open = false;
  for (let k = 0; k <= last; k += 1) {
    if (values[k] === null) {
      open = false;
      continue;
    }
    path += `${open ? "L" : "M"}${g.x(k * step).toFixed(1)},${g.y(values[k]).toFixed(1)}`;
    open = true;
  }
  const end = valueAt(values, t, step);
  if (open && end !== null && t > last * step) path += `L${g.x(t).toFixed(1)},${g.y(end).toFixed(1)}`;
  return path;
}

function valueAt(values, t, step) {
  const k = Math.min(Math.floor(t / step), values.length - 1);
  const next = Math.min(k + 1, values.length - 1);
  if (values[k] === null) return null;
  if (values[next] === null) return values[k];
  return values[k] + (values[next] - values[k]) * (t / step - k);
}

function snapTime(chart, event) {
  const g = geometry(chart);
  const box = chart.svg.getBoundingClientRect();
  const t = g.invert(event.clientX - box.left);
  const step = state.data.step;
  return Math.max(0, Math.min(state.data.duration, Math.round(t / step) * step));
}

function hoverChart(chart, event) {
  const t = snapTime(chart, event);
  const g = geometry(chart);
  const x = g.x(t);
  chart.crosshair.setAttribute("x1", x);
  chart.crosshair.setAttribute("x2", x);
  chart.crosshair.setAttribute("visibility", "visible");
  const k = Math.round(t / state.data.step);
  const rows = state.data.schedulers.map((panel) => {
    const value = panel[chart.key][k];
    const text = value === null ? "none finished yet" : `${NUMBER.format(Math.round(value))} ${chart.unit}`;
    return { panel, text, label: panel.name };
  });
  showTooltip(`minute ${clock(t)}`, rows, event.clientX, event.clientY);
}

function showTooltip(title, rows, x, y) {
  const tip = $("tooltip");
  tip.replaceChildren(element("div", "title", title));
  for (const { panel, text, label } of rows) {
    const row = element("div", `row ${seriesClass(panel)}`);
    row.append(element("span", "line-key"), element("strong", null, text), element("span", null, label));
    tip.append(row);
  }
  tip.hidden = false;
  const width = tip.offsetWidth;
  const left = x + 14 + width > window.innerWidth ? x - 14 - width : x + 14;
  tip.style.left = `${Math.max(4, left)}px`;
  tip.style.top = `${y + 14}px`;
}

function hideTooltip() {
  $("tooltip").hidden = true;
}

function buildTable() {
  const d = state.data;
  const table = $("table");
  const head = element("thead");
  const groups = element("tr");
  groups.append(element("th"));
  const metrics = element("tr");
  metrics.append(element("th", null, "Minute"));
  for (const panel of d.schedulers) {
    const th = element("th", null, panel.name);
    th.colSpan = 3;
    groups.append(th);
    for (const label of ["Waiting", "Mean JCT (s)", "CPU in use"]) metrics.append(element("th", null, label));
  }
  head.append(groups, metrics);
  const body = element("tbody");
  const perMinute = 60 / d.step;
  for (let m = 0; m <= d.window_minutes; m += 1) {
    const k = m * perMinute;
    const row = element("tr");
    row.append(element("td", null, String(m)));
    for (const panel of d.schedulers) {
      const jct = panel.meanJct[k];
      // CPU over the minute that ends here; minute 0 has none before it.
      const shares = panel.cpuShare.slice(k - perMinute, k);
      const cpu = m === 0 ? "" : `${Math.round((100 * shares.reduce((a, b) => a + b, 0)) / shares.length)}%`;
      row.append(
        element("td", null, NUMBER.format(panel.waiting[k])),
        element("td", null, jct === null ? "" : NUMBER.format(Math.round(jct))),
        element("td", null, cpu)
      );
    }
    body.append(row);
  }
  table.append(head, body);
}

function setupControls() {
  const d = state.data;
  const scrub = $("scrub");
  scrub.max = String(d.duration);
  scrub.step = String(d.step);
  scrub.addEventListener("input", () => seek(Number(scrub.value)));
  $("speed").addEventListener("change", (event) => {
    state.speed = Number(event.target.value);
  });
  $("play").addEventListener("click", () => {
    if (!state.playing && state.t >= d.duration) state.t = 0;
    setPlaying(!state.playing);
  });
}

function seek(t) {
  state.t = t;
  if (state.t >= state.data.duration) setPlaying(false);
  render();
}

function setPlaying(playing) {
  state.playing = playing;
  const finished = state.t >= state.data.duration;
  $("play").textContent = playing ? "Pause" : finished ? "Replay" : "Play";
  if (playing) {
    state.lastFrame = null;
    requestAnimationFrame(tick);
  }
}

function tick(now) {
  if (!state.playing) return;
  if (state.lastFrame !== null) {
    const seconds = Math.min((now - state.lastFrame) / 1000, MAX_FRAME_SECONDS);
    state.t = Math.min(state.data.duration, state.t + seconds * state.speed);
  }
  state.lastFrame = now;
  render();
  if (state.t >= state.data.duration) setPlaying(false);
  else requestAnimationFrame(tick);
}

function render() {
  const d = state.data;
  const t = state.t;
  for (const [index, panel] of d.schedulers.entries()) {
    const view = state.panels[index];
    const finished = atBoundary(panel.finished, t, d.step);
    const total = atBoundary(panel.jct_sum, t, d.step);
    view.values.waiting.textContent = NUMBER.format(Math.round(atBoundary(panel.waiting, t, d.step)));
    view.values.finished.textContent = NUMBER.format(Math.round(finished));
    view.values.jct.textContent = finished >= 1 ? `${NUMBER.format(Math.round(total / finished))} s` : "none yet";
    let sum = 0;
    for (let m = 0; m < d.machines; m += 1) {
      const share = atStep(panel.cpuByMachine[m], t, d.step) / 1000;
      sum += share;
      view.fills[m].style.height = `${(share * 100).toFixed(1)}%`;
    }
    view.values.cpu.textContent = `${Math.round((100 * sum) / d.machines)}%`;
  }
  for (const chart of state.charts) {
    const g = geometry(chart);
    const x = g.x(t);
    chart.now.setAttribute("x1", x);
    chart.now.setAttribute("x2", x);
    for (const [index, panel] of d.schedulers.entries()) {
      chart.lines[index].setAttribute("d", linePath(panel[chart.key], t, g, d.step));
      const value = valueAt(panel[chart.key], t, d.step);
      const dot = chart.dots[index];
      if (value === null) {
        dot.setAttribute("visibility", "hidden");
      } else {
        dot.setAttribute("visibility", "visible");
        dot.setAttribute("cx", x);
        dot.setAttribute("cy", g.y(value));
      }
    }
  }
  $("scrub").value = String(t);
  $("clock").textContent = `minute ${clock(t)} of ${clock(d.duration)}`;
  const hover = state.hoverMachine;
  if (hover) machineTooltip(hover);
}

function machineTooltip(hover) {
  const d = state.data;
  const panel = d.schedulers[hover.panel];
  const cpu = atStep(panel.cpuByMachine[hover.machine], state.t, d.step) / 1000;
  const mem = atStep(panel.memByMachine[hover.machine], state.t, d.step) / 1000;
  const cores = Math.round(cpu * d.machine_cpu);
  showTooltip(
    `machine ${hover.machine + 1}, ${panel.name}`,
    [
      { panel, text: `${Math.round(cpu * 100)}%`, label: `CPU, ${cores} of ${d.machine_cpu} cores` },
      { panel, text: `${Math.round(mem * 100)}%`, label: "memory" },
    ],
    hover.x,
    hover.y
  );
}

function showError(error) {
  const box = element("div", "error");
  box.append(
    element("p", null, `Could not load replay.json (${error.message}).`),
    element(
      "p",
      null,
      "Browsers block it on a page opened straight from disk. Serve the folder instead, for " +
        "example with: uv run python -m http.server -d viewer, then open http://localhost:8000."
    )
  );
  $("panels").replaceChildren(box);
}
