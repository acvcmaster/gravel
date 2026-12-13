// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// Charts over time, stacked bars and meters, drawn for this page. A series is known by its colour, its dashes and its name with
// the current value in the legend, so never by colour alone. Text only goes in as text.

import {ticks} from "./metrics.js";

const SVG = "http://www.w3.org/2000/svg";
const HEIGHT = 168, LEFT = 66, RIGHT = 12, TOP = 10, BOTTOM = 24;

export function html(tag, className = "", text = null, children = []) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== null) element.textContent = text;
  element.append(...children);
  return element;
}

function svg(tag, attributes, children = []) {
  const element = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.append(...children);
  return element;
}

// A sample of a series' line or fill, for legends.
const keyLine = (look) => svg("svg", {class: "key", viewBox: "0 0 22 8", "aria-hidden": "true"},
  [svg("line", {class: `line ${look}`, x1: 1, y1: 4, x2: 21, y2: 4})]);
const keyFill = (look) => html("span", `key-fill ${look}`);

const clock = (ms) => new Date(ms).toLocaleTimeString("en-GB");
const ago = (seconds) => (seconds === 0 ? "now" : `${seconds / 60} min ago`);
const isValue = (value) => typeof value === "number";

// The parts of a line: from one point without a value to the next.
export function runs(points, key) {
  const out = [];
  let run = null;
  for (const {time, values} of points) {
    if (!isValue(values[key])) { run = null; continue; }
    if (!run) out.push(run = []);
    run.push([time, values[key]]);
  }
  return out;
}

// A chart over time. `series` are {key, label, look}. `dots` draws a point for each value, for what does not happen all the time.
export function timeChart({title, note, format, dots = false, whole = false}) {
  const plot = svg("svg", {class: "plot", height: HEIGHT, tabindex: 0, role: "img"});
  const legend = html("ul", "legend"), empty = html("p", "chart-empty", "Not measured in this time.");
  const readout = html("div", "readout");
  readout.hidden = true;
  const frame = html("div", "plot-frame", null, [plot, empty, readout]);
  const element = html("figure", "chart card", null, [
    html("figcaption", "", null, [html("strong", "", title), html("span", "note", note)]), legend, frame]);
  let state = null, width = 0, chosen = null;

  const x = (time) => LEFT + ((time - state.from) / (state.now - state.from)) * (width - LEFT - RIGHT);
  const y = (value) => HEIGHT - BOTTOM - (value / state.top) * (HEIGHT - TOP - BOTTOM);

  function axes(lines) {
    const out = [];
    for (const value of lines) {
      const at = Math.round(y(value)) + 0.5;
      out.push(svg("line", {class: value ? "grid" : "base", x1: LEFT, x2: width - RIGHT, y1: at, y2: at}));
      const label = svg("text", {class: "tick", x: LEFT - 8, y: at + 4, "text-anchor": "end"});
      label.textContent = format(value);
      out.push(label);
    }
    const span = state.now - state.from, steps = width < 420 ? 2 : span === 300 ? 5 : span === 900 ? 3 : 4;
    for (let i = 0; i <= steps; i++) {
      const before = (span * i) / steps;
      const label = svg("text", {class: "tick", x: x(state.now - before), y: HEIGHT - 6,
        "text-anchor": i === 0 ? "end" : i === steps ? "start" : "middle"});
      label.textContent = ago(before);
      out.push(label);
    }
    return out;
  }

  function marks({key, look}) {
    const parts = runs(state.points, key), out = [];
    const dot = ([time, value]) => svg("circle", {class: `dot ${look}`, cx: x(time).toFixed(1), cy: y(value).toFixed(1), r: 4});
    if (dots) return parts.flat().map(dot);
    let path = "";
    for (const part of parts) {
      if (part.length === 1) { out.push(dot(part[0])); continue; }
      part.forEach(([time, value], i) => { path += `${i ? "L" : "M"}${x(time).toFixed(1)},${y(value).toFixed(1)}`; });
    }
    if (path) out.unshift(svg("path", {class: `line ${look}`, d: path}));
    return out;
  }

  // The values at the chosen time, on the plot and as text.
  function showChosen() {
    plot.querySelector(".cross")?.remove();
    const point = chosen === null ? null : state.points.filter(({values}) => state.series.some(({key}) => isValue(values[key])))
      .reduce((best, next) => (!best || Math.abs(next.time - chosen) < Math.abs(best.time - chosen) ? next : best), null);
    readout.hidden = !point;
    if (!point) return;
    const at = x(point.time), group = svg("g", {class: "cross"});
    group.append(svg("line", {x1: at, x2: at, y1: TOP, y2: HEIGHT - BOTTOM}));
    const rows = state.series.map(({key, label, look}) => {
      const value = point.values[key];
      if (isValue(value)) group.append(svg("circle", {class: `dot ${look}`, cx: at, cy: y(value), r: 4}));
      return html("div", "", null, [keyLine(look), html("strong", "", isValue(value) ? format(value) : "not measured"), html("span", "", label)]);
    });
    plot.append(group);
    readout.replaceChildren(html("div", "note", clock(state.clockNow - (state.now - point.time) * 1000)), ...rows);
    readout.style.left = `${Math.max(0, Math.min(width - readout.offsetWidth, at > width / 2 ? at - readout.offsetWidth - 12 : at + 12))}px`;
  }

  function draw() {
    if (!state || !width) return;
    plot.setAttribute("width", width);
    const highest = Math.max(0, ...state.series.flatMap(({key}) => runs(state.points, key).flat().map(([, value]) => value)));
    const lines = ticks(state.max ?? highest, {whole});
    state.top = lines.at(-1);
    const has = state.series.some(({key}) => state.points.some(({values}) => isValue(values[key])));
    empty.hidden = has;
    plot.replaceChildren(...axes(has ? lines : [0]).filter((part) => has || part.getAttribute("text-anchor") !== "end" || part.textContent === "now"),
      ...state.series.flatMap(marks));
    const said = state.series.map(({key, label}) => {
      const value = state.points.at(-1)?.values[key];
      return `${label}: ${isValue(value) ? format(value) : "not measured"}`;
    });
    plot.setAttribute("aria-label", `${title}. ${said.join(", ")}. Arrow keys read earlier values.`);
    legend.replaceChildren(...state.series.map(({key, label, look}) => {
      const value = state.points.at(-1)?.values[key];
      return html("li", "", null, [keyLine(look), html("span", "", label), html("strong", "", isValue(value) ? format(value) : "–")]);
    }));
    showChosen();
  }

  const choose = (event) => {
    if (!state) return;
    const inside = (event.clientX - plot.getBoundingClientRect().left - LEFT) / Math.max(1, width - LEFT - RIGHT);
    chosen = state.from + Math.max(0, Math.min(1, inside)) * (state.now - state.from);
    showChosen();
  };
  const leave = () => { chosen = null; if (state) showChosen(); };
  plot.addEventListener("pointermove", choose);
  plot.addEventListener("pointerdown", choose);
  // A finger leaves at once. What it chose stays until something else is touched.
  plot.addEventListener("pointerleave", (event) => { if (event.pointerType !== "touch") leave(); });
  plot.addEventListener("blur", leave);
  plot.addEventListener("keydown", (event) => {
    const step = {ArrowLeft: -1, ArrowRight: 1}[event.key];
    if (event.key === "Escape") leave();
    if (!step || !state) return;
    event.preventDefault();
    const times = state.points.filter(({values}) => state.series.some(({key}) => isValue(values[key]))).map(({time}) => time);
    if (!times.length) return;
    const before = chosen === null ? times.length : times.findIndex((time) => time >= chosen - 0.01);
    chosen = times[Math.max(0, Math.min(times.length - 1, (before < 0 ? times.length : before) + step))];
    showChosen();
  });
  new ResizeObserver(() => {
    const next = Math.floor(frame.clientWidth);
    if (next !== width) { width = next; draw(); }
  }).observe(frame);

  return {
    element,
    title,
    format,
    // `max` fixes the end of the axis. Without it, it follows the values.
    update(next) { state = next; draw(); },
  };
}

// One whole in parts, {label, value, look}, with the amounts as text below. Parts of 0 are left out.
export function stackedBar({parts, whole, format, label}) {
  const shown = parts.filter(({value}) => value > 0);
  const bar = html("div", "stack");
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", `${label}: ${shown.map((part) => `${part.label} ${format(part.value)}`).join(", ")}`);
  for (const {value, look, label: name} of shown) {
    const block = html("span", look);
    block.style.flexGrow = value;
    block.title = `${name}: ${format(value)}`;
    bar.append(block);
  }
  const rest = whole - shown.reduce((sum, {value}) => sum + value, 0);
  if (rest > 0) {
    const free = html("span", "rest");
    free.style.flexGrow = rest;
    bar.append(free);
  }
  const list = html("ul", "legend", null, shown.map((part) => (
    html("li", "", null, [keyFill(part.look), html("span", "", part.label), html("strong", "", format(part.value))]))));
  return html("div", "stacked", null, [html("div", "note", label), bar, list]);
}

// A value against its limit. Without a limit there is only the text.
export function meter({label, value, limit, format, isShare = false}) {
  const text = value === null ? "–" : limit && !isShare ? `${format(value)} of ${format(limit)}` : format(value);
  const row = html("div", "meter-row", null, [html("span", "", label), html("strong", "", text)]);
  if (value === null || !limit) return html("div", "meter", null, [row]);
  const fill = html("span", "");
  fill.style.width = `${Math.max(0, Math.min(100, (100 * value) / limit))}%`;
  const track = html("div", "track", null, [fill]);
  track.setAttribute("role", "img");
  track.setAttribute("aria-label", `${label}: ${text}`);
  return html("div", "meter", null, [row, track]);
}
