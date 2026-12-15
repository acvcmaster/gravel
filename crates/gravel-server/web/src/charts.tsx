// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// Charts over time, stacked bars and meters, drawn for this page. A series is known by its colour, its dashes and its name with
// the current value in the legend, so never by colour alone.

import {useLayoutEffect, useRef, useState} from "react";
import type {KeyboardEvent, PointerEvent} from "react";

import {TICK_GAP, leftMargin, runs, thin, ticks} from "./metrics.ts";
import type {Format, Point, Value} from "./metrics.ts";

const HEIGHT = 168, LEFT = 66, RIGHT = 12, TOP = 10, BOTTOM = 24;
// A line has at most one point for so many pixels. Values closer than that are averaged, so that a fast update does not draw noise.
const PIXELS = 2;

export interface Line {
  key: string;
  label: string;
  /** Its class in the style sheet: colour and dashes. */
  look: string;
}

// A sample of a series' line or fill, for legends.
const KeyLine = ({look}: {look: string}) => <svg className="key" viewBox="0 0 22 8" aria-hidden="true"><line className={`line ${look}`} x1={1} y1={4} x2={21} y2={4}/></svg>;
export const KeyFill = ({look}: {look: string}) => <span className={`key-fill ${look}`}/>;

const clock = (ms: number) => new Date(ms).toLocaleTimeString("en-GB");
const ago = (seconds: number) => (seconds === 0 ? "now" : `${seconds / 60} min ago`);
const isValue = (value: Value | undefined): value is number => typeof value === "number";

export interface ChartProps {
  title: string;
  note: string;
  format: Format;
  lines: Line[];
  points: Point[];
  /** The times at both ends, in the clock of the points. */
  from: number;
  now: number;
  /** The end of the axis. Without it, it follows the values. */
  max?: number | null;
  /** Draws a point for each value, for what does not happen all the time. */
  dots?: boolean;
  /** Only whole numbers on the axis. */
  whole?: boolean;
}

export function TimeChart({title, note, format, lines, points, from, now, max, dots = false, whole = false}: ChartProps) {
  const frame = useRef<HTMLDivElement>(null), readout = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0), [chosen, setChosen] = useState<number | null>(null);
  useLayoutEffect(() => {
    const element = frame.current!, observer = new ResizeObserver(() => setWidth(Math.floor(element.clientWidth)));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const drawn = width > 0 ? thin(points, (PIXELS * (now - from)) / Math.max(1, width - LEFT - RIGHT), lines.map(({key}) => key)) : points;
  const parts = lines.map(({key}) => runs(drawn, key));
  const has = parts.some((part) => part.length > 0);
  const measured = drawn.filter(({values}) => lines.some(({key}) => isValue(values[key])));
  const levels = ticks(max ?? Math.max(0, ...parts.flat(2).map(([, value]) => value)), {whole}), top = levels.at(-1)!;
  const left = leftMargin({labels: has ? levels.map((value) => format(value)) : [], width});
  const x = (time: number) => left + ((time - from) / (now - from)) * (width - left - RIGHT);
  const y = (value: number) => HEIGHT - BOTTOM - (value / top) * (HEIGHT - TOP - BOTTOM);
  const Dot = ({at: [time, value], look}: {at: [number, number]; look: string}) => <circle className={`dot ${look}`} cx={x(time)} cy={y(value)} r={4}/>;

  const point = chosen === null ? null : measured.reduce<Point | null>((best, next) => (
    !best || Math.abs(next.time - chosen) < Math.abs(best.time - chosen) ? next : best), null);
  const at = point ? x(point.time) : 0;
  useLayoutEffect(() => {
    const box = readout.current;
    if (box) box.style.left = `${Math.max(0, Math.min(width - box.offsetWidth, at > width / 2 ? at - box.offsetWidth - 12 : at + 12))}px`;
  });

  const choose = (event: PointerEvent<SVGSVGElement>) => {
    const inside = (event.clientX - event.currentTarget.getBoundingClientRect().left - left) / Math.max(1, width - left - RIGHT);
    setChosen(from + Math.max(0, Math.min(1, inside)) * (now - from));
  };
  const onKey = (event: KeyboardEvent) => {
    const step = {ArrowLeft: -1, ArrowRight: 1}[event.key];
    if (event.key === "Escape") setChosen(null);
    if (!step || !measured.length) return;
    event.preventDefault();
    const index = point ? measured.indexOf(point) : measured.length;
    setChosen(measured[Math.max(0, Math.min(measured.length - 1, index + step))].time);
  };

  const span = now - from, steps = width < 420 ? 2 : span === 300 ? 5 : span === 900 ? 3 : 4;
  const latest = points.at(-1)?.values ?? {};
  const said = lines.map(({key, label}) => `${label}: ${isValue(latest[key]) ? format(latest[key]) : "not measured"}`).join(", ");
  return (
    <figure className="chart card">
      <figcaption><strong>{title}</strong><span className="note">{note}</span></figcaption>
      <ul className="legend">{lines.map(({key, label, look}) => <li key={key}><KeyLine look={look}/><span>{label}</span><strong>{format(latest[key])}</strong></li>)}</ul>
      <div className="plot-frame" ref={frame}>
        <svg className="plot" height={HEIGHT} width={width} tabIndex={0} role="img" aria-label={`${title}. ${said}. Arrow keys read earlier values.`}
          onPointerMove={choose} onPointerDown={choose} onBlur={() => setChosen(null)} onKeyDown={onKey}
          // A finger leaves at once. What it chose stays until something else is touched.
          onPointerLeave={(event) => { if (event.pointerType !== "touch") setChosen(null); }}>
          {width > 0 && <>
            {(has ? levels : [0]).map((value) => (
              <g key={value}>
                <line className={value ? "grid" : "base"} x1={left} x2={width - RIGHT} y1={Math.round(y(value)) + 0.5} y2={Math.round(y(value)) + 0.5}/>
                {has && <text className="tick" x={left - TICK_GAP} y={y(value) + 4} textAnchor="end">{format(value)}</text>}
              </g>))}
            {Array.from({length: steps + 1}, (_, i) => (
              <text key={i} className="tick" x={x(now - (span * i) / steps)} y={HEIGHT - 6} textAnchor={i === 0 ? "end" : i === steps ? "start" : "middle"}>
                {ago((span * i) / steps)}</text>))}
            {lines.map(({key, look}, index) => {
              const path = dots ? "" : parts[index].filter((run) => run.length > 1)
                .map((run) => run.map(([time, value], i) => `${i ? "L" : "M"}${x(time).toFixed(1)},${y(value).toFixed(1)}`).join("")).join("");
              const single = dots ? parts[index].flat() : parts[index].filter((run) => run.length === 1).flat();
              return <g key={key}>{path && <path className={`line ${look}`} d={path}/>}{single.map((value) => <Dot key={value[0]} at={value} look={look}/>)}</g>;
            })}
            {point && (
              <g className="cross"><line x1={at} x2={at} y1={TOP} y2={HEIGHT - BOTTOM}/>
                {lines.map(({key, look}) => { const value = point.values[key]; return isValue(value) && <Dot key={key} at={[point.time, value]} look={look}/>; })}</g>)}
          </>}
        </svg>
        {!has && <p className="chart-empty">Not measured in this time.</p>}
        {point && (
          <div className="readout" ref={readout}>
            <div className="note">{clock(Date.now() - (now - point.time) * 1000)}</div>
            {lines.map(({key, label, look}) => {
              const value = point.values[key];
              return <div key={key}><KeyLine look={look}/><strong>{isValue(value) ? format(value) : "not measured"}</strong><span>{label}</span></div>;
            })}
          </div>)}
      </div>
    </figure>
  );
}

export interface Part {
  label: string;
  value: number;
  look: string;
}

/** One whole in parts, with the amounts as text below. Parts of 0 are left out. */
export function StackedBar({parts, whole, format, label}: {parts: Part[]; whole: number; format: Format; label: string}) {
  const shown = parts.filter(({value}) => value > 0), rest = whole - shown.reduce((sum, {value}) => sum + value, 0);
  return (
    <div className="stacked">
      <div className="note">{label}</div>
      <div className="stack" role="img" aria-label={`${label}: ${shown.map((part) => `${part.label} ${format(part.value)}`).join(", ")}`}>
        {shown.map(({label: name, value, look}) => <span key={name} className={look} style={{flexGrow: value}} title={`${name}: ${format(value)}`}/>)}
        {rest > 0 && <span className="rest" style={{flexGrow: rest}}/>}
      </div>
      <ul className="legend">{shown.map(({label: name, value, look}) => <li key={name}><KeyFill look={look}/><span>{name}</span><strong>{format(value)}</strong></li>)}</ul>
    </div>
  );
}

interface MeterProps {
  label: string;
  value: Value;
  limit?: Value;
  format: Format;
  /** Whether the value is a share of the limit already, so that the limit says nothing. */
  isShare?: boolean;
}

/** A value against its limit. Without a limit there is only the text. */
export function Meter({label, value, limit = null, format, isShare = false}: MeterProps) {
  const text = value !== null && limit && !isShare ? `${format(value)} of ${format(limit)}` : format(value);
  return (
    <div className="meter">
      <div className="meter-row"><span>{label}</span><strong>{text}</strong></div>
      {value !== null && limit ? (
        <div className="track" role="img" aria-label={`${label}: ${text}`}><span style={{width: `${Math.max(0, Math.min(100, (100 * value) / limit))}%`}}/></div>) : null}
    </div>
  );
}
