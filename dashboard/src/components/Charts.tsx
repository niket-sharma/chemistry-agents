import React from "react";

export interface SeriesPoint {
  xLabel: string;
  y: number;
  y2?: number;
}

interface LineChartProps {
  title: string;
  points: SeriesPoint[];
  yLabel: string;
  color?: string;
  formatY?: (v: number) => string;
}

export const SimpleLineChart: React.FC<LineChartProps> = ({
  title,
  points,
  yLabel,
  color = "#38bdf8",
  formatY = (v) => v.toFixed(3),
}) => {
  const width = 520;
  const height = 210;
  const pad = { top: 24, right: 20, bottom: 34, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  if (points.length === 0) {
    return <p className="kpi-note">No data points available.</p>;
  }

  const ys = points.map((p) => p.y);
  const minY = Math.min(...ys, 0);
  const maxY = Math.max(...ys, minY + 1e-6);
  const spanY = maxY - minY || 1;

  const coords = points.map((p, i) => {
    const x =
      points.length === 1
        ? pad.left + plotW / 2
        : pad.left + (i / (points.length - 1)) * plotW;
    const py = pad.top + plotH - ((p.y - minY) / spanY) * plotH;
    return { x, py, ...p };
  });

  const polyline = coords.map((c) => `${c.x.toFixed(1)},${c.py.toFixed(1)}`).join(" ");
  const area = `${pad.left},${pad.top + plotH} ${polyline} ${coords[coords.length - 1].x.toFixed(1)},${pad.top + plotH}`;

  const ticks = [0, 0.5, 1].map((t) => ({
    val: minY + t * spanY,
    y: pad.top + plotH - t * plotH,
  }));

  return (
    <div>
      <div className="kpi-label" style={{ marginBottom: 6 }}>
        {title} ({yLabel})
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", height: "auto", display: "block" }}>
        {ticks.map((tk, idx) => (
          <g key={idx}>
            <line x1={pad.left} y1={tk.y} x2={width - pad.right} y2={tk.y} stroke="#334155" strokeDasharray="3 3" />
            <text x={pad.left - 8} y={tk.y + 4} textAnchor="end" fontSize="11" fill="#94a3b8">
              {formatY(tk.val)}
            </text>
          </g>
        ))}

        {coords.length > 1 && <polygon points={area} fill={color} fillOpacity={0.14} />}
        {coords.length > 1 && <polyline points={polyline} fill="none" stroke={color} strokeWidth={2.5} />}

        {coords.map((c, idx) => (
          <g key={idx}>
            <circle cx={c.x} cy={c.py} r={4.5} fill={color} stroke="#0f172a" strokeWidth={1.5} />
            <text x={c.x} y={c.py - 9} textAnchor="middle" fontSize="10.5" fill="#e2e8f0">
              {formatY(c.y)}
            </text>
            <text x={c.x} y={height - 10} textAnchor="middle" fontSize="11" fill="#94a3b8">
              {c.xLabel}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
};

interface BarItem {
  label: string;
  value: number;
  std?: number;
  color?: string;
  display?: string;
}

interface HorizontalBarChartProps {
  items: BarItem[];
  maxValue?: number;
}

export const HorizontalBarChart: React.FC<HorizontalBarChartProps> = ({ items, maxValue }) => {
  const maxVal = maxValue ?? Math.max(...items.map((i) => i.value + (i.std ?? 0)), 1e-6);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      {items.map((item) => {
        const pct = Math.min(100, Math.max(0, (item.value / maxVal) * 100));
        return (
          <div key={item.label} style={{ display: "grid", gridTemplateColumns: "200px 1fr 110px", gap: 10, alignItems: "center" }}>
            <div className="mono" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={item.label}>
              {item.label}
            </div>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{
                  width: `${pct}%`,
                  background: item.color ?? "#38bdf8",
                }}
              />
            </div>
            <div className="mono num">
              {item.display ?? `${item.value.toFixed(3)}${item.std !== undefined ? ` ± ${item.std.toFixed(3)}` : ""}`}
            </div>
          </div>
        );
      })}
    </div>
  );
};
