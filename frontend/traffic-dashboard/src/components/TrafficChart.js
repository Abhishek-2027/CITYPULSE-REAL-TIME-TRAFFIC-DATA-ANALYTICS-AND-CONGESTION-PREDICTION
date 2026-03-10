/**
 * CityPulse - Traffic Charts Component
 * Bar charts matching paper Figure 2 and Figure 3 style.
 */

import React from "react";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  Legend, ResponsiveContainer, Cell,
} from "recharts";

const CONGESTION_COLORS = { Low: "#2ecc71", Medium: "#f39c12", High: "#e74c3c" };

// ── Congestion Distribution Chart (Figure 2 Right) ─────────────────────────────
export const CongestionDistributionChart = ({ data }) => {
  const chartData = data
    ? Object.entries(data).map(([level, count]) => ({ level, count }))
    : [
        { level: "Low",    count: 40000 },
        { level: "Medium", count: 35000 },
        { level: "High",   count: 25000 },
      ];

  return (
    <div style={{ width: "100%", height: 280 }}>
      <h4 style={{ textAlign: "center", marginBottom: 8, fontSize: 13 }}>
        Distribution of Congestion Levels
      </h4>
      <ResponsiveContainer>
        <BarChart data={chartData} margin={{ top: 5, right: 20, bottom: 5, left: 10 }}>
          <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
          <XAxis dataKey="level" tick={{ fontSize: 12 }} />
          <YAxis tick={{ fontSize: 11 }} />
          <Tooltip formatter={(v) => v.toLocaleString()} />
          <Bar dataKey="count" radius={[3, 3, 0, 0]}>
            {chartData.map((entry, i) => (
              <Cell key={i} fill={CONGESTION_COLORS[entry.level] || "#95a5a6"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
};

// ── Feature Importance Chart (Figure 4) ──────────────────────────────────────
export const FeatureImportanceChart = ({ features, importances }) => {
  if (!features || !importances) return null;
  const data = features.map((f, i) => ({ feature: f, importance: importances[i] }));
  const maxImp = Math.max(...importances);

  return (
    <div style={{ width: "100%", height: 280 }}>
      <h4 style={{ textAlign: "center", marginBottom: 8, fontSize: 13 }}>
        Average Feature Importances (Random Forest)
      </h4>
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 5, right: 20, bottom: 5, left: 10 }}>
          <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
          <XAxis dataKey="feature" tick={{ fontSize: 11 }} />
          <YAxis tick={{ fontSize: 11 }} domain={[0, maxImp * 1.2]} />
          <Tooltip formatter={(v) => v.toFixed(4)} />
          <Bar dataKey="importance" radius={[3, 3, 0, 0]}>
            {data.map((entry, i) => (
              <Cell
                key={i}
                fill={entry.importance === maxImp ? "#e74c3c" : "#bdc3c7"}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
};
