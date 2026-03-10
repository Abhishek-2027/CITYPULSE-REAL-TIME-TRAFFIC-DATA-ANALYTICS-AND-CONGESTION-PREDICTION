/**
 * CityPulse - Congestion Map Component
 * Displays road-level congestion for simulated Cameroon cities.
 * Paper: 'displays road congestion levels with simulated city and road names'
 */

import React from "react";

const LEVEL_STYLES = {
  Low:    { bg: "#d5f5e3", badge: "#2ecc71", text: "Low" },
  Medium: { bg: "#fef9e7", badge: "#f39c12", text: "Medium" },
  High:   { bg: "#fdedec", badge: "#e74c3c", text: "High" },
};

const RoadCard = ({ road }) => {
  const style = LEVEL_STYLES[road.congestion] || LEVEL_STYLES.Medium;
  return (
    <div style={{
      background: style.bg,
      border: `1px solid ${style.badge}30`,
      borderLeft: `4px solid ${style.badge}`,
      borderRadius: 8,
      padding: "10px 14px",
      marginBottom: 8,
    }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <strong style={{ fontSize: 13 }}>{road.road}</strong>
          <div style={{ color: "#666", fontSize: 11 }}>{road.city}</div>
        </div>
        <span style={{
          background: style.badge,
          color: "#fff",
          padding: "3px 10px",
          borderRadius: 12,
          fontSize: 11,
          fontWeight: 600,
        }}>
          {style.text}
        </span>
      </div>
      <div style={{ marginTop: 6, display: "flex", gap: 16, fontSize: 11, color: "#555" }}>
        <span>🚗 {road.v_Vel} km/h</span>
        <span>↔️ {road.Space_Headway}m</span>
        <span>⏱ {road.Time_Headway}s</span>
        <span>🎯 {(road.confidence * 100).toFixed(0)}%</span>
      </div>
    </div>
  );
};

const CongestionMap = ({ roads = [], loading }) => {
  if (loading) return (
    <div style={{ padding: 20, textAlign: "center", color: "#888" }}>
      Loading congestion data...
    </div>
  );

  const summary = roads.reduce((acc, r) => {
    acc[r.congestion] = (acc[r.congestion] || 0) + 1;
    return acc;
  }, {});

  return (
    <div>
      {/* Summary badges */}
      <div style={{ display: "flex", gap: 8, marginBottom: 12, flexWrap: "wrap" }}>
        {Object.entries(LEVEL_STYLES).map(([level, s]) => (
          <span key={level} style={{
            background: s.badge, color: "#fff",
            padding: "4px 12px", borderRadius: 12, fontSize: 12
          }}>
            {s.text}: {summary[level] || 0}
          </span>
        ))}
      </div>

      {/* Road cards */}
      <div style={{ maxHeight: 380, overflowY: "auto" }}>
        {roads.length === 0
          ? <div style={{ color: "#888", textAlign: "center", padding: 20 }}>
              No road data available
            </div>
          : roads.map((road, i) => <RoadCard key={i} road={road} />)
        }
      </div>
    </div>
  );
};

export default CongestionMap;
