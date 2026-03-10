/**
 * CityPulse - Main Dashboard Component
 * Displays all traffic analytics matching the paper's React frontend.
 */

import React, { useState, useEffect, useCallback } from "react";
import { api } from "../services/api";
import { CongestionDistributionChart, FeatureImportanceChart } from "./TrafficChart";
import CongestionMap from "./CongestionMap";

// ─── Styles ──────────────────────────────────────────────────────────────────
const styles = {
  app: {
    fontFamily: "'Segoe UI', system-ui, sans-serif",
    background: "#f0f2f5",
    minHeight: "100vh",
    padding: 0,
  },
  header: {
    background: "linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%)",
    color: "#fff",
    padding: "18px 32px",
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    boxShadow: "0 2px 12px rgba(0,0,0,0.3)",
  },
  headerTitle: { margin: 0, fontSize: 22, fontWeight: 700, letterSpacing: 0.5 },
  headerSub:   { margin: 0, fontSize: 12, opacity: 0.7, marginTop: 2 },
  badge: (color) => ({
    background: color, color: "#fff",
    padding: "3px 10px", borderRadius: 12, fontSize: 11, fontWeight: 600,
  }),
  content: { padding: "24px 32px" },
  grid2:   { display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, marginBottom: 20 },
  grid3:   { display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 16, marginBottom: 20 },
  card: {
    background: "#fff", borderRadius: 12, padding: 20,
    boxShadow: "0 2px 8px rgba(0,0,0,0.06)",
  },
  cardTitle: { fontSize: 14, fontWeight: 600, color: "#2c3e50", marginBottom: 12, marginTop: 0 },
  statCard: (color) => ({
    background: `linear-gradient(135deg, ${color}15, ${color}08)`,
    border: `1px solid ${color}30`,
    borderRadius: 12, padding: 18, textAlign: "center",
  }),
  statValue: (color) => ({
    fontSize: 26, fontWeight: 700, color: color, margin: "4px 0",
  }),
  statLabel: { fontSize: 11, color: "#888", textTransform: "uppercase", letterSpacing: 0.5 },
  input: {
    width: "100%", padding: "9px 12px", border: "1px solid #ddd",
    borderRadius: 8, fontSize: 13, boxSizing: "border-box",
    outline: "none",
  },
  label: { display: "block", fontSize: 12, color: "#555", marginBottom: 4, fontWeight: 500 },
  btn: {
    width: "100%", padding: "10px", background: "#0f3460",
    color: "#fff", border: "none", borderRadius: 8, fontSize: 14,
    fontWeight: 600, cursor: "pointer", marginTop: 8,
  },
  resultBox: (color) => ({
    background: `${color}15`, border: `2px solid ${color}`,
    borderRadius: 10, padding: 16, textAlign: "center", marginTop: 12,
  }),
};

const CONGESTION_COLORS = { Low: "#2ecc71", Medium: "#f39c12", High: "#e74c3c" };

// ─── StatCard ────────────────────────────────────────────────────────────────
const StatCard = ({ label, value, unit, color }) => (
  <div style={styles.statCard(color)}>
    <div style={styles.statLabel}>{label}</div>
    <div style={styles.statValue(color)}>
      {typeof value === "number" ? value.toLocaleString() : value}
      {unit && <span style={{ fontSize: 13, marginLeft: 3 }}>{unit}</span>}
    </div>
  </div>
);

// ─── Predict Form ────────────────────────────────────────────────────────────
const PredictForm = () => {
  const [form, setForm]     = useState({ v_Vel: 60, v_Acc: 0.3, Space_Headway: 25, Time_Headway: 3 });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]   = useState(null);

  const handleChange = (field) => (e) =>
    setForm(f => ({ ...f, [field]: parseFloat(e.target.value) || 0 }));

  const handlePredict = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.predict(form);
      setResult(res);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const color = result ? CONGESTION_COLORS[result.congestion] || "#888" : "#888";

  const fields = [
    { key: "v_Vel",         label: "Velocity (km/h)",       min: 0,  max: 130, step: 0.5 },
    { key: "v_Acc",         label: "Acceleration (m/s²)",   min: -5, max: 5,   step: 0.1 },
    { key: "Space_Headway", label: "Space Headway (m)",     min: 0,  max: 100, step: 0.5 },
    { key: "Time_Headway",  label: "Time Headway (s)",      min: 0,  max: 15,  step: 0.1 },
  ];

  return (
    <div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
        {fields.map(({ key, label, min, max, step }) => (
          <div key={key}>
            <label style={styles.label}>{label}</label>
            <input
              type="number" min={min} max={max} step={step}
              value={form[key]}
              onChange={handleChange(key)}
              style={styles.input}
            />
          </div>
        ))}
      </div>

      <button onClick={handlePredict} disabled={loading} style={{
        ...styles.btn,
        background: loading ? "#888" : "#0f3460",
        cursor: loading ? "not-allowed" : "pointer",
      }}>
        {loading ? "Predicting..." : "🔮 Predict Congestion"}
      </button>

      {error && (
        <div style={{ color: "#e74c3c", fontSize: 12, marginTop: 8, padding: 8,
          background: "#fdedec", borderRadius: 6 }}>
          {error}
        </div>
      )}

      {result && !error && (
        <div style={styles.resultBox(color)}>
          <div style={{ fontSize: 28, marginBottom: 4 }}>
            {result.congestion === "Low" ? "🟢" : result.congestion === "Medium" ? "🟡" : "🔴"}
          </div>
          <div style={{ fontSize: 20, fontWeight: 700, color }}>
            {result.congestion} Congestion
          </div>
          <div style={{ fontSize: 11, color: "#666", marginTop: 4 }}>
            {Object.entries(result.probabilities || {}).map(([k, v]) => (
              <span key={k} style={{ marginRight: 8 }}>
                {k}: {(v * 100).toFixed(1)}%
              </span>
            ))}
          </div>
          <div style={{ fontSize: 10, color: "#aaa", marginTop: 2 }}>
            Latency: {result.latency_ms}ms
          </div>
        </div>
      )}
    </div>
  );
};

// ─── Main Dashboard ───────────────────────────────────────────────────────────
const Dashboard = () => {
  const [stats, setStats]           = useState(null);
  const [mapData, setMapData]       = useState([]);
  const [importances, setImportances] = useState(null);
  const [health, setHealth]         = useState(null);
  const [mapLoading, setMapLoading] = useState(true);

  const loadAll = useCallback(async () => {
    try {
      const [s, m, fi, h] = await Promise.allSettled([
        api.trafficStats(),
        api.congestionMap(),
        api.featureImportances(),
        api.health(),
      ]);
      if (s.status === "fulfilled") setStats(s.value);
      if (m.status === "fulfilled") setMapData(m.value.roads || []);
      if (fi.status === "fulfilled") setImportances(fi.value);
      if (h.status === "fulfilled") setHealth(h.value);
    } finally {
      setMapLoading(false);
    }
  }, []);

  useEffect(() => { loadAll(); }, [loadAll]);

  // Auto-refresh map every 30s
  useEffect(() => {
    const timer = setInterval(async () => {
      try {
        const m = await api.congestionMap();
        setMapData(m.roads || []);
      } catch {}
    }, 30000);
    return () => clearInterval(timer);
  }, []);

  const dist = stats?.congestion_distribution || {};

  return (
    <div style={styles.app}>
      {/* Header */}
      <div style={styles.header}>
        <div>
          <h1 style={styles.headerTitle}>🏙️ CityPulse</h1>
          <p style={styles.headerSub}>Real-Time Traffic Analytics & Congestion Prediction</p>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          {health && (
            <span style={styles.badge("#2ecc71")}>
              ● Model: {health.model}
            </span>
          )}
          <span style={styles.badge("#3498db")}>
            11M Records
          </span>
          <span style={styles.badge("#9b59b6")}>
            RF · Spark · Kafka
          </span>
        </div>
      </div>

      <div style={styles.content}>
        {/* KPI Row */}
        <div style={styles.grid3}>
          <StatCard label="Total Records"       value={stats?.total_records || 11000000}  color="#3498db" />
          <StatCard label="Avg Velocity"        value={stats?.avg_velocity || 45.3}       unit="km/h"  color="#2ecc71" />
          <StatCard label="Avg Space Headway"   value={stats?.avg_space_headway || 19.7}  unit="m"     color="#f39c12" />
        </div>

        {/* Row 2: Congestion Distribution + Feature Importances */}
        <div style={styles.grid2}>
          <div style={styles.card}>
            <CongestionDistributionChart data={dist} />
          </div>
          <div style={styles.card}>
            {importances
              ? <FeatureImportanceChart
                  features={importances.features}
                  importances={importances.importances}
                />
              : <div style={{ padding: 20, color: "#888", textAlign: "center" }}>
                  Loading feature importances...
                </div>
            }
          </div>
        </div>

        {/* Row 3: Predict Form + Congestion Map */}
        <div style={styles.grid2}>
          <div style={styles.card}>
            <p style={styles.cardTitle}>🔮 Predict Congestion Level</p>
            <PredictForm />
          </div>
          <div style={styles.card}>
            <p style={styles.cardTitle}>🗺️ Live Road Congestion — Cameroon</p>
            <CongestionMap roads={mapData} loading={mapLoading} />
          </div>
        </div>

        {/* Footer */}
        <div style={{ textAlign: "center", color: "#aaa", fontSize: 11, marginTop: 8 }}>
          CityPulse · Apache Kafka + Spark Structured Streaming + Random Forest · 
          Peak throughput: ~320K records/min · Macro F1 &gt; 0.96
        </div>
      </div>
    </div>
  );
};

export default Dashboard;
