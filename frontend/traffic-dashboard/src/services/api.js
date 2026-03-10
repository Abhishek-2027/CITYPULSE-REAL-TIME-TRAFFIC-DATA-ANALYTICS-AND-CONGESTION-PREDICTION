/**
 * CityPulse - API Service Layer
 * All HTTP calls to the Flask backend go through here.
 */

const BASE_URL = process.env.REACT_APP_API_URL || "http://localhost:5000/api";

const handleResponse = async (res) => {
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: res.statusText }));
    throw new Error(err.error || `HTTP ${res.status}`);
  }
  return res.json();
};

export const api = {
  health: () =>
    fetch(`${BASE_URL}/health`).then(handleResponse),

  predict: (features) =>
    fetch(`${BASE_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(features),
    }).then(handleResponse),

  trafficStats: () =>
    fetch(`${BASE_URL}/traffic-stats`).then(handleResponse),

  congestionMap: () =>
    fetch(`${BASE_URL}/congestion-map`).then(handleResponse),

  featureImportances: () =>
    fetch(`${BASE_URL}/feature-importances`).then(handleResponse),
};
