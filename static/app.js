"use strict";

// From light to dark, so that the order is clear without telling the hues apart.
// The same colours are used for the forecast in chargehex/plotting.py.
const STEPS = [
  [0.0, "#fdf5bf"], [0.05, "#cbe99c"], [0.1, "#82d39f"], [0.2, "#2fb4b4"],
  [0.4, "#1b82c4"], [0.6, "#2c4fa8"], [0.8, "#2d1b69"],
];
const PLACES = {
  Hamburg: [53.5511, 9.9937], Berlin: [52.52, 13.405], Munich: [48.1372, 11.5755],
  Cologne: [50.9375, 6.9603], Leipzig: [51.3397, 12.3731], "Rural Eifel": [50.1, 6.3],
};
const AREA = { 4: "about 1,800 km²", 5: "about 250 km²", 6: "about 36 km²", 7: "about 5 km²" };

const byId = (id) => document.getElementById(id);
const percent = (p) => (p < 0.1 ? (p * 100).toFixed(1) : Math.round(p * 100)) + "%";
const number = (n) => n.toLocaleString("en-GB", { maximumFractionDigits: n >= 100 ? 0 : 2 });
const colour = (p) => STEPS.findLast(([from]) => p >= from)[1];

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

const map = L.map("map", { preferCanvas: true, minZoom: 5, maxZoom: 15, zoomControl: false });
L.control.zoom({ position: "topright" }).addTo(map);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution: "© OpenStreetMap contributors · Bundesnetzagentur · Zensus 2022 · ESA WorldCover · BKG",
}).addTo(map);
map.fitBounds([[47.3, 5.9], [55.0, 15.0]]);

const hexLayer = L.geoJSON(null, {
  style: ({ properties }) => ({
    fillColor: colour(properties.probability), fillOpacity: 0.78, color: "#ffffff", weight: 0.5,
  }),
  onEachFeature: ({ properties }, layer) => layer.bindTooltip(
    `${percent(properties.probability)} · ${number(properties.devices)} devices · ` +
    `${number(properties.population)} residents`, { sticky: true }),
}).addTo(map);
let selection = null;
let latestView = 0;
let latestForecast = 0;
const MAP_ERROR = "The map could not be loaded. Move the map to try again.";

async function loadHexagons() {
  const request = ++latestView;
  const b = map.getBounds();
  const clamp = (value, limit) => Math.max(-limit, Math.min(limit, value));
  const query = new URLSearchParams({
    west: clamp(b.getWest(), 180), south: clamp(b.getSouth(), 90),
    east: clamp(b.getEast(), 180), north: clamp(b.getNorth(), 90), zoom: map.getZoom(),
  });
  try {
    const response = await fetch(`/hexagons?${query}`);
    if (!response.ok) throw new Error(response.statusText);
    const data = await response.json();
    if (request !== latestView) return; // the map moved on in the meantime
    if (byId("message").textContent === MAP_ERROR) byId("message").textContent = "";
    hexLayer.clearLayers();
    hexLayer.addData(data);
    selection?.bringToFront();
    byId("detail").textContent = data.resolution === 7
      ? `Each hexagon covers ${AREA[7]}.`
      : `Averages over larger hexagons (${AREA[data.resolution]}). Zoom in for detail.`;
  } catch {
    if (request === latestView) byId("message").textContent = MAP_ERROR;
  }
}

function showResult(result) {
  byId("probability").textContent = percent(result.probability);
  byId("verdict").textContent = result.new_charger_expected ? "New device expected" : "No new device expected";
  byId("fill").style.width = percent(result.probability);
  byId("threshold").style.left = percent(result.threshold);
  byId("facts").replaceChildren(...[
    ["State", result.state],
    ["Rank", `${number(result.rank)} of ${number(result.hexagons)}`],
    ["Existing charging devices", number(result.existing_devices)],
    ["of which fast", number(result.existing_fast_devices)],
    ["Residents", number(result.population)],
    ["Hexagon", result.h3_index],
  ].flatMap(([name, value]) => [element("dt", name), element("dd", value)]));
  byId("factors").replaceChildren(...result.top_factors.map((factor) => {
    const item = element("li", "");
    item.append(
      element("span", factor.effect > 0 ? "▲ raises" : "▼ lowers", "push"),
      element("span", factor.label),
      element("span", factor.value === null ? "none" : number(factor.value), "value"),
    );
    return item;
  }));
  byId("result").hidden = false;
  selection?.remove();
  selection = L.polygon(result.boundary, { color: "#e8175d", weight: 4, fill: false, interactive: false }).addTo(map);
}

function clearResult() {
  byId("result").hidden = true;
  selection?.remove();
  selection = null;
}

async function forecast(lat, lon, zoom) {
  const request = ++latestForecast;
  byId("message").textContent = "";
  byId("coordinates").value = `${lat.toFixed(4)}, ${lon.toFixed(4)}`;
  if (zoom) map.setView([lat, lon], zoom);
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lat, lon }),
    });
    const result = response.ok ? await response.json() : null;
    if (request !== latestForecast) return; // another place was chosen in the meantime
    if (result) return showResult(result);
    clearResult();
    byId("message").textContent = response.status === 404
      ? "That point is outside Germany." : "The forecast failed. Check the coordinates.";
  } catch {
    if (request !== latestForecast) return;
    clearResult();
    byId("message").textContent = "The service did not answer. Please try again.";
  }
}

byId("search").addEventListener("submit", (event) => {
  event.preventDefault();
  const match = byId("coordinates").value.match(/^\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*$/);
  if (match) forecast(Number(match[1]), Number(match[2]), 11);
  else byId("message").textContent = "Enter latitude and longitude, for example 53.5511, 9.9937";
});
for (const [name, [lat, lon]] of Object.entries(PLACES)) {
  const button = element("button", name);
  button.type = "button";
  button.addEventListener("click", () => forecast(lat, lon, 11));
  byId("places").append(button);
}
byId("legend").replaceChildren(...STEPS.map(([from, fill]) => {
  const item = element("span", `${from * 100}%${from === 0.8 ? "+" : ""}`);
  item.style.setProperty("--swatch", fill);
  return item;
}));

map.on("click", ({ latlng }) => forecast(latlng.lat, latlng.lng));
map.on("moveend", loadHexagons);
loadHexagons();
fetch("/health").then((r) => r.json()).then((health) => {
  const day = (iso) => new Date(iso).toLocaleDateString(
    "en-GB", { month: "short", year: "numeric", timeZone: "UTC" });
  byId("window").textContent = ` (${day(health.forecast_start)} to ${day(health.forecast_end)})`;
}).catch(() => {});
