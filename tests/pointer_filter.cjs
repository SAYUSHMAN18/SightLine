"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const nodes = new Map();
function $(id) {
  if (!nodes.has(id)) {
    nodes.set(id, {
      classList: { add() {}, remove() {}, toggle() {} },
      style: { setProperty() {} },
      addEventListener() {},
      replaceChildren() {},
    });
  }
  return nodes.get(id);
}

const context = {
  $,
  document: {
    fullscreenEnabled: false,
    fullscreenElement: null,
    documentElement: {},
    addEventListener() {},
  },
  innerWidth: 1000,
  innerHeight: 800,
  window: { innerWidth: 1000, innerHeight: 800 },
  performance: { now: () => 1000 },
  text() {},
  save() {},
};
vm.createContext(context);

const sourcePath = path.join(__dirname, "..", "sightline", "dashboard", "calibration.js");
const source = fs.readFileSync(sourcePath, "utf8");
const result = vm.runInContext(
  `${source}
pointerFilter = "kalman";
gazeKalmanState = null;
const measurements = [0.5, 0.65, 0.35, 0.62, 0.4, 0.55, 0.48];
const outputs = measurements.map((value, index) =>
  smoothKalmanPoint([value, 0.5], index === 0 ? 0 : 33)[0]
);
const variance = values =>
  values.reduce((sum, value) => sum + (value - 0.5) ** 2, 0) / values.length;
const filteredVariance = variance(outputs);
const rawVariance = variance(measurements);
const afterGap = smoothKalmanPoint([0.5, 0.5], 600);
const filterMetrics = {};
for (const mode of ["none", "ema", "kalman", "kalman_ema", "kde"]) {
  pointerFilter = mode;
  gazePointerPoint = null;
  gazePointerLastTime = 0;
  gazeKalmanState = null;
  gazeKalmanEmaPoint = null;
  gazeKdePoints = [];
  const values = [];
  measurements.forEach((value, index) => {
    const at = 1000 + index * 33;
    values.push(filterGazePoint([value, 0.5], at)[0]);
    gazePointerLastTime = at;
  });
  filterMetrics[mode] = { values, variance: variance(values) };
}
pointerFilter = "kde";
gazePointerLastTime = 1000 + (measurements.length - 1) * 33;
const kdeAfterGap = filterGazePoint([0.5, 0.5], gazePointerLastTime + 600);
JSON.stringify({ filteredVariance, rawVariance, afterGap, filterMetrics, kdeAfterGap });`,
  context,
);

const metrics = JSON.parse(result);
assert.ok(metrics.filteredVariance < metrics.rawVariance, "Kalman smoothing should reduce stationary jitter");
assert.deepEqual(metrics.afterGap, [0.5, 0.5], "tracking gaps should reset filter state");
assert.deepEqual(metrics.filterMetrics.none.values, [0.5, 0.65, 0.35, 0.62, 0.4, 0.55, 0.48]);
for (const mode of ["ema", "kalman", "kalman_ema", "kde"]) {
  assert.ok(metrics.filterMetrics[mode].variance < metrics.filterMetrics.none.variance, `${mode} should reduce stationary jitter`);
}
assert.deepEqual(JSON.parse(JSON.stringify(metrics.kdeAfterGap)), [0.5, 0.5], "KDE history should reset after a gap");
const kdeOutlier = JSON.parse(vm.runInContext(
  `gazeKdePoints = [];
  let estimate;
  [[0.5,0.5],[0.51,0.5],[0.49,0.5],[0.5,0.51],[0.5,0.49],[0.95,0.5]].forEach((value,index) => {
    estimate = smoothKdePoint(value, 1000 + index * 40, index ? 40 : 0);
  });
  JSON.stringify(estimate);`,
  context,
));
assert.ok(kdeOutlier[0] < 0.6, "KDE should favor the dense recent cluster over an isolated outlier");
const bounded = vm.runInContext(
  `gazeKalmanState = [
    { position: 0.95, velocity: 20, p00: 0.25, p01: 0, p11: 1 },
    { position: 0.5, velocity: 0, p00: 0.25, p01: 0, p11: 1 }
  ];
  JSON.stringify(smoothKalmanPoint([0.99, 0.5], 100));`,
  context,
);
assert.deepEqual(JSON.parse(bounded), [0.99, 0.5], "out-of-bounds estimates should fall back to the valid sample");
console.log("Kalman pointer filter jitter and gap checks passed.");
