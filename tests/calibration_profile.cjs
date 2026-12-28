"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const nodes = new Map();
let now = 1000;
function $(id) {
  if (!nodes.has(id)) {
    nodes.set(id, {
      classList: { add() {}, remove() {}, toggle() {} },
      style: {},
      addEventListener() {},
      replaceChildren() {},
      click() {},
    });
  }
  return nodes.get(id);
}

const status = {};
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
  performance: { now: () => now },
  webcamRunning: true,
  webcamLastFrameSeq: 1,
  fileURL: "",
  stopAt: 0,
  caps: { browser_input: { gaze: true } },
  sceneMode: () => false,
  text(id, value) {
    status[id] = String(value);
  },
  save() {},
};
vm.createContext(context);

const sourcePath = path.join(__dirname, "..", "sightline", "dashboard", "calibration.js");
const source = fs.readFileSync(sourcePath, "utf8");
vm.runInContext(source, context);
const targetSets = JSON.parse(vm.runInContext(
  `JSON.stringify({
    counts: Object.fromEntries(Object.entries(calibrationTargetSets).map(([name, points]) => [name, points.length])),
    path: [lissajousTarget(0), lissajousTarget(4500), lissajousTarget(9000)]
  })`,
  context,
));
assert.deepEqual(targetSets.counts, { "5": 5, "9": 9, "16": 16, "25": 25 });
assert.deepEqual(targetSets.path[0], [0.5, 0.5]);
assert.ok(Math.abs(targetSets.path[1][0] - 0.1) < 1e-9);
assert.ok(Math.abs(targetSets.path[1][1] - 0.5) < 1e-9);
assert.ok(targetSets.path[2].every(value => Math.abs(value - 0.5) < 1e-9));

const lissajousRun = {
  mode: "lissajous",
  startedAt: 0,
  minimumFrameSeq: 1,
  lastSampleAt: -Infinity,
  lastSampleSeq: null,
  lastValidAt: 0,
  recentAngles: [],
  samples: [],
};
context.testRun = lissajousRun;
vm.runInContext("gazeCalibrationRun = testRun", context);
for (let frame = 0; frame < 3; frame++) {
  now = 1000 + frame * 250;
  context.collectCalibrationFrame({
    frame_seq: frame + 2,
    faces: [{ gaze_status: "estimated", gaze_angles_deg: [frame, -frame] }],
  }, now);
}
assert.equal(lissajousRun.samples.length, 3);
assert.notDeepEqual(
  [lissajousRun.samples[0].target_x, lissajousRun.samples[0].target_y],
  [lissajousRun.samples[2].target_x, lissajousRun.samples[2].target_y],
);
assert.ok(lissajousRun.samples.every(point =>
  point.target_x >= 0.1 && point.target_x <= 0.9 && point.target_y >= 0.1 && point.target_y <= 0.9));
vm.runInContext("gazeCalibrationRun = null", context);

const mapping = {
  angle_center_deg: [0, 0],
  angle_scale_deg: [20, 15],
  coefficients_xy: [
    [0.5, 0.2, 0, 0, 0, 0],
    [0.5, 0, 0.3, 0, 0, 0],
  ],
  model_type: "quadratic",
};
context.testMapping = mapping;
vm.runInContext("gazeCalibration = testMapping", context);
const exported = JSON.parse(JSON.stringify(context.serializeCalibrationProfile()));
assert.equal(exported.format, "sightline-gaze-calibration");
assert.equal(exported.version, 2);
vm.runInContext("gazeCalibration = null", context);
context.importCalibrationProfile(exported);
const imported = vm.runInContext("JSON.stringify(gazeCalibration)", context);
assert.deepEqual(JSON.parse(imported), mapping);
assert.equal(nodes.get("screenMap").hidden, true, "import must not unlock the screen map");
assert.equal(nodes.get("pointerFilter").disabled, true, "import must require fresh validation");
assert.match(status.gazeCalibrationStatus, /five fresh validation targets/);

assert.throws(
  () => context.readCalibrationProfile({ format: "other", version: 1, mapping }),
  /Unsupported/,
);
assert.throws(
  () => context.readCalibrationProfile({
    format: "sightline-gaze-calibration",
    version: 1,
    mapping: { ...mapping, coefficients_xy: [[Number.NaN], []] },
  }),
  /invalid shape or non-finite/,
);
const oldProfile = {
  format: "sightline-gaze-calibration",
  version: 1,
  mapping: { ...mapping },
};
delete oldProfile.mapping.model_type;
assert.equal(context.readCalibrationProfile(oldProfile).model_type, "quadratic");
const linearMapping = {
  angle_center_deg: [0, 0],
  angle_scale_deg: [20, 15],
  coefficients_xy: [[0.5, 0.3, 0], [0.5, 0, 0.3]],
  model_type: "linear",
};
const linearProfile = {
  format: "sightline-gaze-calibration",
  version: 2,
  mapping: linearMapping,
};
context.importCalibrationProfile(linearProfile);
assert.deepEqual(
  JSON.parse(vm.runInContext("JSON.stringify(gazeCalibration)", context)),
  linearMapping,
);
assert.throws(
  () => context.readCalibrationProfile({
    format: "sightline-gaze-calibration",
    version: 2,
    mapping: { ...mapping, model_type: "linear" },
  }),
  /invalid shape or non-finite/,
);
context.webcamRunning = false;
assert.throws(() => context.importCalibrationProfile(exported), /live camera session/);
console.log("Calibration profile round-trip, validation gate, and malformed-input checks passed.");
