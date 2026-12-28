"use strict";

const assert = require("node:assert/strict");
const EventEmitter = require("node:events");
const Module = require("node:module");
const path = require("node:path");

const serviceUrl = "http://127.0.0.1:8000/";
const serviceOrigin = new URL(serviceUrl).origin;
process.env.SIGHTLINE_URL = serviceUrl;

const handlers = new Map();
const windows = [];
let permissionCheck;
let permissionRequest;
let quitCalled = false;

class FakeWebContents extends EventEmitter {
  constructor() {
    super();
    this.mainFrame = { url: serviceUrl };
  }

  setWindowOpenHandler(handler) { this.windowOpenHandler = handler; }
  getURL() { return this.mainFrame.url; }
}

class FakeBrowserWindow extends EventEmitter {
  static getAllWindows() { return windows.filter(window => !window.destroyed); }

  constructor(options) {
    super();
    this.options = options;
    this.webContents = new FakeWebContents();
    this.destroyed = false;
    windows.push(this);
  }

  loadURL(url) { this.url = url; return Promise.resolve(); }
  setMenuBarVisibility(value) { this.menuBarVisible = value; }
  setAlwaysOnTop(value, level) { this.alwaysOnTop = { value, level }; }
  setIgnoreMouseEvents(value, options) { this.mouseEvents = { value, options }; }
  showInactive() { this.visible = true; }
  isDestroyed() { return this.destroyed; }
  close() {
    if (this.destroyed) return;
    this.destroyed = true;
    this.emit("closed");
  }
}

const app = new EventEmitter();
app.whenReady = () => Promise.resolve();
app.quit = () => { quitCalled = true; };
const electron = {
  app,
  BrowserWindow: FakeBrowserWindow,
  dialog: { showErrorBox() {} },
  ipcMain: { handle: (name, handler) => handlers.set(name, handler) },
  screen: {
    getAllDisplays: () => [
      { id: 1, bounds: { x: 0, y: 0, width: 1920, height: 1080 }, scaleFactor: 1 },
      { id: 2, bounds: { x: -1280, y: 0, width: 1280, height: 1024 }, scaleFactor: 1 },
    ],
  },
  session: {
    defaultSession: {
      setPermissionCheckHandler: handler => { permissionCheck = handler; },
      setPermissionRequestHandler: handler => { permissionRequest = handler; },
    },
  },
};

const mainPath = path.resolve(__dirname, "../desktop/main.cjs");
const originalLoad = Module._load;
Module._load = function(request, parent, isMain) {
  if (request === "electron" && parent.filename === mainPath) return electron;
  return originalLoad.call(this, request, parent, isMain);
};
try {
  require(mainPath);
} finally {
  Module._load = originalLoad;
}

async function main() {
  await new Promise(resolve => setImmediate(resolve));
  const dashboard = windows[0];
  assert.ok(dashboard);
  assert.equal(dashboard.url, serviceUrl);
  assert.equal(quitCalled, false);

  assert.equal(permissionCheck(dashboard.webContents, "media", serviceOrigin, { mediaTypes: ["video"] }), true);
  assert.equal(permissionCheck(dashboard.webContents, "media", serviceOrigin, { mediaTypes: ["audio"] }), false);
  assert.equal(permissionCheck(null, "media", serviceOrigin, { mediaTypes: ["video"] }), false);
  let permissionGranted;
  permissionRequest(dashboard.webContents, "media", value => { permissionGranted = value; }, {
    securityOrigin: serviceOrigin,
    mediaTypes: ["video"],
  });
  assert.equal(permissionGranted, true);

  const trustedEvent = {
    sender: dashboard.webContents,
    senderFrame: dashboard.webContents.mainFrame,
  };
  const displays = handlers.get("sightline:get-displays")(trustedEvent);
  assert.equal(displays.length, 2);
  assert.equal(displays[1].bounds.x, -1280);
  assert.throws(() => handlers.get("sightline:get-displays")({
    sender: {},
    senderFrame: { url: serviceUrl },
  }));

  const key = "k".repeat(43);
  const openOverlay = handlers.get("sightline:open-overlay");
  const opened = await openOverlay(trustedEvent, `${serviceOrigin}/overlay?key=${key}`, "2");
  const overlay = windows[1];
  assert.equal(overlay.url, `${serviceOrigin}/overlay?key=${key}`);
  assert.deepEqual(opened.bounds, { x: -1280, y: 0, width: 1280, height: 1024 });
  assert.equal(overlay.options.transparent, true);
  assert.equal(overlay.options.focusable, false);
  assert.deepEqual(overlay.mouseEvents, { value: true, options: { forward: true } });
  assert.equal(overlay.visible, true);
  await assert.rejects(openOverlay(trustedEvent, `https://example.com/overlay?key=${key}`, "2"));
  await assert.rejects(openOverlay(trustedEvent, `${serviceOrigin}/overlay?key=${key}`, "missing"));

  handlers.get("sightline:close-overlay")(trustedEvent);
  assert.equal(overlay.destroyed, true);
  assert.equal(handlers.get("sightline:close-overlay")(trustedEvent), undefined);
  console.log("Desktop IPC, permission, monitor-placement, and click-through tests passed.");
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
