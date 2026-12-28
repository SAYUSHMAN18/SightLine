"use strict";

const { app, BrowserWindow, dialog, ipcMain, screen, session } = require("electron");
const path = require("node:path");
const { allowsCameraOnly, localServiceUrl, overlayUrl } = require("./security.cjs");

const service = localServiceUrl(process.env.SIGHTLINE_URL || "http://127.0.0.1:8000/");
const overlays = new Map();
let dashboard;

function isTrustedSender(event) {
  return dashboard && event.sender === dashboard.webContents &&
    event.senderFrame === dashboard.webContents.mainFrame &&
    new URL(event.senderFrame.url).origin === service.origin;
}

function requireTrustedSender(event) {
  if (!isTrustedSender(event)) throw new Error("Desktop control request is not from SightLine.");
}

function openDashboard() {
  dashboard = new BrowserWindow({
    width: 1380,
    height: 900,
    minWidth: 900,
    minHeight: 650,
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  dashboard.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  dashboard.webContents.on("will-navigate", (event, destination) => {
    if (new URL(destination).origin !== service.origin) event.preventDefault();
  });
  dashboard.loadURL(service.href).catch(error => {
    if (!dashboard || dashboard.isDestroyed()) return;
    dialog.showErrorBox(
      "SightLine server unavailable",
      `Could not open ${service.href}.\nStart the SightLine server first.\n\n${error.message}`,
    );
    app.quit();
  });
  dashboard.on("closed", () => { dashboard = null; });
}

function registerMediaPermission() {
  session.defaultSession.setPermissionCheckHandler((webContents, permission, origin, details) =>
    webContents === dashboard?.webContents &&
    allowsCameraOnly(permission, origin, service.origin, details?.mediaTypes));
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback, details) => {
    let origin = "";
    try {
      origin = details.securityOrigin || new URL(webContents.getURL()).origin;
    } catch {
      callback(false);
      return;
    }
    callback(
      webContents === dashboard?.webContents &&
      allowsCameraOnly(permission, origin, service.origin, details?.mediaTypes),
    );
  });
}

function registerDesktopIpc() {
  ipcMain.handle("sightline:get-displays", event => {
    requireTrustedSender(event);
    return screen.getAllDisplays().map((display, index) => ({
      id: String(display.id),
      label: `Display ${index + 1}`,
      bounds: { ...display.bounds },
      scaleFactor: display.scaleFactor,
    }));
  });

  ipcMain.handle("sightline:open-overlay", async (event, value, displayId) => {
    requireTrustedSender(event);
    const target = overlayUrl(value, service.origin);
    const display = screen.getAllDisplays().find(item => String(item.id) === String(displayId));
    if (!display) throw new Error("The selected display is no longer connected.");
    const existing = overlays.get(String(display.id));
    if (existing && !existing.isDestroyed()) existing.close();
    const window = new BrowserWindow({
      x: display.bounds.x,
      y: display.bounds.y,
      width: display.bounds.width,
      height: display.bounds.height,
      frame: false,
      transparent: true,
      show: false,
      focusable: false,
      skipTaskbar: true,
      resizable: false,
      movable: false,
      alwaysOnTop: true,
      webPreferences: {
        contextIsolation: true,
        nodeIntegration: false,
        sandbox: true,
        webSecurity: true,
      },
    });
    window.setMenuBarVisibility(false);
    window.setAlwaysOnTop(true, "screen-saver");
    window.setIgnoreMouseEvents(true, { forward: true });
    window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
    window.webContents.on("will-navigate", (navigationEvent, destination) => {
      if (new URL(destination).origin !== service.origin ||
          new URL(destination).pathname !== "/overlay") navigationEvent.preventDefault();
    });
    overlays.set(String(display.id), window);
    window.on("closed", () => {
      if (overlays.get(String(display.id)) === window) overlays.delete(String(display.id));
    });
    try {
      await window.loadURL(target.href);
    } catch (error) {
      window.close();
      throw error;
    }
    window.showInactive();
    return { displayId: String(display.id), bounds: { ...display.bounds } };
  });

  ipcMain.handle("sightline:close-overlay", event => {
    requireTrustedSender(event);
    for (const window of overlays.values()) {
      if (!window.isDestroyed()) window.close();
    }
    overlays.clear();
  });
}

app.whenReady().then(() => {
  registerMediaPermission();
  registerDesktopIpc();
  openDashboard();
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) openDashboard();
  });
});

app.on("before-quit", () => {
  for (const window of overlays.values()) {
    if (!window.isDestroyed()) window.close();
  }
  overlays.clear();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") app.quit();
});
