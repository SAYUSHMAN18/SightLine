"use strict";

const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("sightlineDesktop", {
  getDisplays: () => ipcRenderer.invoke("sightline:get-displays"),
  openOverlay: (url, displayId) => ipcRenderer.invoke("sightline:open-overlay", url, displayId),
  closeOverlay: () => ipcRenderer.invoke("sightline:close-overlay"),
});
