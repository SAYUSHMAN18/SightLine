"use strict";

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "[::1]"]);

function localServiceUrl(value) {
  const url = new URL(value);
  if (!["http:", "https:"].includes(url.protocol) || !LOOPBACK_HOSTS.has(url.hostname) ||
      url.username || url.password || url.search || url.hash) {
    throw new Error("SightLine desktop mode only accepts a loopback service URL.");
  }
  return url;
}

function overlayUrl(value, expectedOrigin) {
  const url = new URL(value);
  const key = url.searchParams.get("key");
  if (url.origin !== expectedOrigin || url.pathname !== "/overlay" || !key ||
      !/^[A-Za-z0-9_-]{30,60}$/.test(key) || url.hash || url.username || url.password) {
    throw new Error("Only a valid, local SightLine overlay URL can be opened.");
  }
  return url;
}

function allowsCameraOnly(permission, requestingOrigin, expectedOrigin, mediaTypes) {
  return permission === "media" &&
    requestingOrigin === expectedOrigin &&
    Array.isArray(mediaTypes) &&
    mediaTypes.length === 1 &&
    mediaTypes[0] === "video";
}

module.exports = { allowsCameraOnly, localServiceUrl, overlayUrl };
