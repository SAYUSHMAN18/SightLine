"use strict";

const assert = require("node:assert/strict");
const { allowsCameraOnly, localServiceUrl, overlayUrl } = require("../desktop/security.cjs");

const base = localServiceUrl("http://127.0.0.1:8000/");
assert.equal(base.origin, "http://127.0.0.1:8000");
assert.equal(localServiceUrl("https://localhost:8443/").protocol, "https:");
for (const value of [
  "http://example.com/",
  "file:///index.html",
  "http://user:pass@127.0.0.1:8000/",
  "http://127.0.0.1:8000/?token=secret",
]) {
  assert.throws(() => localServiceUrl(value));
}

const key = "x".repeat(43);
assert.equal(overlayUrl(`http://127.0.0.1:8000/overlay?key=${key}`, base.origin).pathname, "/overlay");
for (const value of [
  `http://example.com/overlay?key=${key}`,
  `http://127.0.0.1:8000/other?key=${key}`,
  "http://127.0.0.1:8000/overlay",
  "http://127.0.0.1:8000/overlay?key=short",
  `http://127.0.0.1:8000/overlay?key=${key}#fragment`,
]) {
  assert.throws(() => overlayUrl(value, base.origin));
}
assert.equal(allowsCameraOnly("media", base.origin, base.origin, ["video"]), true);
assert.equal(allowsCameraOnly("media", base.origin, base.origin, ["audio"]), false);
assert.equal(allowsCameraOnly("media", base.origin, base.origin, ["video", "audio"]), false);
assert.equal(allowsCameraOnly("media", "http://localhost:8000", base.origin, ["video"]), false);
assert.equal(allowsCameraOnly("display-capture", base.origin, base.origin, ["video"]), false);
console.log("Desktop URL and expiring overlay validation passed.");
