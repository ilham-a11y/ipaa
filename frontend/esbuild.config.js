// Bundle JS sederhana pakai esbuild (lebih ringan & cepat dari webpack).
// Output: app/static/dist/main.js
const esbuild = require("esbuild");

esbuild
  .build({
    entryPoints: ["src/main.js"],
    bundle: true,
    minify: true,
    outfile: "../app/static/dist/main.js",
    target: ["es2018"],
  })
  .catch(() => process.exit(1));
