#!/usr/bin/env node
/** Include optional host adapters in both wasm-pack package targets. */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const packageDir = path.resolve(process.argv[2] ?? "");
if (!process.argv[2]) throw new Error("Usage: stage_wasm_host_adapters.mjs <wasm-pack-dir>");
const metadataPath = path.join(packageDir, "package.json");
const metadata = JSON.parse(fs.readFileSync(metadataPath, "utf8"));
if (metadata.name !== "dag-ml-wasm" || metadata.types !== "dag_ml_wasm.d.ts" ||
    (metadata.main !== "dag_ml_wasm.js" && metadata.module !== "dag_ml_wasm.js")) {
  throw new Error("Host adapters require a generated dag-ml-wasm package");
}
for (const name of ["dag_ml_wasm.js", "dag_ml_wasm_bg.wasm", "dag_ml_wasm.d.ts"]) {
  if (!fs.statSync(path.join(packageDir, name)).isFile()) throw new Error("Missing generated WASM file");
}
const extras = ["artifact_inspector.mjs", "artifact_inspector.d.ts", "procedure_results.mjs", "procedure_results.d.ts"];
for (const name of extras) fs.copyFileSync(path.join(repo, "bindings/js", name), path.join(packageDir, name));
metadata.files = [...new Set([...metadata.files, ...extras])];
metadata.exports = {
  ...metadata.exports,
  ".": { types: "./dag_ml_wasm.d.ts", default: "./dag_ml_wasm.js" },
  "./artifact-inspector": { types: "./artifact_inspector.d.ts", import: "./artifact_inspector.mjs" },
  "./procedure-results": { types: "./procedure_results.d.ts", import: "./procedure_results.mjs" },
  // Preserve existing direct access to generated JS/WASM/package files.
  "./*": "./*",
};
fs.writeFileSync(metadataPath, JSON.stringify(metadata, null, 2) + "\n");
console.log("Staged artifact inspector and procedure results: " + metadata.version);
