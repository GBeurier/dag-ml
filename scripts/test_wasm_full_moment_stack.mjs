#!/usr/bin/env node
/** Run all six default single-response MomentStack bases with real Methods WASM. */
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const [dagPackage, methodsPackage, receiptPath, outputPath] = process.argv.slice(2);
const require = createRequire(import.meta.url);
const filename = (folder, file) => path.join(path.resolve(folder), file);
const methods = await import(pathToFileURL(filename(methodsPackage, "index.js")).href);
await methods.loadModule();
const dagMl = require(filename(dagPackage, "dag_ml_wasm.js"));
const { N4mWasmRegressionController, refitMethodsNestedStack } =
  await import(pathToFileURL(filename(dagPackage, "n4m_controller.mjs")).href);
const receipt = JSON.parse(readFileSync(receiptPath, "utf8"));
const { request } = receipt;
const responseNames = receipt.responses ?? ["y"];
const isJoint = responseNames.length > 1;
const samples = request.outer_folds.sample_ids;
const x = new Map(samples.map((id, i) => [id, receipt.x_train[i]]));
const y = new Map(samples.map((id, i) => [id, receipt.selection.calibration.targets.values[i]]));
const queryIds = receipt.q_raw.map((_, i) => `heldout:${i}`);
const query = new Map(queryIds.map((id, i) => [id, receipt.q_raw[i]]));
const dense = rows => ({ data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length });
const rowsFrom = (source, sampleIds) => ({ sampleIds, matrix: dense(sampleIds.map(id => source.get(id))) });
const operators = {};
for (const branch of request.branches) {
  const node = branch.graph.nodes[0];
  delete node.params.method_id;
  delete node.params.stack_data_sha256;
  operators[node.id] = node.operator;
}
const { schema_fingerprint, plan_fingerprint, relation_fingerprint } =
  Object.values(request.branches[0].campaign.data_bindings)[0][0];
const envelope = { schema_version: 1, schema_fingerprint, plan_fingerprint, relation_fingerprint,
  coordinator_relations: null };
const controller = new N4mWasmRegressionController({ methods, operators, targetNames: responseNames,
  resolveFeatures: ({ view }) => rowsFrom(x, view.sample_ids),
  resolveTargets: ({ sampleIds }) => rowsFrom(y, sampleIds),
});
function maxError(got, expected) {
  assert.equal(got.length, expected.length);
  return Math.max(...got.map((value, i) => Math.abs(value - expected[i])));
}
try {
  const runtime = [JSON.stringify([controller.manifest(dagMl)]), JSON.stringify(envelope), controller.callback, undefined];
  let refusal;
  if (isJoint) {
    assert.throws(() => dagMl.execute_nested_response_stack_selection_json(JSON.stringify(request),
      JSON.stringify([...responseNames].reverse()), ...runtime), error => {
      const message = String(error);
      refusal = { operation: "fit", case: "reordered response names", message };
      return /differ from the declared responses/.test(message);
    });
  }
  const selection = JSON.parse(isJoint
    ? dagMl.execute_nested_response_stack_selection_json(JSON.stringify(request), JSON.stringify(responseNames), ...runtime)
    : dagMl.execute_nested_stack_selection_json(JSON.stringify(request), ...runtime));
  const fitted = refitMethodsNestedStack({ methods, request, selection, responseNames,
    resolveTrainingFeatures: ({ sampleIds }) => rowsFrom(x, sampleIds),
    metaSteps: [{ class: "n4m:models.regularized.ridge", params: { alpha: 1e-6, scale_x: false } }],
  });
  try {
    const resolveQuery = ({ sampleIds }) => rowsFrom(query, sampleIds);
    const final = fitted.predict(queryIds, resolveQuery);
    const prediction = isJoint ? Array.from({ length: final.rows }, (_, index) =>
      Array.from(final.data.subarray(index * final.cols, (index + 1) * final.cols))) : Array.from(final.data);
    const base = fitted.predictBase(queryIds, resolveQuery);
    const baseHeldout = Array.from({ length: base.rows }, (_, index) =>
      Array.from(base.data.subarray(index * base.cols, (index + 1) * base.cols)));
    const errors = {
      oof: maxError(selection.calibration.features.values.flat(), receipt.legacy_oof.flat()),
      base_heldout: maxError(baseHeldout.flat(), receipt.legacy_base_heldout.flat()),
      heldout: maxError(prediction.flat(), receipt.legacy_q_prediction.flat()),
    };
    for (const [key, error] of Object.entries(errors)) assert.ok(error <= 1e-8, `${key}: ${error}`);
    const plsId = request.branches[1].target_node;
    const actualChoice = selection.branches[plsId].full_fit.decision.selected_candidate_id;
    assert.equal(actualChoice, receipt.selection.branches[plsId].full_fit.decision.selected_candidate_id);
    writeFileSync(outputPath, JSON.stringify({ ...receipt, route: "node_wasm", request, selection,
      base_heldout: baseHeldout, q_prediction: prediction, errors, expected_refusal: refusal }, null, 2) + "\n");
    console.log("WASM full MomentStack", errors);
  } finally { fitted.close(); }
} finally { controller.close(); }
