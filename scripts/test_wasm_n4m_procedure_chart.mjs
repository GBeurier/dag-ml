#!/usr/bin/env node
/** Real Methods procedures on raw input through the WASM chart host: plan, REFIT, record, PREDICT replay.
 *
 * Usage: node scripts/test_wasm_n4m_procedure_chart.mjs <staged dag-ml-wasm package> <Methods JS dist>
 */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const packageDir = path.resolve(process.argv[2]);
const methodsDist = path.resolve(process.argv[3]);
const methods = await import(pathToFileURL(path.join(methodsDist, 'index.js')).href);
await methods.loadModule();
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const wasmSha256 = sha256(fs.readFileSync(path.join(methodsDist, 'n4m.wasm')));
const pkg = JSON.parse(fs.readFileSync(path.join(packageDir, 'package.json'), 'utf8'));
const dagMl = pkg.type === 'module'
  ? await import(pathToFileURL(path.join(packageDir, 'dag_ml_wasm.js')).href)
  : createRequire(import.meta.url)(path.join(packageDir, 'dag_ml_wasm.js'));
if (pkg.type === 'module') dagMl.initSync({ module: fs.readFileSync(path.join(packageDir, 'dag_ml_wasm_bg.wasm')) });
assert.equal(pkg.exports['./n4m-procedure-chart'].import, './n4m_procedure_chart.mjs');
const chart = await import(pathToFileURL(path.join(packageDir, 'n4m_procedure_chart.mjs')).href);
const owner = call => { try { return call(); } catch (error) { throw typeof error === 'string' ? new Error(error) : error; } };

// Wire encoding: signed zero, non-finite tokens and int64 beyond 2^53 - 1 keep their exact value.
assert.equal(chart.n4mProcedureOutputsJson([
  { kind: 'scalar', name: 'z', value: -0 },
  { kind: 'double_matrix', name: 'm', rows: 1, cols: 3, values: [[NaN, Infinity, -Infinity]] },
  { kind: 'int64_vector', name: 'i', values: [1n, 9007199254740993n] },
]), '[{"kind":"scalar","name":"z","value":-0.0},{"kind":"double_matrix","name":"m","rows":1,"cols":3,'
  + '"values":[["NaN","Infinity","-Infinity"]]},{"kind":"int64_vector","name":"i","values":[1,"9007199254740993"]}]');

// The shared recipe (integer-valued double parameters) signed for this Methods runtime.
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const fixture = JSON.parse(fs.readFileSync(path.join(root, 'examples/fixtures/training/explicit_phase_chart_recipe.v1.json'), 'utf8'));
const controllerId = chart.N4M_PROCEDURE_CHART_CONTROLLER_ID;
// The exact DSL text with only its controller id replaced: a JavaScript round trip would retype 0.0 and 1.0.
const fixtureController = JSON.stringify(JSON.parse(fixture.dsl_json).steps[0].metadata.controller_id);
assert.equal(fixture.dsl_json.split(fixtureController).length, 2);
const dslJson = fixture.dsl_json.split(fixtureController).join(JSON.stringify(controllerId));
assert.equal(JSON.parse(dslJson).steps[0].metadata.controller_id, controllerId);
const ids = fixture.training_sample_ids;
const rows = [[0.5, 2, 1], [1.5, -1, 3], [NaN, 4, 2]];
const source = { sourceId: 'x', sampleIds: ids, matrix: { data: Float64Array.from(rows.flat()), rows: 3, cols: 3 } };
const host = new chart.N4mWasmProcedureChartController({ methods, wasmSha256, source, digest: sha256 });
const manifestsJson = JSON.stringify([host.manifest(dagMl)]);
assert.equal(host.controllerVersion, chart.n4mWasmRuntimeIdentity(methods, wasmSha256).controller_version);
const envelopeJson = JSON.stringify(fixture.envelope);
const planJson = owner(() => dagMl.build_explicit_phase_plan_json(dslJson, envelopeJson, manifestsJson, 'REFIT',
  JSON.stringify(ids)));
assert.ok(planJson.includes('"probabilities":[0.1,0.0,1.0,-0.0]'), 'the plan keeps the typed recipe numbers');
assert.throws(() => owner(() => dagMl.build_explicit_phase_plan_json(dslJson, envelopeJson, manifestsJson, 'REFIT')),
  /REFIT requires explicit training_sample_ids/);
assert.throws(() => owner(() => dagMl.build_explicit_phase_plan_json(dslJson, envelopeJson, manifestsJson, 'FIT_CV',
  JSON.stringify(ids))), /must be REFIT or PREDICT/);

const plan = JSON.parse(planJson);
const outcome = JSON.parse(owner(() => dagMl.execute_initial_full_refit_json(planJson, manifestsJson, envelopeJson,
  JSON.stringify(ids), 'package:test.procedure-chart', `run:${JSON.parse(dslJson).id}:REFIT:in-process`,
  String(plan.campaign.root_seed), host.callback)));
const recordJson = outcome.procedure_record_json;
const packageJson = outcome.initial_full_refit_package_json;
owner(() => dagMl.validate_initial_full_refit_procedure_record_json(recordJson, packageJson));
const record = JSON.parse(recordJson);
const [result] = record.procedure_results;
const request = { operator: 'n4m:utilities.finite_column_quantiles', params: { probabilities: [0.1, 0, 1, -0] } };
const direct = JSON.parse(chart.n4mProcedureOutputsJson(chart.runN4mProcedure(methods, host.admitted, request,
  source.matrix)));
assert.deepEqual(result.outputs, direct, 'the DAG REFIT record equals a direct Methods call');
assert.deepEqual(host.calls, [{ phase: 'REFIT', node_id: 'chart:diagnostic', sample_ids: ids,
  procedures: ['n4m:utilities.finite_column_quantiles'] }]);
assert.equal(JSON.parse(packageJson).artifacts.length, 0, 'a procedure chart publishes no fitted state');

// Fit-free PREDICT replay on the same cohort, with a lineage id beyond 128 bytes bounded by its digest.
const cohort = { role: 'inference', relations: fixture.envelope.coordinator_relations, target_names: ['y'],
  data_content_fingerprint: fixture.envelope.data_content_fingerprint, target_content_fingerprint: null };
const predictEnvelope = owner(() => dagMl.initial_full_refit_predict_envelope_json(packageJson, JSON.stringify(cohort)));
const longRunId = `run:${'p'.repeat(100)}:PREDICT`;
const replay = JSON.parse(owner(() => dagMl.replay_initial_full_refit_json(packageJson, predictEnvelope,
  JSON.stringify(JSON.parse(packageJson).procedure_outputs.map(output => output.output_id)), '{}', longRunId,
  host.callback)));
const [replayed] = replay.replay_outcome.procedure_results;
assert.equal(replayed.phase, 'PREDICT');
assert.deepEqual([...replayed.sample_ids].sort(), [...ids].sort());

// Host refusals on a captured task.
const tasks = [];
const recording = new chart.N4mWasmProcedureChartController({ methods, wasmSha256, source });
recording.manifest(dagMl);
owner(() => dagMl.execute_initial_full_refit_json(planJson, manifestsJson, envelopeJson, JSON.stringify(ids),
  'package:test.capture', 'run:test.capture', '7', (id, task) => { tasks.push(task); return recording.invoke(id, task); }));
const send = mutate => () => { const task = JSON.parse(tasks[0]); mutate(task); return recording.invoke(controllerId, JSON.stringify(task)); };
assert.throws(send(task => { task.phase = 'FIT_CV'; }), /REFIT and PREDICT only/);
assert.throws(send(task => { task.node_plan.kind = 'model'; }), /Foreign procedure chart node/);
assert.throws(send(task => { Object.values(task.data_views)[0].sample_ids[0] = 'sample:unknown'; }), /Unknown raw sample ID/);
assert.throws(send(task => { task.terminal_procedures[0].input_port = 'x_out'; }), /Undeclared procedure, port or input/);
assert.throws(send(task => { task.terminal_procedures[0].params.probabilities = ['0.5']; }), /is not a JSON double_array/);
assert.throws(send(task => { task.artifact_inputs = { 'artifact:any': {} }; }), /raw input only/);
assert.throws(send(task => { task.run_id = `run:${'q'.repeat(120)}`; }), /needs the synchronous SHA-256/);
assert.throws(() => new chart.N4mWasmProcedureChartController({ methods, wasmSha256, source,
  controllerVersion: host.controllerVersion.replace(wasmSha256, '0'.repeat(64)) }), /Loaded Methods runtime differs/);
// The host reads typed results only through the Methods owner reader, never through the result C ABI.
assert.throws(() => new chart.N4mWasmProcedureChartController({ methods: { ...methods, NativeProcedure: class {} },
  wasmSha256, source }), /typed procedure results \(NativeProcedure.runTyped\)/);
for (const controller of [host, recording]) controller.close();
// A host adapter can route a public Methods API outside the generic procedure registry.
const summaryId = 'n4m:diagnostics.preflight_qualification';
const summary = (params, X, sampleIds) => {
  assert.deepEqual(sampleIds, ids);
  const column = Float64Array.from({ length: X.rows }, (_, row) => X.data[row * X.cols]);
  const values = methods.preflightSummary(column, Uint8Array.from(params.valid));
  return [{ name: 'summary', kind: 'double_matrix', rows: 1, cols: values.length, values: [Array.from(values)] }];
};
const hostProcedures = { sha256: sha256(fs.readFileSync(fileURLToPath(import.meta.url))), run: { [summaryId]: summary } };
const adapted = new chart.N4mWasmProcedureChartController({ methods, wasmSha256, source, digest: sha256, hostProcedures });
const adaptedDsl = JSON.parse(dslJson);
adaptedDsl.steps[0].terminal_procedures = [
  { name: 'summary', operator: summaryId, input_port: 'x', params: { valid: [1, 1, 0] } },
];
const adaptedManifest = JSON.stringify([adapted.manifest(dagMl)]);
const adaptedPlan = owner(() => dagMl.build_explicit_phase_plan_json(JSON.stringify(adaptedDsl),
  envelopeJson, adaptedManifest, 'REFIT', JSON.stringify(ids)));
const adaptedRun = JSON.parse(owner(() => dagMl.execute_initial_full_refit_json(adaptedPlan, adaptedManifest,
  envelopeJson, JSON.stringify(ids), 'package:test.typed-host-summary', 'run:test.typed-host-summary', '7', adapted.callback)));
const adaptedRecord = adaptedRun.procedure_record_json;
owner(() => dagMl.validate_initial_full_refit_procedure_record_json(adaptedRecord, adaptedRun.initial_full_refit_package_json));
assert.deepEqual(JSON.parse(adaptedRecord).procedure_results[0].outputs,
  JSON.parse(chart.n4mProcedureOutputsJson(summary({ valid: [1, 1, 0] }, source.matrix, ids))));
const adaptedPackage = adaptedRun.initial_full_refit_package_json;
const adaptedEnvelope = owner(() => dagMl.initial_full_refit_predict_envelope_json(adaptedPackage, JSON.stringify(cohort)));
const replayedSummary = JSON.parse(owner(() => dagMl.replay_initial_full_refit_json(adaptedPackage, adaptedEnvelope,
  JSON.stringify(JSON.parse(adaptedPackage).procedure_outputs.map(output => output.output_id)), '{}',
  'run:test.typed-host-summary:PREDICT', adapted.callback)));
assert.deepEqual(replayedSummary.replay_outcome.procedure_results[0].outputs,
  JSON.parse(adaptedRecord).procedure_results[0].outputs);
assert.throws(() => new chart.N4mWasmProcedureChartController({ methods, wasmSha256, source, hostProcedures: {
  ...hostProcedures, sha256: '0'.repeat(64),
}, controllerVersion: adapted.controllerVersion }), /signed controller version/);
const duplicate = new chart.N4mWasmProcedureChartController({ methods, wasmSha256, source, hostProcedures: {
  ...hostProcedures, run: { 'n4m:utilities.finite_column_quantiles': summary },
} });
assert.throws(() => duplicate.manifest(dagMl), /cannot replace the registered Methods operator/);
adapted.close();
duplicate.close();

console.log('WASM n4m procedure chart: plan, REFIT record, PREDICT replay and refusals passed');
