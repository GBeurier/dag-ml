import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { isAbsolute } from 'node:path';
import { pathToFileURL } from 'node:url';

const modulePath = process.env.DAG_ML_WASM_PKG;
assert.ok(modulePath && isAbsolute(modulePath), 'DAG_ML_WASM_PKG must be an absolute module path');
const moduleUrl = pathToFileURL(modulePath);
const imported = await import(moduleUrl);
const dag = imported.compile_pipeline_dsl_graph_json ? imported : imported.default;
if (typeof dag.initSync === 'function') {
  const wasmBytes = readFileSync(new URL('./dag_ml_wasm_bg.wasm', moduleUrl));
  dag.initSync({ module: wasmBytes });
}

const fixture = new URL('../examples/pipeline_dsl_shared_branch_terminal.json', import.meta.url);
const graph = JSON.parse(dag.compile_pipeline_dsl_graph_json(readFileSync(fixture, 'utf8')));
const models = graph.nodes.filter((node) => node.kind === 'model');

assert.deepEqual(models.map((node) => node.metadata.dsl_branch), ['z', 'a']);
assert.equal(graph.edges.length, models.length);
const nodes = new Map(graph.nodes.map((node) => [node.id, node]));
for (const [index, operator] of ['SNV', 'MSC'].entries()) {
  const model = models[index];
  assert.equal(model.operator, 'Ridge');
  assert.deepEqual(model.params, { alpha: 1.5 });
  assert.equal(model.metadata.dsl_name, 'shared');
  assert.equal(model.metadata.dsl_branch_mode, 'duplication');
  const incoming = graph.edges.filter((edge) => edge.target.node_id === model.id);
  assert.equal(incoming.length, 1);
  const source = nodes.get(incoming[0].source.node_id);
  assert.equal(source.kind, 'transform');
  assert.equal(source.operator, operator);
  assert.equal(source.metadata.dsl_branch, model.metadata.dsl_branch);
}
