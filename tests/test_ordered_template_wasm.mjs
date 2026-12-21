import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const modulePath = process.env.DAG_ML_WASM_PKG;
const cli = process.env.DAG_ML_CLI;
assert.ok(modulePath && isAbsolute(modulePath), 'DAG_ML_WASM_PKG must be an absolute module path');
assert.ok(cli && isAbsolute(cli), 'DAG_ML_CLI must be an absolute executable path');
const moduleUrl = pathToFileURL(modulePath);
const imported = await import(moduleUrl);
const dag = imported.expandTemplate ? imported : imported.default;
assert.equal(typeof dag?.expandTemplate, 'function', 'WASM module must export expandTemplate');
if (typeof dag.initSync === 'function') {
  dag.initSync({ module: readFileSync(new URL('./dag_ml_wasm_bg.wasm', moduleUrl)) });
}
const declarations = readFileSync(new URL('./dag_ml_wasm.d.ts', moduleUrl), 'utf8');
assert.match(declarations, /export function expandTemplate\(input: string, start\?: number(?: \| null)?, stop\?: number(?: \| null)?\): string;/);
const manifest = JSON.parse(dag.contract_manifest_json());
assert.ok(manifest.wasm_exports.includes('expandTemplate'));
assert.ok(manifest.capabilities.includes('expand_ordered_template'));

function cliPage(file, start, stop) {
  const args = ['expand-template', '--input', file];
  if (start !== undefined) args.push('--start', String(start));
  if (stop !== undefined) args.push('--stop', String(stop));
  return execFileSync(cli, args, { encoding: 'utf8' });
}

function assertError(run, code, message) {
  assert.throws(run, (error) => {
    assert.equal(typeof error, 'string', 'expected a structured error descriptor');
    const descriptor = JSON.parse(error);
    assert.equal(descriptor.code, code);
    assert.equal(descriptor.category, code === 'graph_validation' ? 'validation' : 'runtime');
    assert.match(descriptor.message, message);
    return true;
  });
}

const fixture = fileURLToPath(new URL('../examples/fixtures/ordered_template_python_v1.json', import.meta.url));
const request = readFileSync(fixture, 'utf8');
const wasmPage = JSON.parse(dag.expandTemplate(request, 1, 3));
assert.deepEqual(wasmPage, JSON.parse(cliPage(fixture, 1, 3)));
assert.equal(wasmPage.profile, 'ordered-python-v1');
assert.equal(wasmPage.seed, 42);
assert.equal(wasmPage.entropy, 0);
assert.equal(wasmPage.total_count, 4);
assert.deepEqual(wasmPage.variants, [
  { index: 1, value: { z: 0.639426798458, a: 'y' }, choices: [{ _sample_: 0.639426798458 }, { _or_: 'y' }] },
  { index: 2, value: { z: 0.0250107552227, a: 'x' }, choices: [{ _sample_: 0.0250107552227 }, { _or_: 'x' }] },
]);
assert.deepEqual(wasmPage.variants.map(({ value }) => Object.keys(value)), [['z', 'a'], ['z', 'a']]);
assert.deepEqual(JSON.parse(dag.expandTemplate(request)), JSON.parse(cliPage(fixture)));
assert.deepEqual(JSON.parse(dag.expandTemplate(request, 1)).variants.map(({ index }) => index), [1, 2, 3]);
assert.deepEqual(JSON.parse(dag.expandTemplate(request, undefined, 0)).variants, []);
assert.deepEqual(JSON.parse(dag.expandTemplate(request, null, null)), JSON.parse(cliPage(fixture)));

const directory = mkdtempSync(join(tmpdir(), 'dag-template-wasm-'));
try {
  const precision = '{"profile":"ordered-python-v1","template":{"_or_":[1,1.0,9007199254740993,"café"]},"seed":18446744073709551615,"entropy":18446744073709551614}';
  const precisionPath = join(directory, 'precision.json');
  writeFileSync(precisionPath, precision);
  for (const raw of [dag.expandTemplate(precision), cliPage(precisionPath)]) {
    assert.match(raw, /"seed":\s*18446744073709551615[,}]/);
    assert.match(raw, /"value":\s*1,/);
    assert.match(raw, /"value":\s*1\.0,/);
    assert.match(raw, /"value":\s*9007199254740993,/);
    assert.match(raw, /"value":\s*"café",/);
  }
  const entropy = '{"profile":"ordered-python-v1","template":{"_sample_":{"distribution":"uniform","num":1}},"seed":null,"entropy":18446744073709551614}';
  const entropyPath = join(directory, 'entropy.json');
  writeFileSync(entropyPath, entropy);
  for (const raw of [dag.expandTemplate(entropy), cliPage(entropyPath)]) {
    assert.match(raw, /"entropy":\s*18446744073709551614,/);
    assert.match(raw, /"value":\s*0\.199084106919,/);
  }
} finally {
  rmSync(directory, { recursive: true, force: true });
}

assertError(() => dag.expandTemplate('{malformed'), 'graph_validation', /JSON/);
assertError(() => dag.expandTemplate(request.replace('ordered-python-v1', 'unsupported')), 'graph_validation', /Unsupported generator profile/);
assertError(() => dag.expandTemplate(request, 3, 1), 'runtime_validation', /start|stop/);
let coerced = false;
const coercible = { valueOf() { coerced = true; return 1; } };
for (const bound of [-1, 0.5, 2 ** 32, Number.NaN, '1', true, coercible]) {
  assertError(() => dag.expandTemplate(request, bound), 'runtime_validation', /argument `start`/);
  assertError(() => dag.expandTemplate(request, 0, bound), 'runtime_validation', /argument `stop`/);
}
assert.equal(coerced, false, 'ordinal validation must not call JavaScript coercion hooks');
console.log('Ordered WASM template matches the CLI for ordering, ordinals, choice traces, and exact JSON values.');
