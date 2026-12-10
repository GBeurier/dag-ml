import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { PROCEDURE_RESULTS_CONTENT_TYPES } from './procedure_results.mjs';

test('the JavaScript mirror equals the Rust owner declaration', () => {
  const rust = readFileSync(new URL('../../crates/dag-ml-core/src/artifact_facets.rs', import.meta.url), 'utf8');
  const block = rust.slice(rust.indexOf('pub const PROCEDURE_RESULTS_CONTENT_TYPES'));
  const constants = Object.fromEntries([...rust.matchAll(/pub const (\w+_CONTENT_TYPE): &str = "([^"]+)";/g)]
    .map(([, name, id]) => [name, id]));
  const declared = [...block.slice(0, block.indexOf('];')).matchAll(
    /member: "(\w+)",\s+id: (\w+),\s+version: [\w:]+,\s+kind: ArtifactFacetKind::(\w+),\s+fingerprint_profile: "([^"]+)"/g)]
    .map(([, member, id, kind, profile]) => [member, constants[id], kind.toLowerCase(), profile]);
  assert.equal(declared.length, 5);
  assert.deepEqual(Object.entries(PROCEDURE_RESULTS_CONTENT_TYPES)
    .map(([member, value]) => [member, value.id, value.kind, value.fingerprint_profile]), declared);
  for (const value of Object.values(PROCEDURE_RESULTS_CONTENT_TYPES)) assert.equal(value.version, 1);
  assert.ok(Object.isFrozen(PROCEDURE_RESULTS_CONTENT_TYPES)
    && Object.values(PROCEDURE_RESULTS_CONTENT_TYPES).every(Object.isFrozen));
});

test('the R mirror equals the JavaScript mirror', () => {
  const r = readFileSync(new URL('../r/R/procedure_results.R', import.meta.url), 'utf8');
  const declared = [...r.matchAll(/(\w+) = content\("([^"]+)", (\d+)L, "(\w+)", "([^"]+)"\)/g)]
    .map(([, member, id, version, kind, profile]) => [member, id, Number(version), kind, profile]);
  assert.deepEqual(declared, Object.entries(PROCEDURE_RESULTS_CONTENT_TYPES)
    .map(([member, value]) => [member, value.id, value.version, value.kind, value.fingerprint_profile]));
});
