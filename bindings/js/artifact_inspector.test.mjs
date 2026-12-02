import assert from 'node:assert/strict';
import test from 'node:test';
import { inspectDagMlArtifact } from './artifact_inspector.mjs';
const bytes = (value) => new TextEncoder().encode(JSON.stringify(value));
const artifact = (id, version) => ({
  id: 'test',
  owner: 'dag-ml',
  content_type: { id, version },
});
test('stored score context is preserved without aggregation or metric recomputation', () => {
  const score = {
    schema_version: 2,
    selection_metric: 'rmse',
    reports: [
      {
        metrics: { rmse: 0.4 },
        partition: 'validation',
        fold_id: 'avg',
        level: 'sample',
        target_names: ['protein'],
        variant_id: 'v1',
      },
      {
        metrics: { rmse: 0.1 },
        partition: 'test',
        fold_id: null,
        level: 'group',
        target_names: ['water'],
        variant_id: 'v2',
      },
    ],
  };
  const preview = inspectDagMlArtifact(
    bytes(score),
    artifact('dagml.score_set', 2),
  );
  assert.equal(preview.status, 'not_evaluated');
  assert.deepEqual(
    preview.tables[0].rows.map((row) => row.slice(0, 6)),
    [
      ['rmse', 0.4, 'validation', 'avg', 'sample', '["protein"]'],
      ['rmse', 0.1, 'test', null, 'group', '["water"]'],
    ],
  );
  assert.match(preview.detail, /without recalculation/);
});
test('recipe projection preserves graph parameters and branches and refuses unsupported schemas', () => {
  const graph = {
    id: 'recipe',
    nodes: [
      { id: 'a', kind: 'model', operator: 'pls', params: { n_components: 4 } },
    ],
    edges: [],
  };
  const preview = inspectDagMlArtifact(
    bytes(graph),
    artifact('dagml.graph_spec', 1),
  );
  assert.deepEqual(preview.graph, graph);
  assert.equal(preview.tables[0].rows[0][3], '{"n_components":4}');
  assert.throws(
    () => inspectDagMlArtifact(bytes(graph), artifact('dagml.graph_spec', 2)),
    /Unsupported/,
  );
  assert.throws(
    () => inspectDagMlArtifact(bytes([]), artifact('dagml.graph_spec', 1)),
    /JSON object/,
  );
});

test('preview retains distinct uint64 identities and seed tokens', () => {
  const raw =
    '{"nodes":[{"id":"9007199254740993","params":{"seed":18446744073709551615,"ids":[9007199254740992,9007199254740993]}}]}';
  const preview = inspectDagMlArtifact(
    new TextEncoder().encode(raw),
    artifact('dagml.graph_spec', 1),
  );
  assert.deepEqual(preview.graph.nodes[0].params, {
    seed: '18446744073709551615',
    ids: ['9007199254740992', '9007199254740993'],
  });
});
