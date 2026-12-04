#!/usr/bin/env node
/** Nested grouped selection in WASM with real Methods JS fits in one worker.
 * Usage: node scripts/test_wasm_nested_selection.mjs <dag-ml-wasm-node-pkg> <methods-js-dist>
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const require = createRequire(import.meta.url);
const dagPkg = path.resolve(process.argv[2]);
const methods = await import(pathToFileURL(path.join(path.resolve(process.argv[3]), "index.js")).href);
await methods.loadModule();
const dagPackage = JSON.parse(fs.readFileSync(path.join(dagPkg, "package.json"), "utf8"));
const dagMl = dagPackage.type === "module"
  ? await import(pathToFileURL(path.join(dagPkg, "dag_ml_wasm.js")).href)
  : require(path.join(dagPkg, "dag_ml_wasm.js"));
if (dagPackage.type === "module") {
  dagMl.initSync({ module: fs.readFileSync(path.join(dagPkg, "dag_ml_wasm_bg.wasm")) });
}
const { N4mWasmRegressionController, prepareLinearRidgeCandidates, prepareLinearRidgeStackRequest, refitMethodsNestedStack } = await import(pathToFileURL(path.join(dagPkg, "n4m_controller.mjs")).href);

const sha = text => createHash("sha256").update(text).digest("hex");
const nodeId = "model:probe";
const method = "n4m:models.pls.pls_regression";
const params = { center_x: true, scale_x: false, center_y: true, scale_y: false };

// 30 samples in 10 groups of 3, two latent directions plus small noise.
let state = 0x2545f4914f6cdd1dn;
const next = () => {
  state = (state * 6364136223846793005n + 1442695040888963407n) & 0xffffffffffffffffn;
  return Number(state >> 11n) / 2 ** 53 - 0.5;
};
const ids = Array.from({ length: 30 }, (_, i) => `sample:${String(i).padStart(2, "0")}`);
const x = new Map(), y0 = new Map();
for (const id of ids) {
  const a = next(), b = next();
  x.set(id, Array.from({ length: 6 }, (_, j) => a * (j + 1) + b * (6 - j) + 0.01 * next()));
  y0.set(id, 2 * a - b + 0.01 * next());
}
const groups = Object.fromEntries(ids.map((id, i) => [id, `group:${Math.floor(i / 3)}`]));

const envelope = {
  schema_version: 1, schema_fingerprint: sha("schema"), plan_fingerprint: sha("plan"),
  relation_fingerprint: null, coordinator_relations: null,
};
const graph = {
  id: "graph:nested", interface: { inputs: [], outputs: [] },
  nodes: [{ id: nodeId, kind: "model", operator: { type: method }, params,
    ports: { inputs: [{ name: "x", kind: "data", representation: "tabular_numeric", cardinality: "one", description: "" }],
      outputs: [{ name: "y_hat", kind: "prediction", representation: null, cardinality: "one", description: "" }] },
    metadata: {}, seed_label: null }],
  edges: [], search_space_fingerprint: null, metadata: {},
};
const campaign = {
  id: "campaign:nested", root_seed: 7,
  data_bindings: { [nodeId]: [{ node_id: nodeId, input_name: "x", request_id: "x",
    schema_fingerprint: envelope.schema_fingerprint, plan_fingerprint: envelope.plan_fingerprint,
    relation_fingerprint: null, output_representation: "tabular_numeric", feature_set_id: "x",
    source_ids: ["nir"], require_relations: false }] },
};
const request = {
  id: "nested", graph, campaign, target_node: nodeId,
  candidates: [1, 2, 3].map(k => ({ candidate_id: `n_components:${String(k).padStart(3, "0")}`,
    params: { n_components: k } })),
  sample_groups: groups, outer: { n_splits: 5 }, inner: { n_splits: 3 }, selection_metric: "rmse",
};
const dense = rows => ({ data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length });

const raw = [[0.2, 0.1, 0.3, 0.5, 0.9, 1.2], [-0.5, 0.4, 0.8, 1.1, 1.2, 1.6]];
const queryIds = raw.map((_, i) => `heldout:${i}`);
const query = new Map(queryIds.map((id, i) => [id, raw[i]]));
const trainFeatures = ({ sampleIds }) => ({ sampleIds, matrix: dense(sampleIds.map(id => x.get(id))) });
const queryFeatures = ({ sampleIds }) => ({ sampleIds, matrix: dense(sampleIds.map(id => query.get(id))) });

function run(y, metrics) {
  const views = [];
  const controller = new N4mWasmRegressionController({
    methods, operators: { [nodeId]: { type: method } },
    resolveFeatures: ({ view, task }) => {
      views.push({ fold: task.fold_id, partition: view.partition, ids: [...view.sample_ids] });
      return { sampleIds: [...view.sample_ids], matrix: dense(view.sample_ids.map(id => x.get(id))) };
    },
    resolveTargets: ({ sampleIds }) => ({ sampleIds: [...sampleIds], matrix: dense(sampleIds.map(id => [y.get(id)])) }),
  });
  try {
    const manifests = [controller.manifest(dagMl)];
    const outcome = JSON.parse(dagMl.execute_nested_selection_json(
      JSON.stringify(request), JSON.stringify(manifests), JSON.stringify(envelope), controller.callback,
      metrics));
    return { outcome, views };
  } finally { controller.close(); }
}

const { outcome, views } = run(y0);
assert.equal(outcome.scopes.length, 5);
assert.equal(outcome.oof.length, 30);
assert.equal(outcome.n_fits, 5 * (3 * 3 + 1));
for (const fold of outcome.outer_fold_set.folds) {
  const held = new Set(fold.validation_sample_ids.map(id => groups[id]));
  assert.ok(fold.train_sample_ids.every(id => !held.has(groups[id])), "a group crosses an outer fold");
}
// Inner views never leave their outer training pool; fit and validation are disjoint.
for (const view of views) {
  const [outer] = view.fold.split(".inner.");
  if (outer === view.fold) continue;
  const pool = outcome.outer_fold_set.folds.find(f => f.fold_id === outer).train_sample_ids;
  assert.ok(view.ids.every(id => pool.includes(id)), "inner view leaves its outer training pool");
}
for (const scope of outcome.scopes) {
  const fold = outcome.outer_fold_set.folds.find(f => f.fold_id === scope.outer_fold_id);
  assert.equal(scope.outer_fold_id, fold.fold_id);
  const best = scope.candidates.reduce((a, b) => (b.score < a.score ? b : a));
  assert.equal(scope.decision.selected_candidate_id, best.candidate_id);
  // Independent reference: the selected recipe fitted directly on the outer pool.
  const k = Number(best.candidate_id.split(":")[1]);
  const model = methods.RolePipeline.fromSteps([{ class: method, params: { ...params, n_components: k } }]);
  try {
    model.fit(dense(fold.train_sample_ids.map(id => x.get(id))), dense(fold.train_sample_ids.map(id => [y0.get(id)])));
    const expected = model.predict(dense(fold.validation_sample_ids.map(id => x.get(id)))).data;
    fold.validation_sample_ids.forEach((id, i) => {
      const row = outcome.oof.find(r => r.sample_id === id);
      assert.equal(row.outer_fold_id, fold.fold_id);
      assert.equal(row.y_true, y0.get(id));
      assert.ok(Math.abs(row.prediction - expected[i]) <= 1e-12 * (1 + Math.abs(expected[i])));
    });
  } finally { model.dispose(); }
}
assert.ok(outcome.model_metrics.rmse < 0.05 && !("r2" in outcome.model_metrics));

// Host metrics decide the selection (Methods RMSE here); DAG-ML keeps the
// comparison and the tie rule (constant metrics tie to the smallest ID).
if (methods.statsRegressionScores) {
  let calls = 0;
  const viaMethods = run(y0, (name, payload) => {
    calls++;
    const { y_true, y_pred } = JSON.parse(payload);
    const s = methods.statsRegressionScores(Float64Array.from(y_true), Float64Array.from(y_pred));
    return name === "mse" ? s.rmse * s.rmse : name === "rmse" ? s.rmse : s.mae;
  }).outcome;
  assert.equal(calls, 5 * 3 + 3);
  viaMethods.scopes.forEach((scope, i) =>
    assert.equal(scope.decision.selected_candidate_id, outcome.scopes[i].decision.selected_candidate_id));
}
const tied = run(y0, () => 1).outcome;
assert.ok(tied.scopes.every(scope => scope.decision.selected_candidate_id === "n_components:001"));
assert.throws(() => run(y0, () => -1), /finite and nonnegative/);

// Outer validation targets never reach their own inner selection.
const shifted = new Map(y0);
for (const id of outcome.outer_fold_set.folds[0].validation_sample_ids) shifted.set(id, y0.get(id) + 100);
const changed = run(shifted).outcome;
assert.deepEqual(changed.scopes[0].candidates, outcome.scopes[0].candidates);
assert.deepEqual(changed.scopes[0].decision, outcome.scopes[0].decision);

// Infeasible plans are refused before any controller call.
let calls = 0;
const refusal = new N4mWasmRegressionController({ methods, operators: { [nodeId]: { type: method } },
  resolveFeatures: () => { calls++; throw new Error("unexpected"); }, resolveTargets: () => { throw new Error("unexpected"); } });
try {
  assert.throws(() => dagMl.execute_nested_selection_json(
    JSON.stringify({ ...request, outer: { n_splits: 11 } }), JSON.stringify([refusal.manifest(dagMl)]),
    JSON.stringify(envelope), refusal.callback, undefined), /GroupKFold|exceeds/);
} finally { refusal.close(); }
assert.equal(calls, 0);
fs.writeSync(1, "WASM nested selection: 5 outer x 3 inner folds, real Methods fits, parity with direct fits\n");

// Two independently tuned branches of a stack share the declared partition.
const ridgeId = "base:ridge";
const ridgeMethod = "n4m:models.regularized.ridge";
const ridgeParams = { center_x: true, center_y: true, scale_x: false };
const ridgeRequest = structuredClone(request);
ridgeRequest.id = "nested-ridge";
ridgeRequest.target_node = ridgeId;
Object.assign(ridgeRequest.graph.nodes[0], {
  id: ridgeId, operator: { type: ridgeMethod }, params: ridgeParams,
});
ridgeRequest.campaign.data_bindings = {
  [ridgeId]: [{ ...campaign.data_bindings[nodeId][0], node_id: ridgeId }],
};
ridgeRequest.candidates = [0.03, 0.3, 3].map((alpha, i) => ({
  candidate_id: `ridge:${i}`, params: { alpha },
}));

const stackController = new N4mWasmRegressionController({
  methods, operators: { [nodeId]: { type: method }, [ridgeId]: { type: ridgeMethod } },
  resolveFeatures: ({ view }) => ({
    sampleIds: [...view.sample_ids], matrix: dense(view.sample_ids.map(id => x.get(id))),
  }),
  resolveTargets: ({ sampleIds }) => ({
    sampleIds: [...sampleIds], matrix: dense(sampleIds.map(id => [y0.get(id)])),
  }),
});
const stackRequest = {
  meta_node: "meta:ridge", target_name: "y", outer_folds: structuredClone(outcome.outer_fold_set),
  branches: [request, ridgeRequest],
};
stackRequest.outer_folds.sample_ids.reverse();
try {
  const result = JSON.parse(dagMl.execute_nested_stack_selection_json(
    JSON.stringify(stackRequest), JSON.stringify([stackController.manifest(dagMl)]),
    JSON.stringify(envelope), stackController.callback, undefined,
  ));
  const { features, targets } = result.calibration;
  assert.deepEqual(features.sample_ids, stackRequest.outer_folds.sample_ids);
  assert.deepEqual(features.columns, ["base:ridge__y", "model:probe__y"]);
  for (const [i, id] of features.sample_ids.entries()) {
    assert.deepEqual(features.values[i], [ridgeId, nodeId].map(producer =>
      result.branches[producer].outer.oof.find(row => row.sample_id === id).prediction));
    assert.deepEqual(targets.values[i], [y0.get(id)]);
  }
  const invalidStack = structuredClone(stackRequest);
  invalidStack.branches[0].graph.nodes.push(invalidStack.branches[0].graph.nodes[0]);
  assert.throws(() => refitMethodsNestedStack({ methods, request: invalidStack, selection: result,
    resolveTrainingFeatures: trainFeatures, metaSteps: [{ class: ridgeMethod, params: { alpha: 0.01 } }],
  }), /one Methods role pipeline node per branch/);
  const fitted = refitMethodsNestedStack({ methods, request: stackRequest, selection: result,
    resolveTrainingFeatures: trainFeatures, metaSteps: [{ class: ridgeMethod, params: { alpha: 0.01, scale_x: false } }],
  });
  try {
    const heldout = Array.from(fitted.predict(queryIds, queryFeatures).data);
    assert.throws(() => fitted.predict(queryIds, request => ({ ...queryFeatures(request),
      sampleIds: [...request.sampleIds].reverse(),
    })), /sample IDs disagree/);
    assert.ok(heldout.every(Number.isFinite));
    fs.writeSync(1, `STACK_PORTABLE_WASM ${JSON.stringify({
      calibration: result.calibration, folds: stackRequest.outer_folds,
      pls_scopes: result.branches[nodeId].outer.scopes,
      ridge_scopes: result.branches[ridgeId].outer.scopes,
      pls_final: result.branches[nodeId].full_fit.decision,
      ridge_final: result.branches[ridgeId].full_fit.decision,
      q_raw: raw.flat(), q_prediction: heldout, x_train: features.sample_ids.map(id => x.get(id)),
    })}\n`);
  } finally { fitted.close(); }
  assert.throws(() => fitted.predict(queryIds, queryFeatures), /closed/);
} finally { stackController.close(); }

// Linear Ridge stack: tune two strict affine views, with a fixed meta strength.
const detrendRequest = structuredClone(ridgeRequest);
const detrendId = "base:ridge_detrend";
detrendRequest.id = "nested-ridge-detrend";
detrendRequest.target_node = detrendId;
const detrendStep = {
  class: "n4m:preprocessing.baselines.detrend", params: { polyorder: 1 },
};
const detrendOperator = {
  type: "N4mRolePipeline",
  steps: [detrendStep, { class: ridgeMethod }],
};
detrendRequest.graph.nodes[0].id = detrendId;
detrendRequest.graph.nodes[0].operator = detrendOperator;
detrendRequest.campaign.data_bindings = {
  [detrendId]: [{ ...campaign.data_bindings[nodeId][0], node_id: detrendId }],
};
const ridgeStackController = new N4mWasmRegressionController({
  methods, operators: { [ridgeId]: { type: ridgeMethod }, [detrendId]: detrendOperator },
  resolveFeatures: ({ view }) => ({
    sampleIds: [...view.sample_ids], matrix: dense(view.sample_ids.map(id => x.get(id))),
  }),
  resolveTargets: ({ sampleIds }) => ({
    sampleIds: [...sampleIds], matrix: dense(sampleIds.map(id => [y0.get(id)])),
  }),
});
const useDefaultGrid = process.argv.includes("--default-grid");
const wideProfile = process.argv.includes("--wide");
const explicitAlias = process.argv.includes("--explicit-alias");
let linearRequest = {
  ...stackRequest,
  branches: [detrendRequest, ridgeRequest],
  scope_overrides: Object.fromEntries(outcome.scopes.map((scope, index) => [scope.outer_fold_id, {
    folds: scope.inner_fold_set,
    candidates: { [ridgeId]: ridgeRequest.candidates.map(candidate => ({
      ...candidate, params: { alpha: candidate.params.alpha * (index + 1) },
    })) },
  }])),
};
if (useDefaultGrid || explicitAlias) {
  const defaultGroups = Object.fromEntries(ids.map(id => [id, id]));
  const outer = structuredClone(stackRequest.outer_folds);
  outer.sample_ids = [...ids];
  outer.sample_groups = defaultGroups;
  if (wideProfile) {
    const wider = row => [...row, ...row.map(value => value ** 2), ...row.map(value => value ** 3)];
    for (const [id, row] of x) x.set(id, wider(row));
    for (const [id, row] of query) query.set(id, wider(row));
  }
  const template = { ...stackRequest, outer_folds: outer, branches: [detrendRequest, ridgeRequest]
    .map(branch => ({ ...branch, sample_groups: defaultGroups })) };
  if (useDefaultGrid) {
    linearRequest = prepareLinearRidgeStackRequest({ methods, dagMl, resolveRawFeatures: trainFeatures, request: template });
  } else {
    const scopes = JSON.parse(dagMl.contiguous_stack_training_scopes_json(JSON.stringify(outer), 3));
    linearRequest = { ...template, scope_overrides: Object.fromEntries(Object.entries(scopes)
      .map(([fold, folds]) => [fold, { folds, candidates: {} }])) };
  }
}
if (process.argv.includes("--full-default-bank")) {
  const bank = [
    [0, []], [8, [11, 2]], [8, [21, 3]], [9, [11, 2, 1]], [9, [21, 3, 1]],
    [9, [11, 2, 2]], [7, [1]], [7, [2]], [18, [1, 4, 2]], [18, [2, 4, 2]],
  ];
  const wide = row => [...row, ...Array.from({ length: 18 }, (_, j) =>
    Math.sin(row[j % row.length] * (j + 1)) + Math.cos(row[(j + 3) % row.length] * (j + 2)))];
  for (const [id, row] of x) x.set(id, wide(row));
  for (const [id, row] of query) query.set(id, wide(row));
  const full = JSON.parse(dagMl.contiguous_stack_folds_json(JSON.stringify(ids), 3));
  const fixedMethod = "n4m:aom_pop.aom_chain_fixed_fit";
  const branches = bank.map(([kind, params], index) => {
    const branch = structuredClone(ridgeRequest);
    const nodeId = `base:aom${String(index).padStart(2, "0")}`;
    branch.id = `strict-ridge-${index}`;
    branch.target_node = nodeId;
    branch.sample_groups = full.sample_groups;
    Object.assign(branch.graph.nodes[0], { id: nodeId, operator: { type: fixedMethod },
      params: { ...ridgeParams, scale_y: false, head: "ridge", op_kinds: [kind],
        param_offsets: [0, params.length], chain_params: params } });
    branch.campaign.data_bindings = { [nodeId]: [{ ...campaign.data_bindings[request.target_node][0], node_id: nodeId }] };
    return branch;
  });
  const bankRequest = prepareLinearRidgeStackRequest({ methods, dagMl, resolveRawFeatures: trainFeatures,
    request: { ...stackRequest, outer_folds: full, branches },
  });
  const operators = Object.fromEntries(branches.map(branch => [branch.target_node, { type: fixedMethod }]));
  const controller = new N4mWasmRegressionController({ methods, operators,
    resolveFeatures: ({ view }) => trainFeatures({ sampleIds: view.sample_ids }),
    resolveTargets: ({ sampleIds }) => ({ sampleIds, matrix: dense(sampleIds.map(id => [y0.get(id)])) }),
  });
  try {
    const selection = JSON.parse(dagMl.execute_nested_stack_selection_json(JSON.stringify(bankRequest),
      JSON.stringify([controller.manifest(dagMl)]), JSON.stringify(envelope), controller.callback, undefined));
    const { features, targets } = selection.calibration;
    const metaId = bankRequest.meta_node;
    const metaRequest = structuredClone(ridgeRequest);
    metaRequest.id = "default-bank-meta";
    metaRequest.target_node = metaId;
    metaRequest.graph.nodes[0].id = metaId;
    metaRequest.sample_groups = full.sample_groups;
    metaRequest.candidates = prepareLinearRidgeCandidates(methods, dense(features.values));
    metaRequest.campaign.data_bindings = { [metaId]: [{ ...campaign.data_bindings[nodeId][0], node_id: metaId }] };
    const byId = new Map(features.sample_ids.map((id, index) => [id, index]));
    const metaController = new N4mWasmRegressionController({ methods, operators: { [metaId]: { type: ridgeMethod } },
      resolveFeatures: ({ view }) => ({ sampleIds: view.sample_ids,
        matrix: dense(view.sample_ids.map(id => features.values[byId.get(id)])) }),
      resolveTargets: ({ sampleIds }) => ({ sampleIds,
        matrix: dense(sampleIds.map(id => targets.values[byId.get(id)])) }),
    });
    let metaSelection;
    try {
      metaSelection = JSON.parse(dagMl.select_parameters_for_full_fit_json(JSON.stringify(metaRequest), JSON.stringify(full),
        JSON.stringify([metaController.manifest(dagMl)]), JSON.stringify(envelope), metaController.callback, undefined));
    } finally { metaController.close(); }
    const metaAlpha = metaRequest.candidates.find(c => c.candidate_id === metaSelection.decision.selected_candidate_id).params.alpha;
    const fitted = refitMethodsNestedStack({ methods, request: bankRequest, selection, resolveTrainingFeatures: trainFeatures,
      metaSteps: [{ class: ridgeMethod, params: { ...ridgeParams, alpha: metaAlpha } }],
    });
    try {
      const heldout = Array.from(fitted.predict(queryIds, queryFeatures).data);
      const compressed = fitted.exportAffine();
      const queryRows = queryIds.map(id => query.get(id));
      const compact = queryRows.map(row => row.reduce((sum, value, i) => sum + value * compressed.coefficients.data[i],
        compressed.intercept.data[0]));
      assert.ok(compact.every((value, i) => Math.abs(value - heldout[i]) <= 1e-10));
      const base = fitted.predictBase(queryIds, queryFeatures);
      const basePredictions = Array.from({ length: base.rows }, (_, index) =>
        Array.from(base.data.subarray(index * base.cols, (index + 1) * base.cols)));
      fs.writeSync(1, `STACK_LINEAR_DEFAULT_BANK ${JSON.stringify({ request: bankRequest, selection, metaSelection,
        metaCandidates: metaRequest.candidates, x_train: features.sample_ids.map(id => x.get(id)),
        q_raw: queryRows, base_heldout: basePredictions, q_prediction: heldout, compressed_q_prediction: compact })}\n`);
    } finally { fitted.close(); }
  } finally { controller.close(); ridgeStackController.close(); }
  process.exit(0);
}
try {
  const result = JSON.parse(dagMl.execute_nested_stack_selection_json(
    JSON.stringify(linearRequest),
    JSON.stringify([ridgeStackController.manifest(dagMl)]),
    JSON.stringify(envelope), ridgeStackController.callback, undefined,
  ));
  const { features, targets } = result.calibration;
  assert.deepEqual(features.columns, ["base:ridge__y", "base:ridge_detrend__y"]);
  const metaId = "meta:ridge";
  const metaRequest = structuredClone(ridgeRequest);
  metaRequest.id = "tune-meta";
  metaRequest.target_node = metaId;
  metaRequest.graph.nodes[0].id = metaId;
  metaRequest.campaign.data_bindings = {
    [metaId]: [{ ...campaign.data_bindings[nodeId][0], node_id: metaId }],
  };
  metaRequest.candidates = [0.001, 0.01, 0.1].map((alpha, i) => ({
    candidate_id: `meta:${i}`, params: { alpha },
  }));
  if (useDefaultGrid) metaRequest.candidates = prepareLinearRidgeCandidates(methods, dense(features.values));
  metaRequest.sample_groups = linearRequest.outer_folds.sample_groups;
  const metaIndex = new Map(features.sample_ids.map((id, i) => [id, i]));
  const metaController = new N4mWasmRegressionController({
    methods, operators: { [metaId]: { type: ridgeMethod } },
    resolveFeatures: ({ view }) => ({
      sampleIds: [...view.sample_ids], matrix: dense(view.sample_ids.map(id => features.values[metaIndex.get(id)])),
    }),
    resolveTargets: ({ sampleIds }) => ({
      sampleIds: [...sampleIds], matrix: dense(sampleIds.map(id => targets.values[metaIndex.get(id)])),
    }),
  });
  let metaSelection;
  try {
    metaSelection = JSON.parse(dagMl.select_parameters_for_full_fit_json(
      JSON.stringify(metaRequest), JSON.stringify(linearRequest.outer_folds),
      JSON.stringify([metaController.manifest(dagMl)]), JSON.stringify(envelope),
      metaController.callback, undefined,
    ));
  } finally { metaController.close(); }
  const selectedMeta = { ...ridgeParams,
    ...metaRequest.candidates.find(c => c.candidate_id === metaSelection.decision.selected_candidate_id).params };
  const fitted = refitMethodsNestedStack({ methods, request: linearRequest, selection: result,
    resolveTrainingFeatures: trainFeatures, metaSteps: [{ class: ridgeMethod, params: selectedMeta }],
  });
  try {
    const heldout = Array.from(fitted.predict(queryIds, queryFeatures).data);
    assert.ok(heldout.every(Number.isFinite));
    const compressed = fitted.exportAffine();
    const queryRows = queryIds.map(id => query.get(id));
    const compact = queryRows.map(row => row.reduce((sum, value, i) => sum + value * compressed.coefficients.data[i],
      compressed.intercept.data[0]));
    assert.ok(compact.every((value, i) => Math.abs(value - heldout[i]) <= 1e-10));
    const grids = Object.fromEntries([['ridge', ridgeId], ['detrend', detrendId]].flatMap(([name, node]) => {
      const scopeCandidates = Object.fromEntries(Object.entries(linearRequest.scope_overrides)
        .filter(([, scope]) => scope.candidates[node]).map(([fold, scope]) => [fold, scope.candidates[node]]));
      const branch = linearRequest.branches.find(branch => branch.target_node === node);
      return [[`${name}_scope_candidates`, scopeCandidates], [`${name}_full_candidates`, branch.candidates]];
    }));
    fs.writeSync(1, `STACK_PORTABLE_WASM ${JSON.stringify({
      model: "linear_ridge_stack", calibration: result.calibration, folds: linearRequest.outer_folds,
      ...grids, ...(useDefaultGrid ? { grid_policy: "raw_centered_trace", meta_candidates: metaRequest.candidates } : {}),
      detrend_scopes: result.branches[detrendId].outer.scopes,
      ridge_scopes: result.branches[ridgeId].outer.scopes,
      detrend_final: result.branches[detrendId].full_fit.decision,
      ridge_final: result.branches[ridgeId].full_fit.decision, meta_selection: metaSelection.decision,
      compressed_q_prediction: compact,
      q_raw: queryRows.flat(), q_prediction: heldout, x_train: features.sample_ids.map(id => x.get(id)),
    })}\n`);
  } finally { fitted.close(); }
} finally { ridgeStackController.close(); }
