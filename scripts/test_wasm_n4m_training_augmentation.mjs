#!/usr/bin/env node
/** Execute fold-local Methods augmentation through the WASM DAG scheduler. */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const [dagRoot, methodsRoot, adapter = join(dagRoot, "n4m_estimator_controller.mjs")] = process.argv.slice(2);
const dag = await import(pathToFileURL(join(dagRoot,"dag_ml_wasm.js")));
dag.initSync({module: await readFile(join(dagRoot,"dag_ml_wasm_bg.wasm"))});
const methods = await import(pathToFileURL(join(methodsRoot,"index.js")));
await methods.loadModule();
const { N4mWasmEstimatorControllers } = await import(pathToFileURL(adapter));
const json=JSON.stringify, digest = value => createHash("sha256").update(value).digest("hex");
const hash = value => digest(json(value));
// The population shared with the Rust native augmenter node (cross-binding fixture).
const shared=JSON.parse(await readFile(join(dirname(fileURLToPath(import.meta.url)),
  "../examples/fixtures/augmentation/append_population.v1.json"),"utf8"));
const {sample_ids:sampleIds, x:X, y:Y}=shared;
const targetNames=["y"], sourceId="spectra", seed=19;
const index=new Map(sampleIds.map((id,i)=>[id,i]));
const dense = values => ({data:Float64Array.from(values.flat()),rows:values.length,cols:values[0].length});
const select=(data,ids)=>ids.map(id=>data[index.get(id)]);
const plan={id:"io:augmentation-fixture",output_representation:"tabular_numeric",issues:[],steps:[{
 kind:"materialize",source_id:sourceId,adapter_id:null,input_representation:null,output_representation:"tabular_numeric",
 fit_scope:"stateless",requires_user_choice:false,metadata:{output:"port:X"},
}]};
const relations={records:sampleIds.map(id=>({observation_id:`obs:${id}`,sample_id:id,target_id:`target:${id}`,
 source_id:sourceId,group_id:null,origin_sample_id:null,is_augmented:false}))};
const env={schema_version:1,schema_fingerprint:hash({id:sourceId,features:3}),
 plan_fingerprint:hash(plan),relation_fingerprint:dag.sample_relation_set_fingerprint_json(json(relations)),
 plan,coordinator_relations:relations,data_content_fingerprint:hash(X),target_content_fingerprint:hash(Y),metadata:{}};
const node="model:ridge", binding={node_id:node,input_name:"x",request_id:plan.id,
 schema_fingerprint:env.schema_fingerprint,plan_fingerprint:env.plan_fingerprint,relation_fingerprint:env.relation_fingerprint,
 output_representation:"tabular_numeric",feature_set_id:"x",source_ids:[sourceId],require_relations:true,
 view_policy:{fit_partition:"fold_train",predict_partition:"fold_validation",include_augmented_train:false,include_augmented_validation:false,
 include_excluded:false,require_sample_ids:true},metadata:{}};
const folds={id:"outer",sample_ids:sampleIds,sample_groups:{},folds:shared.folds.map(fold=>({...fold,metadata:{}}))};
const receipts=[];
const controller = new N4mWasmEstimatorControllers({methods,dagMl:dag,digest,targetNames,
 resolveFeatures: ({view})=>({sampleIds:view.sample_ids,matrix:dense(select(X,view.sample_ids))}),
 resolveTargets: ({sampleIds:ids})=>({sampleIds:ids,matrix:dense(select(Y,ids))}),
 onTrainingAugmentation: report=>receipts.push(report)});
const training=shared.augmenter;
const learner={method_id:shared.learner.method_id,...shared.learner.params};
const owner="controller:n4m.regressor";
assert.throws(() => controller.planned({controller_id:owner,params:{...learner,
  train_augmentation:{...training,params:{alpha:0.65}}}}),/recorded nonnegative seed/);
function compile(foldSet) {
  const compiled=JSON.parse(dag.compile_pipeline_dsl_artifact_with_controllers_json(json({
    id:"dsl:augmentation-fixture",input:{name:"x",representation:"tabular_numeric"},
    campaign_id:"campaign:augmentation-fixture",root_seed:seed,data_bindings:[binding],
    ...(foldSet && {split_invocation:{id:"split:augmentation-fixture",controller_id:null,params:{},fold_set:foldSet}}),
    steps:[{id:node,kind:"model",operator:"n4m:models.regularized.ridge",
      params:{...learner,train_augmentation:training}}],
  }),json(controller.manifests)));
  return dag.build_execution_plan_json("plan:augmentation-fixture",json(compiled.graph),
    json(compiled.campaign_template),json(controller.manifests));
}
const built=compile(folds);
const parsed=JSON.parse(built);
const variant=parsed.variants[0].id ?? parsed.variants[0].variant_id;
const execute = phase => JSON.parse(dag.execute_execution_plan_phase_with_envelope_json(built,json(controller.manifests),json(env),
  variant,`run:augmentation-fixture:${phase}`,String(seed),phase,controller.callback));
const modelParams=shared.learner.params;
try {
  const result=execute("FIT_CV");
  assert.equal(receipts.length,3);
  for (const receipt of receipts) {
    const fold=folds.folds.find(fold=>fold.fold_id===receipt.foldId);
    assert.deepEqual(receipt.calibrationIds,sampleIds.filter(id=>fold.train_sample_ids.includes(id)));
    assert.deepEqual(receipt.evaluationIds,fold.validation_sample_ids);
    assert.ok(receipt.parentIds.flat().every(id=>receipt.calibrationIds.includes(id)));
    // Same declared append policy, same fitted population as the Rust route.
    const expected=shared.expected[fold.fold_id];
    assert.deepEqual(receipt.parentIds.map(parents=>parents[1]),expected.partners);
    const f64Digest = values => digest(Buffer.from(Float64Array.from(values).buffer));
    assert.equal(f64Digest(receipt.parentWeights.map(weights=>weights[0])), expected.primary_weights_sha256);
    // Bit-identical generated matrices across the Rust and JS bindings.
    assert.equal(f64Digest(receipt.spectra.flat()), expected.generated_x_sha256);
    assert.equal(f64Digest(receipt.targets.flat()), expected.generated_y_sha256);
    const validation=result.node_results.find(row=>row.lineage.fold_id===fold.fold_id)
      .predictions.find(block=>block.partition==="validation");
    assert.deepEqual(validation.sample_ids,fold.validation_sample_ids);
    const Xfit=select(X,receipt.calibrationIds), Yfit=select(Y,receipt.calibrationIds);
    const Xeval=dense(select(X,fold.validation_sample_ids));
    const model=new methods.Ridge(modelParams), unaugmented=new methods.Ridge(modelParams);
    try {
      model.fit(dense([...Xfit,...receipt.spectra]),dense([...Yfit,...receipt.targets]));
      assert.deepEqual(validation.values.flat(), [...model.predict(Xeval).data]);
      validation.values.flat().forEach((value,row)=>
        assert.ok(Math.abs(value-expected.validation_predictions[row])<=1e-12,`${fold.fold_id} row ${row}`));
      unaugmented.fit(dense(Xfit),dense(Yfit));
      assert.notDeepEqual(validation.values.flat(), [...unaugmented.predict(Xeval).data]);
    } finally { model.dispose(); unaugmented.dispose(); }
  }
  const refit=JSON.parse(dag.execute_initial_full_refit_json(compile(),json(controller.manifests),json(env),
    json(sampleIds),"package:augmentation-fixture","run:augmentation-refit",String(seed),controller.callback));
  assert.equal(receipts.length,4);
  assert.equal(receipts[3].phase,"REFIT");
  assert.deepEqual(receipts[3].calibrationIds,sampleIds);
  assert.deepEqual(receipts[3].evaluationIds,[]);
  assert.equal(refit.node_results[0].artifacts.length,1);
} finally {
  controller.close();
}
console.log("Native Mixup was fitted once inside each fold and once at refit. Validation identities and predictions agree.");
