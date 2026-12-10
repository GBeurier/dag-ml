/** Model-free Methods procedures on raw input for DAG-ML's synchronous WASM ABI.
 *
 * The WASM counterpart of the R and Octave procedure-chart profiles
 * (docs/contracts/initial-full-refit-v1.md, "Model-free procedures on raw
 * input"). A `chart` node fits nothing: each NodeTask.terminal_procedures
 * request runs one admitted Methods generic procedure on the raw rows of one
 * host-owned source, joined to the task's data view by sample ID. The host
 * returns the native result entries, in native order and with their native
 * kind (Methods `NativeProcedure.runTyped`), as NodeResult.procedure_results,
 * plus a passthrough `x_out` data handle.
 * It emits no fit, artifact, prediction or target. DAG-ML owns admission,
 * schedule, digests, package and record; Methods computes every number.
 *
 * With `targets` and `paired` sources (and `manifest(dagMl, inputPorts)`), a
 * procedure may bind the Methods input roles `y` (the targets of its own
 * rows) and the row-paired signed int64 roles `labels`, `groups`, and `fold_ids`, each from a
 * `sample_metadata` port whose view rows must equal the procedure rows in
 * order. Values are joined by sample ID; int64 operands stay BigInt64Array
 * from the host source to Methods (DAG-ML
 * `execute_initial_full_refit_with_procedure_references_json` supplies the
 * role inputs' identities).
 */

export const N4M_PROCEDURE_REPRESENTATION = "n4m_procedure_result";
export const N4M_PROCEDURE_CHART_CONTROLLER_ID = "controller:methods.wasm.diagnostic-chart";

const SAFE_INTEGER = BigInt(Number.MAX_SAFE_INTEGER);
const REQUEST_KEYS = ["port_name", "operator", "input_port", "params", "role_inputs"];
// The input roles this host routes: the target and the row-paired operands.
const PAIRED_ROLES = ["labels", "groups", "fold_ids"];
const PAIRED_DOMAIN = "paired_target_domain";
const ROUTED_ROLES = ["axis", "y", "target_domain", PAIRED_DOMAIN, ...PAIRED_ROLES];

function requireCondition(condition, message) {
  if (!condition) throw new Error(message);
}

// DAG-ML identifiers hold at most 128 UTF-8 bytes; a longer lineage id becomes its digest.
function lineageId(parts, digest) {
  const id = parts.join(":");
  if (new TextEncoder().encode(id).length <= 128) return id;
  requireCondition(typeof digest === "function",
    "A lineage identifier over 128 bytes needs the synchronous SHA-256 `digest` option");
  const hex = digest(new TextEncoder().encode(JSON.stringify(parts)));
  requireCondition(typeof hex === "string" && /^[0-9a-f]{64}$/.test(hex), "Synchronous SHA-256 required");
  return `${parts[0]}:${hex}`;
}

function sampleIds(value, label) {
  requireCondition(Array.isArray(value) && value.length > 0 &&
    value.every(id => typeof id === "string" && id.length > 0) &&
    new Set(value).size === value.length, label + " needs unique nonempty sample IDs");
  return value;
}

/**
 * Identity of the loaded Methods WASM runtime:
 * `n4m-abi-<abi>+methods-<version>+rev.<revision>+lib-sha256.<n4m.wasm digest>`,
 * the same form as the Python and R hosts. `wasmSha256` is the SHA-256 of the
 * n4m.wasm bytes this host instantiated; only the host knows them.
 */
export function n4mWasmRuntimeIdentity(methods, wasmSha256) {
  requireCondition(typeof wasmSha256 === "string" && /^[0-9a-f]{64}$/.test(wasmSha256),
    "The loaded n4m.wasm needs its lowercase SHA-256");
  requireCondition(typeof methods?.gitRevision === "function" && typeof methods?.version === "function" &&
    typeof methods?.abiVersion === "function", "A loaded Methods WASM module with gitRevision() is required");
  const revision = methods.gitRevision();
  const abi = Array.from(methods.abiVersion()).join(".");
  const version = methods.version();
  requireCondition(/^[0-9a-f]{40}$/.test(revision) && typeof version === "string" && version.length > 0,
    "The loaded Methods WASM module does not report its version and git revision");
  return { abi, version, revision, wasm_sha256: wasmSha256,
    controller_version: `n4m-abi-${abi}+methods-${version}+rev.${revision}+lib-sha256.${wasmSha256}` };
}

// JSON parameters reach Methods with their manifest type and no coercion.
function checkedParams(entry, params) {
  requireCondition(params !== null && typeof params === "object" && !Array.isArray(params),
    "Procedure params must be an object");
  const types = new Map(entry.params.map(param => [param.name, param.type]));
  const integer = value => Number.isSafeInteger(value);
  const valid = {
    int: integer,
    double: value => typeof value === "number",
    bool: value => typeof value === "boolean",
    enum: value => typeof value === "string",
    int_array: value => Array.isArray(value) && value.every(integer),
    double_array: value => Array.isArray(value) && value.every(item => typeof item === "number"),
  };
  for (const [name, value] of Object.entries(params)) {
    requireCondition(types.has(name), `Unknown Methods parameter '${name}' for ${entry.method_id}`);
    const check = valid[types.get(name)];
    requireCondition(check !== undefined && check(value),
      `Methods parameter '${name}' of ${entry.method_id} is not a JSON ${types.get(name)}`);
  }
  return structuredClone(params);
}

/** Wire form of the typed entries of `NativeProcedure.runTyped`, in native order. */
function wireOutputs(entries) {
  return entries.map(({ name, kind, value }) => {
    if (kind === "double_matrix") {
      const { data, rows, cols } = value;
      return { kind, name, rows, cols, values: Array.from({ length: rows },
        (_, row) => Array.from(data.subarray(row * cols, (row + 1) * cols))) };
    }
    if (kind === "scalar") return { kind, name, value };
    if (kind === "int_vector" || kind === "int64_vector" || kind === "string_vector") {
      return { kind, name, values: Array.from(value) };
    }
    throw new Error(`Methods result entry '${name}' has no typed procedure kind`);
  });
}

/**
 * Run one admitted Methods generic procedure on host rows and return its typed
 * entries in native order: doubles as JS numbers (`-0`, NaN and infinities
 * kept), int64 values as BigInt. `admitted` lists the `n4m:<method_id>`
 * references of the signed controller manifest. Only `X` is sent.
 */
export function runN4mProcedure(methods, admitted, request, matrix) {
  requireCondition(typeof request?.operator === "string" && Array.isArray(admitted) &&
    admitted.includes(request.operator), "Undeclared procedure, port or input");
  const methodId = request.operator.slice("n4m:".length);
  const entry = methods.manifest().methods.find(method => method.method_id === methodId);
  requireCondition(entry?.kind === "procedure" && entry.roles.includes("generic"),
    `Not a Methods generic procedure: ${methodId}`);
  requireCondition(matrix && matrix.data instanceof Float64Array && Number.isSafeInteger(matrix.rows) &&
    Number.isSafeInteger(matrix.cols) && matrix.rows > 0 && matrix.cols > 0 &&
    matrix.data.length === matrix.rows * matrix.cols, "Procedure rows need a row-major Float64Array matrix");
  const procedure = new (methods.methodClass(methodId))();
  procedure.params = checkedParams(entry, request.params ?? {});
  return wireOutputs(procedure.runTyped(matrix));
}

/**
 * Run one Methods generic procedure that binds input roles: `y` a row-major
 * Float64Array target matrix of the procedure rows, `labels`/`groups`/`fold_ids`
 * BigInt64Array operands of the procedure rows. `admittedRoles` is the signed
 * manifest's `terminal_procedure_roles`.
 */
export function runN4mRoleProcedure(methods, admittedRoles, request, matrix, { axis, y, target_domain, labels, groups, fold_ids } = {}) {
  const usage = admittedRoles?.[request?.operator];
  requireCondition(usage !== undefined, "Procedure not admitted with input roles");
  const methodId = request.operator.slice("n4m:".length);
  const entry = methods.manifest().methods.find(method => method.method_id === methodId);
  requireCondition(entry?.kind === "procedure" && entry.roles.includes("generic"),
    `Not a Methods generic procedure: ${methodId}`);
  for (const [name, values] of Object.entries({ labels, groups, fold_ids })) {
    requireCondition(values === undefined || (values instanceof BigInt64Array && values.length === matrix.rows),
      `Role ${name} must be one BigInt64Array value per procedure row`);
  }
  const procedure = new (methods.methodClass(methodId))();
  procedure.params = checkedParams(entry, request.params ?? {});
  const inputs = {};
  if (axis !== undefined) inputs.axis = axis;
  if (labels !== undefined) inputs.labels = labels;
  if (groups !== undefined) inputs.groups = groups;
  if (fold_ids !== undefined) inputs.foldIds = fold_ids;
  if (target_domain !== undefined) inputs.XTarget = target_domain;
  return wireOutputs(procedure.runTyped(matrix, y, inputs));
}

function f64Json(value) {
  if (Number.isNaN(value)) return "\"NaN\"";
  if (value === Infinity) return "\"Infinity\"";
  if (value === -Infinity) return "\"-Infinity\"";
  return Object.is(value, -0) ? "-0.0" : JSON.stringify(value);
}

/** Exact NodeResult wire text of typed outputs: `-0.0`, NaN/Infinity tokens, int64 beyond 2^53 - 1 as text. */
export function n4mProcedureOutputsJson(outputs) {
  return "[" + outputs.map(output => {
    const head = `{"kind":${JSON.stringify(output.kind)},"name":${JSON.stringify(output.name)}`;
    if (output.kind === "scalar") return `${head},"value":${f64Json(output.value)}}`;
    if (output.kind === "double_matrix") {
      return `${head},"rows":${output.rows},"cols":${output.cols},"values":[` +
        output.values.map(row => "[" + row.map(f64Json).join(",") + "]").join(",") + "]}";
    }
    if (output.kind === "int64_vector") {
      return `${head},"values":[` + output.values.map(value => BigInt(value) <= SAFE_INTEGER &&
        BigInt(value) >= -SAFE_INTEGER ? String(value) : JSON.stringify(String(value))).join(",") + "]}";
    }
    requireCondition(output.kind !== "string_vector" || output.values.every(value => !value.includes("\u0000")),
      "Procedure strings cannot contain NUL");
    return `${head},"values":${JSON.stringify(output.values)}}`;
  }).join(",") + "]";
}

/**
 * The procedure-chart host. Construct after `await methods.loadModule()` with
 * one raw source `{sourceId, sampleIds, matrix}` (row-major Float64Array; any
 * value, non-finite included, reaches Methods unchanged).
 */
export class N4mWasmProcedureChartController {
  /** @param {import("./n4m_procedure_chart.d.ts").ProcedureChartOptions} options */
  constructor({ methods, wasmSha256, source, controllerId = N4M_PROCEDURE_CHART_CONTROLLER_ID, controllerVersion, digest,
    targets, paired, references, referenceProcedures = [], hostProcedures }) {
    requireCondition(typeof methods?.methodClass === "function" && typeof methods?.manifest === "function" &&
      typeof methods?.NativeProcedure?.prototype?.runTyped === "function",
    "A loaded Methods WASM module with typed procedure results (NativeProcedure.runTyped) is required");
    requireCondition(typeof controllerId === "string" && controllerId.length > 0, "Controller identity must be nonempty");
    requireCondition(digest === undefined || typeof digest === "function", "digest must be a synchronous SHA-256 function");
    this.runtime = n4mWasmRuntimeIdentity(methods, wasmSha256);
    this.hostProcedures = new Map();
    if (hostProcedures !== undefined) {
      requireCondition(/^[0-9a-f]{64}$/.test(hostProcedures?.sha256) &&
        hostProcedures.run && typeof hostProcedures.run === "object" && !Array.isArray(hostProcedures.run),
      "Host procedures require the SHA-256 of their executable module and an operator table");
      this.hostProcedures = new Map(Object.entries(hostProcedures.run));
      requireCondition(this.hostProcedures.size > 0 && [...this.hostProcedures].every(([id, run]) =>
        /^n4m:[a-z0-9_]+(?:\.[a-z0-9_]+)+$/.test(id) && typeof run === "function"),
      "Host procedures must declare n4m operator IDs and their synchronous handlers");
      this.runtime.controller_version += `+host-procedures-sha256.${hostProcedures.sha256}`;
    }
    requireCondition(controllerVersion === undefined || controllerVersion === this.runtime.controller_version,
      "Loaded Methods runtime differs from the signed controller version: " +
      `${this.runtime.controller_version} != ${controllerVersion}`);
    requireCondition(source && Object.keys(source).every(key => ["sourceId", "sampleIds", "matrix", "axis"].includes(key)) &&
      typeof source.sourceId === "string" && source.sourceId.length > 0, "Closed raw source {sourceId, sampleIds, matrix, axis?} required");
    const ids = sampleIds(source.sampleIds, "Raw source");
    const { data, rows, cols } = source.matrix ?? {};
    requireCondition(data instanceof Float64Array && rows === ids.length && Number.isSafeInteger(cols) && cols > 0 &&
      data.length === rows * cols, "Raw source shape mismatch");
    this.methods = methods;
    this.digest = digest;
    this.controllerId = controllerId;
    this.controllerVersion = this.runtime.controller_version;
    this.sourceId = source.sourceId;
    this.width = cols;
    this.rows = new Map(ids.map((id, row) => [id, data.slice(row * cols, (row + 1) * cols)]));
    requireCondition(source.axis === undefined || (source.axis instanceof Float64Array &&
      source.axis.length === cols && source.axis.every(Number.isFinite)),
    "The feature axis needs one finite binary64 coordinate per column");
    this.axis = source.axis?.slice();
    // Host-owned targets of the procedure rows (any width), joined by sample ID.
    this.targets = null;
    if (targets !== undefined) {
      const targetIds = sampleIds(targets?.sampleIds, "Targets");
      const { data: y, rows: yRows, cols: yCols } = targets.matrix ?? {};
      requireCondition(y instanceof Float64Array && yRows === targetIds.length && Number.isSafeInteger(yCols) &&
        yCols > 0 && y.length === yRows * yCols, "Targets shape mismatch");
      this.targets = { cols: yCols, rows: new Map(targetIds.map((id, row) => [id, y.slice(row * yCols, (row + 1) * yCols)])) };
    }
    // Host-owned row-paired signed int64 operands (labels, groups), by chart input port.
    this.paired = new Map();
    for (const [port, item] of Object.entries(paired ?? {})) {
      const pairedIds = sampleIds(item?.sampleIds, `Paired source ${port}`);
      requireCondition(port !== "x" && item.values instanceof BigInt64Array && item.values.length === pairedIds.length,
        `Paired source ${port} needs one BigInt64Array value per sample ID`);
      this.paired.set(port, new Map(pairedIds.map((id, row) => [id, item.values[row]])));
    }
    this.references = new Map();
    requireCondition(Array.isArray(referenceProcedures) && referenceProcedures.every(
      operator => typeof operator === "string" && operator.startsWith("n4m:")),
    "Reference procedures must be explicit Methods operator IDs");
    this.referenceProcedures = new Set(referenceProcedures);
    for (const [port, item] of Object.entries(references ?? {})) {
      const referenceIds = sampleIds(item?.sampleIds, `Reference source ${port}`);
      const { data: reference, rows: count, cols: width } = item.matrix ?? {};
      requireCondition(port !== "x" && !this.paired.has(port) && reference instanceof Float64Array &&
        count === referenceIds.length && width === this.width && reference.length === count * width,
      `Reference source ${port} must have distinct rows at the procedure feature width`);
      this.references.set(port, new Map(referenceIds.map((id, row) => [id, reference.slice(row * width, (row + 1) * width)])));
    }
    this.admittedRoles = null;
    this.admitted = null;
    this.buffers = new Map();
    this.calls = [];
    this.nextHandle = 1;
    this.closed = false;
    this.callback = (controllerId, taskJson) => this.invoke(controllerId, taskJson);
  }

  /**
   * The signed chart manifest: the X-only procedures DAG-ML admits from the loaded Methods manifest.
   * With `inputPorts` (the chart node's compiled input ports), it also declares those ports and
   * admits, in `terminal_procedure_roles`, the procedures whose roles are only those this host routes.
   */
  manifest(dagMl, inputPorts) {
    const methods = this.methods.manifest();
    if (this.hostProcedures.size) {
      const conflict = methods.methods.find(entry => this.hostProcedures.has(`n4m:${entry.method_id}`));
      requireCondition(!conflict, `A host procedure cannot replace the registered Methods operator ${conflict?.method_id}`);
    }
    this.admitted = JSON.parse(dagMl.n4m_terminal_procedure_refs_json(JSON.stringify(methods)));
    this.admitted.push(...this.hostProcedures.keys());
    const manifest = {
      controller_id: this.controllerId, controller_version: this.controllerVersion, operator_kind: "chart",
      priority: 0, supported_phases: ["REFIT", "PREDICT"],
      input_ports: [{ cardinality: "one", description: "", kind: "data", name: "x", representation: "tabular_numeric" }],
      output_ports: [
        { cardinality: "one", description: "", kind: "data", name: "x_out", representation: "tabular_numeric" },
        { name: "procedures", kind: "metric", representation: N4M_PROCEDURE_REPRESENTATION, cardinality: "many",
          unit_level: null, alignment_key: null, target_level: null, description: "" },
      ],
      data_requirements: null, capabilities: ["deterministic"], fit_scope: "stateless", rng_policy: "ignores_seed",
      artifact_policy: "host_only", terminal_procedures: [...this.admitted],
    };
    if (inputPorts !== undefined || this.axis !== undefined) {
      const axisOnly = inputPorts === undefined;
      inputPorts ??= manifest.input_ports;
      requireCondition(Array.isArray(inputPorts) && inputPorts.some(port => port?.name === "x"),
        "inputPorts must be the chart's compiled input ports");
      const candidates = JSON.parse(dagMl.n4m_terminal_procedure_role_refs_json(JSON.stringify(methods)));
      this.admittedRoles = Object.fromEntries(Object.entries(candidates)
        .filter(([operator, roles]) => Object.keys(roles).every(role => (axisOnly ? role === "axis" : ROUTED_ROLES.includes(role)) &&
          (role !== PAIRED_DOMAIN || this.references.size > 0) &&
          (role !== "axis" || this.axis !== undefined) &&
          (role !== "target_domain" || this.references.size > 0 && this.referenceProcedures.has(operator)))));
      manifest.input_ports = structuredClone(inputPorts);
      manifest.terminal_procedure_roles = structuredClone(this.admittedRoles);
    }
    dagMl.validate_controller_manifest_json(JSON.stringify(manifest));
    return manifest;
  }

  /** NodeTask JSON in, NodeResult JSON out (REFIT and PREDICT of a chart node only). */
  invoke(controllerId, taskJson) {
    requireCondition(!this.closed, "Controller closed");
    requireCondition(controllerId === this.controllerId && this.admitted !== null,
      "Foreign procedure chart controller, or manifest() was not called");
    const task = JSON.parse(taskJson);
    const node = task.node_plan;
    requireCondition(node?.kind === "chart" && node.controller_id === this.controllerId, "Foreign procedure chart node");
    requireCondition(node.controller_version === this.controllerVersion,
      `Loaded Methods runtime differs from the signed controller version: ${this.controllerVersion} != ${node.controller_version}`);
    requireCondition(task.phase === "REFIT" || task.phase === "PREDICT", "A procedure chart runs in REFIT and PREDICT only");
    const empty = value => value == null || (Array.isArray(value) ? value.length === 0 : Object.keys(value).length === 0);
    requireCondition(Object.values(task.input_handles ?? {}).every(handle => handle?.kind === "data_view") &&
      ["artifact_inputs", "prediction_inputs", "terminal_data_outputs", "data_view_receipts",
        "required_loss_attestations", "residual_targets"].every(key => empty(task[key])),
    "A procedure chart reads its raw input only");
    // One view for `x` and one per requested role port, nothing else.
    const rolePorts = new Set((task.terminal_procedures ?? [])
      .flatMap(request => Object.values(request?.role_inputs ?? {})).filter(port => port !== "x"));
    const viewKeys = Object.keys(task.data_views ?? {}).sort();
    const expectedKeys = ["data:x", ...[...rolePorts].map(port => `data:${port}`)].sort();
    requireCondition(viewKeys.length === expectedKeys.length && viewKeys.every((key, i) => key === expectedKeys[i]),
      rolePorts.size ? "One raw input view and one view per requested role port required" : "One raw input view required");
    const view = task.data_views["data:x"];
    requireCondition(Array.isArray(view.source_ids) && view.source_ids.length === 1 && view.source_ids[0] === this.sourceId &&
      empty(view.columns), "Raw source view mismatch");
    const ids = sampleIds(view.sample_ids, "Raw input view");
    const data = new Float64Array(ids.length * this.width);
    ids.forEach((id, row) => {
      const values = this.rows.get(id);
      requireCondition(values !== undefined, "Unknown raw sample ID");
      data.set(values, row * this.width);
    });
    const matrix = { data, rows: ids.length, cols: this.width };
    const texts = [];
    const procedureResults = (task.terminal_procedures ?? []).map(request => {
      requireCondition(request && typeof request === "object" && Object.keys(request).every(key => REQUEST_KEYS.includes(key)) &&
        request.input_port === "x", "Undeclared procedure, port or input");
      const roles = request.role_inputs ?? {};
      if (Object.keys(roles).length === 0) {
        requireCondition(this.admitted.includes(request.operator), "Undeclared procedure, port or input");
        const run = this.hostProcedures.get(request.operator);
        const outputs = run ? run(request.params ?? {}, matrix, ids) :
          runN4mProcedure(this.methods, this.admitted, request, matrix);
        texts.push(n4mProcedureOutputsJson(outputs));
        return { port_name: request.port_name, sample_ids: ids, outputs: `__N4M_PROCEDURE_OUTPUTS_${texts.length}__` };
      }
      const admitted = this.admittedRoles?.[request.operator];
      requireCondition(admitted !== undefined, "Procedure not admitted with input roles");
      const operands = {};
      const roleSampleIds = {};
      for (const [role, port] of Object.entries(roles)) {
        requireCondition(Object.hasOwn(admitted, role), `Procedure role ${role} is not admitted`);
        if (role === "axis") {
          requireCondition(port === "x" && this.axis !== undefined, "The axis role reads the feature coordinates of input x");
          operands.axis = this.axis;
          continue;
        } else if (role === "y") {
          // The targets of exactly the procedure rows, in their order.
          requireCondition(port === "x" && this.targets !== null, "The target role reads the targets of input x");
          const y = new Float64Array(ids.length * this.targets.cols);
          ids.forEach((id, row) => {
            const values = this.targets.rows.get(id);
            requireCondition(values !== undefined, "No target for a procedure row");
            y.set(values, row * this.targets.cols);
          });
          operands.y = { data: y, rows: ids.length, cols: this.targets.cols };
        } else if (role === "target_domain" || role === PAIRED_DOMAIN) {
          const reference = this.references.get(port);
          const roleView = task.data_views[`data:${port}`];
          requireCondition(reference !== undefined && Array.isArray(roleView.source_ids) &&
            roleView.source_ids.length === 1 && roleView.source_ids[0] === port && empty(roleView.columns),
          "Reference role view mismatch");
          const rows = sampleIds(roleView.sample_ids, "Reference role view");
          const pairedDomain = role === PAIRED_DOMAIN;
          requireCondition(!pairedDomain || rows.length === ids.length && rows.every((id, row) => id === ids[row]),
            "Paired target-domain rows must equal the procedure rows in order");
          const procedureRows = new Set(ids);
          const values = new Float64Array(rows.length * this.width);
          rows.forEach((id, row) => {
            const source = reference.get(id);
            requireCondition(source !== undefined && (pairedDomain || !procedureRows.has(id)),
              pairedDomain ? "Unknown paired target-domain row"
                : "Reference rows must belong to the separate source and differ from the procedure rows");
            values.set(source, row * this.width);
          });
          operands.target_domain = { data: values, rows: rows.length, cols: this.width };
          roleSampleIds[role] = rows;
          continue;
        } else if (PAIRED_ROLES.includes(role)) {
          // One exact int64 value per procedure row, joined by sample ID.
          const source = this.paired.get(port);
          requireCondition(port !== "x" && source !== undefined, "The row-paired role port has no host int64 source");
          const roleView = task.data_views[`data:${port}`];
          requireCondition(Array.isArray(roleView.source_ids) && roleView.source_ids.length === 1 &&
            roleView.source_ids[0] === port && empty(roleView.columns), "Row-paired role view mismatch");
          const rows = sampleIds(roleView.sample_ids, "Row-paired role view");
          requireCondition(rows.length === ids.length && rows.every((id, i) => id === ids[i]),
            "Row-paired role rows differ from the procedure rows");
          const values = new BigInt64Array(ids.length);
          ids.forEach((id, row) => {
            const value = source.get(id);
            requireCondition(value !== undefined, "No row-paired value for a procedure row");
            values[row] = value;
          });
          operands[role] = values;
        } else {
          throw new Error(`Procedure role ${role} is not routed by this host`);
        }
        roleSampleIds[role] = [...ids];
      }
      texts.push(n4mProcedureOutputsJson(runN4mRoleProcedure(this.methods, this.admittedRoles, request, matrix, operands)));
      return { port_name: request.port_name, sample_ids: ids, outputs: `__N4M_PROCEDURE_OUTPUTS_${texts.length}__`,
        ...(Object.keys(roleSampleIds).length ? { role_sample_ids: roleSampleIds } : {}) };
    });
    const handle = { handle: this.nextHandle++, kind: "data", owner_controller: this.controllerId };
    this.buffers.set(handle.handle, { sampleIds: [...ids], matrix });
    this.calls.push({ phase: task.phase, node_id: node.node_id, sample_ids: [...ids],
      procedures: (task.terminal_procedures ?? []).map(request => request.operator) });
    const result = {
      node_id: node.node_id, outputs: { x_out: handle }, predictions: [], regression_targets: [],
      artifacts: [], artifact_handles: {}, procedure_results: procedureResults,
      lineage: {
        record_id: lineageId(["lineage:methods-procedure-chart", task.run_id, node.node_id, task.phase,
          task.variant_id ?? "base"], this.digest),
        run_id: task.run_id, node_id: node.node_id, phase: task.phase, controller_id: this.controllerId,
        controller_version: this.controllerVersion, variant_id: task.variant_id ?? null, fold_id: task.fold_id ?? null,
        branch_path: task.branch_path ?? [], input_lineage: [], artifact_refs: [], params_fingerprint: node.params_fingerprint,
        data_model_shape_fingerprint: null, aggregation_policy_fingerprint: null,
        seed: null, // The DAG-ML WASM bridge injects the exact u64 seed.
        unsafe_flags: [], metrics: {}, loss_attestations: [], early_stopping_records: [],
      },
    };
    let text = JSON.stringify(result);
    texts.forEach((outputs, index) => {
      const token = `"__N4M_PROCEDURE_OUTPUTS_${index + 1}__"`;
      requireCondition(text.split(token).length === 2, "Ambiguous procedure output placeholder");
      text = text.replace(token, () => outputs);
    });
    return text;
  }

  /** Copy of the passthrough `x_out` rows of one invocation. */
  dataOutput(handle) {
    requireCondition(handle?.owner_controller === this.controllerId && handle.kind === "data",
      "Data handle has another owner or kind");
    const entry = this.buffers.get(handle.handle);
    requireCondition(entry !== undefined, "Unknown data handle");
    return { sampleIds: [...entry.sampleIds], matrix: { ...entry.matrix, data: entry.matrix.data.slice() } };
  }

  releaseDataOutput(handle) {
    requireCondition(handle?.owner_controller === this.controllerId && this.buffers.delete(handle.handle),
      "Unknown data handle");
  }

  close() {
    this.closed = true;
    this.buffers.clear();
    this.rows.clear();
  }
}
