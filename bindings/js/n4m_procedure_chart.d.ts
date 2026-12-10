export declare const N4M_PROCEDURE_REPRESENTATION: "n4m_procedure_result";
export declare const N4M_PROCEDURE_CHART_CONTROLLER_ID: "controller:methods.wasm.diagnostic-chart";

export interface HostMatrix {
  data: Float64Array;
  rows: number;
  cols: number;
}
export interface N4mWasmRuntimeIdentity {
  abi: string;
  version: string;
  revision: string;
  wasm_sha256: string;
  /** `n4m-abi-<abi>+methods-<version>+rev.<revision>+lib-sha256.<n4m.wasm digest>` */
  controller_version: string;
}
/** One typed native result entry, in native order. Doubles keep `-0`, NaN and infinities. */
export type N4mProcedureOutput =
  | { kind: "scalar"; name: string; value: number }
  | { kind: "double_matrix"; name: string; rows: number; cols: number; values: number[][] }
  | { kind: "int_vector"; name: string; values: number[] }
  | { kind: "int64_vector"; name: string; values: bigint[] }
  | { kind: "string_vector"; name: string; values: string[] };
export interface ProcedureChartOptions {
  /** The loaded `@nirs4all/methods` module (after `loadModule()`). */
  methods: unknown;
  /** SHA-256 of the n4m.wasm bytes this host instantiated. */
  wasmSha256: string;
  /** One raw source with rows by sample ID and optional coordinates in column order. */
  source: { sourceId: string; sampleIds: string[]; matrix: HostMatrix; axis?: Float64Array };
  controllerId?: string;
  /** When given, it must equal the loaded runtime identity. */
  controllerVersion?: string;
  /** Synchronous SHA-256 (bytes to lowercase hex); required only when a lineage id exceeds 128 bytes. */
  digest?: (bytes: Uint8Array) => string;
  /** Targets of the procedure rows by sample ID, for the `y` role. */
  targets?: { sampleIds: string[]; matrix: HostMatrix };
  /** Row-paired signed int64 sources by chart input port, for the `labels`/`groups` roles. */
  paired?: Record<string, { sampleIds: string[]; values: BigInt64Array }>;
  /** Binary64 domain sources by port, for independent or identity-paired target domains. */
  references?: Record<string, { sampleIds: string[]; matrix: HostMatrix }>;
  /** Methods operators whose domain operand uses separate population rows. */
  referenceProcedures?: readonly string[];
  /** Synchronous in-process adapters over Methods APIs outside its generic procedure registry. */
  hostProcedures?: {
    /** SHA-256 of the loaded adapter module. Included in the signed controller version. */
    sha256: string;
    run: Record<string, (params: Readonly<Record<string, unknown>>, X: HostMatrix,
      sampleIds: readonly string[]) => N4mProcedureOutput[]>;
  };
}
export interface DataHandle {
  handle: number;
  kind: "data";
  owner_controller: string;
}

export declare function n4mWasmRuntimeIdentity(methods: unknown, wasmSha256: string): N4mWasmRuntimeIdentity;
/** One admitted Methods generic procedure on host rows; only `X` is sent. */
export declare function runN4mProcedure(methods: unknown, admitted: string[],
  request: { operator: string; params?: Record<string, unknown> }, matrix: HostMatrix): N4mProcedureOutput[];
/** Run one admitted Methods generic procedure with its declared role operands. */
export declare function runN4mRoleProcedure(methods: unknown, admittedRoles: Record<string, Record<string, unknown>>,
  request: { operator: string; params?: Record<string, unknown> }, matrix: HostMatrix,
  operands?: { axis?: Float64Array; y?: HostMatrix; target_domain?: HostMatrix; labels?: BigInt64Array; groups?: BigInt64Array;
    fold_ids?: BigInt64Array }): N4mProcedureOutput[];
/** Exact NodeResult wire text of typed outputs. */
export declare function n4mProcedureOutputsJson(outputs: N4mProcedureOutput[]): string;

/** Model-free chart host: Methods procedures on the raw Data input, REFIT and PREDICT only. */
export declare class N4mWasmProcedureChartController {
  constructor(options: ProcedureChartOptions);
  readonly controllerId: string;
  readonly controllerVersion: string;
  readonly runtime: N4mWasmRuntimeIdentity;
  /** Invocations served: phase, node, ordered sample IDs and procedures. */
  readonly calls: Array<{ phase: "REFIT" | "PREDICT"; node_id: string; sample_ids: string[]; procedures: string[] }>;
  readonly callback: (controllerId: string, taskJson: string, exactSeed?: string | null) => string;
  /** With `inputPorts` (the chart node's compiled input ports), the manifest also admits routed roles. */
  manifest(dagMl: { n4m_terminal_procedure_refs_json(json: string): string;
    n4m_terminal_procedure_role_refs_json?(json: string): string;
    validate_controller_manifest_json(json: string): void }, inputPorts?: unknown[]): Record<string, unknown>;
  invoke(controllerId: string, taskJson: string): string;
  dataOutput(handle: DataHandle): { sampleIds: string[]; matrix: HostMatrix };
  releaseDataOutput(handle: DataHandle): void;
  close(): void;
}
