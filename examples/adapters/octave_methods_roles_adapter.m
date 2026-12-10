function octave_methods_roles_adapter(host_procedures)
% Persistent DAG-ML controller. Numerical recipes and states are Methods-owned.
if nargin < 1, host_procedures = []; end
parts = sscanf(version(), '%d.%d');
assert(numel(parts) >= 2 && (parts(1) > 7 || (parts(1) == 7 && parts(2) >= 1)) && ...
    exist('jsondecode', 'builtin') == 5 && exist('jsonencode', 'builtin') == 5, ...
    'The product adapter requires Octave 7.1+ with native JSON support');
if strcmp(getenv('DAGML_OCTAVE_MODE'), 'describe')
    fprintf(1, '%s\n', jsonencode(struct('schema_version', 1, ...
        'protocol', 'dag-ml-process-adapter', 'adapter_id', 'dag-ml-octave-methods-roles', ...
        'supported_modes', {{'jsonl'}}, 'capabilities', {{'control_frames_v1', ...
        'node_task_json_v1', 'node_result_json_v1', 'persistent_workers', ...
        'portable_artifact_bridge_v1', 'worker_env'}})));
    return;
end
methods_path = getenv('DAG_ML_OCTAVE_METHODS_PATH');
assert(~isempty(methods_path), 'DAG_ML_OCTAVE_METHODS_PATH must select the public Methods binding');
addpath(methods_path);
mex_path = getenv('DAG_ML_OCTAVE_MEX_PATH');
if ~isempty(mex_path), addpath(mex_path); end
[~, ~, endian] = computer();
assert(strcmp(endian, 'L'), 'Exact binary64 transport requires a little-endian host');
config_path = getenv('DAGML_OCTAVE_ROLE_CONFIG');
config_dir = fileparts(config_path);
config_text = fileread(config_path);
config = decode(config_text);
if isfield(config, 'manifest') && isfield(config.manifest, 'operator_kind') && ...
        strcmp(config.manifest.operator_kind, 'chart')
    procedure_chart_controller(config, config_dir, host_procedures);
    return;
end
assert(isempty(host_procedures), 'Host procedures require a procedure chart manifest');
controller = 'controller:methods.octave.regression';
plugin = 'dagml.methods.octave.regression';
version_id = '1.0.0';
assert(same_json(config.manifest, config.trusted_manifest), ...
    'Current signed controller differs from independently trusted manifest');
assert(strcmp(config.manifest.controller_id, controller) && ...
    strcmp(config.manifest.controller_version, version_id) && ...
    strcmp(config.manifest.operator_kind, 'model') && ...
    any(strcmp(ids(config.manifest.capabilities), 'consumes_oof_predictions')), ...
    'Invalid current Octave Methods controller manifest');
assert(islogical(config.allow_fit) && isscalar(config.allow_fit), 'allow_fit must be logical');
assert(config.allow_fit == ~isempty(config.targets), 'Replay must not receive target values');
allow_training_rows = false;
if isfield(config, 'allow_training_rows')
    assert(islogical(config.allow_training_rows) && isscalar(config.allow_training_rows), ...
        'allow_training_rows must be logical');
    allow_training_rows = config.allow_training_rows;
end
config.target_names = ids(config.target_names);
% Terminal data ports implemented here: the Methods transformer-chain output, and under the
% reserved name `calibration_keep_mask` the Methods fit keep mask of the REFIT fit rows.
data_ports = {};
keep_mask_port = 'calibration_keep_mask';
% Sample IDs of the rows of the current REFIT fit, when they are exactly the rows the Methods
% RolePipeline was fitted on (no generated rows); empty otherwise.
refit_fit_ids = {};
declared = cells(config.manifest.output_ports);
for i = 1:numel(declared)
    if strcmp(declared{i}.kind, 'data')
        assert(isvarname(declared{i}.name), 'Data output port names must be identifiers');
        data_ports{end + 1} = declared{i}.name; %#ok<AGROW>
    end
end
allow_missing = false;
if isfield(config, 'allow_missing_features')
    assert(islogical(config.allow_missing_features) && isscalar(config.allow_missing_features), ...
        'allow_missing_features must be logical');
    allow_missing = config.allow_missing_features;
end
assert(isstruct(config.sources) && ~isempty(fieldnames(config.sources)), 'Sources must be named');
source_keys = fieldnames(config.sources);
for i = 1:numel(source_keys)
    key = source_keys{i}; source = config.sources.(key);
    source.sample_ids = ids(source.sample_ids);
    source.feature_names = ids(source.feature_names);
    source.rows = input_rows(source.rows, numel(source.sample_ids), numel(source.feature_names), config_dir, allow_missing);
    config.sources.(key) = source;
end
if config.allow_fit
    config.targets.sample_ids = ids(config.targets.sample_ids);
    config.targets.values = input_rows(config.targets.values, ...
        numel(config.targets.sample_ids), numel(config.target_names), config_dir);
end
% An optional classification: the ordered vocabulary (class id i names class_labels{i + 1}, as the
% categorical target gives them) and the auxiliary prediction ports of the DSL model step. Class ids
% cross unchanged: they are never sorted, re-encoded or mapped to other ids here.
classification = [];
if isfield(config, 'classification')
    classification = config.classification;
    assert(isstruct(classification) && isscalar(classification) && ...
        isequal(sort(fieldnames(classification)), sort({'class_labels'; 'prediction_ports'})), ...
        'A classification declares exactly class_labels and prediction_ports');
    classification.class_labels = ids(classification.class_labels);
    ports = classification.prediction_ports;
    if ischar(ports), ports = {ports}; end
    classification.prediction_ports = cells(ports);
    assert(numel(classification.class_labels) >= 2 && numel(config.target_names) == 1, ...
        'Classification requires one categorical target and at least two ordered class labels');
    assert(all(cellfun(@(port) ischar(port) && any(strcmp(port, {'probabilities', 'decision_scores'})), ...
        classification.prediction_ports)) && ...
        numel(unique(classification.prediction_ports)) == numel(classification.prediction_ports), ...
        'Classification auxiliary prediction ports are probabilities and decision_scores');
    if config.allow_fit
        y = config.targets.values;
        assert(all(y == fix(y) & y >= 0 & y < numel(classification.class_labels)), ...
            'Classification targets must be class ids of the declared vocabulary');
    end
end
assert(isstruct(config.operators) && ~isempty(fieldnames(config.operators)), 'Operators must be named');
operator_keys = fieldnames(config.operators);
fit_inputs = struct();
if isfield(config, 'fit_inputs')
    assert(config.allow_fit && numel(operator_keys) == 1, ...
        'Additional fit inputs require one calibration operator');
    for cell_key = fieldnames(config.fit_inputs)'
        key = cell_key{1}; sidecar = config.fit_inputs.(key);
        assert(any(strcmp(key, {'block_sizes', 'feature_groups', 'X_target', 'sample_weight'})), ...
            'Unsupported additional fit input');
        shape = sidecar.shape;
        assert(numel(shape) == 2 && all(shape > 0) && all(shape == fix(shape)), 'Invalid fit input shape');
        fit_inputs.(key) = input_rows(sidecar, shape(1), shape(2), config_dir);
    end
end
% Optional per-sample inputs (Methods ABI 2.28), keyed by sample ID, never by row position.
% `external_parameter` is the measured D of EPO: a fit passes the values of its own fitting rows
% and the transform data port those of its block rows. `fold_ids` is the calibration fold vector
% of a fold-aware selector: fit only, each FIT_CV/REFIT fit passes the values of its fitting
% rows in DAG order, and no transform or prediction ever receives it. An absent ID is refused.
row_inputs = struct();
if isfield(config, 'row_inputs')
    assert(isstruct(config.row_inputs) && isscalar(config.row_inputs), 'Row inputs must be named');
    row_keys = fieldnames(config.row_inputs);
    assert(~isempty(row_keys) && all(ismember(row_keys, {'external_parameter'; 'fold_ids'})) && ...
        numel(operator_keys) == 1, ...
        'Row inputs are external_parameter or fold_ids of one calibration operator');
    for i = 1:numel(row_keys)
        key = row_keys{i}; entry = config.row_inputs.(key);
        assert(isstruct(entry) && isscalar(entry) && ...
            isequal(sort(fieldnames(entry)), sort({'sample_ids'; 'values'})), ...
            'A row input declares exactly sample_ids and values');
        row_ids = ids(entry.sample_ids);
        assert(~isempty(row_ids) && numel(unique(row_ids)) == numel(row_ids), ...
            'A row input needs one value per unique sample ID');
        row_column = input_rows(entry.values, numel(row_ids), 1, config_dir);
        if strcmp(key, 'fold_ids')
            assert(config.allow_fit, 'fold_ids is a fit input: a replay adapter cannot receive it');
            assert(all(row_column == fix(row_column) & abs(row_column) <= 2^53), ...
                'fold_ids must be integers');
            row_column = int64(row_column);
        end
        row_inputs.(key) = struct('sample_ids', {row_ids}, 'values', row_column);
        assert(~isfield(fit_inputs, key), [key ' is a row input']);
    end
end
% An optional spectral axis of the one source: binary64 coordinates and their declared unit.
% Methods states every output coordinate; the adapter only checks and carries them.
feature_axis = [];
if isfield(config, 'feature_axis')
    feature_axis = config.feature_axis;
    assert(isstruct(feature_axis) && isscalar(feature_axis) && ...
        isequal(sort(fieldnames(feature_axis)), sort({'values'; 'unit'; 'fit_input'})) && ...
        ischar(feature_axis.unit) && size(feature_axis.unit, 1) == 1 && ...
        ~isempty(strtrim(feature_axis.unit)) && islogical(feature_axis.fit_input) && ...
        isscalar(feature_axis.fit_input) && numel(source_keys) == 1, ...
        'A feature axis needs one source, a unit and an explicit fit_input flag');
    assert(~feature_axis.fit_input || config.allow_fit, 'A replay adapter cannot pass a fit input');
    feature_axis.values = input_rows(feature_axis.values, 1, ...
        numel(config.sources.(source_keys{1}).feature_names), config_dir);
    assert(any(strcmp(methods('n4m.RolePipeline'), 'stepFitResult')), ...
        'The Methods Octave binding cannot read fitted spectral coordinates (no RolePipeline.stepFitResult)');
end
% Training sample augmentations declared on a model operator. Methods computes every generated
% row; FIT_CV and REFIT append them to the fitting rows only, and PREDICT never augments.
augmentation_specs = containers.Map('KeyType', 'char', 'ValueType', 'any');
% A retention recipe holds Methods sample filters only: no regressor, classifier, state or
% prediction. Its REFIT result is the calibration keep mask of its own fit rows.
retention_recipes = containers.Map('KeyType', 'char', 'ValueType', 'logical');
RETENTION_SCHEMA = 'dagml.methods.retention.v1';
operators_text = json_member(config_text, 'operators');
for i = 1:numel(operator_keys)
    operator = config.operators.(operator_keys{i});
    steps = recipe(struct(), operator);
    probe = n4m.RolePipeline(native_steps(steps));
    retention_recipes(operator_keys{i}) = is_retention(probe);
    probe.close();
    augmentation_specs(operator_keys{i}) = sample_augmentations(operator, ...
        json_member(operators_text, operator_keys{i}), feature_axis);
    assert(~retention_recipes(operator_keys{i}) || (isempty(classification) && ...
        isempty(augmentation_specs(operator_keys{i})) && any(strcmp(keep_mask_port, data_ports))), ...
        ['A sample-filter retention recipe declares the calibration_keep_mask data port and ' ...
        'neither a classification nor sample augmentations']);
    % Mixed class ids are not class ids: a supervised mixture needs numeric regression targets.
    assert(isempty(classification) || ~any(cellfun(@(spec) spec.mixed, ...
        augmentation_specs(operator_keys{i}))), ...
        'A supervised mixture mixes numeric targets and cannot precede a declared classification');
end
next_augmentation = 0;
models = containers.Map('KeyType', 'char', 'ValueType', 'any');
artifacts = containers.Map('KeyType', 'char', 'ValueType', 'any');
data_buffers = containers.Map('KeyType', 'char', 'ValueType', 'any');
next_handle = 0;
closed = false;
cleanup = onCleanup(@close_all); %#ok<NASGU>
while true
    line = read_json_line();
    if ~ischar(line), break; end
    try
        frame = decode(line);
        assert(isstruct(frame) && frame.schema_version == 1, 'Unsupported process schema');
        switch char(frame.type)
            case 'init'
                assert(~closed && strcmp(frame.controller_id, controller), 'Foreign controller initialization');
                runtime = struct('octave', version(), 'role_pipeline', which('n4m.RolePipeline'), ...
                    'mex', which('n4m.n4m_role_pipeline_mex'), 'methods_version', n4m.version());
                assert(~isempty(runtime.mex), 'The public RolePipeline MEX is required');
                reply = struct('type', 'ack', 'schema_version', 1, 'status', 'initialized', 'runtime', runtime);
            case 'task'
                assert(~closed, 'Octave Methods controller is closed');
                task_text = json_member(line, 'task');
                seed = json_member(task_text, 'seed');
                assert(~isempty(regexp(seed, '^(0|[1-9][0-9]*)$', 'once')) && ...
                    (numel(seed) < 20 || (numel(seed) == 20 && ...
                    lex_le(seed, '18446744073709551615'))), 'Seed must be an exact u64 token');
                node_result = invoke(frame.task);
                reply = struct('type', 'result', 'schema_version', 1, 'result', node_result);
                encoded = jsonencode(reply);
                encoded = strrep(encoded, '"seed":"__DAGML_U64_SEED__"', ['"seed":' seed]);
                fprintf(1, '%s\n', encoded); fflush(1); continue;
            case 'data_output'
                assert(~closed, 'Octave Methods controller is closed');
                reply = struct('type', 'data_output', 'schema_version', 1, ...
                    'result', data_output(frame.task));
            case 'portable_artifact'
                assert(~closed, 'Octave Methods controller is closed');
                reply = struct('type', 'portable_artifact', 'schema_version', 1, ...
                    'result', portable(frame.task));
            case 'close'
                close_all();
                reply = struct('type', 'ack', 'schema_version', 1, 'status', 'closed');
            otherwise
                error('Unsupported Octave Methods process frame');
        end
        fprintf(1, '%s\n', jsonencode(reply)); fflush(1);
        if strcmp(frame.type, 'close'), break; end
    catch problem
        fprintf(1, '%s\n', jsonencode(struct('type', 'error', 'schema_version', 1, ...
            'error', struct('code', 'octave_methods_refusal', 'message', problem.message))));
        fflush(1);
    end
end

    function audit(operation, node, sample_ids, digests)
        if nargin < 2, node = NaN; end
        if nargin < 3, sample_ids = {}; end
        record = struct('operation', operation, 'node_id', node, 'sample_ids', {sample_ids});
        if nargin >= 4
            names = fieldnames(digests);
            for j = 1:numel(names), record.(names{j}) = digests.(names{j}); end
        end
        fid = fopen(config.audit_path, 'a'); assert(fid >= 0, 'Cannot write lifecycle audit');
        guard = onCleanup(@() fclose(fid)); %#ok<NASGU>
        fprintf(fid, '%s\n', jsonencode(record));
        assert(fflush(fid) == 0, 'Cannot flush lifecycle audit');
    end
    function dispose(entry)
        entry.model.close(); audit('dispose', entry.node_id);
    end
    function close_all()
        if closed, return; end
        keys = models.keys();
        for j = 1:numel(keys)
            entry = models(keys{j}); remove(models, keys{j});
            dispose(entry); audit('release', entry.node_id);
        end
        if artifacts.Count, remove(artifacts, artifacts.keys()); end
        if data_buffers.Count, remove(data_buffers, data_buffers.keys()); end
        closed = true;
    end
    function handle = keep(entry)
        assert(next_handle < 2^31 - 1, 'Octave Methods handle space exhausted');
        next_handle = next_handle + 1;
        models(sprintf('%d', next_handle)) = entry;
        handle = struct('handle', next_handle, 'kind', 'model', 'owner_controller', controller);
    end
    function block = join_blocks(blocks)
        assert(~isempty(blocks), 'No current feature blocks');
        sample_ids = blocks{1}.sample_ids; X = []; names = {};
        for j = 1:numel(blocks)
            b = blocks{j};
            assert(numel(b.sample_ids) == numel(sample_ids) && ...
                isempty(setxor(sample_ids, b.sample_ids)), 'Feature block sample coverage mismatch');
            [present, rows] = ismember(sample_ids, b.sample_ids); assert(all(present));
            X = [X b.X(rows, :)]; %#ok<AGROW>
            names = [names b.feature_names]; %#ok<AGROW>
        end
        block = struct('sample_ids', {sample_ids}, 'X', X, 'feature_names', {ids(names)});
    end
    function block = features(task, partition)
        views = task.data_views; keys = ordered_keys(views); blocks = {};
        for j = 1:numel(keys)
            key = keys{j}; view = views.(key);
            if ~strcmp(view.partition, partition), continue; end
            nonfit = any(strcmp(partition, {'fold_validation', 'predict'}));
            assert(islogical(view.include_augmented) && isscalar(view.include_augmented) && ...
                ~view.include_augmented && islogical(view.include_excluded) && ...
                isscalar(view.include_excluded) && (nonfit || ~view.include_excluded), ...
                'Augmented or excluded fitting views require a specialized controller');
            sources = ids(view.source_ids);
            assert(numel(sources) == 1 && isfield(config.sources, sources{1}), ...
                'Native view requires one named current source');
            source = config.sources.(sources{1});
            if strcmp(partition, 'predict') && empty_value(optional_member(view, 'sample_ids'))
                % A PREDICT view that lists no rows (dag-ml-cli session replay) selects every
                % row of the named current source, in source order, as the R and Python adapters.
                sample_ids = source.sample_ids;
            else
                sample_ids = ids(view.sample_ids);
            end
            [present, rows] = ismember(sample_ids, source.sample_ids);
            assert(all(present), 'Unknown source sample IDs');
            columns = 1:numel(source.feature_names);
            if isfield(view, 'columns') && ~isempty(view.columns)
                [present, columns] = ismember(ids(view.columns), source.feature_names);
                assert(all(present), 'Unknown source columns');
            end
            assert(isempty(feature_axis) || isequal(columns, 1:numel(source.feature_names)), ...
                'A feature axis describes every source column in order');
            names = cellfun(@(name) [namespace(key) '/' name], source.feature_names(columns), ...
                'UniformOutput', false);
            blocks{end + 1} = struct('sample_ids', {sample_ids}, 'X', source.rows(rows, columns), ...
                'feature_names', {names}); %#ok<AGROW>
        end
        block = join_blocks(blocks);
    end
    function block = predictions(task, outer)
        inputs = task.prediction_inputs; keys = ordered_keys(inputs); blocks = {};
        suffixes = struct('FIT_CV', ':outer', 'REFIT', ':refit', 'PREDICT', ':predict');
        suffix = suffixes.(task.phase);
        for j = 1:numel(keys)
            key = keys{j}; input = inputs.(key);
            if outer, selected = endsWith(key, suffix);
            else, selected = isempty(regexp(key, ':(outer|refit|predict|test)$', 'once')); end
            if ~selected, continue; end
            sample_ids = ids(input.sample_ids);
            assert(strcmp(input.prediction_level, 'sample'), 'Prediction inputs require sample level');
            if strcmp(task.phase, 'FIT_CV') || (strcmp(task.phase, 'REFIT') && ~outer)
                assert(strcmp(input.partition, 'validation'), 'Meta training requires native validation OOF');
                if strcmp(task.phase, 'FIT_CV') && ~outer
                    assert(~any(strcmp(cells(input.fold_ids), task.fold_id)), ...
                        'Outer fold predictions cannot train its meta-model');
                end
            end
            if outer && ~strcmp(task.phase, 'FIT_CV')
                assert(any(strcmp(input.partition, {'test', 'final'})), 'Meta prediction requires off-fold rows');
            end
            width = input.prediction_width;
            assert(isscalar(width) && isfinite(width) && width >= 1 && width == fix(width));
            X = matrix_rows(input.values, numel(sample_ids), width);
            names = arrayfun(@(k) [namespace(key) '/' num2str(k)], 0:width-1, 'UniformOutput', false);
            blocks{end + 1} = struct('sample_ids', {sample_ids}, 'X', X, 'feature_names', {names}); %#ok<AGROW>
        end
        block = join_blocks(blocks);
    end
    function labels = class_ids(model, block)
        % Methods predicts the class ids; they must be ids of the declared vocabulary.
        labels = double(model.predictLabels(block.X, block.feature_names));
        labels = labels(:);
        assert(numel(labels) == numel(block.sample_ids) && all(labels == fix(labels) & ...
            labels >= 0 & labels < numel(classification.class_labels)), ...
            'Native class predictions must be class ids of the declared vocabulary');
    end
    function V = class_columns(model, block, port)
        % Methods probabilities or decision scores, column j for class id j - 1. A method
        % without the capability is refused by Methods; nothing is derived here.
        if strcmp(port, 'probabilities'), V = model.predictProba(block.X, block.feature_names);
        else, V = model.decisionFunction(block.X, block.feature_names); end
        k = numel(classification.class_labels);
        assert(isa(V, 'double') && isreal(V) && isequal(size(V), [numel(block.sample_ids) k]) && ...
            all(isfinite(V(:))), 'Native %s must be one finite row of %d class columns per sample', port, k);
        assert(~strcmp(port, 'probabilities') || (all(V(:) >= 0 & V(:) <= 1) && ...
            all(abs(sum(V, 2) - 1) <= 1e-8)), ...
            'Native class probabilities must be distributions over the declared classes');
    end
    function values = target_rows(sample_ids)
        assert(~isempty(config.targets), 'Inference must not access target values');
        [present, rows] = ismember(sample_ids, config.targets.sample_ids);
        assert(all(present), 'Unknown target sample IDs');
        values = config.targets.values(rows, :);
    end
    function out = result(task, block, model, calibration_unit, refs, handles)
        if nargin < 5, refs = {}; handles = struct(); end
        record = struct('x_sha256', binary64_digest(block.X));
        node = task.node_plan; fold = nullable(task.fold_id); variant = nullable(task.variant_id);
        blocks = {};
        if ~is_retention(model)
            if isempty(classification)
                values = model.predict(block.X, block.feature_names);
                values = matrix_rows(values, numel(block.sample_ids), numel(config.target_names));
            else
                values = class_ids(model, block);
            end
            prediction = struct('producer_node', node.node_id, 'partition', 'final', ...
                'fold_id', fold, 'sample_ids', {block.sample_ids}, 'values', {json_rows(values)}, ...
                'target_names', {config.target_names});
            if strcmp(task.phase, 'FIT_CV'), prediction.partition = 'validation'; end
            blocks = {prediction};
        end
        if ~isempty(classification)
            % Scored class ids on the primary `oof` port; each declared auxiliary port is the
            % Methods output of the same rows, one column per class id in vocabulary order.
            blocks{1}.producer_port = 'oof';
            record.class_ids_sha256 = binary64_digest(values);
            names = cellfun(@(label) [config.target_names{1} ':' label], ...
                classification.class_labels, 'UniformOutput', false);
            for j = 1:numel(classification.prediction_ports)
                port = classification.prediction_ports{j};
                auxiliary = prediction;
                auxiliary.producer_port = port;
                V = class_columns(model, block, port);
                auxiliary.values = json_rows(V); auxiliary.target_names = names;
                blocks{end + 1} = auxiliary; %#ok<AGROW>
                record.([port '_sha256']) = binary64_digest(V);
            end
        end
        lineage = struct('record_id', ['lineage:methods-octave:' task.run_id ':' node.node_id ':' ...
            task.phase ':' fallback(task.variant_id, 'base') ':' fallback(task.fold_id, 'full')], ...
            'run_id', task.run_id, 'node_id', node.node_id, 'phase', task.phase, ...
            'controller_id', controller, 'controller_version', version_id, ...
            'variant_id', variant, 'fold_id', fold, 'branch_path', {cells(task.branch_path)}, ...
            'input_lineage', {{}}, 'artifact_refs', {refs}, ...
            'params_fingerprint', node.params_fingerprint, 'data_model_shape_fingerprint', NaN, ...
            'aggregation_policy_fingerprint', NaN, 'seed', '__DAGML_U64_SEED__', ...
            'unsafe_flags', {{}}, 'metrics', struct(), 'loss_attestations', {{}}, ...
            'early_stopping_records', {{}});
        out = struct('node_id', node.node_id, 'outputs', struct(), 'artifacts', {refs}, ...
            'artifact_handles', handles, 'predictions', {blocks}, 'lineage', lineage);
        if strcmp(task.phase, 'FIT_CV')
            units = cellfun(@(id) struct('level', 'sample', 'id', id), block.sample_ids, 'UniformOutput', false);
            out.regression_targets = {struct('level', 'sample', 'unit_ids', {units}, ...
                'values', {json_rows(target_rows(block.sample_ids))}, 'target_names', {config.target_names})};
        end
        audit(task.phase, node.node_id, block.sample_ids, record);
        requested = data_requests(task);
        for j = 1:numel(requested)
            out.outputs.(requested{j}) = keep_data(task, block, model, requested{j}, calibration_unit);
        end
    end
    function requested = data_requests(task)
        % The DAG names the terminal data ports it requires in REFIT and PREDICT.
        requested = optional_member(task, 'terminal_data_outputs');
        if empty_value(requested), requested = {}; return; end
        requested = ids(requested);
        assert(any(strcmp(task.phase, {'REFIT', 'PREDICT'})) && ...
            all(ismember(requested, data_ports)), 'Undeclared or misplaced terminal data output');
    end
    function clear_refit_ids()
        refit_fit_ids = {};
    end
    function handle = keep_mask_data(task, block, model, port)
        % The Methods RolePipeline fit keep mask (ABI 2.27) of this REFIT fit, one row per fit
        % sample ID (1 kept by every sample filter, 0 removed). It is a fact of the fit: a
        % hydrated state, FIT_CV, meta-models and augmented fits have none here.
        assert(strcmp(task.phase, 'REFIT') && ~isempty(refit_fit_ids) && ...
            isequal(block.sample_ids, refit_fit_ids), ['The calibration keep mask is a fact of a ' ...
            'REFIT fit on its own rows; replays, meta-models and augmented fits have none']);
        keep = model.fitKeepMask();
        assert(islogical(keep) && numel(keep) == numel(refit_fit_ids), ...
            'Methods returned a keep mask that does not cover the REFIT fit rows');
        buffer = struct('values', double(keep(:)), 'sample_ids', {refit_fit_ids}, ...
            'node_id', task.node_plan.node_id, 'port', port, 'phase', task.phase);
        assert(next_handle < 2^31 - 1, 'Octave Methods handle space exhausted');
        next_handle = next_handle + 1;
        data_buffers(sprintf('%d', next_handle)) = buffer;
        handle = struct('handle', next_handle, 'kind', 'data', 'owner_controller', controller);
        audit('data_output', task.node_plan.node_id, refit_fit_ids, ...
            struct('phase', task.phase, 'port', port, 'handle', next_handle, ...
            'keep_sha256', binary64_digest(buffer.values), ...
            'retained_sample_ids', {refit_fit_ids(keep(:)')}));
    end
    function handle = keep_data(task, block, model, port, calibration_unit)
        if strcmp(port, keep_mask_port)
            handle = keep_mask_data(task, block, model, port); return;
        end
        % Methods computes the transformer-chain output; the buffer stays controller-owned.
        % Only a transform input reaches a transform; fold_ids never does.
        if isfield(row_inputs, 'external_parameter')
            aux = struct('external_parameter', row_values(block.sample_ids, 'external_parameter'));
            T = model.transformWithInputs(block.X, aux, block.feature_names);
        else
            T = model.transform(block.X, block.feature_names);
        end
        assert(isa(T, 'double') && isreal(T) && ismatrix(T) && ...
            size(T, 1) == numel(block.sample_ids) && size(T, 2) >= 1 && all(isfinite(T(:))), ...
            'Methods transform output must be one finite real double row per sample');
        buffer = struct('values', T, 'sample_ids', {block.sample_ids}, ...
            'node_id', task.node_plan.node_id, 'port', port, 'phase', task.phase);
        record = struct('phase', task.phase, 'port', port);
        if ~isempty(feature_axis)
            assert(numel(block.feature_names) == numel(feature_axis.values), ...
                'The feature axis needs one value per current column');
            [buffer.axis, buffer.axis_unit, buffer.axis_steps] = ...
                owner_axis(model, feature_axis.values, feature_axis.unit, calibration_unit);
            assert(numel(buffer.axis) == size(T, 2), ...
                'The Methods output axis needs one coordinate per transformed column');
            record.axis_sha256 = binary64_digest(buffer.axis);
            record.axis_unit = buffer.axis_unit;
        end
        assert(next_handle < 2^31 - 1, 'Octave Methods handle space exhausted');
        next_handle = next_handle + 1;
        data_buffers(sprintf('%d', next_handle)) = buffer;
        handle = struct('handle', next_handle, 'kind', 'data', 'owner_controller', controller);
        record.handle = next_handle;
        audit('data_output', task.node_plan.node_id, block.sample_ids, record);
    end
    function values = row_values(sample_ids, key)
        % The row input `key` of these sample IDs, in their order; an absent ID is refused.
        entry = row_inputs.(key);
        [present, rows] = ismember(sample_ids, entry.sample_ids);
        assert(all(present), [key ' has no value for some sample IDs']);
        values = entry.values(rows);
    end
    function out = data_output(task)
        handle = task.handle;
        assert(isstruct(handle) && strcmp(handle.owner_controller, controller) && ...
            strcmp(handle.kind, 'data') && isscalar(handle.handle) && handle.handle >= 1 && ...
            handle.handle == fix(handle.handle), 'Unknown or foreign Methods data handle');
        key = sprintf('%d', handle.handle);
        assert(isKey(data_buffers, key), 'Unknown or released Methods data handle');
        entry = data_buffers(key);
        switch char(task.operation)
            case 'export'
                % Exact host transport of the Methods buffer, row-major binary64.
                bytes = typecast(reshape(entry.values.', 1, []), 'uint8');
                name = ['data-' key '.f64'];
                fid = fopen(fullfile(config_dir, name), 'w'); assert(fid >= 0, 'Cannot write data output');
                written = fwrite(fid, bytes, 'uint8');
                assert(fclose(fid) == 0 && written == numel(bytes), 'Cannot write data output');
                out = struct('operation', 'exported', 'node_id', entry.node_id, 'port', entry.port, ...
                    'phase', entry.phase, 'sample_ids', {entry.sample_ids}, ...
                    'encoding', 'binary64-le-row-major', 'file', name, ...
                    'shape', size(entry.values), 'sha256', hash('sha256', char(bytes)));
                if isfield(entry, 'axis')
                    % The Methods output coordinates, exact binary64 like the values.
                    out.axis = write_binary64(config_dir, ['data-' key '-axis.f64'], entry.axis);
                    out.axis_unit = entry.axis_unit;
                    out.axis_steps = entry.axis_steps;
                end
            case 'release'
                remove(data_buffers, key); audit('data_release', entry.node_id);
                out = struct('operation', 'released');
            otherwise
                error('Unsupported data output operation');
        end
    end
    function check_artifact(ref, payload)
        digest = hash('sha256', char(payload));
        assert(strcmp(ref.controller_id, controller) && strcmp(ref.kind, 'methods_role_pipeline') && ...
            strcmp(ref.backend, 'raw') && strcmp(ref.plugin, plugin) && ...
            strcmp(ref.plugin_version, version_id) && strcmp(ref.content_fingerprint, digest) && ...
            strcmp(ref.uri, ['artifacts/' digest '.json']) && ref.size_bytes == numel(payload), ...
            'Methods RAW artifact owner, hash, size, URI or plugin mismatch');
        assert(numel(ids(ref.id)) == 1, 'Invalid artifact ID');
    end
    function out = portable(task)
        assert(task.schema_version == 1, 'Unsupported portable bridge schema');
        switch char(task.operation)
            case 'export_artifact_payload'
                assert(isKey(artifacts, task.artifact_id), 'Unknown Methods artifact'); audit('export');
                out = struct('operation', 'exported_artifact_payload', 'schema_version', 1, ...
                    'payload', {num2cell(double(artifacts(task.artifact_id)))});
            case 'release_hydrated_artifact_payload'
                h = task.handle; key = handle_key(h);
                assert(isKey(models, key), 'Unknown or released hydrated Methods handle');
                entry = models(key); remove(models, key); dispose(entry);
                audit('release', entry.node_id);
                out = struct('operation', 'released_hydrated_artifact_payload', 'schema_version', 1);
            case 'hydrate_artifact_payload'
                request = task.request;
                assert(strcmp(request.controller_id, controller) && isfield(config.operators, request.node_id), ...
                    'Portable Methods node or owner mismatch');
                payload = byte_array(task.payload); check_artifact(request.artifact, payload);
                text = native2unicode(payload, 'UTF-8');
                % Scan root keys before decoding, rejecting duplicate wrapper keys.
                json_member(text, 'schema'); saved = decode(text);
                assert(~strcmp(saved.schema, RETENTION_SCHEMA), ['A sample-filter retention ' ...
                    'recipe has no state to replay: its calibration keep mask is a fact of its ' ...
                    'REFIT fit; refit it']);
                fields = {'schema', 'node_id', 'params_fingerprint', 'target_names', 'steps', 'feature_names', 'states'};
                if ~isempty(classification), fields{end + 1} = 'class_labels'; end
                assert(isequal(sort(fieldnames(saved)), sort(fields(:))) && ...
                    strcmp(saved.schema, wrapper_schema(classification)) && ...
                    strcmp(saved.node_id, request.node_id) && ...
                    strcmp(saved.params_fingerprint, request.params_fingerprint), 'Closed Methods RAW wrapper mismatch');
                assert(isequal(ids(saved.target_names), config.target_names), 'Saved target names mismatch');
                assert(isempty(classification) || isequal(ids(saved.class_labels), ...
                    classification.class_labels), 'Saved class vocabulary or order mismatch');
                names = ids(saved.feature_names);
                steps = recipe(struct(), struct('type', 'N4mRolePipeline', 'steps', {cells(saved.steps)}));
                state_tokens = json_array_elements(json_member(text, 'states'));
                states = cellfun(@decode, state_tokens, 'UniformOutput', false);
                assert(~isempty(states), 'Incomplete native state sequence');
                for k = 1:numel(states)
                    states{k} = byte_array(states{k});
                    assert(numel(states{k}) >= 4 && isequal(states{k}(1:4), uint8('N4ME')), 'Native N4ME state required');
                end
                model = n4m.RolePipeline(native_steps(steps), names);
                retained_key = '';
                try
                    % One N4ME state per stateful step: sample filters keep none.
                    assert(numel(states) == stateful_steps(model), 'Incomplete native state sequence');
                    model.importStates(states);
                    classes = learner(model, classification);
                    entry = struct('model', model, 'node_id', saved.node_id, ...
                        'params_fingerprint', saved.params_fingerprint, 'steps', {steps}, ...
                        'feature_names', {names}, 'artifact', request.artifact, ...
                        'calibration_unit', '');
                    handle = keep(entry); retained_key = sprintf('%d', handle.handle);
                    audit('hydrate', saved.node_id, {}, class_record(classes));
                catch problem
                    if ~isempty(retained_key) && isKey(models, retained_key), remove(models, retained_key); end
                    model.close(); audit('dispose', saved.node_id); rethrow(problem);
                end
                out = struct('operation', 'hydrated_artifact_payload', 'schema_version', 1, 'handle', handle);
            otherwise
                error('Unsupported portable artifact operation');
        end
    end
    function key = handle_key(handle)
        assert(isstruct(handle) && strcmp(handle.owner_controller, controller) && ...
            strcmp(handle.kind, 'model') && isscalar(handle.handle) && ...
            isfinite(handle.handle) && handle.handle >= 1 && handle.handle == fix(handle.handle), ...
            'Unknown or foreign hydrated Methods handle');
        key = sprintf('%d', handle.handle);
    end
    function [block, y] = augment_training(task, train, train_y, specs)
        % Each declaration generates one row per fitting row from the fitting rows (never from
        % rows generated before) through the public Methods procedure binding. `batch` draws
        % once over all rows with the declared seed; `sample` draws row i (zero based) alone
        % with seed + i. Generated rows are appended after the fitting rows, are named
        % `<origin>::augmentation:<k>` and inherit their origin's targets. The audit records
        % their lineage and the exact rows as a binary64 sidecar.
        % A supervised mixture (`targets` "mixed", the only declaration of its operator) is one
        % batch draw of the Methods augmenter with the fitting targets and `return_lineage`:
        % generated row i has fitting row i as primary parent and the Methods partner row as
        % second parent (the same row when Methods draws it), and takes the Methods mixed target.
        X = train.X; n = size(X, 1);
        sample_ids = train.sample_ids; rows = {X}; targets = {train_y};
        for k = 1:numel(specs)
            spec = specs{k}; params = spec.params; aux = struct();
            if spec.mixed
                seeds = repmat(params.seed, 1, n);
                [G, T, partners, weights] = mixture_rows(spec.method_id, X, train_y, params);
                generated = cellfun(@(id) sprintf('%s::augmentation:%d', id, k), train.sample_ids, ...
                    'UniformOutput', false);
                next_augmentation = next_augmentation + 1;
                tag = sprintf('augment-%d', next_augmentation);
                record = struct('phase', task.phase, 'fold_id', nullable(task.fold_id), 'step', k, ...
                    'method_id', spec.method_id, 'variation_scope', spec.variation_scope, ...
                    'targets', 'mixed', 'declaration', spec.declaration, ...
                    'seeds', {num2cell(seeds)}, 'generated_sample_ids', {generated}, ...
                    'partner_sample_ids', {train.sample_ids(partners + 1)}, ...
                    'partner_indices', {num2cell(partners(:)')}, ...
                    'x_sha256', binary64_digest(X), 'y_sha256', binary64_digest(train_y), ...
                    'generated', write_binary64(config_dir, [tag '.f64'], G), ...
                    'generated_targets', write_binary64(config_dir, [tag '-y.f64'], T), ...
                    'primary_weights', write_binary64(config_dir, [tag '-w.f64'], weights));
                audit('augment', task.node_plan.node_id, train.sample_ids, record);
                sample_ids = [sample_ids generated]; %#ok<AGROW>
                rows{end + 1} = G; targets{end + 1} = T; %#ok<AGROW>
                continue;
            end
            if spec.axis, aux.axis = feature_axis.values; end
            if strcmp(spec.variation_scope, 'batch')
                seeds = repmat(params.seed, 1, n);
                G = augmenter_rows(spec.method_id, X, params, aux);
            else
                seeds = params.seed + (0:n - 1);
                assert(seeds(end) <= 9007199254740991, ...
                    'The per-row augmentation seeds must stay exact integers');
                G = zeros(size(X));
                for r = 1:n
                    params.seed = seeds(r);
                    G(r, :) = augmenter_rows(spec.method_id, X(r, :), params, aux);
                end
            end
            generated = cellfun(@(id) sprintf('%s::augmentation:%d', id, k), train.sample_ids, ...
                'UniformOutput', false);
            next_augmentation = next_augmentation + 1;
            record = struct('phase', task.phase, 'fold_id', nullable(task.fold_id), 'step', k, ...
                'method_id', spec.method_id, 'variation_scope', spec.variation_scope, ...
                'declaration', spec.declaration, 'seeds', {num2cell(seeds)}, ...
                'generated_sample_ids', {generated}, 'x_sha256', binary64_digest(X), ...
                'generated', write_binary64(config_dir, sprintf('augment-%d.f64', next_augmentation), G));
            if spec.axis
                record.axis_sha256 = binary64_digest(feature_axis.values);
                record.axis_unit = feature_axis.unit;
            end
            audit('augment', task.node_plan.node_id, train.sample_ids, record);
            sample_ids = [sample_ids generated]; %#ok<AGROW>
            rows{end + 1} = G; targets{end + 1} = train_y; %#ok<AGROW>
        end
        assert(numel(unique(sample_ids)) == numel(sample_ids), ...
            'Generated sample IDs collide with the fitting sample IDs');
        block = struct('sample_ids', {sample_ids}, 'X', vertcat(rows{:}), ...
            'feature_names', {train.feature_names});
        y = vertcat(targets{:});
    end
    function out = invoke(task)
        node = task.node_plan;
        assert(strcmp(node.kind, 'model') && strcmp(node.controller_id, controller) && ...
            strcmp(node.controller_version, version_id) && isfield(config.operators, node.node_id), ...
            'Current Methods controller or node mismatch');
        assert(any(strcmp(task.phase, {'FIT_CV', 'REFIT', 'PREDICT'})), 'Unsupported Methods phase');
        assert(empty_value(optional_member(task, 'data_view_receipts')) && empty_value(optional_member(task, 'required_loss_attestations')) && ...
            empty_value(optional_member(task, 'residual_targets')) && (empty_value(optional_member(task, 'fit_influence')) || ...
            (strcmp(task.fit_influence.mechanism, 'uniform_rows') && empty_value(optional_member(task.fit_influence, 'row_weights')) && ...
            empty_value(optional_member(task.fit_influence, 'target_row_weights')))), ...
            'Generated views, losses, residuals or nonuniform influence need a specialized controller');
        prediction_keys = fieldnames(task.prediction_inputs);
        assert(~strcmp(task.phase, 'FIT_CV') || ~any(endsWith(prediction_keys, ':test')), ...
            'Additional CV test streams need a specialized controller');
        meta = ~isempty(prediction_keys);
        assert(~meta || empty_value(optional_member(task, 'terminal_data_outputs')), ...
            'Terminal data outputs of a meta-model need a specialized controller');
        steps = recipe(node, config.operators.(node.node_id));
        retention = retention_recipes(node.node_id);
        if retention
            requested = data_requests(task);
            assert(strcmp(task.phase, 'REFIT') && ~meta && numel(requested) == 1 && ...
                strcmp(requested{1}, keep_mask_port), ['A sample-filter retention recipe runs in ' ...
                'a packaged REFIT only and publishes only the calibration_keep_mask data output: ' ...
                'it has no state, prediction or fold fit']);
        end
        if strcmp(task.phase, 'PREDICT')
            keys = fieldnames(task.artifact_inputs);
            assert(numel(keys) == 1 && isfield(task.input_handles, keys{1}), 'PREDICT needs one attested model artifact');
            key = handle_key(task.input_handles.(keys{1}));
            assert(isKey(models, key), 'Unknown hydrated Methods handle'); entry = models(key);
            input = task.artifact_inputs.(keys{1});
            assert(strcmp(entry.node_id, node.node_id) && strcmp(input.node_id, node.node_id) && ...
                strcmp(input.controller_id, controller) && ...
                strcmp(entry.params_fingerprint, node.params_fingerprint) && ...
                strcmp(input.params_fingerprint, node.params_fingerprint) && ...
                same_json(input.artifact, entry.artifact) && ...
                same_json(entry.steps, steps), 'PREDICT owner, recipe or parameters mismatch');
            if meta, block = predictions(task, true); else, block = features(task, 'predict'); end
            assert(isequal(entry.feature_names, block.feature_names), 'Portable Methods feature order mismatch');
            % Only a state fitted by this controller carries the unit of its fit axis.
            out = result(task, block, entry.model, entry.calibration_unit); return;
        end
        assert(config.allow_fit, 'Fitting is disabled for this replay adapter');
        if meta, train = predictions(task, false);
        elseif strcmp(task.phase, 'FIT_CV'), train = features(task, 'fold_train');
        else, train = features(task, 'full_train'); end
        if strcmp(task.phase, 'FIT_CV')
            if meta, valid = predictions(task, true); else, valid = features(task, 'fold_validation'); end
        elseif meta && any(endsWith(prediction_keys, ':refit')), valid = predictions(task, true);
        else, valid = train; end
        assert(isequal(train.feature_names, valid.feature_names), 'Fit and validation feature order mismatch');
        assert(~strcmp(task.phase, 'FIT_CV') || isempty(intersect(train.sample_ids, valid.sample_ids)), ...
            'Fit and validation sample IDs overlap');
        specs = augmentation_specs(node.node_id);
        assert(isempty(specs) || (~meta && ~isfield(fit_inputs, 'sample_weight') && ...
            isempty(fieldnames(row_inputs))), ['Sample augmentation of meta-model inputs, of ' ...
            'weighted rows or of rows with row inputs needs a specialized controller']);
        assert(~meta || isempty(fieldnames(row_inputs)), 'Row inputs describe source samples, not meta-model inputs');
        % Both parents of a mixed row must be fitting rows of every fit that sees it; no
        % scheduler proves that for fold-local draws, so a supervised mixture runs in REFIT only.
        assert(~strcmp(task.phase, 'FIT_CV') || ~any(cellfun(@(spec) spec.mixed, specs)), ...
            ['A supervised mixture runs in REFIT only: fold-local or CV mixtures need a ' ...
            'multi-origin scheduler that this controller does not have']);
        model = n4m.RolePipeline(native_steps(steps), train.feature_names);
        retained = false;
        try
            y = target_rows(train.sample_ids);
            % `fitted` is what the learner sees: the fitting rows, then any generated rows.
            % `train` and `valid` keep the DAG rows; predictions never cover generated rows.
            fitted = train;
            if ~isempty(specs), [fitted, y] = augment_training(task, train, y, specs); end
            inputs = fit_inputs;
            % The unit of the axis passed to this fit; a restored state never has one.
            fitted_unit = '';
            if ~isempty(feature_axis) && feature_axis.fit_input
                inputs.axis = feature_axis.values; fitted_unit = feature_axis.unit;
            end
            if isfield(inputs, 'sample_weight')
                [present, rows] = ismember(train.sample_ids, config.targets.sample_ids);
                assert(all(present) && numel(inputs.sample_weight) == numel(config.targets.sample_ids), ...
                    'Weights must align with the calibration sample IDs');
                inputs.sample_weight = inputs.sample_weight(rows);
            end
            % Row inputs of the fitting rows, joined by sample ID in DAG order.
            for cell_key = fieldnames(row_inputs)'
                inputs.(cell_key{1}) = row_values(train.sample_ids, cell_key{1});
            end
            if isempty(classification)
                model.fit(fitted.X, y, inputs);
            else
                % A Methods classifier fits on the integral class ids, passed as `labels`.
                inputs.labels = int64(y); model.fit(fitted.X, [], inputs);
            end
            classes = [];
            if ~retention, classes = learner(model, classification); end
            digests = struct('x_sha256', binary64_digest(fitted.X), 'y_sha256', binary64_digest(y));
            for cell_key = fieldnames(inputs)'
                key = cell_key{1};
                digests.([key '_sha256']) = binary64_digest(inputs.(key));
            end
            extra = class_record(classes);
            for cell_key = fieldnames(extra)', digests.(cell_key{1}) = extra.(cell_key{1}); end
            audit('fit', node.node_id, fitted.sample_ids, digests);
            if strcmp(task.phase, 'FIT_CV')
                out = result(task, valid, model, fitted_unit);
            else
                states = model.exportStates(allow_training_rows);
                assert(numel(states) == stateful_steps(model), 'One N4ME state per stateful recipe step required');
                states = cellfun(@(state) num2cell(double(state(:)')), states, 'UniformOutput', false);
                % A retention recipe keeps no state: its RAW record names the fitted recipe only,
                % and a replay of it is refused (the keep mask is a fact of this REFIT fit).
                schema = wrapper_schema(classification);
                if retention, schema = RETENTION_SCHEMA; end
                saved = struct('schema', schema, 'node_id', node.node_id, ...
                    'params_fingerprint', node.params_fingerprint, 'target_names', {config.target_names}, ...
                    'steps', {steps}, 'feature_names', {train.feature_names}, 'states', {states});
                % A classifier wrapper also binds the ordered class vocabulary of its class ids.
                if ~isempty(classification), saved.class_labels = classification.class_labels; end
                payload = unicode2native(jsonencode(saved), 'UTF-8'); digest = hash('sha256', char(payload));
                artifact_id = ['artifact:methods:' task.run_id ':' node.node_id ':' fallback(task.variant_id, 'base') ':refit'];
                assert(~isKey(artifacts, artifact_id), 'Duplicate Methods REFIT artifact');
                ref = struct('id', artifact_id, 'kind', 'methods_role_pipeline', 'controller_id', controller, ...
                    'backend', 'raw', 'uri', ['artifacts/' digest '.json'], 'content_fingerprint', digest, ...
                    'size_bytes', numel(payload), 'plugin', plugin, 'plugin_version', version_id);
                handle = keep(struct('model', model, 'node_id', node.node_id, ...
                    'params_fingerprint', node.params_fingerprint, 'steps', {steps}, ...
                    'feature_names', {train.feature_names}, 'artifact', ref, ...
                    'calibration_unit', fitted_unit));
                retained = true; artifacts(artifact_id) = payload;
                handles = struct(); handles.(artifact_id) = handle;
                % The REFIT result rows are the fit rows; generated rows make the mask another fact.
                if isempty(specs) && ~meta, refit_fit_ids = fitted.sample_ids; else, refit_fit_ids = {}; end
                guard_ids = onCleanup(@() clear_refit_ids()); %#ok<NASGU>
                out = result(task, valid, model, fitted_unit, {ref}, handles);
            end
        catch problem
            if retained
                key = sprintf('%d', handle.handle); remove(models, key); remove(artifacts, artifact_id);
            end
            dispose(struct('model', model, 'node_id', node.node_id)); rethrow(problem);
        end
        if ~retained, dispose(struct('model', model, 'node_id', node.node_id)); end
    end
end

function procedure_chart_controller(config, config_dir, host_procedures)
% Model-free procedure profile, selected by a `chart` manifest: Methods generic
% procedures on the raw rows of one named source, sent in
% NodeTask.terminal_procedures and returned in NodeResult.procedure_results. No
% fit, state, artifact or prediction. Numerical results come only from the
% public binding `n4m.procedure`; this function routes rows by sample ID and
% writes the typed native entries in their native order.
% A procedure admitted in manifest.terminal_procedure_roles may bind Methods
% input roles (request.role_inputs): `y` names the input `x` itself and reads
% the targets of exactly the procedure rows from the closed `targets` source,
% by sample ID and in their order; `target_domain` names another raw input port
% whose view rows are read from `references.<port>` and passed as X_target;
% `labels`, `groups` and `fold_ids` name a `sample_metadata` input port whose view rows must be
% exactly the procedure rows: one exact int64 value per row is read from the
% closed `paired.<port>` int64-le sidecar by sample ID and passed in aux.
% Each role reports the rows it used in role_sample_ids.
controller = 'controller:methods.octave.diagnostic-chart';
methods_version = n4m.version();
[library, library_sha256] = loaded_methods_library();
abi = regexp(methods_version, '\+abi\.([0-9]+\.[0-9]+\.[0-9]+)$', 'tokens', 'once');
assert(~isempty(abi) && ~isempty(which('n4m.n4m_procedure_mex')), ...
    'The public Methods procedure binding is required');
% The Octave binding exposes no git revision: the library file digest names it.
version_id = ['n4m-abi-' abi{1} '+methods-' methods_version '+lib-sha256.' library_sha256];
host_operators = {};
if ~isempty(host_procedures)
    assert(isstruct(host_procedures) && isscalar(host_procedures) && ...
        isequal(sort(fieldnames(host_procedures)), {'operators'; 'run'; 'sha256'}) && ...
        ischar(host_procedures.sha256) && ~isempty(regexp(host_procedures.sha256, '^[0-9a-f]{64}$', 'once')) && ...
        isa(host_procedures.run, 'function_handle'), 'Invalid signed host procedure handler');
    host_operators = cells(host_procedures.operators);
    assert(~isempty(host_operators) && numel(unique(host_operators)) == numel(host_operators) && ...
        all(cellfun(@(id) ischar(id) && ~isempty(regexp(id, '^n4m:[a-z0-9_]+(\.[a-z0-9_]+)+$', 'once')), ...
        host_operators)), 'Invalid host procedure operator ID');
    version_id = [version_id '+host-procedures-sha256.' host_procedures.sha256];
end
manifest = config.manifest;
required_keys = {'manifest'; 'trusted_manifest'; 'source'; 'audit_path'};
assert(all(ismember(required_keys, fieldnames(config))) && ...
    all(ismember(fieldnames(config), [required_keys; {'axis'; 'targets'; 'references'; 'paired'}])) && ...
    same_json(manifest, config.trusted_manifest) && strcmp(manifest.controller_id, controller) && ...
    strcmp(manifest.fit_scope, 'stateless') && strcmp(manifest.artifact_policy, 'host_only'), ...
    'Current procedure chart manifest differs from the trusted controller');
assert(strcmp(manifest.controller_version, version_id), ['Loaded Methods runtime differs from the ' ...
    'signed controller version: ' version_id ' != ' manifest.controller_version]);
admitted = cells(optional_member(manifest, 'terminal_procedures'));
% operator -> role -> usage; jsondecode keeps the `n4m:` keys verbatim.
admitted_roles = optional_member(manifest, 'terminal_procedure_roles');
if isempty(admitted_roles), admitted_roles = struct(); end
assert(all(ismember(host_operators, admitted)) && isempty(intersect(host_operators, fieldnames(admitted_roles))), ...
    'Host procedures must be declared as raw-input operators by the signed manifest');
assert(~isempty(admitted) || ~isempty(fieldnames(admitted_roles)), 'The chart admits no procedure');
source = raw_source(config.source, config_dir, {'source_id'; 'sample_ids'; 'rows'});
axis = [];
if isfield(config, 'axis')
    axis = input_rows(config.axis, 1, size(source.rows, 2), config_dir, false);
end
% Host-owned targets of the procedure rows (any width), joined by sample ID.
targets = [];
if isfield(config, 'targets')
    targets = raw_source(config.targets, config_dir, {'sample_ids'; 'rows'});
end
% Host-owned reference populations, by chart input port.
references = struct();
if isfield(config, 'references')
    assert(isstruct(config.references) && isscalar(config.references), 'References must be an object');
    for cell_port = fieldnames(config.references)'
        references.(cell_port{1}) = raw_source(config.references.(cell_port{1}), config_dir, ...
            {'source_id'; 'sample_ids'; 'rows'});
    end
end
% Host-owned row-paired signed int64 operands, by chart input port.
paired = struct();
if isfield(config, 'paired')
    assert(isstruct(config.paired) && isscalar(config.paired), 'Paired sources must be an object');
    for cell_port = fieldnames(config.paired)'
        paired.(cell_port{1}) = int64_source(config.paired.(cell_port{1}), config_dir);
    end
end
next_handle = 0; closed = false;
while true
    line = read_json_line();
    if ~ischar(line), break; end
    try
        frame = decode(line);
        assert(isstruct(frame) && frame.schema_version == 1, 'Unsupported process schema');
        assert(~closed, 'Octave procedure chart is closed');
        switch char(frame.type)
            case 'init'
                assert(strcmp(frame.controller_id, controller), 'Foreign controller initialization');
                reply = struct('type', 'ack', 'schema_version', 1, 'status', 'initialized', ...
                    'runtime', struct('execution_host', 'octave', 'octave', version(), ...
                    'signed_controller', controller, 'controller_version', version_id, ...
                    'methods_version', methods_version, 'procedure', which('n4m.procedure'), ...
                    'mex', which('n4m.n4m_procedure_mex'), 'library', library, ...
                    'library_sha256', library_sha256));
            case 'task'
                task_text = json_member(line, 'task');
                seed = json_member(task_text, 'seed');
                assert(strcmp(seed, 'null') || (~isempty(regexp(seed, '^(0|[1-9][0-9]*)$', 'once')) && ...
                    (numel(seed) < 20 || (numel(seed) == 20 && lex_le(seed, '18446744073709551615')))), ...
                    'Seed must be null or an exact u64 token');
                [node_result, texts] = invoke_chart(frame.task, task_text);
                encoded = jsonencode(struct('type', 'result', 'schema_version', 1, 'result', node_result));
                for k = 1:numel(texts)
                    token = sprintf('"__DAGML_PROCEDURE_OUTPUTS_%d__"', k);
                    assert(numel(strfind(encoded, token)) == 1, 'Ambiguous procedure output placeholder');
                    encoded = strrep(encoded, token, texts{k});
                end
                token = '"seed":"__DAGML_U64_SEED__"';
                assert(numel(strfind(encoded, token)) == 1, 'Ambiguous seed placeholder');
                fprintf(1, '%s\n', strrep(encoded, token, ['"seed":' seed])); fflush(1); continue;
            case 'close'
                closed = true;
                reply = struct('type', 'ack', 'schema_version', 1, 'status', 'closed');
            otherwise
                error('Unsupported Octave procedure chart frame');
        end
        fprintf(1, '%s\n', jsonencode(reply)); fflush(1);
        if closed, break; end
    catch problem
        fprintf(1, '%s\n', jsonencode(struct('type', 'error', 'schema_version', 1, ...
            'error', struct('code', 'octave_methods_procedure_refusal', 'message', problem.message))));
        fflush(1);
    end
end
    function [out, texts] = invoke_chart(task, task_text)
        node = task.node_plan;
        assert(strcmp(node.kind, 'chart') && strcmp(node.controller_id, controller), ...
            'Foreign procedure chart node');
        assert(strcmp(node.controller_version, version_id), ['Loaded Methods runtime differs from ' ...
            'the signed controller version: ' version_id ' != ' node.controller_version]);
        assert(any(strcmp(task.phase, {'REFIT', 'PREDICT'})), 'A procedure chart runs in REFIT and PREDICT only');
        for field = {'artifact_inputs', 'prediction_inputs', 'terminal_data_outputs', ...
                'data_view_receipts', 'required_loss_attestations', 'residual_targets'}
            assert(empty_value(optional_member(task, field{1})), 'A procedure chart reads its raw input only');
        end
        handles = struct2cell(optional_member(task, 'input_handles'));
        assert(all(cellfun(@(h) isstruct(h) && strcmp(h.kind, 'data_view'), handles)), ...
            'A procedure chart reads its raw input only');
        requests = cells(optional_member(task, 'terminal_procedures'));
        % One view for `x` and one per requested reference port, nothing else.
        role_ports = {};
        for j = 1:numel(requests)
            roles = optional_member(requests{j}, 'role_inputs');
            if isstruct(roles)
                for cell_role = fieldnames(roles)'
                    port = roles.(cell_role{1});
                    if ~strcmp(port, 'x'), role_ports{end + 1} = port; end %#ok<AGROW>
                end
            end
        end
        role_ports = unique(role_ports);
        assert(isfield(task.data_views, 'data:x') && ...
            isequal(sort(fieldnames(task.data_views)), sort([{'data:x'}, ...
            cellfun(@(port) ['data:' port], role_ports, 'UniformOutput', false)])'), ...
            'One raw input view and one view per requested reference port required');
        [sample_ids, X] = view_rows(task.data_views.('data:x'), source);
        raw_requests = {};
        if ~isempty(requests)
            raw_requests = json_array_elements(json_member(task_text, 'terminal_procedures'));
        end
        assert(numel(raw_requests) == numel(requests), 'Procedure request transport mismatch');
        results = cell(1, numel(requests)); texts = cell(1, numel(requests));
        audit_roles = cell(1, numel(requests));
        for j = 1:numel(requests)
            request = requests{j};
            roles = optional_member(request, 'role_inputs');
            assert(isstruct(request) && all(ismember(fieldnames(request), ...
                {'port_name', 'operator', 'input_port', 'params', 'role_inputs'})) && ...
                strcmp(request.input_port, 'x') && ischar(request.operator), ...
                'Undeclared procedure, port or input');
            if empty_value(roles)
                assert(any(strcmp(request.operator, admitted)), 'Undeclared procedure, port or input');
                roles = struct();
            else
                assert(isstruct(roles) && isfield(admitted_roles, request.operator), ...
                    'Procedure not admitted with input roles');
            end
            custom = any(strcmp(request.operator, host_operators));
            params = struct();
            if isfield(request, 'params')
                params = exact_params(request.params, json_member(raw_requests{j}, 'params'), custom);
            end
            reference = []; Y = []; aux = struct(); role_ids = struct(); digests = struct();
            for cell_role = fieldnames(roles)'
                role = cell_role{1}; port = roles.(role);
                assert(isfield(admitted_roles.(request.operator), role), ...
                    ['Procedure role ' role ' is not admitted']);
                switch role
                    case 'axis'
                        assert(strcmp(port, 'x') && ~isempty(axis), ...
                            'The axis role reads the feature coordinates of input x');
                        aux.axis = axis;
                        digests.axis_sha256 = binary64_digest(axis);
                    case 'y'
                        % The targets of exactly the procedure rows, in their order.
                        assert(strcmp(port, 'x') && ~isempty(targets), ...
                            'The target role reads the targets of input x');
                        [present, at] = ismember(sample_ids, targets.sample_ids);
                        assert(all(present), 'No target for a procedure row');
                        Y = targets.rows(at, :); role_ids.y = sample_ids;
                        digests.y_sha256 = binary64_digest(Y);
                    case {'target_domain', 'paired_target_domain'}
                        assert(~strcmp(port, 'x') && isfield(references, port), ...
                            'The reference role port has no host reference source');
                        [reference_ids, reference] = view_rows(task.data_views.(['data:' port]), ...
                            references.(port));
                        if strcmp(role, 'paired_target_domain')
                            assert(isequal(reference_ids, sample_ids), ...
                                'Paired target-domain rows must equal the procedure rows in order');
                        else
                            assert(isempty(intersect(reference_ids, sample_ids)), ...
                                'Reference rows overlap the procedure rows');
                        end
                        assert(size(reference, 2) == size(X, 2), 'Target domain has a different feature width');
                        role_ids.(role) = reference_ids;
                        digests.([role '_sha256']) = binary64_digest(reference);
                    case {'labels', 'groups', 'fold_ids'}
                        % One exact int64 value per procedure row, joined by sample ID.
                        assert(~strcmp(port, 'x') && isfield(paired, port), ...
                            'The row-paired role port has no host int64 source');
                        [paired_ids, values] = view_rows(task.data_views.(['data:' port]), paired.(port));
                        assert(isequal(paired_ids, sample_ids), ...
                            'Row-paired role rows differ from the procedure rows');
                        aux.(role) = values; role_ids.(role) = sample_ids;
                        digests.([role '_int64_sha256']) = hash('sha256', char(typecast(values(:)', 'uint8')));
                    otherwise
                        error('Procedure role %s is not routed by this host', role);
                end
            end
            if custom
                native = host_procedures.run(request.operator, params, X);
            else
                native = n4m.procedure(request.operator(numel('n4m:') + 1:end), ...
                    X, params, reference, Y, aux, 'typed');
            end
            texts{j} = procedure_outputs_json(native);
            results{j} = struct('port_name', request.port_name, 'sample_ids', {sample_ids}, ...
                'outputs', sprintf('__DAGML_PROCEDURE_OUTPUTS_%d__', j));
            if ~isempty(fieldnames(role_ids))
                results{j}.role_sample_ids = role_ids;
            end
            if ~isempty(fieldnames(digests))
                audit_roles{j} = struct('operator', request.operator, 'role_sample_ids', role_ids, ...
                    'digests', digests); %#ok<AGROW>
            end
        end
        assert(next_handle < 2^31 - 1, 'Octave procedure handle space exhausted');
        next_handle = next_handle + 1;
        fid = fopen(config.audit_path, 'a'); assert(fid >= 0, 'Cannot write lifecycle audit');
        fprintf(fid, '%s\n', jsonencode(struct('operation', 'procedures', 'phase', task.phase, ...
            'node_id', node.node_id, 'sample_ids', {sample_ids}, 'x_sha256', binary64_digest(X), ...
            'procedures', {cellfun(@(r) r.operator, requests, 'UniformOutput', false)}, ...
            'roles', {audit_roles(~cellfun(@isempty, audit_roles))})));
        assert(fclose(fid) == 0, 'Cannot write lifecycle audit');
        record_id = ['lineage:methods-procedure-chart:' task.run_id ':' node.node_id ':' task.phase ':' ...
            fallback(task.variant_id, 'base')];
        if numel(unicode2native(record_id, 'UTF-8')) > 128
            record_id = ['lineage:methods-procedure-chart:' hash('sha256', record_id)];
        end
        lineage = struct('record_id', record_id, 'run_id', task.run_id, ...
            'node_id', node.node_id, 'phase', task.phase, 'controller_id', controller, ...
            'controller_version', version_id, 'variant_id', nullable(task.variant_id), ...
            'fold_id', nullable(task.fold_id), 'branch_path', {cells(task.branch_path)}, ...
            'input_lineage', {{}}, 'artifact_refs', {{}}, 'params_fingerprint', node.params_fingerprint, ...
            'data_model_shape_fingerprint', NaN, 'aggregation_policy_fingerprint', NaN, ...
            'seed', '__DAGML_U64_SEED__', 'unsafe_flags', {{}}, 'metrics', struct(), ...
            'loss_attestations', {{}}, 'early_stopping_records', {{}});
        out = struct('node_id', node.node_id, 'outputs', struct('x_out', struct('handle', next_handle, ...
            'kind', 'data', 'owner_controller', controller)), 'predictions', {{}}, ...
            'regression_targets', {{}}, 'artifacts', {{}}, 'artifact_handles', struct(), ...
            'procedure_results', {results}, 'lineage', lineage);
    end
end
function source = raw_source(source, config_dir, keys)
% A closed host source: unique sample IDs and their exact binary64 rows (any
% value, non-finite included, reaches Methods unchanged).
assert(isstruct(source) && isscalar(source) && isequal(sort(fieldnames(source)), sort(keys)), ...
    'Closed raw source required');
source.sample_ids = ids(source.sample_ids);
assert(numel(unique(source.sample_ids)) == numel(source.sample_ids), 'Raw source sample IDs must be unique');
shape = source.rows.shape;
assert(isnumeric(shape) && numel(shape) == 2 && shape(1) == numel(source.sample_ids), 'Raw source shape mismatch');
source.rows = input_rows(source.rows, shape(1), shape(2), config_dir, 'any');
end
function source = int64_source(source, config_dir)
% A closed host source of exact signed int64 values, one per unique sample ID,
% from a little-endian int64 sidecar bound by its shape and SHA-256 (never binary64).
assert(isstruct(source) && isscalar(source) && ...
    isequal(sort(fieldnames(source)), sort({'source_id'; 'sample_ids'; 'values'})), ...
    'Closed int64 source required');
source.sample_ids = ids(source.sample_ids);
n = numel(source.sample_ids);
assert(numel(unique(source.sample_ids)) == n, 'Int64 source sample IDs must be unique');
value = source.values;
assert(isstruct(value) && isscalar(value) && ...
    isequal(sort(fieldnames(value)), sort({'encoding'; 'file'; 'shape'; 'sha256'})) && ...
    strcmp(value.encoding, 'int64-le') && ischar(value.file) && ...
    ~isempty(regexp(value.file, '^[A-Za-z0-9_-][A-Za-z0-9._-]*$', 'once')) && ...
    isnumeric(value.shape) && isequal(reshape(value.shape, 1, []), [n 1]) && ...
    ischar(value.sha256) && ~isempty(regexp(value.sha256, '^[0-9a-f]{64}$', 'once')), ...
    'Invalid int64 sidecar reference');
fid = fopen(fullfile(config_dir, value.file), 'r'); assert(fid >= 0, 'Cannot read int64 sidecar');
bytes = fread(fid, Inf, 'uint8=>uint8'); fclose(fid);
assert(numel(bytes) == 8 * n && strcmp(hash('sha256', char(bytes')), value.sha256), ...
    'Int64 sidecar size or SHA-256 mismatch');
source.rows = reshape(typecast(bytes, 'int64'), n, 1);
end
function [sample_ids, X] = view_rows(view, source)
% The view lists its rows explicitly; they are joined to the source by sample ID.
assert(isequal(ids(view.source_ids), {source.source_id}) && ...
    empty_value(optional_member(view, 'columns')), 'Raw source view mismatch');
sample_ids = ids(view.sample_ids);
[present, rows] = ismember(sample_ids, source.sample_ids);
assert(all(present), 'Unknown raw sample ID');
X = source.rows(rows, :);
end
function [library, digest] = loaded_methods_library()
% The libn4m file this process mapped, read from the kernel, and its SHA-256.
maps = strsplit(fileread('/proc/self/maps'), char(10));
paths = {};
for i = 1:numel(maps)
    token = regexp(maps{i}, '^(?:\S+\s+){5}(\S*/libn4m\.so\S*)$', 'tokens', 'once');
    if ~isempty(token), paths{end + 1} = token{1}; end %#ok<AGROW>
end
paths = unique(paths);
assert(numel(paths) == 1, 'Exactly one loaded Methods library required');
library = paths{1};
fid = fopen(library, 'r'); assert(fid >= 0, 'Cannot read the loaded Methods library');
bytes = fread(fid, Inf, 'uint8=>uint8'); fclose(fid);
digest = hash('sha256', char(bytes'));
end
function params = exact_params(decoded, text, allow_matrices)
% Methods parameters keep their exact JSON numbers: jsondecode is not correctly
% rounded, so each number token is re-read with the C library parser.
if nargin < 3, allow_matrices = false; end
assert(isstruct(decoded) && isscalar(decoded), 'Procedure parameters must be an object');
params = struct();
names = fieldnames(decoded);
for i = 1:numel(names)
    value = decoded.(names{i}); token = json_member(text, names{i});
    if ischar(value) || islogical(value)
        params.(names{i}) = value;
    elseif isnumeric(value)
        if token(1) == '['
            items = json_array_elements(token);
            if allow_matrices && ~isempty(items) && startsWith(strtrim(items{1}), '[')
                rows = cellfun(@(row) numeric_array(json_array_elements(row)), items, 'UniformOutput', false);
                params.(names{i}) = vertcat(rows{:});
            else
                params.(names{i}) = numeric_array(items);
            end
        else
            params.(names{i}) = exact_number(token);
        end
    else
        error('Procedure parameter %s must be a string, boolean, number or number array', names{i});
    end
end
end
function values = numeric_array(tokens)
values = reshape(cellfun(@exact_number, tokens), 1, []);
end
function value = exact_number(token)
token = strtrim(token);
assert(~isempty(regexp(token, '^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$', 'once')), ...
    'Procedure parameter arrays must hold JSON numbers');
[value, count] = sscanf(token, '%lf');
assert(count == 1 && isscalar(value), 'Invalid JSON number');
end
function text = procedure_outputs_json(native)
% Preserve native kind and order, including 1-by-1 double matrices.
parts = cell(1, numel(native));
for i = 1:numel(native)
    entry = native(i);
    value = entry.value;
    head = ['{"name":' jsonencode(entry.name) ',"kind":' jsonencode(entry.kind) ','];
    switch entry.kind
        case 'string_vector'
            items = cellfun(@jsonencode, reshape(value, 1, []), 'UniformOutput', false);
            parts{i} = [head '"values":[' strjoin(items, ',') ']}'];
        case 'int_vector'
            items = arrayfun(@(v) sprintf('%d', v), reshape(value, 1, []), 'UniformOutput', false);
            parts{i} = [head '"values":[' strjoin(items, ',') ']}'];
        case 'int64_vector'
            items = arrayfun(@int64_json, reshape(value, 1, []), 'UniformOutput', false);
            parts{i} = [head '"values":[' strjoin(items, ',') ']}'];
        case 'scalar'
            parts{i} = [head '"value":' f64_json(value) '}'];
        case 'double_matrix'
            rows = cell(1, size(value, 1));
            for r = 1:size(value, 1)
                rows{r} = ['[' strjoin(arrayfun(@f64_json, value(r, :), 'UniformOutput', false), ',') ']'];
            end
            parts{i} = sprintf('%s"rows":%d,"cols":%d,"values":[%s]}', head, ...
                size(value, 1), size(value, 2), strjoin(rows, ','));
        otherwise
            error('Methods result entry %s has unsupported procedure kind %s', entry.name, entry.kind);
    end
end
text = ['[' strjoin(parts, ',') ']'];
end
function text = f64_json(x)
% Exact binary64 as 17 significant digits; explicit non-finite tokens.
if isnan(x), text = '"NaN"';
elseif isinf(x), if x > 0, text = '"Infinity"'; else, text = '"-Infinity"'; end
else
    text = sprintf('%.17g', x);
    if isempty(regexp(text, '[.eE]', 'once')), text = [text '.0']; end
end
end
function text = int64_json(v)
% Octave prints an int64 exactly; beyond 2^53 - 1 it travels as its decimal string.
text = sprintf('%d', v);
if v > int64(9007199254740991) || v < -int64(9007199254740991), text = ['"' text '"']; end
end
function ok = same_json(a, b)
if isstruct(a) && isstruct(b) && isscalar(a) && isscalar(b)
    keys = sort(fieldnames(a));
    ok = isequal(keys, sort(fieldnames(b)));
    if ok
        for i = 1:numel(keys)
            if ~same_json(a.(keys{i}), b.(keys{i})), ok = false; return; end
        end
    end
elseif iscell(a) && iscell(b)
    ok = numel(a) == numel(b);
    if ok
        for i = 1:numel(a)
            if ~same_json(a{i}, b{i}), ok = false; return; end
        end
    end
else
    ok = isequaln(a, b);
end
end
function value = decode(text)
value = jsondecode(text, 'makeValidName', false);
end
function value = optional_member(object, name)
% Rust serde defaults omit empty receipts/losses/targets/influence fields.
if isfield(object, name), value = object.(name); else, value = []; end
end
function ok = empty_value(value)
if isstruct(value), ok = isempty(fieldnames(value)); else, ok = isempty(value); end
end
function value = nullable(value)
if isempty(value), value = NaN; end
end
function text = fallback(value, replacement)
if isempty(value), text = replacement; else, text = char(value); end
end
function value = cells(value)
if iscell(value), value = reshape(value, 1, []);
elseif isempty(value), value = {};
else, value = reshape(num2cell(value), 1, []); end
end
function names = ids(value)
if ischar(value), value = {value}; end
names = cells(value);
assert(~isempty(names) && all(cellfun(@(s) ischar(s) && ~isempty(strtrim(s)), names)) && ...
    numel(unique(names)) == numel(names), 'IDs/names must be unique nonempty strings');
end
function X = matrix_rows(value, rows, cols)
if iscell(value)
    value = cells(value); assert(numel(value) == rows, 'Numeric row count mismatch');
    X = zeros(rows, cols);
    for i = 1:rows
        row = value{i}; if iscell(row), row = cell2mat(row); end
        assert(isnumeric(row) && numel(row) == cols, 'Numeric column count mismatch');
        X(i, :) = reshape(row, 1, []);
    end
else
    assert(isnumeric(value) && numel(value) == rows * cols, 'Numeric matrix shape mismatch');
    if rows == 1 || cols == 1, X = reshape(value, rows, cols);
    else, assert(isequal(size(value), [rows cols]), 'Numeric matrix row/column order mismatch'); X = value; end
end
assert(all(isfinite(X(:))), 'Numeric matrices must be finite'); X = double(X);
end
function X = input_rows(value, rows, cols, directory, allow_missing)
% Exact binary64 sidecar; inline decimal JSON stays accepted but is not correctly rounded.
if nargin < 5, allow_missing = false; end
any_value = ischar(allow_missing) && strcmp(allow_missing, 'any');
assert(~any_value || isstruct(value), 'Unrestricted values need an exact binary64 sidecar');
if ~isstruct(value), X = matrix_rows(value, rows, cols); return; end
assert(isscalar(value) && isequal(sort(fieldnames(value)), sort({'encoding'; 'file'; 'shape'; 'sha256'})) && ...
    strcmp(value.encoding, 'binary64-le-row-major') && ischar(value.file) && ...
    ~isempty(regexp(value.file, '^[A-Za-z0-9_-][A-Za-z0-9._-]*$', 'once')) && ...
    isnumeric(value.shape) && isequal(reshape(value.shape, 1, []), [rows cols]) && ...
    ischar(value.sha256) && ~isempty(regexp(value.sha256, '^[0-9a-f]{64}$', 'once')), ...
    'Invalid binary64 numeric matrix reference');
fid = fopen(fullfile(directory, value.file), 'r'); assert(fid >= 0, 'Cannot read binary64 numeric matrix');
bytes = fread(fid, Inf, 'uint8=>uint8'); fclose(fid);
assert(numel(bytes) == 8 * rows * cols && strcmp(hash('sha256', char(bytes')), value.sha256), ...
    'Binary64 numeric matrix size or SHA-256 mismatch');
X = reshape(typecast(bytes, 'double'), cols, rows).';
if any_value, return; end
assert(all(isfinite(X(:)) | (allow_missing & isnan(X(:)))), 'Invalid non-finite numeric matrix value');
end
function ref = write_binary64(directory, name, X)
% Row-major little-endian binary64 sidecar, bound by its shape and SHA-256.
bytes = typecast(reshape(double(X).', 1, []), 'uint8');
fid = fopen(fullfile(directory, name), 'w'); assert(fid >= 0, 'Cannot write a binary64 sidecar');
written = fwrite(fid, bytes, 'uint8');
assert(fclose(fid) == 0 && written == numel(bytes), 'Cannot write a binary64 sidecar');
ref = struct('encoding', 'binary64-le-row-major', 'file', name, 'shape', size(X), ...
    'sha256', hash('sha256', char(bytes)));
end
function [axis, unit, steps] = owner_axis(model, axis, unit, calibration_unit)
% The output axis of the transformers and selectors, as Methods states it; never computed here.
% A step keeps its input axis only when Methods declares it column aligned with equal widths.
% Otherwise its fitted state must publish `axis`, in `axis_unit` when published and else in the
% unit of its fit axis, together with the `fit_axis` that the current axis is checked against.
% A step whose method takes the `axis` fit input must state its `fit_axis`. The unit of that fit
% axis is proven by the state's own `fit_axis_unit` or, without it, by `calibration_unit`: the
% unit of the axis this controller passed to the fit. A restored state has no calibration unit,
% so a fit axis without an owner unit is refused rather than labeled with the requested unit.
info = model.stepsInfo(); steps = {};
% `bound`: the current unit is proven to be the unit the fitted state saw at this step.
bound = ~isempty(calibration_unit) && strcmp(calibration_unit, unit);
for k = 1:numel(info)
    step = info(k);
    if any(strcmp(step.role, {'regressor', 'classifier', 'sample_filter'})), continue; end
    label = sprintf('step %d (%s): ', k - 1, step.method_id);
    assert(isfield(step, 'axis_input'), ['The Methods Octave binding does not state the ' ...
        'axis input requirement of its steps (no stepsInfo axis_input)']);
    assert(numel(axis) == step.n_features_in, [label 'the axis does not describe its input columns']);
    result = model.stepFitResult(k - 1);
    verified = isfield(result, 'fit_axis');
    assert(verified || strcmp(step.axis_input, 'none'), [label 'the method takes the axis fit ' ...
        'input but its fitted state states no fit_axis; the fitted axis cannot be verified']);
    if verified
        assert(isfield(result, 'fit_axis_columns'), [label 'the fitted state states a fit_axis ' ...
            'without its fit_axis_columns']);
        columns = double(result.fit_axis_columns(:)');
        assert(isequal(size(result.fit_axis), [1 numel(columns)]) && ...
            all(columns >= 0 & columns < numel(axis)), [label 'invalid Methods fit_axis entries']);
        assert(isequal(typecast(result.fit_axis, 'uint64'), typecast(axis(columns + 1), 'uint64')), ...
            [label 'the fitted state was fitted on another axis']);
        if isfield(result, 'fit_axis_unit')
            assert(isequal(result.fit_axis_unit, {unit}), ...
                [label 'Methods requires the fit axis in ' result.fit_axis_unit{1} ', not ' unit]);
            bound = true;
        else
            assert(bound, [label 'the fitted state does not state the unit of its fit axis, and ' ...
                'no calibration unit of this controller is bound to it; its output cannot be labeled']);
        end
    end
    if isfield(result, 'axis')
        assert(verified, [label 'the fitted state publishes an axis but no fit_axis; ' ...
            'the Methods library predates the spectral coordinate contract']);
        assert(isequal(size(result.axis), [1 step.n_features_out]) && all(isfinite(result.axis)), ...
            [label 'invalid Methods output axis']);
        axis = result.axis; basis = 'owner_fit_result';
        if isfield(result, 'axis_unit')
            assert(iscell(result.axis_unit) && numel(result.axis_unit) == 1 && ...
                ischar(result.axis_unit{1}) && ~isempty(result.axis_unit{1}), ...
                [label 'invalid Methods axis unit']);
            unit = result.axis_unit{1};
        end
    elseif step.column_aligned && step.n_features_in == step.n_features_out
        basis = 'column_aligned';
    else
        error('%sMethods states no output axis: the step is not column aligned and its fitted state publishes none', label);
    end
    steps{end + 1} = struct('step', k - 1, 'method_id', step.method_id, 'basis', basis, ...
        'fit_axis_verified', verified); %#ok<AGROW>
end
end
function digest = binary64_digest(X)
% SHA-256 of the effective matrix as row-major little-endian binary64.
digest = hash('sha256', char(typecast(reshape(double(X).', 1, []), 'uint8')));
end
function rows = json_rows(X)
rows = arrayfun(@(i) num2cell(X(i, :)), 1:size(X, 1), 'UniformOutput', false);
end
function bytes = byte_array(value)
if iscell(value), value = cell2mat(cells(value)); end
assert(isnumeric(value) && isvector(value) && ~isempty(value) && ...
    all(isfinite(value(:))) && all(value(:) == fix(value(:))) && ...
    all(value(:) >= 0 & value(:) <= 255) && numel(value) <= 134217728, 'Invalid bounded native byte array');
bytes = uint8(value(:)');
end
function prefix = namespace(key)
prefix = regexprep(key, ':(validation|outer|refit|predict|test)$', '');
end
function keys = ordered_keys(object)
assert(isstruct(object) && isscalar(object), 'Expected exact-key JSON object');
keys = fieldnames(object); tokens = cellfun(@(key) [namespace(key) char(1) key], keys, 'UniformOutput', false);
[~, order] = sort(tokens); keys = keys(order);
end
function value = is_retention(model)
% A recipe of Methods sample filters only (ABI 2.27 retention recipe).
info = model.stepsInfo();
value = ~isempty(info) && all(strcmp({info.role}, 'sample_filter'));
end
function n = stateful_steps(model)
% The fitted states of a native recipe: sample filters keep none.
info = model.stepsInfo();
n = sum([info.state_index] >= 0);
end
function steps = recipe(node, operator)
assert(isstruct(operator) && isfield(operator, 'type'), 'A current compiled Methods operator is required');
if strcmp(operator.type, 'N4mRolePipeline'), steps = cells(operator.steps);
else
    assert(startsWith(operator.type, 'n4m:') && numel(operator.type) > 4, 'Invalid native Methods operator');
    steps = {struct('class', operator.type, 'params', struct())};
end
assert(~isempty(steps) && numel(steps) <= 128, 'Methods recipes require 1 to 128 steps');
for i = 1:numel(steps)
    step = steps{i}; assert(isstruct(step) && isscalar(step));
    assert(all(ismember(fieldnames(step), {'class', 'methodId', 'params'})) && ...
        xor(isfield(step, 'class') && ~isempty(step.class), isfield(step, 'methodId') && ~isempty(step.methodId)), ...
        'Invalid closed native Methods recipe');
    if isfield(step, 'class') && ~isempty(step.class)
        assert(ischar(step.class) && startsWith(step.class, 'n4m:') && numel(step.class) > 4);
    else, assert(ischar(step.methodId) && ~isempty(step.methodId)); end
    if ~isfield(step, 'params'), step.params = struct(); end
    assert(isstruct(step.params) && isscalar(step.params), 'Methods parameters must be an object');
    steps{i} = step;
end
if isfield(node, 'params')
    assert(isstruct(node.params) && isscalar(node.params), 'Planned parameters must be an object');
    keys = fieldnames(node.params);
    for i = 1:numel(keys), steps{end}.params.(keys{i}) = node.params.(keys{i}); end
end
end
function specs = sample_augmentations(operator, operator_text, feature_axis)
% Closed training sample augmentation declarations of one native RolePipeline operator:
% {"methodId", "params", "variation_scope", "count", "selection", "axis"}. Parameters keep their
% exact JSON numbers. The seed is explicit: the controller derives none from the DAG seed. Methods
% validates the method, its parameters and its fit inputs, and refuses augmenters that mix targets.
specs = {};
if ~isfield(operator, 'sample_augmentations'), return; end
assert(strcmp(operator.type, 'N4mRolePipeline'), 'Sample augmentation needs an N4mRolePipeline operator');
declared = cells(operator.sample_augmentations);
tokens = json_array_elements(json_member(operator_text, 'sample_augmentations'));
assert(~isempty(declared) && numel(tokens) == numel(declared), ...
    'sample_augmentations must be a nonempty array of declarations');
fields = sort({'methodId'; 'params'; 'variation_scope'; 'count'; 'selection'; 'axis'});
for k = 1:numel(declared)
    spec = declared{k};
    % The optional `targets` names how generated rows get their targets: "inherited" (the
    % default, single-parent augmenters) or "mixed" (a supervised two-parent Methods mixture).
    mixed = false;
    if isstruct(spec) && isscalar(spec) && isfield(spec, 'targets')
        assert(ischar(spec.targets) && any(strcmp(spec.targets, {'inherited', 'mixed'})), ...
            'targets must be "inherited" or "mixed"');
        mixed = strcmp(spec.targets, 'mixed');
        spec = rmfield(spec, 'targets');
    end
    assert(isstruct(spec) && isscalar(spec) && isequal(sort(fieldnames(spec)), fields), ['A sample ' ...
        'augmentation declares exactly methodId, params, variation_scope, count, selection and axis, ' ...
        'and optionally targets']);
    assert(ischar(spec.methodId) && size(spec.methodId, 1) == 1 && ~isempty(strtrim(spec.methodId)) && ...
        ~startsWith(spec.methodId, 'n4m:'), 'An augmentation methodId names one Methods method');
    assert(ischar(spec.variation_scope) && any(strcmp(spec.variation_scope, {'batch', 'sample'})), ...
        'variation_scope must be batch or sample');
    assert(isnumeric(spec.count) && isscalar(spec.count) && spec.count == 1, 'Only count 1 is supported');
    assert(ischar(spec.selection) && strcmp(spec.selection, 'all'), 'Only selection all is supported');
    assert(islogical(spec.axis) && isscalar(spec.axis), ...
        'axis must state whether the augmenter receives the feature axis');
    params = exact_params(spec.params, json_member(tokens{k}, 'params'));
    assert(isfield(params, 'seed'), [spec.methodId ' needs an explicit seed']);
    assert(isnumeric(params.seed) && isscalar(params.seed) && params.seed >= 0 && ...
        params.seed == fix(params.seed) && params.seed <= 9007199254740991, ...
        'The augmentation seed must be an exact integer in [0, 2^53 - 1]');
    if spec.axis
        % Like the R SDK, no unit is converted: the augmenter receives the declared axis in nm.
        assert(~isempty(feature_axis), [spec.methodId ' receives the feature axis, which this ' ...
            'controller does not declare']);
        assert(strcmp(feature_axis.unit, 'nm'), ...
            'n4m augmenters take the axis in nanometres: the feature axis unit must be nm');
    end
    if mixed
        % The measured supervised profile: one batch draw over all fitting rows, in REFIT only.
        % Methods refuses a method that takes no targets or no lineage request.
        assert(numel(declared) == 1, ['A supervised mixture must be the only sample augmentation ' ...
            'of its operator: one draw mixes the whole fitting batch']);
        assert(strcmp(spec.variation_scope, 'batch'), ...
            'A supervised mixture needs variation_scope batch: one draw mixes the whole fitting batch');
        assert(~spec.axis, 'A supervised mixture takes no feature axis in this profile');
        assert(~isfield(params, 'return_lineage'), ['A supervised mixture must not declare ' ...
            'return_lineage: the controller always requests the Methods lineage']);
    end
    specs{end + 1} = struct('method_id', spec.methodId, 'params', params, ...
        'variation_scope', spec.variation_scope, 'axis', spec.axis, 'mixed', mixed, ...
        'declaration', tokens{k}); %#ok<AGROW>
end
end
function [G, T, partners, weights] = mixture_rows(method_id, X, Y, params)
% One draw of a supervised two-parent Methods mixture with its lineage: mixed rows and mixed
% targets in the input row order, the zero-based partner row of each and its primary weight
% (the partner has 1 - weight). Every value is the Methods output; nothing is recomputed here.
params.return_lineage = true;
result = n4m.procedure(method_id, X, params, [], Y);
assert(isstruct(result) && isequal(sort(fieldnames(result)), ...
    sort({'X'; 'Y'; 'partner_indices'; 'primary_weights'})), ...
    [method_id ' is not a supervised two-parent Methods mixture with lineage']);
n = size(X, 1);
G = result.X; T = result.Y;
partners = double(result.partner_indices(:)); weights = double(result.primary_weights(:));
assert(isa(G, 'double') && isreal(G) && isequal(size(G), size(X)) && all(isfinite(G(:))) && ...
    isa(T, 'double') && isreal(T) && isequal(size(T), size(Y)) && all(isfinite(T(:))), ...
    [method_id ' returned mixed rows or targets of another shape or non-finite values']);
assert(numel(partners) == n && all(partners == fix(partners) & partners >= 0 & partners < n) && ...
    numel(weights) == n && isreal(weights) && all(isfinite(weights)), ...
    [method_id ' returned a lineage that does not name one fitting partner and weight per row']);
end
function G = augmenter_rows(method_id, X, params, aux)
% One draw of a single-parent Methods augmenter: rows of the input's shape, in its row order.
result = n4m.procedure(method_id, X, params, [], [], aux);
assert(isstruct(result) && isequal(fieldnames(result), {'X'}), ...
    [method_id ' is not a single-parent Methods augmenter']);
G = result.X;
assert(isa(G, 'double') && isreal(G) && isequal(size(G), size(X)) && all(isfinite(G(:))), ...
    [method_id ' returned rows of another shape or non-finite values']);
end
function translated = native_steps(steps)
translated = cell(size(steps));
for i = 1:numel(steps)
    step = steps{i};
    if isfield(step, 'class') && ~isempty(step.class), method_id = step.class(5:end);
    else, method_id = step.methodId; end
    translated{i} = struct('method_id', method_id, 'params', step.params);
end
end
function classes = learner(model, classification)
% The terminal Methods role must match the declared task. Without a classification it is a
% regressor. With one it is a classifier whose fitted or imported classes are exactly the
% vocabulary ids 0..k-1: a fit scope that lacks a class is refused, never padded or reordered.
info = model.stepsInfo(); classes = [];
if isempty(classification)
    assert(~isempty(info) && strcmp(info(end).role, 'regressor'), ...
        'Methods Octave controller accepts regressors unless a classification is declared');
    return;
end
assert(~isempty(info) && strcmp(info(end).role, 'classifier'), ...
    'A declared classification requires a terminal Methods classifier');
classes = reshape(double(model.classes()), 1, []);
k = numel(classification.class_labels);
assert(isequal(classes, 0:k - 1), ['The Methods classifier knows class ids [%s], not the ' ...
    'declared vocabulary ids 0..%d'], num2str(classes), k - 1);
end
function schema = wrapper_schema(classification)
if isempty(classification), schema = 'dagml.methods.regression.v1';
else, schema = 'dagml.methods.classification.v1'; end
end
function record = class_record(classes)
% Lifecycle record of the fitted class ids; empty for a regressor.
record = struct();
if ~isempty(classes), record.class_ids = num2cell(classes); end
end
function line = read_json_line()
% Byte-wise input keeps a persistent pipe responsive before EOF, as the existing adapter.
line = '';
while true
    byte = fread(0, 1, 'char=>char');
    if isempty(byte), if isempty(line), line = -1; end; return; end
    if byte == char(10), return; end
    assert(numel(line) < 268435456, 'Process frame exceeds its bound');
    line(end + 1) = byte; %#ok<AGROW>
end
end
function token = json_member(text, wanted)
% Extract an exact top-level JSON token without converting a u64 to double.
i = 1; n = numel(text); keys = {}; token = '';
while i <= n && isspace(text(i)), i = i + 1; end
assert(i <= n && text(i) == '{', 'Expected JSON object'); i = i + 1;
while true
    while i <= n && (isspace(text(i)) || text(i) == ','), i = i + 1; end
    assert(i <= n, 'Incomplete JSON object');
    if text(i) == '}', break; end
    last = token_end(text, i); key = jsondecode(text(i:last));
    assert(ischar(key) && ~any(strcmp(keys, key)), 'Duplicate JSON object key'); keys{end + 1} = key;
    i = last + 1; while i <= n && isspace(text(i)), i = i + 1; end
    assert(i <= n && text(i) == ':', 'Expected JSON member colon'); i = i + 1;
    while i <= n && isspace(text(i)), i = i + 1; end
    last = token_end(text, i);
    if strcmp(key, wanted), token = strtrim(text(i:last)); end
    i = last + 1;
end
assert(~isempty(token), ['Missing JSON member ' wanted]);
end
function tokens = json_array_elements(text)
i = 1; n = numel(text); tokens = {};
while i <= n && isspace(text(i)), i = i + 1; end
assert(i <= n && text(i) == '[', 'Expected JSON array'); i = i + 1;
while true
    while i <= n && (isspace(text(i)) || text(i) == ','), i = i + 1; end
    assert(i <= n, 'Incomplete JSON array');
    if text(i) == ']', return; end
    last = token_end(text, i); tokens{end + 1} = text(i:last); i = last + 1;
end
end
function last = token_end(text, first)
in_string = false; escaped = false; depth = 0;
for i = first:numel(text)
    byte = text(i);
    if in_string
        if escaped, escaped = false;
        elseif byte == char(92), escaped = true;
        elseif byte == '"'
            in_string = false;
            if depth == 0, last = i; return; end
        end
    elseif byte == '"', in_string = true;
    elseif byte == '{' || byte == '[', depth = depth + 1;
    elseif byte == '}' || byte == ']'
        if depth == 0, last = i - 1; return; end
        depth = depth - 1; if depth == 0, last = i; return; end
    elseif depth == 0 && (byte == ',' || isspace(byte)), last = i - 1; return;
    end
end
last = numel(text);
end
function ok = lex_le(a, b)
index = find(a ~= b, 1); ok = isempty(index) || a(index) < b(index);
end
