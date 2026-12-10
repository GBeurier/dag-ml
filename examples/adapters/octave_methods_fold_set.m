function out = octave_methods_fold_set(request_path, output_path, fold_set_path)
%OCTAVE_METHODS_FOLD_SET Run one Methods splitter and emit its DAG-ML FoldSet.
%   OCTAVE_METHODS_FOLD_SET(REQUEST.json, OUT.json, FOLD_SET.json) calls the
%   public Methods procedure binding (n4m.procedure) on the request's rows and
%   writes the folds as a DAG-ML FoldSet. Methods owns the split arithmetic and
%   the fold order; DAG-ML owns the FoldSet contract, its leakage checks and
%   every later use. This adapter only maps returned row indices to sample IDs.
%
%   The request carries the splitter's live libn4m manifest entry. Parameter
%   names and types and the y/groups input demands come from that entry, never
%   from a per-method table: undeclared inputs are not passed, a required input
%   must be supplied and an unknown parameter is refused. Doubles travel as
%   IEEE-754 bit patterns and matrices as binary64 sidecars, because jsondecode
%   is not correctly rounded; a non-finite value is refused before Methods runs,
%   as in the role adapter's sidecars. Group labels reach Methods as first-seen integer
%   codes (the native group splitters compare labels for equality only); the
%   FoldSet keeps the labels in sample_groups so DAG-ML refuses any fold that
%   puts one group on both sides. Each Methods fold becomes FoldSet fold
%   n4m.fold.<i> with train and validation IDs in native order. A set in which
%   some sample is not validated exactly once uses partition_mode resampled.
request = jsondecode(fileread(request_path), 'makeValidName', false);
entry = request.manifest_entry;
method = request.method_id;
require(ischar(method) && strcmp(entry.method_id, method), 'manifest entry is not the requested splitter');
require(any(strcmp(cellify(entry.roles), 'splitter')), ...
    sprintf('Methods declares ''%s'' without the splitter role', method));
ids = cellify(request.sample_ids);
n = numel(ids);
require(n >= 2 && numel(unique(ids)) == n, 'splitter sample IDs must be unique, at least two');
X = matrix(request.x, fileparts(request_path), n);
params = typed_params(entry, request.params, method);
demand = entry.inputs;
Y = [];
if supplied(demand, 'y', ~isempty(request.y), method)
    Y = matrix(request.y, fileparts(request_path), n);
end
aux = struct();
labels = {};
if supplied(demand, 'groups', ~isempty(request.groups), method)
    labels = cellify(request.groups);
    require(numel(labels) == n, 'splitter groups must hold one label per sample');
    [~, first, codes] = unique(labels, 'stable');
    require(numel(first) >= 1, 'splitter groups are empty');
    aux.groups = int64(codes(:));
end
names = fieldnames(demand);
for k = 1:numel(names)
    require(any(strcmp(names{k}, {'y', 'groups'})) || ~strcmp(demand.(names{k}), 'required'), ...
        sprintf('splitter ''%s'' requires input %s, which this adapter does not supply', method, names{k}));
end
started = tic();
native = n4m.procedure(method, X, params, [], Y, aux);
elapsed_ms = toc(started) * 1000;
require(isfield(native, 'folds') && numel(native.folds) >= 1, sprintf('splitter ''%s'' returned no fold', method));
counts = zeros(n, 1);
folds = cell(1, numel(native.folds));
raw = cell(1, numel(native.folds));
for f = 1:numel(native.folds)
    train = rows(native.folds(f).train, n, method, 'train');
    test = rows(native.folds(f).test, n, method, 'test');
    require(~isempty(train) && ~isempty(test), sprintf('splitter ''%s'' returned an empty fold side', method));
    counts(test + 1) = counts(test + 1) + 1;
    folds{f} = struct('fold_id', sprintf('n4m.fold.%d', f - 1), ...
        'train_sample_ids', {ids(train + 1)}, 'validation_sample_ids', {ids(test + 1)}, ...
        'metadata', struct());
    raw{f} = struct('train', {num2cell(train(:).')}, 'test', {num2cell(test(:).')});
end
if isempty(labels)
    groups = struct();
else
    groups = containers.Map(ids, labels);
end
fold_set = struct('id', request.fold_set_id, 'sample_ids', {ids}, 'folds', {folds}, ...
    'sample_groups', groups);
if ~all(counts == 1)
    fold_set.partition_mode = 'resampled';
end
write_text(fold_set_path, jsonencode(fold_set));
out = struct('method_id', method, 'fold_count', numel(folds), 'native_folds', {raw}, ...
    'inputs_passed', struct('y', ~isempty(Y), 'groups', ~isempty(labels)), ...
    'partition_mode', ifelse(all(counts == 1), 'partition', 'resampled'), ...
    'methods_package_version', n4m.version(), 'elapsed_ms', elapsed_ms);
write_text(output_path, jsonencode(out));
end

function params = typed_params(entry, requested, method)
declared = entry.params;
if isstruct(declared)
    declared = num2cell(declared);
end
params = struct();
requested = cellify(requested);
for k = 1:numel(requested)
    p = requested{k};
    match = find(cellfun(@(d) strcmp(d.name, p.name), declared), 1);
    require(~isempty(match), sprintf('splitter ''%s'' has no parameter ''%s'' in this Methods build', method, p.name));
    switch declared{match}.type
        case 'double'
            params.(p.name) = from_bits(p.bits);
        case 'int'
            value = from_bits(p.bits);
            require(value == fix(value), sprintf('parameter %s must be an integer', p.name));
            params.(p.name) = value;
        case 'bool'
            require(islogical(p.bool), sprintf('parameter %s must be a boolean', p.name));
            params.(p.name) = p.bool;
        case {'enum', 'string'}
            require(ischar(p.text), sprintf('parameter %s must be text', p.name));
            params.(p.name) = p.text;
        otherwise
            error('octave_methods_fold_set:parameter', 'unsupported Methods parameter type %s', declared{match}.type);
    end
end
end

function yes = supplied(demand, name, given, method)
value = 'none';
if isfield(demand, name)
    value = demand.(name);
end
require(any(strcmp(value, {'none', 'optional', 'required'})), sprintf('unknown Methods input demand %s', value));
require(~strcmp(value, 'required') || given, sprintf('splitter ''%s'' requires %s', method, name));
yes = ~strcmp(value, 'none') && given;
end

function values = matrix(spec, directory, height)
require(strcmp(spec.encoding, 'binary64-le-row-major'), 'matrices travel as binary64-le-row-major sidecars');
shape = spec.shape(:).';
require(numel(shape) == 2 && shape(1) == height && shape(2) >= 1, 'matrix rows must align with the sample IDs');
path = fullfile(directory, spec.file);
fid = fopen(path, 'rb');
require(fid >= 0, ['cannot open ' path]);
bytes = fread(fid, Inf, 'uint8=>uint8');
fclose(fid);
require(numel(bytes) == 8 * prod(shape), 'matrix sidecar byte length differs from its shape');
require(strcmp(hash('sha256', char(bytes(:).')), spec.sha256), 'matrix sidecar SHA-256 differs');
values = reshape(typecast(bytes(:).', 'double'), shape(2), shape(1)).';
require(all(isfinite(values(:))), 'splitter matrices must hold finite values');
end

function indexes = rows(value, n, method, side)
indexes = double(value(:));
require(all(indexes == fix(indexes)) && all(indexes >= 0) && all(indexes < n) && ...
    numel(unique(indexes)) == numel(indexes), sprintf('splitter ''%s'' returned invalid %s rows', method, side));
end

function value = from_bits(bits)
require(ischar(bits) && numel(bits) == 16, 'doubles travel as 16 hex digits of their IEEE-754 bits');
bytes = uint8(sscanf(bits, '%2x'));
value = typecast(bytes(end:-1:1).', 'double');
end

function values = cellify(value)
if iscell(value)
    values = value(:).';
elseif ischar(value)
    values = {value};
elseif isstruct(value)
    values = num2cell(value(:).');
else
    values = num2cell(value(:).');
end
end

function value = ifelse(condition, yes, no)
if condition
    value = yes;
else
    value = no;
end
end

function write_text(path, text)
fid = fopen(path, 'w');
require(fid >= 0, ['cannot write ' path]);
fputs(fid, text);
fclose(fid);
end

function require(condition, message)
if ~condition
    error('octave_methods_fold_set:refused', '%s', message);
end
end
