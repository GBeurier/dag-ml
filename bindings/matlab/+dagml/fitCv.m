function result = fitCv(dsl, controllers, envelope, adapter, varargin)
%FITCV Run FIT_CV only on one concrete pipeline over its precomputed FoldSet.
%   The DSL split invocation carries the FoldSet (for example a single
%   resampled holdout computed by a host splitter). DAG-ML validates and
%   schedules the folds and scores each validation fold. Nothing is
%   selected, refitted or averaged. Options: 'cli', 'output',
%   'processWorkers', 'processTimeoutMs', 'processRetries', 'planId',
%   'runId', 'rootSeed'.
if ispc
    error('dagml:FitCv:Platform', 'fitCv requires a POSIX shell.');
end
parser = inputParser;
addParameter(parser, 'cli', 'dag-ml-cli');
addParameter(parser, 'output', '');
addParameter(parser, 'processWorkers', 1);
addParameter(parser, 'processTimeoutMs', 30000);
addParameter(parser, 'processRetries', 0);
addParameter(parser, 'planId', 'plan:cli.process.dsl.fit.cv');
addParameter(parser, 'runId', 'run:cli.process.dsl.fit.cv');
addParameter(parser, 'rootSeed', 12345);
parse(parser, varargin{:});
options = parser.Results;
inputs = {'--dsl', requiredFile(dsl, 'dsl'), ...
    '--controllers', requiredFile(controllers, 'controllers'), ...
    '--envelope', requiredFile(envelope, 'envelope'), ...
    '--adapter', requiredFile(adapter, 'adapter')};
cliArgs = [{scalarText(options.cli, 'CLI'), 'run-process-dsl-fit-cv'}, inputs, ...
    {'--plan-id', scalarText(options.planId, 'plan ID'), ...
    '--run-id', scalarText(options.runId, 'run ID'), ...
    '--root-seed', integerOption(options.rootSeed, 'rootSeed', 0), ...
    '--process-workers', integerOption(options.processWorkers, 'processWorkers', 1), ...
    '--process-timeout-ms', integerOption(options.processTimeoutMs, 'processTimeoutMs', 1), ...
    '--process-retries', integerOption(options.processRetries, 'processRetries', 0)}];
temporaryOutput = isempty(options.output);
if temporaryOutput
    output = [tempname(), '.json'];
    cleanup = onCleanup(@() deleteIfExists(output)); %#ok<NASGU>
else
    output = scalarText(options.output, 'output');
end
cliArgs(end + 1:end + 2) = {'--output', output};
quoted = cellfun(@shellQuote, cliArgs, 'UniformOutput', false);
[status, message] = system(strjoin(quoted, ' '));
if status ~= 0
    error('dagml:FitCv:CLI', 'dag-ml FIT_CV failed (exit %d): %s', status, strtrim(message));
end
if exist(output, 'file') ~= 2
    error('dagml:FitCv:MissingOutcome', 'dag-ml FIT_CV exited without writing an outcome.');
end
result = jsondecode(fileread(output), 'makeValidName', false);
if ~isfield(result, 'node_results') || ~isfield(result, 'prediction_blocks') || ...
        ~isfield(result, 'scores')
    error('dagml:FitCv:MissingEvidence', 'dag-ml FIT_CV outcome lacks results, predictions or scores.');
end
end

function path = requiredFile(value, label)
path = scalarText(value, label);
if exist(path, 'file') ~= 2
    error('dagml:FitCv:MissingFile', '%s does not exist: %s', label, path);
end
end

function text = scalarText(value, label)
if ischar(value) && isrow(value)
    text = value;
elseif isstring(value) && isscalar(value)
    text = char(value);
else
    error('dagml:FitCv:Option', '%s must be scalar text.', label);
end
if isempty(strtrim(text)) || any(text == char(0)) || ...
        any(text == char(10)) || any(text == char(13))
    error('dagml:FitCv:Option', ...
        '%s must be non-empty text without control characters.', label);
end
end

function text = integerOption(value, label, minimum)
if ~isnumeric(value) || ~isscalar(value) || ~isfinite(value) || ...
        value < minimum || value ~= fix(value)
    error('dagml:FitCv:Option', '%s must be an integer >= %d.', label, minimum);
end
text = sprintf('%.0f', value);
end

function quoted = shellQuote(value)
quote = char(39);
quoted = [quote, strrep(value, quote, [quote, '"', quote, '"', quote]), quote];
end

function deleteIfExists(path)
if exist(path, 'file') == 2
    delete(path);
end
end
