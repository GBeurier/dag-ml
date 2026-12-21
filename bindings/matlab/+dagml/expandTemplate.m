function pageJson = expandTemplate(requestJson, varargin)
%EXPANDTEMPLATE Return an ordered DAG-ML template page as JSON text.
%   PAGEJSON = dagml.expandTemplate(REQUESTJSON) expands an ordered-python-v1
%   request with template, seed, and entropy fields.
%   Name-value options: 'start' (inclusive, default 0), 'stop' (exclusive,
%   default [] for the end), and 'cli' (default 'dag-ml-cli').
%   Ordinals can be integer scalars, safe whole floating-point numbers, or
%   unsigned decimal text. The CLI validates the template and page bounds.
if ispc
    error('dagml:ExpandTemplate:Platform', 'expandTemplate requires a POSIX shell.');
end
parser = inputParser;
addParameter(parser, 'start', 0);
addParameter(parser, 'stop', []);
addParameter(parser, 'cli', 'dag-ml-cli');
parse(parser, varargin{:});
options = parser.Results;

requestJson = scalarText(requestJson, 'requestJson');
cli = scalarText(options.cli, 'cli');
if any(cli == char(10)) || any(cli == char(13))
    error('dagml:ExpandTemplate:Input', 'cli must be a command or file path without line breaks.');
end
args = {cli, 'expand-template', '--start', ordinal(options.start, 'start')};
if ~isequal(options.stop, [])
    args(end + 1:end + 2) = {'--stop', ordinal(options.stop, 'stop')};
end

inputPath = [tempname(), '.json'];
outputPath = [tempname(), '.json'];
cleanup = onCleanup(@() deleteTemporaryFiles(inputPath, outputPath)); %#ok<NASGU>
writeJson(inputPath, requestJson);
args(end + 1:end + 4) = {'--input', inputPath, '--output', outputPath};
quoted = cellfun(@shellQuote, args, 'UniformOutput', false);
[status, output] = system([strjoin(quoted, ' '), ' 2>&1']);
if status ~= 0
    error('dagml:ExpandTemplate:CLI', 'dag-ml expand-template failed (exit %d): %s', ...
        status, strtrim(output));
end

handle = fopen(outputPath, 'rb');
if handle < 0
    error('dagml:ExpandTemplate:Output', 'dag-ml expand-template did not write a page.');
end
closeOutput = onCleanup(@() fclose(handle)); %#ok<NASGU>
pageJson = native2unicode(fread(handle, Inf, '*uint8').', 'UTF-8');
end

function text = scalarText(value, label)
if isstring(value) && isscalar(value)
    value = char(value);
end
if ~ischar(value) || ~isrow(value) || isempty(strtrim(value)) || any(value == char(0))
    error('dagml:ExpandTemplate:Input', '%s must be non-empty scalar text.', label);
end
text = value;
end

function text = ordinal(value, label)
if isstring(value) && isscalar(value)
    value = char(value);
end
if ischar(value) && isrow(value) && ~isempty(regexp(value, '^(0|[1-9][0-9]*)\z', 'once'))
    text = value;
    return
end
if isnumeric(value) && isscalar(value) && isreal(value) && isfinite(value) && value >= 0
    if isinteger(value)
        text = sprintf('%u', value);
        return
    end
    if value <= flintmax(class(value)) - 1 && value == fix(value)
        text = sprintf('%.0f', abs(value));
        return
    end
end
error('dagml:ExpandTemplate:Ordinal', ...
    '%s must be a safe non-negative whole number, integer scalar, or unsigned decimal text.', label);
end

function writeJson(path, text)
bytes = unicode2native(text, 'UTF-8');
if ~isequal(native2unicode(bytes, 'UTF-8'), text)
    error('dagml:ExpandTemplate:Input', 'requestJson must be valid Unicode text.');
end
handle = fopen(path, 'wb');
if handle < 0
    error('dagml:ExpandTemplate:Input', 'Could not open the temporary JSON request.');
end
closeInput = onCleanup(@() fclose(handle)); %#ok<NASGU>
if fwrite(handle, bytes, 'uint8') ~= numel(bytes)
    error('dagml:ExpandTemplate:Input', 'Could not write the whole JSON request.');
end
end

function quoted = shellQuote(value)
quote = char(39);
quoted = [quote, strrep(value, quote, [quote, '"', quote, '"', quote]), quote];
end

function deleteTemporaryFiles(varargin)
for index = 1:numel(varargin)
    path = varargin{index};
    if exist(path, 'file') == 2
        delete(path);
    end
end
end
