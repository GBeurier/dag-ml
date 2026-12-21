function expand_template
% Qualify raw ordered template expansion through the public host binding.
cli = getenv('DAG_ML_CLI');
if isempty(cli)
    cli = 'dag-ml-cli';
end
testRoot = fileparts(mfilename('fullpath'));
fixture = fullfile(testRoot, '..', '..', '..', 'examples', 'fixtures', ...
    'ordered_template_python_v1.json');
request = fileread(fixture);
page = dagml.expandTemplate(request, 'start', 1, 'stop', '3', 'cli', cli);
assert(isequal(page, cliPage(cli, fixture)));
parsed = jsondecode(page);
assert(strcmp(parsed.profile, 'ordered-python-v1'));
assert(parsed.seed == 42 && parsed.entropy == 0 && parsed.total_count == 4);
assert(isequal([parsed.variants.index], [1, 2]));
assert(isequal(fieldnames(parsed.variants(1).value), {'z'; 'a'}));
assert(parsed.variants(1).value.z == 0.639426798458);
assert(strcmp(parsed.variants(1).value.a, 'y'));
assert(parsed.variants(2).value.z == 0.0250107552227);
assert(strcmp(parsed.variants(2).value.a, 'x'));
assert(~isempty(regexp(page, '"_sample_"\s*:\s*0\.639426798458[\s\S]*"_or_"\s*:\s*"y"', 'once')));

cafe = native2unicode(uint8([99, 97, 102, 195, 169]), 'UTF-8');
precision = ['{"profile":"ordered-python-v1","template":{"_or_":[1,1.0,9007199254740993,"', cafe, ...
    '"]},"seed":18446744073709551615,"entropy":18446744073709551614}'];
exact = dagml.expandTemplate(precision, 'cli', cli);
assert(token(exact, '"seed"\s*:\s*18446744073709551615,'));
assert(token(exact, '"value"\s*:\s*1,'));
assert(token(exact, '"value"\s*:\s*1\.0,'));
assert(token(exact, '"value"\s*:\s*9007199254740993,'));
assert(~isempty(strfind(char(unicode2native(exact, 'UTF-8')), char([99, 97, 102, 195, 169])))); %#ok<STREMP>

unseeded = ['{"profile":"ordered-python-v1","template":{"_sample_":{"distribution":"uniform","num":1}},', ...
    '"seed":null,"entropy":18446744073709551614}'];
entropyPage = dagml.expandTemplate(unseeded, 'cli', cli);
assert(token(entropyPage, '"seed"\s*:\s*null,'));
assert(token(entropyPage, '"entropy"\s*:\s*18446744073709551614,'));
assert(token(entropyPage, '"value"\s*:\s*0\.199084106919,'));

large = ['{"profile":"ordered-python-v1","template":{"_range_":[0,9007199254740993]},', ...
    '"seed":0,"entropy":0}'];
largePage = dagml.expandTemplate(large, 'start', '9007199254740993', ...
    'stop', '9007199254740994', 'cli', cli);
assert(token(largePage, '"index"\s*:\s*9007199254740993,'));
assert(token(largePage, '"total_count"\s*:\s*9007199254740994,'));
firstIndex = uint64(9007199254740992) + uint64(1);
assert(isequal(largePage, dagml.expandTemplate(large, 'start', firstIndex, 'cli', cli)));

assertRefusal(@() dagml.expandTemplate(struct(), 'cli', cli), ...
    'dagml:ExpandTemplate:Input', 'requestJson');
assertRefusal(@() dagml.expandTemplate(request, 'start', 2^53, 'cli', cli), ...
    'dagml:ExpandTemplate:Ordinal', 'start');
assertRefusal(@() dagml.expandTemplate(request, 'stop', '01', 'cli', cli), ...
    'dagml:ExpandTemplate:Ordinal', 'stop');
assertRefusal(@() dagml.expandTemplate(request, 'start', 3, 'stop', 1, 'cli', cli), ...
    'dagml:ExpandTemplate:CLI', 'Expected start <= stop');
unsupported = strrep(request, 'ordered-python-v1', 'unsupported');
assertRefusal(@() dagml.expandTemplate(unsupported, 'cli', cli), ...
    'dagml:ExpandTemplate:CLI', 'Unsupported generator profile');
disp('Ordered template JSON, UTF-8 bytes, exact page indices, and refusals passed.');
end

function yes = token(text, expression)
yes = ~isempty(regexp(text, expression, 'once'));
end

function page = cliPage(cli, fixture)
quote = char(39);
shellQuote = @(value) [quote, strrep(value, quote, [quote, '"', quote, '"', quote]), quote];
destination = [tempname(), '.json'];
[status, message] = system(strjoin({shellQuote(cli), 'expand-template', '--input', shellQuote(fixture), ...
    '--start', '1', '--stop', '3', '--output', shellQuote(destination), '2>&1'}, ' '));
assert(status == 0, message);
cleanup = onCleanup(@() delete(destination)); %#ok<NASGU>
page = fileread(destination);
end

function assertRefusal(call, identifier, message)
try
    call();
catch failure
    assert(strcmp(failure.identifier, identifier), failure.message);
    assert(~isempty(strfind(failure.message, message)), failure.message); %#ok<STREMP>
    return
end
error('dagml:Test:ExpectedFailure', 'Expected %s.', identifier);
end
