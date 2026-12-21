function shared_branch_terminal
% Compile a shared terminal estimator through the public MATLAB/Octave facade.
testRoot = fileparts(mfilename('fullpath'));
fixture = fullfile(testRoot, '..', '..', '..', 'examples', ...
    'pipeline_dsl_shared_branch_terminal.json');
graph = dagml.compilePipelineDslGraph(fileread(fixture));
nodes = graph.nodes;
if isstruct(nodes)
    nodes = num2cell(nodes);
end
models = nodes(cellfun(@(node) strcmp(node.kind, 'model'), nodes));
assert(numel(models) == 2, 'Expected one model per branch.');
branches = {'z', 'a'};
operators = {'SNV', 'MSC'};
assert(numel(graph.edges) == numel(models));
for index = 1:numel(models)
    model = models{index};
    assert(strcmp(model.operator, 'Ridge'));
    assert(isequal(model.params, struct('alpha', 1.5)));
    assert(strcmp(model.metadata.dsl_name, 'shared'));
    assert(strcmp(model.metadata.dsl_branch, branches{index}));
    assert(strcmp(model.metadata.dsl_branch_mode, 'duplication'));
    incoming = graph.edges(arrayfun(@(edge) strcmp(edge.target.node_id, model.id), graph.edges));
    assert(numel(incoming) == 1);
    source = nodes(cellfun(@(node) strcmp(node.id, incoming.source.node_id), nodes));
    assert(numel(source) == 1);
    assert(strcmp(source{1}.kind, 'transform'));
    assert(strcmp(source{1}.operator, operators{index}));
    assert(strcmp(source{1}.metadata.dsl_branch, branches{index}));
end

try
    dagml.compilePipelineDslGraph('{');
    error('dagml:Test:ExpectedFailure', 'Malformed JSON must fail compilation.');
catch failure
    assert(strcmp(failure.identifier, 'dagml:CompilePipelineDslGraph:Compiler'));
end
end
