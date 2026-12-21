function graph = compilePipelineDslGraph(dslJson, nativeLibrary)
% Compile exact pipeline DSL JSON through the native DAG-ML graph compiler.
if nargin < 2
    nativeLibrary = getenv('DAGML_NATIVE_LIBRARY');
end
if isstring(dslJson) && isscalar(dslJson)
    dslJson = char(dslJson);
end
if isstring(nativeLibrary) && isscalar(nativeLibrary)
    nativeLibrary = char(nativeLibrary);
end
if ~ischar(dslJson) || ~isrow(dslJson) || isempty(strtrim(dslJson))
    error('dagml:CompilePipelineDslGraph:Input', 'Pipeline DSL must be non-empty JSON text.');
end
if ~ischar(nativeLibrary) || ~isrow(nativeLibrary) || isempty(strtrim(nativeLibrary))
    error('dagml:CompilePipelineDslGraph:Library', 'Pass the native library path or set DAGML_NATIVE_LIBRARY.');
end
bytes = dagml.compilePipelineDslGraphNative(unicode2native(dslJson, 'UTF-8'), nativeLibrary);
graph = jsondecode(native2unicode(reshape(bytes, 1, []), 'UTF-8'));
end
