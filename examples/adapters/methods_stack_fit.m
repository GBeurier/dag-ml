function methods_stack_fit(spool)
% Fit the concrete recipe handed down by the process transport.
if nargin < 1, spool = ''; end
if ~isempty(spool)
    request = fullfile(spool, 'request.json');
    response = fullfile(spool, 'response.json');
    temporary = fullfile(spool, 'response.tmp');
    parent = str2double(getenv('DAGML_STACK_HOST_PID'));
    while getppid() == parent && ~exist(fullfile(spool, 'close'), 'file')
        if ~exist(request, 'file')
            pause(0.01);
            continue;
        end
        try
            result = struct();
            result.prediction = fit_payload(jsondecode(fileread(request)));
        catch failure
            result = struct('error', failure.message);
        end
        unlink(request);
        file = fopen(temporary, 'w');
        fprintf(file, '%s', jsonencode(result));
        fclose(file);
        movefile(temporary, response);
    end
else
    payload = jsondecode(fileread(getenv('DAGML_STACK_FIT')));
    fprintf('%s', jsonencode(fit_payload(payload)));
end
end

function predicted = fit_payload(payload)
model = n4m.RolePipeline(payload.steps);
cleanup = onCleanup(@() model.close());
model.fit(payload.x, payload.y);
values = model.predict(payload.query);
predicted = num2cell(values, 2);
end
