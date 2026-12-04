function methods_stack_fit()
% Fit the concrete recipe handed down by the process transport.
payload = jsondecode(fileread(getenv('DAGML_STACK_FIT')));
model = n4m.RolePipeline(payload.steps);
model.fit(payload.x, payload.y);
predicted = model.predict(payload.query);
fprintf('%s', jsonencode(num2cell(predicted(:))));
end
