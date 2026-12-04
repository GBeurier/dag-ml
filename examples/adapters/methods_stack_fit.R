# Fit the concrete recipe handed down by the process transport.
library(n4m)
payload <- jsonlite::fromJSON(Sys.getenv("DAGML_STACK_FIT"), simplifyDataFrame = FALSE)
fit <- n4m_estimator_fit(n4m_role_pipeline(payload$steps), payload$x, payload$y)
cat(jsonlite::toJSON(as.double(predict(fit, payload$query)), digits = NA))
