# Fit the concrete recipe handed down by the process transport.
library(n4m)

fit_payload <- function(payload) {
  fit <- n4m_estimator_fit(n4m_role_pipeline(payload$steps), payload$x, payload$y)
  as.double(predict(fit, payload$query))
}

if ("--jsonl" %in% commandArgs(trailingOnly = TRUE)) {
  stream <- file("stdin", open = "r")
  repeat {
    line <- readLines(stream, n = 1L, warn = FALSE)
    if (!length(line)) break
    result <- tryCatch(
      list(prediction = fit_payload(jsonlite::fromJSON(line, simplifyDataFrame = FALSE))),
      error = function(error) list(error = conditionMessage(error))
    )
    cat(jsonlite::toJSON(result, digits = NA), "\n", sep = "")
    flush(stdout())
  }
  close(stream)
} else {
  payload <- jsonlite::fromJSON(Sys.getenv("DAGML_STACK_FIT"), simplifyDataFrame = FALSE)
  cat(jsonlite::toJSON(fit_payload(payload), digits = NA))
}
