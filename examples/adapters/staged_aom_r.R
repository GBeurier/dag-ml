#!/usr/bin/env Rscript
# Staged selection JSONL controller using the public Methods R roles.
library(n4m)

calibration <- jsonlite::fromJSON(Sys.getenv("AOM_CALIBRATION"))
input <- file("stdin", open = "r")
operators <- c(identity = 0L, finite_difference = 15L, detrend_poly = 7L)
describe_candidate <- function(candidate) {
  chain <- candidate$params$chain
  parameters <- lapply(chain, function(op) as.numeric(op[[2]]))
  kinds <- vapply(chain, function(op) {
    kind <- op[[1]]
    if (is.character(kind)) as.integer(operators[kind]) else as.integer(kind)
  }, integer(1))
  defaults <- list(op_kinds = kinds,
                   param_offsets = c(0L, cumsum(lengths(parameters))),
                   chain_params = as.numeric(unlist(parameters)),
                   scale_x = FALSE, scale_y = FALSE)
  if (is.null(candidate$params$fit)) defaults else modifyList(defaults, candidate$params$fit)
}

repeat {
  line <- readLines(input, n = 1L, warn = FALSE)
  if (!length(line)) break
  task <- jsonlite::fromJSON(line, simplifyVector = FALSE)
  if (!is.null(task$type)) {
    stopifnot(task$schema_version == 1L)
    if (task$type == "init") {
      stopifnot(task$controller_id == "controller:staged.selection")
      cat('{"type":"ack","schema_version":1,"status":"initialized"}\n')
      flush(stdout())
      next
    }
    stopifnot(task$type == "close")
    break
  }
  reply <- list(fold_set_fingerprint = task$fold_set_fingerprint)
  if (task$operation == "plan") {
    scope <- task$fold_set_fingerprint
    sample_ids <- unlist(task$fold_set$sample_ids)
    index <- match(sample_ids, calibration$calibration_ids)
    stopifnot(!anyNA(index), length(index) == length(calibration$calibration_ids))
    x <- calibration$x[index, , drop = FALSE]
    y <- calibration$y[index]
    each <- lapply(task$fold_set$folds, function(fold) unlist(fold$validation_sample_ids))
    fold_ids <- rep(seq_along(each) - 1L, lengths(each))[match(sample_ids, unlist(each))]
    reply$operation <- "ready"
  } else if (task$operation == "refit") {
    stopifnot(identical(scope, task$fold_set_fingerprint))
    candidate <- task$candidate
    model <- do.call(n4m_aom_chain_fixed_fit,
      c(describe_candidate(candidate),
        list(head = candidate$group, param = candidate$params$parameter)))
    model <- n4m_estimator_fit(model, x, y)
    holdout <- jsonlite::fromJSON(Sys.getenv("AOM_HOLDOUT"))
    jsonlite::write_json(as.numeric(predict(model, holdout)), Sys.getenv("AOM_PREDICTIONS"),
                         digits = NA)
    reply$operation <- "fitted"
    reply$candidate_id <- candidate$id
    reply$model <- list(handle = 1L, kind = "model", owner_controller = "controller:methods.aom")
  } else {
    stopifnot(identical(scope, task$fold_set_fingerprint),
              task$operation %in% c("screen", "exact_score"))
    reply$operation <- "scores"
    reply$scores <- lapply(task$candidates, function(candidate) {
      params <- describe_candidate(candidate)
      ridge <- candidate$group == "ridge"
      if (!is.null(task$policy)) params <- modifyList(params, task$policy)
      role <- do.call(n4m_aom_chain_scores, c(params, list(
        chain_offsets = c(0L, length(params$op_kinds)), cv = length(each),
        heads = candidate$group,
        ridge_lambdas = if (ridge) candidate$params$parameter else numeric(),
        pls_components = if (!ridge) candidate$params$parameter else integer()
      )))
      result <- n4m_run(role, x, y, fold_ids = fold_ids)
      stopifnot(result$score_only == 1, nrow(result$candidate_scores) == 1L)
      list(candidate_id = candidate$id, loss = result$candidate_scores[1, 5])
    })
  }
  cat(jsonlite::toJSON(reply, auto_unbox = TRUE, digits = NA), "\n", sep = "")
  flush(stdout())
}
close(input)
