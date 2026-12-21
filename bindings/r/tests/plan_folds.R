library(dagml)

cli <- Sys.getenv("DAGML_PLAN_FOLDS_TEST_CLI")
if (nzchar(cli)) {
  sample_ids <- c("S90", "s2", "S12", "S4", "s105", "S31", "s008",
                  "S77", "s19", "S50", "s3", "S01", "S104")
  interleaved <- dagml_plan_folds(
    list(kind = "interleaved", id = "folds:test", n_splits = 12L,
         sample_ids = as.list(sample_ids)), cli)
  stopifnot(identical(vapply(interleaved$folds, `[[`, "", "fold_id"),
                      paste0("fold", 0:11)),
            setequal(unlist(interleaved$folds[[1L]]$validation_sample_ids),
                     sample_ids[c(1L, 13L)]),
            identical(interleaved$folds[[11L]]$validation_sample_ids,
                      list(sample_ids[[11L]])))
  groups <- stats::setNames(c("a", "A", "x", "A", "x", "a"), sample_ids[1:6])
  request <- list(kind = "grouped", id = "folds:test", n_splits = 3L,
                  sample_groups = as.list(groups), group_order = list("a", "A", "x"))
  grouped <- dagml_plan_folds(request, cli)
  stopifnot(identical(lapply(grouped$folds, function(fold)
    unique(unname(groups[unlist(fold$validation_sample_ids)]))),
    list("a", "A", "x")))
  request$group_order <- list("a", "a", "x")
  refusal <- tryCatch(dagml_plan_folds(request, cli), error = identity)
  stopifnot(inherits(refusal, "error"), grepl("group order", conditionMessage(refusal)))
} else {
  message("Set DAGML_PLAN_FOLDS_TEST_CLI to run the native fold-planning contract test")
}
