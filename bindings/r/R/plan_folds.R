#' Plan cross-validation folds with the native DAG-ML CLI
#'
#' @param request A named list with `kind`, `id`, and `n_splits`. For
#'   `"interleaved"`, supply `sample_ids` in input row order. For `"grouped"`,
#'   supply a named `sample_groups` list and `group_order` for ties between
#'   groups of equal size. Supply the ID arrays as unnamed lists of strings.
#' @param cli Path to `dag-ml-cli` or a command on `PATH`.
#' @return Native FoldSet decoded as an R list.
#' @export
dagml_plan_folds <- function(request, cli = "dag-ml-cli") {
  cli <- dagml_initial_refit_path(cli, "cli", FALSE)
  input <- tempfile("dagml-fold-request-", fileext = ".json")
  output <- tempfile("dagml-fold-set-", fileext = ".json")
  on.exit(unlink(c(input, output)))
  jsonlite::write_json(request, input, auto_unbox = TRUE, digits = NA)
  messages <- suppressWarnings(system2(cli, c("plan-folds", "--request",
    shQuote(input), "--output", shQuote(output)), stdout = TRUE, stderr = TRUE))
  status <- attr(messages, "status")
  if (!is.null(status) && status != 0L)
    stop(sprintf("dag-ml plan-folds failed (exit %d): %s", status,
                 paste(messages, collapse = "\n")), call. = FALSE)
  if (!file.exists(output))
    stop("dag-ml plan-folds exited without writing a fold set", call. = FALSE)
  jsonlite::fromJSON(output, simplifyVector = FALSE, bigint_as_char = TRUE)
}
