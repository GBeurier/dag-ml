#' Expand an ordered DAG-ML template
#'
#' @param request A UTF-8 JSON string with `profile`, `template`, `seed`
#'   and `entropy` fields.
#' @param start Zero-based inclusive start ordinal.
#' @param stop Exclusive stop ordinal, or `NULL` for the end of the expansion.
#' @param cli Path to `dag-ml-cli` or a command on `PATH`.
#' @return A UTF-8 JSON string containing the native template page.
#' @export
dagml_expand_template <- function(request, start = 0L, stop = NULL,
                                  cli = "dag-ml-cli") {
  if (!is.character(request) || length(request) != 1L ||
      is.na(request) || !nzchar(trimws(request))) {
    stop("request must be one non-empty JSON string", call. = FALSE)
  }
  cli <- dagml_initial_refit_path(cli, "cli", FALSE)
  args <- c("expand-template", "--start", dagml_template_ordinal(start, "start"))
  if (!is.null(stop))
    args <- c(args, "--stop", dagml_template_ordinal(stop, "stop"))
  input <- tempfile("dagml-template-", fileext = ".json")
  output <- tempfile("dagml-template-page-", fileext = ".json")
  on.exit(unlink(c(input, output)))
  writeBin(charToRaw(enc2utf8(request)), input)
  messages <- suppressWarnings(system2(cli, c(args, "--input", shQuote(input),
    "--output", shQuote(output)), stdout = TRUE, stderr = TRUE))
  status <- attr(messages, "status")
  if (!is.null(status) && status != 0L)
    stop(sprintf("dag-ml expand-template failed (exit %d): %s", status,
                 paste(messages, collapse = "\n")), call. = FALSE)
  if (!file.exists(output))
    stop("dag-ml expand-template exited without writing a page", call. = FALSE)
  page <- rawToChar(readBin(output, "raw", n = file.size(output)))
  Encoding(page) <- "UTF-8"
  page
}

dagml_template_ordinal <- function(value, label) {
  if (length(value) == 1L && !is.na(value)) {
    if (is.character(value) && grepl("\\A(?:0|[1-9][0-9]*)\\z", value, perl = TRUE))
      return(value)
    if ((is.integer(value) || is.double(value)) && !is.object(value) && is.finite(value) &&
        value >= 0 && value <= 2^53 - 1 && value == floor(value))
      return(if (value == 0) "0" else sprintf("%.0f", value))
  }
  stop(sprintf("%s must be a non-negative safe whole number or an unsigned decimal string",
               label), call. = FALSE)
}
