library(dagml)

cli <- Sys.getenv("DAGML_EXPAND_TEMPLATE_TEST_CLI", Sys.which("dag-ml-cli"))
if (!nzchar(cli)) {
  message("Set DAGML_EXPAND_TEMPLATE_TEST_CLI to run the ordered template contract test")
} else {
  # Same request as examples/fixtures/ordered_template_python_v1.json.
  request <- paste0('{"profile":"ordered-python-v1","template":{',
    '"z":{"_sample_":{"distribution":"uniform","from":0,"to":1,"num":2}},',
    '"a":{"_or_":["x","y"]}},"seed":42,"entropy":17}')
  page <- dagml_expand_template(request, start = "1", stop = 3L, cli = cli)
  parsed <- jsonlite::fromJSON(page, simplifyVector = FALSE)
  stopifnot(identical(parsed$profile, "ordered-python-v1"),
    parsed$seed == 42, parsed$entropy == 0, parsed$total_count == 4,
    identical(unlist(lapply(parsed$variants, `[[`, "index")), 1:2),
    identical(parsed$variants[[1]]$value, list(z = 0.639426798458, a = "y")),
    identical(parsed$variants[[2]]$value, list(z = 0.0250107552227, a = "x")),
    identical(parsed$variants[[1]]$choices, list(list(`_sample_` = 0.639426798458), list(`_or_` = "y"))),
    identical(parsed$variants[[2]]$choices, list(list(`_sample_` = 0.0250107552227), list(`_or_` = "x"))))

  precision <- paste0('{"profile":"ordered-python-v1",',
    '"template":{"_or_":[1,1.0,9007199254740993,"caf\u00e9"]},',
    '"seed":18446744073709551615,"entropy":18446744073709551614}')
  exact <- dagml_expand_template(precision, cli = cli)
  stopifnot(grepl('"seed": 18446744073709551615', exact, fixed = TRUE),
    grepl('"value": 1,', exact, fixed = TRUE),
    grepl('"value": 1.0,', exact, fixed = TRUE),
    grepl('"value": 9007199254740993,', exact, fixed = TRUE),
    grepl('"value": "caf\u00e9",', exact, fixed = TRUE))
  unseeded <- paste0('{"profile":"ordered-python-v1",',
    '"template":{"_sample_":{"distribution":"uniform","num":1}},',
    '"seed":null,"entropy":18446744073709551614}')
  exact_entropy <- dagml_expand_template(unseeded, cli = cli)
  stopifnot(grepl('"seed": null', exact_entropy, fixed = TRUE),
    grepl('"entropy": 18446744073709551614', exact_entropy, fixed = TRUE),
    grepl('"value": 0.199084106919,', exact_entropy, fixed = TRUE))
  stopifnot(identical(dagml_expand_template(request, start = -0.0, stop = 1L, cli = cli),
    dagml_expand_template(request, stop = 1L, cli = cli)))
  if (.Machine$sizeof.pointer >= 8L) {
    large <- paste0('{"profile":"ordered-python-v1","template":{"_range_":[0,9007199254740993]},',
      '"seed":0,"entropy":0}')
    exact_ordinal <- dagml_expand_template(large, start = "9007199254740993",
      stop = "9007199254740994", cli = cli)
    stopifnot(grepl('"index": 9007199254740993,', exact_ordinal, fixed = TRUE),
      grepl('"total_count": 9007199254740994,', exact_ordinal, fixed = TRUE))
  }

  invalid <- tryCatch(dagml_expand_template(list(profile = "ordered-python-v1"), cli = cli), error = conditionMessage)
  stopifnot(grepl("request must be one non-empty JSON string", invalid, fixed = TRUE))
  invalid <- tryCatch(dagml_expand_template(request, start = 2^53, cli = cli), error = conditionMessage)
  stopifnot(grepl("start must be a non-negative safe whole number", invalid, fixed = TRUE))
  invalid <- tryCatch(dagml_expand_template(request, start = 3L, stop = 1L, cli = cli), error = conditionMessage)
  stopifnot(grepl("dag-ml expand-template failed", invalid, fixed = TRUE))
  unsupported <- sub("ordered-python-v1", "unsupported", request, fixed = TRUE)
  invalid <- tryCatch(dagml_expand_template(unsupported, cli = cli), error = conditionMessage)
  stopifnot(grepl("Unsupported generator profile: unsupported", invalid, fixed = TRUE))
}
