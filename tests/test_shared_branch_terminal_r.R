library(dagml)

fixture <- file.path("examples", "pipeline_dsl_shared_branch_terminal.json")
recipe <- paste(readLines(fixture, warn = FALSE, encoding = "UTF-8"),
                collapse = "\n")
graph <- dagml_compile_pipeline_dsl_graph(recipe)
models <- Filter(function(node) node$kind == "model", graph$nodes)
stopifnot(length(models) == 2L,
          identical(vapply(models, function(node) node$metadata$dsl_branch,
                          character(1)), c("z", "a")),
          length(graph$edges) == length(models))
nodes <- setNames(graph$nodes, vapply(graph$nodes, function(node) node$id, ""))
operators <- c("SNV", "MSC")
for (index in seq_along(models)) {
  model <- models[[index]]
  stopifnot(model$operator == "Ridge", identical(model$params, list(alpha = 1.5)),
            model$metadata$dsl_name == "shared",
            model$metadata$dsl_branch_mode == "duplication")
  incoming <- Filter(function(edge) edge$target$node_id == model$id, graph$edges)
  stopifnot(length(incoming) == 1L)
  source <- nodes[[incoming[[1L]]$source$node_id]]
  stopifnot(source$kind == "transform", source$operator == operators[index],
            source$metadata$dsl_branch == model$metadata$dsl_branch)
}

invalid <- tryCatch(dagml_compile_pipeline_dsl_graph("{"), error = identity)
stopifnot(inherits(invalid, "error"),
          grepl("native DSL graph compilation failed", conditionMessage(invalid)))
