#!/usr/bin/env Rscript
# Persistent raw ND controller. Numerical operations are exclusively in n4m.
# A `chart` manifest selects the model-free procedure profile (procedure_chart).
suppressPackageStartupMessages(library(n4m))
adapter_argument <- grep("^--file=", commandArgs(), value=TRUE)
source(file.path(dirname(sub("^--file=", "", adapter_argument)), "matrix_sidecar.R"))
require_ok <- function(ok, message) if (!isTRUE(ok)) stop(message, call.=FALSE)
order_sources <- c("nir", "image", "series", "metadata")
controller <- "controller:methods.r.multimodal"
plugin <- "dagml.methods.r.multimodal"
ids <- function(value) {
  value <- unlist(value, use.names=FALSE)
  require_ok(is.character(value) && length(value) > 0L && all(nzchar(value)) && !anyDuplicated(value), "Unique nonempty IDs required")
  value
}
closed_keys <- function(value, expected) is.list(value) && !is.null(names(value)) && identical(sort(names(value)), sort(expected))
same <- function(a, b) {
  if (is.list(a) && is.list(b)) {
    if (is.null(names(a)) != is.null(names(b)) || length(a) != length(b)) return(FALSE)
    if (!is.null(names(a))) {
      if (!identical(sort(names(a)), sort(names(b)))) return(FALSE)
      return(all(vapply(names(a), function(key) same(a[[key]], b[[key]]), logical(1))))
    }
    return(all(vapply(seq_along(a), function(i) same(a[[i]], b[[i]]), logical(1))))
  }
  identical(a,b) || (is.numeric(a) && is.numeric(b) && identical(as.double(a),as.double(b)))
}
encode <- function(value) jsonlite::toJSON(value, auto_unbox=TRUE, null="null", digits=I(17L), force=TRUE)
bounded_identifier <- function(parts) {
  identifier <- paste(parts, collapse=":")
  if (nchar(identifier, type="bytes") <= 128L) return(identifier)
  payload <- charToRaw(enc2utf8(encode(as.list(parts))))
  paste0(parts[[1L]], ":", digest::digest(payload, algo="sha256", serialize=FALSE))
}
# A bounded lexical walk catches duplicate fields before jsonlite drops them.
json_tokens <- function(text) {
  require_ok(nchar(text,type="bytes") <= 134217728L, "JSON transport budget exceeded")
  i <- 1L; n <- nchar(text); members <- list()
  skip <- function() { while (i <= n && grepl("[[:space:]]",substr(text,i,i))) i <<- i+1L }
  string <- function() {
    first <- i; i <<- i+1L
    while (i <= n) { ch <- substr(text,i,i); i <<- i+1L; if (ch == "\\") i <<- i+1L else if (ch == '"') return(jsonlite::fromJSON(substr(text,first,i-1L))) }
    stop("Unterminated JSON string",call.=FALSE)
  }
  value <- function(depth=0L) {
    require_ok(depth <= 128L,"JSON nesting budget exceeded"); skip(); ch <- substr(text,i,i)
    if(ch == '"') { string(); return(invisible(NULL)) }
    if(ch %in% c("{","[")) {
      obj <- ch == "{"; end <- if(obj) "}" else "]"; i <<- i+1L; seen <- character(); skip()
      if(substr(text,i,i)==end) {i <<- i+1L;return(invisible(NULL))}
      repeat {
        key <- NULL
        if(obj) { require_ok(substr(text,i,i)=='"',"Expected JSON key");key <- string();require_ok(!key %in% seen,"Duplicate JSON field");seen <- c(seen,key);skip();require_ok(substr(text,i,i)==":","Expected colon");i <<- i+1L;skip() }
        first <- i; value(depth+1L); last <- i-1L
        if(obj && depth==0L) members[[key]] <<- substr(text,first,last)
        skip();if(substr(text,i,i)==end){i <<- i+1L;break};require_ok(substr(text,i,i)==",","Expected comma");i <<- i+1L;skip()
      }
      return(invisible(NULL))
    }
    token <- regmatches(substr(text,i,n),regexpr("^(null|true|false|-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?)",substr(text,i,n),perl=TRUE))
    require_ok(length(token)==1L&&nzchar(token),"Invalid JSON token")
    if(!token %in% c("null","true","false")) require_ok(is.finite(as.double(token)),"Nonfinite JSON number")
    i <<- i+nchar(token)
  }
  value();skip();require_ok(i==n+1L,"Trailing JSON data");members
}
decode <- function(text) {json_tokens(text);jsonlite::fromJSON(text,simplifyVector=FALSE)}
number <- function(value, lower=0, upper=Inf, integer=FALSE) is.numeric(value)&&length(value)==1L&&is.finite(value)&&value>=lower&&value<=upper&&(!integer||value==floor(value))
validate_recipe <- function(recipe, schemas) {
  require_ok(closed_keys(recipe,c("schema_version","fusion","source_order","encoders","source_weights","model"))&&number(recipe$schema_version,1,1,TRUE)&&identical(recipe$fusion,"early"),"Closed early fusion recipe required")
  selected <- ids(recipe$source_order);require_ok(all(selected%in%order_sources)&&closed_keys(schemas,order_sources)&&closed_keys(recipe$encoders,selected)&&closed_keys(recipe$source_weights,selected),"Selected recipe and complete raw declarations required")
  repr <- c("signal_1d","rgb_image","series_mv","tabular_mixed")
  for(i in seq_along(order_sources)) {
    name <- order_sources[[i]]; schema <- schemas[[name]];shape <- unlist(schema$input_shape,use.names=FALSE)
    require_ok(closed_keys(schema,c("representation_id","input_shape","dtype","identity"))&&identical(schema$representation_id,repr[[i]])&&is.numeric(shape)&&length(shape)>0L&&length(shape)<=7L&&all(is.finite(shape)&shape>0&shape==floor(shape))&&prod(shape)<=1048576&&(name!="metadata"||identical(as.double(shape),2)),"Fixed raw source schema required")
    require_ok(is.character(schema$dtype)&&length(schema$dtype)==1L&&nchar(schema$dtype,type="bytes")%in%1:128&&is.character(schema$identity)&&length(schema$identity)==1L&&nchar(schema$identity,type="bytes")>0L&&nchar(schema$identity,type="bytes")<=1048576,"Source identity budget exceeded");decode(schema$identity)
  }
  for(name in selected)require_ok(number(recipe$source_weights[[name]]),"Finite nonnegative source weight required")
  require_ok((!"nir"%in%selected||same(recipe$encoders$nir,list(kind="standard_scaler",with_mean=TRUE,with_std=TRUE)))&&(!"metadata"%in%selected||same(recipe$encoders$metadata,list(kind="column_transformer",numeric_columns=list(0L),categorical_columns=list(1L),with_mean=TRUE,with_std=TRUE,handle_unknown="ignore",sparse_output=FALSE,drop=NULL))),"Closed scaler/mixed encoder required")
  for(name in intersect(c("image","series"),selected)) {e <- recipe$encoders[[name]];require_ok(closed_keys(e,c("kind","n_components","whiten","random_state"))&&identical(e$kind,"tensor_pca")&&number(e$n_components,1,min(2147483647,prod(unlist(schemas[[name]]$input_shape))),TRUE)&&identical(e$whiten,FALSE)&&number(e$random_state,0,4294967295,TRUE),"Declared unwhitened PCA required")}
  m <- recipe$model;require_ok(closed_keys(m,c("method_id","params"))&&identical(m$method_id,"models.regularized.ridge")&&closed_keys(m$params,c("alpha","center_x","center_y","scale_x"))&&number(m$params$alpha)&&identical(m$params$center_x,TRUE)&&identical(m$params$center_y,TRUE)&&identical(m$params$scale_x,FALSE),"Closed native Ridge recipe required")
}
recipe_for <- function(operator, params=list()) {
  if(is.null(params))params <- list()
  require_ok(closed_keys(operator,c("type","recipe","source_schemas"))&&identical(operator$type,"N4mMultimodalPipeline")&&is.list(params)&&all(names(params)%in%c("model__alpha","source_weights__image","transformers__image__n_components","recipe","source_schemas")),"Explicit operator/effective parameters required")
  require_ok(("recipe"%in%names(params))==("source_schemas"%in%names(params)),"Both immutable declarations required")
  require_ok(!"recipe"%in%names(params)||all(names(params)%in%c("recipe","source_schemas","model__alpha")),"Structural multimodal tuning permits alpha only")
  for(name in intersect(c("recipe","source_schemas"),names(params)))require_ok(same(params[[name]],operator[[name]]),"Structural declaration differs from signed operator")
  recipe <- operator$recipe
  if(!is.null(params$model__alpha))recipe$model$params$alpha <- params$model__alpha
  if(!is.null(params$source_weights__image)){require_ok("image"%in%names(recipe$source_weights),"Inactive image parameter");recipe$source_weights$image <- params$source_weights__image}
  if(!is.null(params$transformers__image__n_components)){require_ok("image"%in%names(recipe$encoders),"Inactive image parameter");recipe$encoders$image$n_components <- params$transformers__image__n_components}
  validate_recipe(recipe,operator$source_schemas);recipe
}
selected_schemas <- function(recipe,schemas) schemas[ids(recipe$source_order)]
byte_array <- function(value,maximum=134217728L) {
  value <- unlist(value,use.names=FALSE);require_ok(is.numeric(value)&&length(value)>0L&&length(value)<=maximum&&all(is.finite(value)&value>=0&value<=255&value==floor(value)),"Exact bounded byte array required");as.raw(value)
}
validate_wrapper <- function(saved) {
  require_ok(closed_keys(saved,c("schema","node_id","params_fingerprint","target_names","recipe","source_schemas","state"))&&identical(saved$schema,"dagml.methods.multimodal.v1")&&length(ids(saved$target_names))==1L,"Closed complete predictor wrapper required")
  state <- byte_array(saved$state,67108864L);require_ok(length(state)>=28L&&identical(as.integer(state[1:12]),c(78L,52L,77L,70L,1L,0L,0L,0L,2L,0L,0L,0L)),"Unsupported N4MF state header");validate_recipe(saved$recipe,saved$source_schemas);state
}
# --- Model-free procedure profile -------------------------------------------
# A `chart` manifest selects it: Methods generic procedures on the raw rows of
# one named source, sent in NodeTask.terminal_procedures and returned in
# NodeResult.procedure_results. No fit, state, artifact, prediction or target.
# The typed result is the Methods R binding's own `n4m_run_typed()`: every
# native entry in native order with its kind; double matrices keep their
# shape, scalars have no dim, int32 vectors are R integers and int64 vectors
# their exact decimal text. Doubles are written with 17 significant digits
# (exact binary64) and non-finite tokens; an int64 beyond 2^53 - 1 is its
# decimal string.
# A procedure admitted in manifest$terminal_procedure_roles may bind Methods
# input roles (request$role_inputs): `y` names the input `x` itself and reads
# the targets of exactly the procedure rows from the closed `targets` binary64
# source, by sample ID and in their order; `labels`, `groups` and `fold_ids` name a
# `sample_metadata` input port whose view rows must be exactly the procedure
# rows: one exact int64 value per row is read from the closed `paired$<port>`
# int64-le sidecar by sample ID and passed to Methods as its exact signed
# decimal text (never through a double). Each role reports the rows it used in
# role_sample_ids. The target domain is a separate binary64 source with its
# own ordered reference rows.
procedure_paired_roles <- c("labels", "groups", "fold_ids")
procedure_routed_roles <- c("axis", "y", "target_domain", "paired_target_domain", procedure_paired_roles)
# Exact signed decimal text of little-endian two's-complement int64 values.
int64_text <- function(bytes) {
  require_ok(is.raw(bytes) && length(bytes) %% 8L == 0L, "Whole int64 values required")
  if (!length(bytes)) return(character())
  apply(matrix(as.integer(bytes), nrow=8L), 2L, function(b) {
    negative <- b[[8L]] >= 128L
    if (negative) {b <- 255L - b; carry <- 1L; for (k in 1:8) {v <- b[[k]] + carry; b[[k]] <- v %% 256L; carry <- v %/% 256L}}
    digits <- 0L
    for (byte in rev(b)) {
      carry <- byte
      for (k in seq_along(digits)) {v <- digits[[k]] * 256L + carry; digits[[k]] <- v %% 10L; carry <- v %/% 10L}
      while (carry > 0L) {digits <- c(digits, carry %% 10L); carry <- carry %/% 10L}
    }
    paste0(if (negative) "-" else "", paste(rev(digits), collapse=""))
  })
}
f64_json <- function(values) vapply(as.double(values), function(x) {
  if (is.na(x)) return('"NaN"')
  if (is.infinite(x)) return(if (x > 0) '"Infinity"' else '"-Infinity"')
  text <- sprintf("%.17g", x); if (!grepl("[.eE]", text)) text <- paste0(text, ".0"); text
}, character(1))
procedure_outputs_json <- function(entries) {
  member <- function(key, text) paste0('"', key, '":', text)
  array <- function(items) paste0("[", paste(items, collapse=","), "]")
  require_ok(inherits(entries, "n4m_procedure_result"), "Typed Methods procedure result required")
  parts <- vapply(unclass(entries), function(entry) {
    require_ok(identical(names(entry), c("name", "kind", "value")), "Typed Methods result entry required")
    name <- entry$name; kind <- entry$kind; value <- entry$value
    body <- switch(kind,
      scalar={require_ok(is.double(value) && length(value) == 1L && is.null(dim(value)), "Typed scalar required"); member("value", f64_json(value))},
      double_matrix={require_ok(is.double(value) && is.matrix(value), "Typed double matrix required")
        rows <- nrow(value); cols <- ncol(value); cells <- f64_json(t(value))
        paste(member("rows", rows), member("cols", cols), member("values", array(vapply(seq_len(rows), function(i) array(cells[(i - 1L) * cols + seq_len(cols)]), character(1)))), sep=",")},
      int_vector={require_ok(is.integer(value) && !anyNA(value), "Typed int32 vector required"); member("values", array(sprintf("%d", value)))},
      int64_vector={require_ok(is.character(value) && !anyNA(value) && all(grepl("^-?(0|[1-9][0-9]*)$", value)), "Typed int64 vector required"); member("values", array(vapply(value, function(text) if (abs(as.numeric(text)) <= 9007199254740991) text else paste0('"', text, '"'), character(1))))},
      string_vector=member("values", if (length(value)) as.character(jsonlite::toJSON(enc2utf8(value))) else "[]"),
      stop("Unknown typed Methods result kind", call.=FALSE))
    paste0("{", member("kind", paste0('"', kind, '"')), ",", member("name", as.character(jsonlite::toJSON(enc2utf8(name), auto_unbox=TRUE))), ",", body, "}")
  }, character(1))
  array(parts)
}
# One JSON parameter as the R storage of its Methods type: a number, a string
# or a logical stays as decoded; an array becomes a double vector (empty
# included). Anything else is refused, never coerced.
procedure_param <- function(value, name) {
  if (is.list(value)) {
    require_ok(is.null(names(value)) && all(vapply(value, function(v) (is.integer(v) || is.double(v)) && length(v) == 1L, logical(1))), paste0("Methods parameter array must hold numbers: ", name))
    return(as.double(unlist(value)))
  }
  require_ok((is.numeric(value) || is.character(value) || is.logical(value)) && length(value) == 1L, paste0("Methods parameter must be one number, string or logical: ", name))
  value
}
procedure_chart <- function(config) {
  controller <<- "controller:methods.r.diagnostic-chart"
  required <- c("manifest", "trusted_manifest", "source", "audit_path")
  require_ok(is.list(config) && all(required %in% names(config)) && all(names(config) %in% c(required, "axis", "targets", "paired", "references")) && !anyDuplicated(names(config)), "Closed procedure chart configuration required")
  methods_ns <- asNamespace("n4m")
  require_ok(all(vapply(c("n4m_run_typed", "n4m_git_revision"), exists, logical(1), envir=methods_ns, inherits=FALSE)), "Methods R package without typed procedure results (n4m_run_typed)")
  runtime <- c(n4m::n4m_version(), n4m::n4m_git_revision(), paste(n4m::n4m_abi_version(), collapse="."))
  binding_path <- normalizePath(getLoadedDLLs()[["n4m"]][["path"]])
  binding_sha256 <- digest::digest(file=binding_path, algo="sha256")
  maps <- readLines("/proc/self/maps")
  library_path <- unique(sub("^(\\S+\\s+){5}", "", maps[grepl("/libn4m\\.so", maps)]))
  require_ok(length(library_path) == 1L && file.exists(library_path), "Exactly one loaded Methods library required")
  library_sha256 <- digest::digest(file=library_path, algo="sha256")
  version_id <- paste0("n4m-abi-", runtime[[3L]], "+methods-", runtime[[1L]], "+rev.", runtime[[2L]], "+lib-sha256.", library_sha256)
  manifest <- config$manifest
  require_ok(same(manifest, config$trusted_manifest) && identical(manifest$controller_id, controller) && identical(manifest$operator_kind, "chart") && identical(manifest$fit_scope, "stateless") && identical(manifest$artifact_policy, "host_only"), "Current procedure chart manifest differs from the trusted controller")
  require_ok(identical(manifest$controller_version, version_id), paste0("Loaded Methods runtime differs from the signed controller version: ", version_id, " != ", manifest$controller_version))
  admitted <- as.character(unlist(manifest$terminal_procedures, use.names=FALSE))
  # operator -> role -> usage; only the roles this host routes may be admitted.
  admitted_roles <- if (is.null(manifest$terminal_procedure_roles)) list() else manifest$terminal_procedure_roles
  require_ok(is.list(admitted_roles) && (!length(admitted_roles) || (!is.null(names(admitted_roles)) && all(vapply(admitted_roles, function(roles) is.list(roles) && length(roles) > 0L && !is.null(names(roles)) && all(names(roles) %in% procedure_routed_roles), logical(1))))), "Procedure role is outside the routed profile")
  require_ok(length(admitted) > 0L || length(admitted_roles) > 0L, "The chart admits no procedure")
  # One closed little-endian sidecar of `width` 8-byte values per row, by sample ID.
  sidecar <- function(spec, keys, encoding, what) {
    require_ok(closed_keys(spec, keys), paste0("Closed ", what, " required"))
    samples <- if ("sample_ids" %in% keys) ids(spec$sample_ids) else NULL
    matrix <- matrix_sidecar(spec[c("encoding", "file", "shape", "sha256")],
                             dirname(Sys.getenv("DAGML_METHODS_MULTIMODAL_CONFIG")),
                             if (is.null(samples)) 1L else length(samples), encoding=encoding)
    c(list(samples=samples), matrix)
  }
  binary64_rows <- function(read) {
    matrix(binary64_values(read), nrow=read$shape[[1L]], byrow=TRUE)
  }
  source <- config$source
  raw <- sidecar(source, c("source_id", "sample_ids", "encoding", "file", "shape", "sha256"), "binary64-le-row-major", "binary64 raw source")
  samples <- raw$samples
  # Exact binary64 rows; any value, non-finite included, reaches Methods unchanged.
  rows_x <- binary64_rows(raw)
  axis <- NULL
  if (!is.null(config$axis)) {
    read <- sidecar(config$axis, c("encoding", "file", "shape", "sha256"),
                    "binary64-le-row-major", "binary64 feature axis")
    axis <- as.vector(binary64_rows(read))
    require_ok(length(axis) == ncol(rows_x) && all(is.finite(axis)), "One finite axis coordinate per column required")
  }
  # Host-owned targets of the procedure rows (any width), joined by sample ID.
  targets <- NULL
  if (!is.null(config$targets)) {
    read <- sidecar(config$targets, c("sample_ids", "encoding", "file", "shape", "sha256"), "binary64-le-row-major", "binary64 target source")
    targets <- list(samples=read$samples, rows=binary64_rows(read))
  }
  # Host-owned row-paired signed int64 operands (labels, groups), by chart input port.
  paired <- list()
  if (!is.null(config$paired)) {
    require_ok(is.list(config$paired) && length(config$paired) > 0L && !is.null(names(config$paired)) && !anyDuplicated(names(config$paired)), "Paired sources must be an object")
    for (port in names(config$paired)) {
      spec <- config$paired[[port]]
      read <- sidecar(spec, c("source_id", "sample_ids", "encoding", "file", "shape", "sha256"), "int64-le", "int64 paired source")
      require_ok(identical(spec$source_id, port) && read$shape[[2L]] == 1, "A paired source holds one int64 column of its own port")
      paired[[port]] <- list(samples=read$samples, values=matrix(read$bytes, nrow=8L))
    }
  }
  references <- list()
  if (!is.null(config$references)) {
    ports <- names(config$references)
    require_ok(is.list(config$references) && length(ports) > 0L && !anyDuplicated(ports)
               && !any(ports %in% c("x", names(paired))), "Reference sources must use separate ports")
    for (port in ports) {
      spec <- config$references[[port]]
      read <- sidecar(spec, c("source_id", "sample_ids", "encoding", "file", "shape", "sha256"),
                      "binary64-le-row-major", "binary64 reference source")
      require_ok(identical(spec$source_id, port) && read$shape[[2L]] == ncol(rows_x),
                 "A reference source must name its port and have the procedure feature width")
      references[[port]] <- list(samples=read$samples, rows=binary64_rows(read))
    }
  }
  next_handle <- 0L; closed <- FALSE
  audit <- function(operation, ...) cat(encode(c(list(operation=operation), list(...))), "\n", file=config$audit_path, append=TRUE, sep="")
  invoke <- function(task) {
    node <- task$node_plan
    require_ok(identical(node$kind, "chart") && identical(node$controller_id, controller), "Foreign procedure chart node")
    require_ok(identical(node$controller_version, version_id), paste0("Loaded Methods runtime differs from the signed controller version: ", version_id, " != ", node$controller_version))
    require_ok(task$phase %in% c("REFIT", "PREDICT"), "A procedure chart runs in REFIT and PREDICT only")
    require_ok(all(vapply(task$input_handles, function(handle) identical(handle$kind, "data_view"), logical(1))) && length(task$artifact_inputs) == 0L && length(task$prediction_inputs) == 0L && length(task$terminal_data_outputs) == 0L && length(task$data_view_receipts) == 0L && length(task$required_loss_attestations) == 0L && is.null(task$residual_targets), "A procedure chart reads its raw input only")
    # One view for `x` and one per requested role port.
    role_ports <- unique(unlist(lapply(task$terminal_procedures, function(request) {
      ports <- unlist(request[["role_inputs"]], use.names=FALSE); ports[ports != "x"]
    }), use.names=FALSE))
    views <- c("data:x", if (length(role_ports)) paste0("data:", role_ports))
    require_ok(is.list(task$data_views) && setequal(names(task$data_views), views) && length(task$data_views) == length(views), "One raw input view and one view per requested role port required")
    view <- task$data_views[["data:x"]]
    # The view lists its rows explicitly; they are joined to the source by sample ID.
    require_ok(identical(ids(view$source_ids), ids(source$source_id)) && length(view$columns) == 0L, "Raw source view mismatch")
    sample_ids <- ids(view$sample_ids); rows <- match(sample_ids, samples)
    require_ok(!anyNA(rows), "Unknown raw sample ID")
    X <- rows_x[rows, , drop=FALSE]; flat <- as.double(t(X))
    results <- list(); texts <- character(); audit_roles <- list()
    for (request in task$terminal_procedures) {
      require_ok(is.list(request) && all(names(request) %in% c("port_name", "operator", "input_port", "params", "role_inputs")) && identical(request[["input_port"]], "x") && is.character(request[["operator"]]) && length(request[["operator"]]) == 1L, "Undeclared procedure, port or input")
      roles <- request[["role_inputs"]]
      if (!length(roles)) {
        require_ok(request[["operator"]] %in% admitted, "Undeclared procedure, port or input")
        roles <- list()
      } else {
        require_ok(is.list(roles) && !is.null(names(roles)) && !anyDuplicated(names(roles)) && request[["operator"]] %in% names(admitted_roles), "Procedure not admitted with input roles")
      }
      Y <- NULL; aux <- list(); role_ids <- list(); digests <- list()
      for (role in names(roles)) {
        port <- roles[[role]]
        require_ok(role %in% names(admitted_roles[[request[["operator"]]]]), paste0("Procedure role ", role, " is not admitted"))
        require_ok(is.character(port) && length(port) == 1L, "A role names one input port")
        if (identical(role, "axis")) {
          require_ok(identical(port, "x") && !is.null(axis), "The axis role reads the feature coordinates of input x")
          aux$axis <- axis
          digests$axis_sha256 <- config$axis$sha256
        } else if (identical(role, "y")) {
          # The targets of exactly the procedure rows, in their order.
          require_ok(identical(port, "x") && !is.null(targets), "The target role reads the targets of input x")
          at <- match(sample_ids, targets$samples)
          require_ok(!anyNA(at), "No target for a procedure row")
          Y <- targets$rows[at, , drop=FALSE]; role_ids$y <- as.list(sample_ids)
          digests$y_sha256 <- digest::digest(writeBin(as.double(t(Y)), raw(), size=8L, endian="little"), algo="sha256", serialize=FALSE)
        } else if (role %in% c("target_domain", "paired_target_domain")) {
          reference <- references[[port]]
          role_view <- task$data_views[[paste0("data:", port)]]
          require_ok(!is.null(reference) && identical(ids(role_view$source_ids), port)
                     && length(role_view$columns) == 0L, "Reference role view mismatch")
          reference_ids <- ids(role_view$sample_ids)
          at <- match(reference_ids, reference$samples)
          aligned <- if (identical(role, "paired_target_domain")) identical(reference_ids, sample_ids) else
            !any(reference_ids %in% sample_ids)
          require_ok(!anyNA(at) && aligned,
                     "Domain rows must belong to the declared source and obey the role's pairing rule")
          aux$X_target <- reference$rows[at, , drop=FALSE]
          role_ids[[role]] <- as.list(reference_ids)
          bytes <- writeBin(as.double(t(aux$X_target)), raw(), size=8L, endian="little")
          digests[[paste0(role, "_sha256")]] <- digest::digest(bytes, algo="sha256", serialize=FALSE)
        } else if (role %in% procedure_paired_roles) {
          # One exact int64 value per procedure row, joined by sample ID.
          require_ok(!identical(port, "x") && !is.null(paired[[port]]), "The row-paired role port has no host int64 source")
          role_view <- task$data_views[[paste0("data:", port)]]
          require_ok(identical(ids(role_view$source_ids), port) && length(role_view$columns) == 0L, "Row-paired role view mismatch")
          require_ok(identical(ids(role_view$sample_ids), sample_ids), "Row-paired role rows differ from the procedure rows")
          at <- match(sample_ids, paired[[port]]$samples)
          require_ok(!anyNA(at), "No row-paired value for a procedure row")
          value_bytes <- as.vector(paired[[port]]$values[, at, drop=FALSE])
          aux[[role]] <- int64_text(value_bytes); role_ids[[role]] <- as.list(sample_ids)
          digests[[paste0(role, "_int64_sha256")]] <- digest::digest(value_bytes, algo="sha256", serialize=FALSE)
        } else {
          stop(paste0("Procedure role ", role, " is not routed by this host"), call.=FALSE)
        }
      }
      params <- if (is.null(request$params)) list() else request$params
      require_ok(is.list(params) && (!length(params) || (!is.null(names(params)) && all(nzchar(names(params))))), "Named Methods parameters required")
      params <- Map(procedure_param, params, names(params))
      method_id <- sub("^n4m:", "", request$operator)
      constructor <- tryCatch(n4m::n4m_constructor(method_id), error=function(e) NULL)
      require_ok(is.function(constructor), paste0("Unknown Methods method: ", method_id))
      require_ok(all(names(params) %in% names(formals(constructor))), paste0("Unknown Methods parameter for ", method_id))
      procedure <- do.call(constructor, params)
      require_ok(inherits(procedure, "n4m_procedure"), paste0("Not a Methods generic procedure: ", method_id))
      entries <- do.call(n4m::n4m_run_typed, c(list(procedure, X, Y), aux))
      texts <- c(texts, procedure_outputs_json(entries))
      result <- list(port_name=request$port_name, sample_ids=as.list(sample_ids), outputs=sprintf("__DAGML_PROCEDURE_OUTPUTS_%d__", length(texts)))
      if (length(role_ids)) {
        result$role_sample_ids <- role_ids
      }
      if (length(digests)) {
        audit_roles <- c(audit_roles, list(list(operator=request[["operator"]], digests=digests)))
      }
      results <- c(results, list(result))
    }
    require_ok(next_handle < 2147483647L, "Handle space exhausted"); next_handle <<- next_handle + 1L
    fallback <- function(x, y) if (is.null(x)) y else x
    audit("procedures", phase=task$phase, node_id=node$node_id, sample_ids=as.list(sample_ids), x_sha256=digest::digest(writeBin(flat, raw(), size=8L, endian="little"), algo="sha256", serialize=FALSE), procedures=as.list(vapply(task$terminal_procedures, function(r) r$operator, character(1))), roles=audit_roles)
    out <- list(node_id=node$node_id, outputs=list(x_out=list(handle=next_handle, kind="data", owner_controller=controller)), predictions=list(), regression_targets=list(), artifacts=list(), artifact_handles=setNames(list(), character()), procedure_results=results,
      lineage=list(record_id=bounded_identifier(c("lineage:methods-procedure-chart", task$run_id, node$node_id, task$phase, fallback(task$variant_id, "base"))), run_id=task$run_id, node_id=node$node_id, phase=task$phase, controller_id=controller, controller_version=version_id, variant_id=task$variant_id, fold_id=task$fold_id, branch_path=task$branch_path, input_lineage=list(), artifact_refs=list(), params_fingerprint=node$params_fingerprint, data_model_shape_fingerprint=NULL, aggregation_policy_fingerprint=NULL, seed="__DAGML_U64_SEED__", unsafe_flags=list(), metrics=setNames(list(), character()), loss_attestations=list(), early_stopping_records=list()))
    list(result=out, texts=texts)
  }
  input <- file("stdin", open="r"); on.exit(close(input), add=TRUE)
  repeat {
    line <- readLines(input, n=1L, warn=FALSE); if (!length(line)) break
    reply <- tryCatch({frame <- decode(line); require_ok(number(frame$schema_version, 1, 1, TRUE), "Unsupported process schema"); require_ok(!closed, "Controller closed")
      if (frame$type == "init") {require_ok(identical(frame$controller_id, controller), "Foreign controller init"); list(type="ack", schema_version=1L, status="initialized", runtime=list(execution_host="r", signed_controller=controller, controller_version=version_id, r=R.version.string, methods_version=runtime[[1L]], methods_revision=runtime[[2L]], methods_abi=runtime[[3L]], library=library_path, library_sha256=library_sha256, methods_r_package=as.character(utils::packageVersion("n4m")), methods_r_binding=binding_path, methods_r_binding_sha256=binding_sha256))}
      else if (frame$type == "task") {
        seed <- json_tokens(json_tokens(line)$task)$seed
        require_ok(is.character(seed) && length(seed) == 1L && (identical(seed, "null") || (grepl("^(0|[1-9][0-9]*)$", seed) && (nchar(seed) < 20L || (nchar(seed) == 20L && seed <= "18446744073709551615")))), "Exact null or u64 seed token required")
        done <- invoke(frame$task); text <- encode(list(type="result", schema_version=1L, result=done$result))
        for (k in seq_along(done$texts)) {
          token <- sprintf('"__DAGML_PROCEDURE_OUTPUTS_%d__"', k)
          require_ok(lengths(regmatches(text, gregexpr(token, text, fixed=TRUE))) == 1L, "Ambiguous procedure output placeholder")
          text <- sub(token, done$texts[[k]], text, fixed=TRUE)
        }
        require_ok(lengths(regmatches(text, gregexpr('"seed":"__DAGML_U64_SEED__"', text, fixed=TRUE))) == 1L, "Ambiguous seed placeholder")
        cat(sub('"seed":"__DAGML_U64_SEED__"', paste0('"seed":', seed), text, fixed=TRUE), "\n", sep=""); flush(stdout()); NULL
      }
      else if (frame$type == "close") {closed <<- TRUE; list(type="ack", schema_version=1L, status="closed")}
      else stop("Unsupported process frame", call.=FALSE)
    }, error=function(e) list(type="error", schema_version=1L, error=list(code="r_methods_procedure_refusal", message=conditionMessage(e))))
    if (!is.null(reply)) {cat(encode(reply), "\n", sep=""); flush(stdout())}; if (closed) break
  }
}
main <- function() {
  config_path <- Sys.getenv("DAGML_METHODS_MULTIMODAL_CONFIG")
  config_dir <- dirname(config_path)
  config <- decode(readChar(config_path, file.info(config_path)$size, useBytes=TRUE))
  if(identical(config$manifest$operator_kind,"chart"))return(procedure_chart(config))
  if(!is.null(config$controller_id))controller <<- config$controller_id
  owners <- setNames(c("python","wasm","r","octave"),paste0("controller:methods.",c("python","wasm","r","octave"),".multimodal"))
  require_ok(controller%in%names(owners)&&(!isTRUE(config$allow_fit)||identical(owners[[controller]],"r")),"Closed producer owner required; fitting requires R ownership")
  plugin <<- paste0("dagml.methods.",owners[[controller]],".multimodal")
  require_ok(same(config$manifest,config$trusted_manifest)&&identical(config$manifest$controller_id,controller)&&identical(config$manifest$controller_version,"1.0.0")&&identical(config$manifest$operator_kind,"model"),"Current manifest differs from independently trusted controller")
  require_ok(is.logical(config$allow_fit)&&length(config$allow_fit)==1L&&config$allow_fit==!is.null(config$targets),"Replay cannot receive targets")
  target_names <- ids(config$target_names);source_ids <- ids(config$source_ids);require_ok(length(target_names)==1L&&length(source_ids)==4L&&closed_keys(config$sources,order_sources),"One target/four raw sources required")
  sources <- config$sources
  for(name in order_sources) {
    s <- sources[[name]];s$sample_ids <- ids(s$sample_ids);shape <- as.integer(unlist(s$descriptor$input_shape));n <- length(s$sample_ids)
    if(name=="metadata") {
      require_ok(is.list(s$rows)&&length(s$rows)==n&&all(vapply(s$rows,function(row)is.list(row)&&length(row)==2L&&(is.numeric(row[[1L]])||is.character(row[[1L]]))&&number(suppressWarnings(as.double(row[[1L]])),-Inf)&&is.character(row[[2L]])&&nchar(row[[2L]],type="bytes")<=1048576,logical(1))),"Finite numeric/raw UTF-8 metadata rows required")
      s$values <- do.call(rbind,lapply(s$rows,function(row)c(as.character(row[[1L]]),row[[2L]])))
    } else {
      require_ok(identical(as.integer(unlist(s$shape)), c(n,shape)) &&
                 number(prod(c(n,shape)), 1, 16777216, TRUE), "Raw tensor shape/budget mismatch")
      values <- binary64_values(matrix_sidecar(s$data, config_dir, n, prod(shape)))
      require_ok(all(is.finite(values)), "Raw tensor values must be finite")
      # Transport is row-major; conversion only changes storage strides.
      s$values <- aperm(array(as.double(values),dim=rev(c(n,shape))),rev(seq_along(c(n,shape))))
    }
    sources[[name]] <- s
  }
  for(node in names(config$operators)){op <- config$operators[[node]];recipe_for(op,config$node_params[[node]]);require_ok(same(op$source_schemas,lapply(sources,function(s)s$descriptor)),"Current independent raw schema mismatch")}
  models <- new.env(parent=emptyenv());artifacts <- new.env(parent=emptyenv());next_handle <- 0L;closed <- FALSE
  audit <- function(operation,...) {if(!is.null(config$audit_path))cat(encode(c(list(operation=operation),list(...))),"\n",file=config$audit_path,append=TRUE,sep="")}
  dispose <- function(entry){n4m::n4m_close(entry$model);audit("dispose")}
  close_all <- function(){if(closed)return(invisible(NULL));failure <- NULL;for(key in ls(models,all.names=TRUE)){entry <- models[[key]];rm(list=key,envir=models);tryCatch(dispose(entry),error=function(e){if(is.null(failure))failure <<- e})};rm(list=ls(artifacts,all.names=TRUE),envir=artifacts);closed <<- TRUE;if(!is.null(failure))stop(failure)}
  on.exit(close_all(),add=TRUE)
  keep <- function(entry){require_ok(next_handle<2147483647L,"Handle space exhausted");next_handle <<- next_handle+1L;models[[as.character(next_handle)]] <- entry;list(handle=next_handle,kind="model",owner_controller=controller)}
  handle_key <- function(handle){require_ok(identical(handle$kind,"model")&&identical(handle$owner_controller,controller)&&number(handle$handle,1,2147483647,TRUE),"Foreign model handle");key <- as.character(handle$handle);require_ok(exists(key,models,inherits=FALSE),"Unknown model handle");key}
  features <- function(task,partition){views <- Filter(function(view)identical(view$partition,partition),task$data_views);require_ok(length(views)==1L,"One native raw view required");view <- views[[1L]];samples <- ids(view$sample_ids);require_ok(identical(ids(view$source_ids),source_ids)&&!isTRUE(view$include_augmented)&&(partition%in%c("fold_validation","predict")||!isTRUE(view$include_excluded))&&length(view$columns)==0L,"Raw native source view mismatch");blocks <- list();selected <- ids(config$operators[[task$node_plan$node_id]]$recipe$source_order);for(name in order_sources){s <- sources[[name]];rows <- match(samples,s$sample_ids);require_ok(!anyNA(rows),"Unknown raw sample ID");if(!name%in%selected)next;if(name=="metadata")blocks[[name]] <- s$values[rows,,drop=FALSE] else blocks[[name]] <- do.call(`[`,c(list(s$values,rows),rep(list(TRUE),length(dim(s$values))-1L),list(drop=FALSE)))};list(sample_ids=samples,blocks=blocks[selected])}
  target_samples <- target_values <- NULL
  if (!is.null(config$targets)) {
    target_samples <- ids(config$targets$sample_ids)
    target_values <- binary64_values(matrix_sidecar(config$targets$values, config_dir, length(target_samples), 1L))
    require_ok(all(is.finite(target_values)), "Training targets must be finite")
  }
  targets <- function(samples) {
    require_ok(!is.null(target_values), "Replay cannot read targets")
    rows <- match(samples, target_samples)
    require_ok(!anyNA(rows), "Unknown target sample ID")
    matrix(target_values[rows], ncol=1L)
  }
  result <- function(task,block,model,refs=list()) {
    op <- config$operators[[task$node_plan$node_id]];values <- as.double(stats::predict(model,block$blocks,source_schemas=selected_schemas(op$recipe,op$source_schemas)));require_ok(length(values)==length(block$sample_ids)&&all(is.finite(values)),"Native prediction shape mismatch")
    node <- task$node_plan;fallback <- function(x,y)if(is.null(x))y else x
    out <- list(node_id=node$node_id,outputs=setNames(list(),character()),artifacts=refs,artifact_handles=setNames(list(),character()),predictions=list(list(producer_node=node$node_id,partition=if(task$phase=="FIT_CV")"validation" else "final",fold_id=task$fold_id,sample_ids=as.list(block$sample_ids),values=lapply(values,function(v)list(v)),target_names=as.list(target_names))),lineage=list(record_id=bounded_identifier(c("lineage:methods-multimodal",task$run_id,node$node_id,task$phase,fallback(task$variant_id,"base"),fallback(task$fold_id,"full"))),run_id=task$run_id,node_id=node$node_id,phase=task$phase,controller_id=controller,controller_version="1.0.0",variant_id=task$variant_id,fold_id=task$fold_id,branch_path=task$branch_path,input_lineage=list(),artifact_refs=refs,params_fingerprint=node$params_fingerprint,data_model_shape_fingerprint=NULL,aggregation_policy_fingerprint=NULL,seed="__DAGML_U64_SEED__",unsafe_flags=list(),metrics=setNames(list(),character()),loss_attestations=list(),early_stopping_records=list()))
    if(!is.null(config$targets))out$regression_targets <- list(list(level="sample",unit_ids=lapply(block$sample_ids,function(id)list(level="sample",id=id)),values=lapply(as.double(targets(block$sample_ids)),function(v)list(v)),target_names=as.list(target_names)))
    if(task$phase%in%c("FIT_CV","REFIT")&&any(vapply(task$data_views,function(view)identical(view$partition,"predict"),logical(1)))) {
      test <- features(task,"predict");predicted <- as.double(stats::predict(model,test$blocks,source_schemas=selected_schemas(op$recipe,op$source_schemas)));require_ok(length(predicted)==length(test$sample_ids)&&all(is.finite(predicted)),"Native test prediction width mismatch")
      out$predictions <- c(out$predictions,list(list(producer_node=node$node_id,partition="test",fold_id=task$fold_id,sample_ids=as.list(test$sample_ids),values=lapply(predicted,function(value)list(value)),target_names=as.list(target_names))))
      if(!is.null(config$targets))out$regression_targets <- c(out$regression_targets,list(list(level="sample",unit_ids=lapply(test$sample_ids,function(id)list(level="sample",id=id)),values=lapply(as.double(targets(test$sample_ids)),function(value)list(value)),target_names=as.list(target_names))))
    }
    audit(task$phase,node_id=node$node_id,sample_ids=as.list(block$sample_ids));out
  }
  portable <- function(task) {
    require_ok(number(task$schema_version,1,1,TRUE),"Unsupported artifact bridge")
    if(task$operation=="export_artifact_payload"){require_ok(exists(task$artifact_id,artifacts,inherits=FALSE),"Unknown artifact");audit("export");return(list(operation="exported_artifact_payload",schema_version=1L,payload=as.list(as.integer(artifacts[[task$artifact_id]]))))}
    if(task$operation=="release_hydrated_artifact_payload"){key <- handle_key(task$handle);entry <- models[[key]];rm(list=key,envir=models);dispose(entry);audit("release");return(list(operation="released_hydrated_artifact_payload",schema_version=1L))}
    require_ok(task$operation=="hydrate_artifact_payload","Unknown artifact operation");payload <- byte_array(task$payload);request <- task$request;ref <- request$artifact;sha <- digest::digest(payload,algo="sha256",serialize=FALSE)
    require_ok(identical(request$controller_id,controller)&&identical(ref$controller_id,controller)&&identical(ref$kind,"methods_multimodal_pipeline")&&identical(ref$backend,"raw")&&identical(ref$plugin,plugin)&&identical(ref$plugin_version,"1.0.0")&&is.null(ref$native_predictor_descriptor)&&is.null(ref$native_estimator_descriptor)&&identical(ref$content_fingerprint,sha)&&identical(ref$uri,paste0("artifacts/",sha,".json"))&&number(ref$size_bytes,length(payload),length(payload),TRUE),"RAW owner/plugin/hash/URI/size mismatch")
    saved <- decode(rawToChar(payload));state <- validate_wrapper(saved);operator <- config$operators[[saved$node_id]]
    require_ok(!is.null(operator)&&identical(saved$node_id,request$node_id)&&identical(saved$params_fingerprint,request$params_fingerprint)&&identical(ids(saved$target_names),target_names)&&same(saved$source_schemas,operator$source_schemas)&&same(saved$recipe,recipe_for(operator,config$node_params[[saved$node_id]])),"Selected recipe/schema/node mismatch before hydration")
    model <- n4m::n4m_multimodal_pipeline_from_state(state,saved$recipe,selected_schemas(saved$recipe,saved$source_schemas));retained <- FALSE;on.exit(if(!retained)n4m::n4m_close(model),add=TRUE);handle <- keep(list(model=model,saved=saved,artifact=ref));retained <- TRUE;audit("hydrate");list(operation="hydrated_artifact_payload",schema_version=1L,handle=handle)
  }
  invoke <- function(task) {
    node <- task$node_plan;operator <- config$operators[[node$node_id]];require_ok(identical(node$kind,"model")&&identical(node$controller_id,controller)&&identical(node$controller_version,"1.0.0")&&!is.null(operator)&&task$phase%in%c("FIT_CV","REFIT","PREDICT"),"Foreign native node/phase")
    require_ok(length(task$prediction_inputs)==0L&&length(task$data_view_receipts)==0L&&length(task$required_loss_attestations)==0L&&is.null(task$residual_targets)&&(is.null(task$fit_influence)||(identical(task$fit_influence$mechanism,"uniform_rows")&&length(task$fit_influence$row_weights)==0L)),"Generated/OOF/loss/residual/nonuniform inputs unsupported")
    recipe <- recipe_for(operator,node$params)
    if(task$phase=="PREDICT"){require_ok(length(task$artifact_inputs)==1L,"One complete predictor required");key <- names(task$artifact_inputs)[[1L]];entry <- models[[handle_key(task$input_handles[[key]])]];input <- task$artifact_inputs[[key]];require_ok(identical(input$node_id,node$node_id)&&identical(input$controller_id,controller)&&identical(input$params_fingerprint,node$params_fingerprint)&&same(input$artifact,entry$artifact)&&identical(entry$saved$node_id,node$node_id)&&identical(entry$saved$params_fingerprint,node$params_fingerprint)&&same(entry$saved$recipe,recipe)&&same(entry$saved$source_schemas,operator$source_schemas),"PREDICT binding mismatch");return(result(task,features(task,"predict"),entry$model))}
    require_ok(config$allow_fit,"Fitting disabled for replay");train <- features(task,if(task$phase=="FIT_CV")"fold_train" else "full_train");valid <- if(task$phase=="FIT_CV")features(task,"fold_validation") else train;require_ok(task$phase!="FIT_CV"||length(intersect(train$sample_ids,valid$sample_ids))==0L,"Training validation overlap")
    model <- n4m::n4m_multimodal_pipeline(recipe,selected_schemas(recipe,operator$source_schemas));retained <- FALSE;on.exit(if(!retained){n4m::n4m_close(model);audit("dispose")},add=TRUE);n4m::n4m_fit(model,train$blocks,targets(train$sample_ids));audit("fit",node_id=node$node_id,fold_id=task$fold_id,sample_ids=as.list(train$sample_ids),source_order=recipe$source_order,source_weights=recipe$source_weights,recipe=recipe)
    if(task$phase=="FIT_CV")return(result(task,valid,model))
    saved <- list(schema="dagml.methods.multimodal.v1",node_id=node$node_id,params_fingerprint=node$params_fingerprint,target_names=as.list(target_names),recipe=recipe,source_schemas=operator$source_schemas,state=as.list(as.integer(n4m::n4m_export_state(model))));validate_wrapper(saved);payload <- charToRaw(enc2utf8(encode(saved)));require_ok(length(payload)<=134217728L,"Complete payload budget exceeded");sha <- digest::digest(payload,algo="sha256",serialize=FALSE);id <- bounded_identifier(c("artifact:methods.multimodal",task$run_id,node$node_id,if(is.null(task$variant_id))"base" else task$variant_id,"refit"));require_ok(!exists(id,artifacts,inherits=FALSE),"Duplicate REFIT artifact");ref <- list(id=id,kind="methods_multimodal_pipeline",controller_id=controller,backend="raw",uri=paste0("artifacts/",sha,".json"),content_fingerprint=sha,size_bytes=length(payload),plugin=plugin,plugin_version="1.0.0");out <- result(task,valid,model,list(ref));handle <- keep(list(model=model,saved=saved,artifact=ref));artifacts[[id]] <- payload;out$artifact_handles[[id]] <- handle;retained <- TRUE;out
  }
  input <- file("stdin",open="r");on.exit(close(input),add=TRUE)
  repeat {
    line <- readLines(input,n=1L,warn=FALSE);if(!length(line))break
    reply <- tryCatch({frame <- decode(line);require_ok(number(frame$schema_version,1,1,TRUE),"Unsupported process schema");require_ok(!closed,"Controller closed");
      if(frame$type=="init"){require_ok(identical(frame$controller_id,controller),"Foreign controller init");list(type="ack",schema_version=1L,status="initialized",runtime=list(execution_host="r",signed_controller=controller,r=R.version.string,n4m=find.package("n4m"),dlls=lapply(getLoadedDLLs(),function(dll)dll[["path"]])))}
      else if(frame$type=="task"){seed <- json_tokens(json_tokens(line)$task)$seed;require_ok(is.character(seed)&&length(seed)==1L&&(identical(seed,"null")||(grepl("^(0|[1-9][0-9]*)$",seed)&&(nchar(seed)<20L||(nchar(seed)==20L&&seed<="18446744073709551615")))),"Exact null or u64 seed token required");out <- encode(list(type="result",schema_version=1L,result=invoke(frame$task)));cat(sub('"seed":"__DAGML_U64_SEED__"',paste0('"seed":',seed),out,fixed=TRUE),"\n",sep="");flush(stdout());NULL}
      else if(frame$type=="portable_artifact")list(type="portable_artifact",schema_version=1L,result=portable(frame$task))
      else if(frame$type=="close"){close_all();list(type="ack",schema_version=1L,status="closed")}
      else stop("Unsupported process frame",call.=FALSE)
    },error=function(e)list(type="error",schema_version=1L,error=list(code="r_methods_multimodal_refusal",message=conditionMessage(e))))
    if(!is.null(reply)){cat(encode(reply),"\n",sep="");flush(stdout())};if(closed)break
  }
}
main()
