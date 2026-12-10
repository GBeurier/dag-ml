matrix_sidecar <- function(spec, directory, rows, width=NULL, encoding="binary64-le-row-major") {
  shape <- as.double(unlist(spec$shape, use.names=FALSE))
  count <- prod(shape)
  stopifnot(
    is.list(spec), identical(sort(names(spec)), c("encoding", "file", "sha256", "shape")),
    identical(spec$encoding, encoding), is.character(spec$file), length(spec$file) == 1L,
    grepl("^[A-Za-z0-9_-][A-Za-z0-9._-]*$", spec$file),
    is.character(spec$sha256), length(spec$sha256) == 1L, grepl("^[a-f0-9]{64}$", spec$sha256),
    length(shape) == 2L, all(is.finite(shape) & shape >= 1 & shape == floor(shape)),
    shape[[1L]] == rows, is.null(width) || shape[[2L]] == width
  )
  path <- file.path(directory, spec$file)
  if (!isTRUE(file.info(path)$size == 8 * count)) stop("Matrix sidecar size mismatch")
  bytes <- readBin(path, "raw", n=8 * count)
  if (length(bytes) != 8 * count ||
      !identical(digest::digest(bytes, algo="sha256", serialize=FALSE), spec$sha256)) {
    stop("Matrix sidecar size or SHA-256 mismatch")
  }
  list(shape=shape, bytes=bytes)
}

binary64_values <- function(sidecar) {
  readBin(sidecar$bytes, "double", n=prod(sidecar$shape), size=8L, endian="little")
}
