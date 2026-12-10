"""The R worker's matrix reader preserves exact binary64 and refuses changed files."""

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from scripts.matrix_sidecar import binary64_rows

ROOT = Path(__file__).resolve().parents[1]


def test_r_worker_matrix_sidecar_preserves_binary64(tmp_path):
    rscript = shutil.which(os.environ.get("DAG_ML_RSCRIPT", "Rscript"))
    if not rscript:
        pytest.skip("Rscript is required to exercise the R sidecar reader")
    probe = subprocess.run(
        [rscript, "--vanilla", "-e", 'quit(status=as.integer(!requireNamespace("digest", quietly=TRUE)))'],
        check=False,
    )
    if probe.returncode:
        pytest.skip("The R sidecar reader requires the digest package")
    rows = [[-0.0, 5e-324], [1 / 3, 1.7976931348623157e308]]
    (tmp_path / "input.json").write_text(json.dumps(binary64_rows(tmp_path, "input.f64", rows, 2, 2)))
    script = """
args <- commandArgs(TRUE)
source(args[[1L]])
directory <- args[[2L]]
spec <- jsonlite::fromJSON(file.path(directory, "input.json"), simplifyVector=FALSE)
sidecar <- matrix_sidecar(spec, directory, 2L, 2L)
writeBin(binary64_values(sidecar), file.path(directory, "output.f64"), size=8L, endian="little")
spec$sha256 <- paste(rep("0", 64L), collapse="")
stopifnot(inherits(try(matrix_sidecar(spec, directory, 2L, 2L), silent=TRUE), "try-error"))
"""
    subprocess.run(
        [rscript, "--vanilla", "-e", script, str(ROOT / "examples/adapters/matrix_sidecar.R"), str(tmp_path)],
        check=True,
    )
    assert (tmp_path / "output.f64").read_bytes() == (tmp_path / "input.f64").read_bytes()
