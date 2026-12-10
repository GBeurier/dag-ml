"""Little-endian matrix files for local Methods process workers."""

import hashlib
import math
from pathlib import Path
import struct
import tempfile
from typing import Any

BINARY64_ROWS = "binary64-le-row-major"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def binary64_rows(workdir: Path, name: str, rows: Any, height: int, width: int,
                  *, allow_missing: bool = False) -> dict[str, Any]:
    """Write a dense numeric matrix as exact little-endian binary64 for the Octave adapter.

    Octave's ``jsondecode`` is not correctly rounded, so decimal JSON can move fitted
    inputs by one ulp. The sidecar holds the same IEEE values, row-major, bound by size
    and SHA-256; the adapter refuses any shape, digest or name mismatch.
    """
    _require(not isinstance(rows, (str, bytes, dict)), "Numeric row count mismatch")
    pack_row = struct.Struct(f"<{width}d").pack
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=workdir, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            count = 0
            for count, row in enumerate(rows, 1):
                _require(count <= height, "Numeric row count mismatch")
                _require(isinstance(row, (list, tuple)) and len(row) == width, "Numeric column count mismatch")
                _require(all(isinstance(value, (int, float)) and not isinstance(value, bool) and
                            (math.isfinite(value) or allow_missing and math.isnan(value)) for value in row),
                        "Numeric matrices must be finite or carry explicitly enabled missing values")
                data = pack_row(*row)
                stream.write(data)
                digest.update(data)
            _require(count == height, "Numeric row count mismatch")
            stream.close()
            temporary.replace(workdir / name)
        finally:
            temporary.unlink(missing_ok=True)
    return {"encoding": BINARY64_ROWS, "file": name, "shape": [height, width], "sha256": digest.hexdigest()}
