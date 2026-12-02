# Connect a published IO data provider to DAG-ML

Run this example from this directory. Cargo resolves the IO and DMD libraries
and the IO release's own test fixtures from crates.io. The standalone
workspace keeps these example dependencies out of the DAG runtime.

```bash
fixtures=$(cargo metadata --locked --format-version 1 | python3 -c '
import json, pathlib, sys
package = next(p for p in json.load(sys.stdin)["packages"] if p["name"] == "nirs4all-io-dagml")
print(pathlib.Path(package["manifest_path"]).parent / "tests" / "fixtures")
')
cargo run --locked -- "$fixtures"
```

A host opens typed IO views for weather records, irregular time series,
RGB images, hyperspectral regions, genetic markers and mixed tables. It
registers each as an opaque model input and supplies an explicit target-free
inference cohort. The controller checks values, missingness and the requested
sample order (`001,002,010` instead of source order `001,010,002`). All six
routes also run together. A changed schema must fail before any handle is
materialized.

The predictions in this example are diagnostic. For cross-validation,
OOF scoring and cold replay with a synthetic host, see the
[opaque input contract](../../docs/contracts/OPAQUE_NAMED_INPUTS.md).
