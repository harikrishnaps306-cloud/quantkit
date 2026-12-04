"""100% local, zero-API-cost dataset exporter for `make_dataset` and `make_smile_dataset`.

Exports reproducible, invariant-audited synthetic option datasets to local
Parquet (via `pyarrow` or `polars`), Arrow IPC, or CSV files alongside a JSON
metadata sidecar. Performs no network calls and requires no API keys.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, Union


def save_dataset(
    dataset: Dict[str, Any],
    output_dir: Union[str, Path],
    *,
    name: str = "quantkit_dataset",
    fmt: str = "parquet",
) -> Dict[str, Path]:
    """Save a dataset dict from `make_dataset` or `make_smile_dataset` to disk locally.

    `fmt` may be `'parquet'`, `'ipc'` (Arrow IPC), or `'csv'`.
    Returns a dict of written file paths (`{'data': Path, 'metadata': Path}`).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cols = dataset["columns"]
    meta = dataset["metadata"]
    fmt_lower = fmt.lower()

    if fmt_lower == "parquet":
        data_path = out_dir / f"{name}.parquet"
        _write_parquet(cols, data_path)
    elif fmt_lower in ("ipc", "arrow"):
        data_path = out_dir / f"{name}.ipc"
        _write_ipc(cols, data_path)
    elif fmt_lower == "csv":
        data_path = out_dir / f"{name}.csv"
        _write_csv(cols, data_path)
    else:
        raise ValueError("fmt must be 'parquet', 'ipc', or 'csv'")

    meta_path = out_dir / f"{name}.metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return {"data": data_path, "metadata": meta_path}


def _write_parquet(cols: Dict[str, Any], path: Path) -> None:
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        table = pa.table({k: v for k, v in cols.items()})
        pq.write_table(table, str(path))
        return
    except ImportError:
        pass
    try:
        import polars as pl  # type: ignore[import-not-found]

        pl.DataFrame({k: v for k, v in cols.items()}).write_parquet(str(path))
        return
    except ImportError as exc:
        raise ImportError(
            "Saving Parquet requires pyarrow or polars (or use fmt='csv')"
        ) from exc


def _write_ipc(cols: Dict[str, Any], path: Path) -> None:
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.ipc as ipc  # type: ignore[import-not-found]

        table = pa.table({k: v for k, v in cols.items()})
        with ipc.new_file(str(path), table.schema) as writer:
            writer.write_table(table)
        return
    except ImportError as exc:
        raise ImportError(
            "Saving Arrow IPC requires pyarrow (or use fmt='csv')"
        ) from exc


def _write_csv(cols: Dict[str, Any], path: Path) -> None:
    keys = list(cols.keys())
    n = len(cols[keys[0]]) if keys else 0
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for i in range(n):
            writer.writerow([cols[k][i].item() if hasattr(cols[k][i], "item") else cols[k][i] for k in keys])
