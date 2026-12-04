"""100% local, zero-UDF-overhead Polars DataFrame helpers powered by quantkit's Rust core.

Requires `polars` (`pip install polars`), which is optional for core `quantkit`.
All computations run locally via GIL-released Rayon-parallel Rust batch kernels.
"""

from typing import Any, Dict, Union
import numpy as np

from . import _quantkit as _qk


def _require_polars() -> Any:
    try:
        import polars as pl  # type: ignore[import-not-found]
        return pl
    except ImportError as exc:
        raise ImportError(
            "polars is required for quantkit.polars_ext (install with: pip install polars)"
        ) from exc


def _collect_if_lazy(df: Any) -> Any:
    pl = _require_polars()
    return df.collect() if isinstance(df, pl.LazyFrame) else df


def _col_f64(df: Any, name: Union[str, float]) -> Union[float, np.ndarray]:
    if isinstance(name, (int, float)):
        return float(name)
    return df.get_column(name).to_numpy().astype(np.float64, copy=False)


def add_bs_price(
    df: Any,
    *,
    spot: Union[str, float] = "spot",
    strike: Union[str, float] = "strike",
    rate: Union[str, float] = "rate",
    vol: Union[str, float] = "volatility",
    expiry: Union[str, float] = "expiry",
    div_yield: Union[str, float] = 0.0,
    is_call: bool = True,
    errors: str = "nan",
    out_col: str = "bs_price",
) -> Any:
    """Append a `bs_price` column to a Polars DataFrame/LazyFrame using Rust batch pricing."""
    pl = _require_polars()
    frame = _collect_if_lazy(df)
    prices = _qk.bs_price_batch(
        _col_f64(frame, spot),
        _col_f64(frame, strike),
        _col_f64(frame, rate),
        _col_f64(frame, vol),
        _col_f64(frame, expiry),
        is_call=is_call,
        div_yield=_col_f64(frame, div_yield),
        errors=errors,
    )
    return frame.with_columns(pl.Series(out_col, prices))


def add_implied_vol(
    df: Any,
    *,
    price: Union[str, float] = "price",
    spot: Union[str, float] = "spot",
    strike: Union[str, float] = "strike",
    rate: Union[str, float] = "rate",
    expiry: Union[str, float] = "expiry",
    div_yield: Union[str, float] = 0.0,
    is_call: bool = True,
    errors: str = "nan",
    out_col: str = "implied_vol",
) -> Any:
    """Append an `implied_vol` column (with per-row error isolation) to a Polars DataFrame."""
    pl = _require_polars()
    frame = _collect_if_lazy(df)
    ivs = _qk.implied_vol_batch(
        _col_f64(frame, price),
        _col_f64(frame, spot),
        _col_f64(frame, strike),
        _col_f64(frame, rate),
        _col_f64(frame, expiry),
        is_call=is_call,
        div_yield=_col_f64(frame, div_yield),
        errors=errors,
    )
    return frame.with_columns(pl.Series(out_col, ivs))


def add_bs_greeks(
    df: Any,
    *,
    spot: Union[str, float] = "spot",
    strike: Union[str, float] = "strike",
    rate: Union[str, float] = "rate",
    vol: Union[str, float] = "volatility",
    expiry: Union[str, float] = "expiry",
    div_yield: Union[str, float] = 0.0,
    is_call: bool = True,
    errors: str = "nan",
    prefix: str = "",
) -> Any:
    """Append `delta`, `gamma`, `vega`, `theta`, `rho` columns to a Polars DataFrame."""
    pl = _require_polars()
    frame = _collect_if_lazy(df)
    g = _qk.bs_greeks_batch(
        _col_f64(frame, spot),
        _col_f64(frame, strike),
        _col_f64(frame, rate),
        _col_f64(frame, vol),
        _col_f64(frame, expiry),
        is_call=is_call,
        div_yield=_col_f64(frame, div_yield),
        errors=errors,
    )
    return frame.with_columns(
        [pl.Series(f"{prefix}{k}", v) for k, v in g.items()]
    )


def chain_dealer_gex(
    df: Any,
    spot: float,
    *,
    strike: str = "strike",
    vol: str = "volatility",
    expiry: str = "expiry",
    open_interest: str = "open_interest",
    is_call: str = "is_call",
    rate: float = 0.0,
    div_yield: float = 0.0,
    contract_multiplier: float = 100.0,
) -> Dict[str, Any]:
    """Compute chain-level Dealer GEX summary directly from a Polars option-chain DataFrame."""
    frame = _collect_if_lazy(df)
    return _qk.dealer_gex(
        float(spot),
        frame.get_column(strike).to_numpy().astype(np.float64, copy=False),
        frame.get_column(vol).to_numpy().astype(np.float64, copy=False),
        frame.get_column(expiry).to_numpy().astype(np.float64, copy=False),
        frame.get_column(open_interest).to_numpy().astype(np.float64, copy=False),
        frame.get_column(is_call).to_numpy().astype(np.bool_, copy=False),
        rate=rate,
        div_yield=div_yield,
        contract_multiplier=contract_multiplier,
    )
