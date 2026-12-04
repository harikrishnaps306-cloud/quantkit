from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union, overload
import numpy as np
from numpy.typing import NDArray

__version__: str
STATUS: Dict[str, int]

class QuantError(ValueError): ...

FloatArray = NDArray[np.float64]
FloatOrArray = Union[float, FloatArray]
ErrorsMode = Literal["raise", "nan"]
SmileConvention = Literal["sticky_delta", "sticky_strike"]
BarrierType = Literal["up_and_out", "up_and_in", "down_and_out", "down_and_in"]
BoolArray = NDArray[np.bool_]

class VolSurface:
    def __init__(
        self,
        spot: float,
        slices: Sequence[Tuple[float, Sequence[float], Sequence[float]]],
        rate: float = 0.0,
        div_yield: float = 0.0,
    ) -> None: ...
    def vol(self, strike: float, expiry: float) -> float: ...
    def local_vol(self, strike: float, expiry: float) -> float: ...
    def surface_greeks(
        self,
        strike: float,
        expiry: float,
        is_call: bool = True,
        convention: SmileConvention = "sticky_delta",
    ) -> Dict[str, float]: ...
    def check_arbitrage(self) -> Dict[str, Any]: ...
    def check_arbitrage_sampled(
        self,
        strikes_per_expiry: int = 50,
        extra_expiries_between: int = 3,
    ) -> Dict[str, Any]: ...

def bs_price(
    spot: float,
    strike: float,
    rate: float,
    vol: float,
    expiry: float,
    is_call: bool = True,
    div_yield: float = 0.0,
) -> float: ...

def bs_greeks(
    spot: float,
    strike: float,
    rate: float,
    vol: float,
    expiry: float,
    is_call: bool = True,
    div_yield: float = 0.0,
) -> Dict[str, float]: ...

def implied_vol(
    price: float,
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    is_call: bool = True,
    div_yield: float = 0.0,
    tolerance: float = 1e-12,
    max_iterations: int = 100,
) -> float: ...

def binomial_price(
    spot: float,
    strike: float,
    rate: float,
    vol: float,
    expiry: float,
    is_call: bool = True,
    american: bool = True,
    steps: int = 200,
    div_yield: float = 0.0,
) -> float: ...

def mc_european(
    spot: float,
    strike: float,
    rate: float,
    vol: float,
    expiry: float,
    is_call: bool = True,
    div_yield: float = 0.0,
    paths: int = 100_000,
    seed: int = 0,
    antithetic: bool = True,
) -> Tuple[float, float]: ...

def mc_american(
    spot: float,
    strike: float,
    rate: float,
    vol: float,
    expiry: float,
    is_call: bool = False,
    div_yield: float = 0.0,
    steps: int = 50,
    paths: int = 50_000,
    seed: int = 0,
    antithetic: bool = True,
) -> Tuple[float, float]: ...

def mc_american_detailed(
    spot: float,
    strike: float,
    rate: float,
    vol: float,
    expiry: float,
    is_call: bool = False,
    div_yield: float = 0.0,
    steps: int = 50,
    train_paths: int = 50_000,
    eval_paths: int = 100_000,
    train_seed: int = 1,
    eval_seed: int = 2,
    antithetic: bool = True,
) -> Dict[str, Any]: ...

@overload
def bs_price_batch(
    spot: float,
    strike: float,
    rate: float,
    vol: float,
    expiry: float,
    is_call: bool = True,
    div_yield: Optional[float] = None,
    errors: ErrorsMode = "raise",
) -> float: ...
@overload
def bs_price_batch(
    spot: FloatOrArray,
    strike: FloatOrArray,
    rate: FloatOrArray,
    vol: FloatOrArray,
    expiry: FloatOrArray,
    is_call: bool = True,
    div_yield: Optional[FloatOrArray] = None,
    errors: ErrorsMode = "raise",
) -> Union[float, FloatArray]: ...

def bs_price_detailed(
    spot: FloatOrArray,
    strike: FloatOrArray,
    rate: FloatOrArray,
    vol: FloatOrArray,
    expiry: FloatOrArray,
    is_call: bool = True,
    div_yield: Optional[FloatOrArray] = None,
) -> Dict[str, Any]: ...

def bs_greeks_batch(
    spot: FloatOrArray,
    strike: FloatOrArray,
    rate: FloatOrArray,
    vol: FloatOrArray,
    expiry: FloatOrArray,
    is_call: bool = True,
    div_yield: Optional[FloatOrArray] = None,
    errors: ErrorsMode = "raise",
) -> Dict[str, Union[float, FloatArray]]: ...

def implied_vol_batch(
    price: FloatOrArray,
    spot: FloatOrArray,
    strike: FloatOrArray,
    rate: FloatOrArray,
    expiry: FloatOrArray,
    is_call: bool = True,
    div_yield: Optional[FloatOrArray] = None,
    tolerance: float = 1e-12,
    max_iterations: int = 100,
    errors: ErrorsMode = "raise",
) -> Union[float, FloatArray]: ...

def implied_vol_detailed(
    price: FloatOrArray,
    spot: FloatOrArray,
    strike: FloatOrArray,
    rate: FloatOrArray,
    expiry: FloatOrArray,
    is_call: bool = True,
    div_yield: Optional[FloatOrArray] = None,
    tolerance: float = 1e-12,
    max_iterations: int = 100,
) -> Dict[str, Any]: ...

def mc_european_detailed(
    spot: FloatOrArray,
    strike: FloatOrArray,
    rate: FloatOrArray,
    vol: FloatOrArray,
    expiry: FloatOrArray,
    is_call: bool = True,
    div_yield: Optional[FloatOrArray] = None,
    paths: int = 50_000,
    seed: int = 0,
    antithetic: bool = True,
) -> Dict[str, Any]: ...

def historical_var(returns: FloatArray, confidence: float = 0.95) -> float: ...
def historical_cvar(returns: FloatArray, confidence: float = 0.95) -> float: ...
def parametric_var(returns: FloatArray, confidence: float = 0.95) -> float: ...
def sharpe_ratio(returns: FloatArray, risk_free_per_period: float = 0.0, periods_per_year: float = 252.0) -> float: ...
def sortino_ratio(returns: FloatArray, mar_per_period: float = 0.0, periods_per_year: float = 252.0) -> float: ...
def max_drawdown(returns: FloatArray) -> float: ...
def annualized_volatility(returns: FloatArray, periods_per_year: float = 252.0) -> float: ...

def svi_fit(log_moneyness: FloatArray, total_variance: FloatArray) -> Dict[str, float]: ...
def svi_fit_arbitrage_free(log_moneyness: FloatArray, total_variance: FloatArray) -> Dict[str, float]: ...

def make_dataset(
    rows: int = 10_000,
    seed: int = 0,
    spot: float = 100.0,
    moneyness: Tuple[float, float] = (0.5, 2.0),
    expiry: Tuple[float, float] = (1.0 / 52.0, 3.0),
    volatility: Tuple[float, float] = (0.05, 1.0),
    rate: Tuple[float, float] = (-0.01, 0.06),
    dividend_yield: Tuple[float, float] = (0.0, 0.05),
    kinds: Literal["both", "calls", "puts"] = "both",
    latin_hypercube: bool = True,
    include_boundary: bool = True,
) -> Dict[str, Any]: ...

def set_num_threads(n: int) -> None: ...
def status_name(code: int) -> str: ...

def black76_price(forward: float, strike: float, rate: float, vol: float, expiry: float, is_call: bool = True) -> float: ...
def black76_greeks(forward: float, strike: float, rate: float, vol: float, expiry: float, is_call: bool = True) -> Dict[str, float]: ...
def black76_implied_vol(price: float, forward: float, strike: float, rate: float, expiry: float, is_call: bool = True, tolerance: float = 1e-12, max_iterations: int = 100) -> float: ...

def bachelier_price(forward: float, strike: float, rate: float, normal_vol: float, expiry: float, is_call: bool = True) -> float: ...
def bachelier_greeks(forward: float, strike: float, rate: float, normal_vol: float, expiry: float, is_call: bool = True) -> Dict[str, float]: ...
def bachelier_implied_vol(price: float, forward: float, strike: float, rate: float, expiry: float, is_call: bool = True, tolerance: float = 1e-12, max_iterations: int = 100) -> float: ...

def bs_second_order_greeks(spot: float, strike: float, rate: float, vol: float, expiry: float, is_call: bool = True, div_yield: float = 0.0) -> Dict[str, float]: ...
def dealer_gex(spot: float, strikes: FloatArray, vols: FloatArray, expiries: FloatArray, open_interest: FloatArray, is_call: BoolArray, rate: float = 0.0, div_yield: float = 0.0, contract_multiplier: float = 100.0) -> Dict[str, Any]: ...
def backtest_var(returns: FloatArray, var_forecasts: FloatArray, confidence: float = 0.95, es_forecasts: Optional[FloatArray] = None) -> Dict[str, Any]: ...

def sabr_implied_vol(forward: float, strike: float, expiry: float, alpha: float, beta: float, rho: float, nu: float) -> float: ...
def sabr_fit(forward: float, expiry: float, strikes: FloatArray, vols: FloatArray, beta: float = 0.5) -> Dict[str, float]: ...
def ssvi_fit_arbitrage_free(expiries: Sequence[float], ks_per_slice: Sequence[Sequence[float]], ws_per_slice: Sequence[Sequence[float]]) -> Dict[str, Any]: ...
def ssvi_local_vol(k: float, expiry: float, rho: float, eta: float, gamma: float, expiries: Sequence[float], thetas: Sequence[float]) -> float: ...
def make_smile_dataset(
    svi_a: float,
    svi_b: float,
    svi_rho: float,
    svi_m: float,
    svi_sigma: float,
    rows: int = 10_000,
    seed: int = 0,
    spot: float = 100.0,
    moneyness: Tuple[float, float] = (0.5, 2.0),
    expiry: Tuple[float, float] = (1.0 / 52.0, 3.0),
    rate: Tuple[float, float] = (-0.01, 0.06),
    dividend_yield: Tuple[float, float] = (0.0, 0.05),
    kinds: Literal["both", "calls", "puts"] = "both",
    latin_hypercube: bool = True,
    include_boundary: bool = True,
) -> Dict[str, Any]: ...

def barrier_price(spot: float, strike: float, rate: float, vol: float, expiry: float, barrier: float, barrier_type: BarrierType = "down_and_out", rebate: float = 0.0, is_call: bool = True, div_yield: float = 0.0) -> float: ...
def barrier_price_batch(spot: FloatOrArray, strike: FloatOrArray, rate: FloatOrArray, vol: FloatOrArray, expiry: FloatOrArray, barrier: FloatOrArray, barrier_type: BarrierType = "down_and_out", rebate: FloatOrArray = 0.0, is_call: bool = True, div_yield: Optional[FloatOrArray] = None, errors: ErrorsMode = "raise") -> Union[float, FloatArray]: ...
def asian_geometric_price(spot: float, strike: float, rate: float, vol: float, expiry: float, fixings: int = 12, is_call: bool = True, div_yield: float = 0.0) -> float: ...
def asian_arithmetic_mc(spot: float, strike: float, rate: float, vol: float, expiry: float, fixings: int = 12, is_call: bool = True, div_yield: float = 0.0, paths: int = 50_000, seed: int = 0, antithetic: bool = True) -> Tuple[float, float]: ...

def black76_price_batch(forward: FloatOrArray, strike: FloatOrArray, rate: FloatOrArray, vol: FloatOrArray, expiry: FloatOrArray, is_call: bool = True, errors: ErrorsMode = "raise") -> Union[float, FloatArray]: ...
def black76_implied_vol_batch(price: FloatOrArray, forward: FloatOrArray, strike: FloatOrArray, rate: FloatOrArray, expiry: FloatOrArray, is_call: bool = True, tolerance: float = 1e-12, max_iterations: int = 100, errors: ErrorsMode = "raise") -> Union[float, FloatArray]: ...
def bachelier_price_batch(forward: FloatOrArray, strike: FloatOrArray, rate: FloatOrArray, normal_vol: FloatOrArray, expiry: FloatOrArray, is_call: bool = True, errors: ErrorsMode = "raise") -> Union[float, FloatArray]: ...
def bachelier_implied_vol_batch(price: FloatOrArray, forward: FloatOrArray, strike: FloatOrArray, rate: FloatOrArray, expiry: FloatOrArray, is_call: bool = True, tolerance: float = 1e-12, max_iterations: int = 100, errors: ErrorsMode = "raise") -> Union[float, FloatArray]: ...
def bs_second_order_greeks_batch(spot: FloatOrArray, strike: FloatOrArray, rate: FloatOrArray, vol: FloatOrArray, expiry: FloatOrArray, is_call: bool = True, div_yield: Optional[FloatOrArray] = None, errors: ErrorsMode = "raise") -> Dict[str, Union[float, FloatArray]]: ...

def basket_moment_matched_price(spots: Sequence[float], weights: Sequence[float], vols: Sequence[float], corr: Sequence[float], strike: float, rate: float, expiry: float, div_yields: Optional[Sequence[float]] = None, is_call: bool = True) -> float: ...
def basket_mc(spots: Sequence[float], weights: Sequence[float], vols: Sequence[float], corr: Sequence[float], strike: float, rate: float, expiry: float, div_yields: Optional[Sequence[float]] = None, is_call: bool = True, paths: int = 50_000, seed: int = 0, antithetic: bool = True) -> Tuple[float, float]: ...
