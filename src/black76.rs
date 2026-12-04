//! Black-76 pricing, Greeks, and implied volatility for options on forwards/futures.
//!
//! A Black-76 contract with forward `F`, strike `K`, risk-free rate `r`,
//! volatility `sigma`, and expiry `T` is equivalent to Black-Scholes-Merton
//! with spot `S = F` and continuous dividend yield `q = r`, except that `rho`
//! differentiates with respect to `r` at fixed forward (`rho = -T * price`).

use crate::bsm;
use crate::error::{check_finite, QuantError, Result};
use crate::greeks::{self, Greeks};
use crate::implied_vol::{self, IvSolution, SolverConfig};
use crate::option::{Contract, OptionParams, OptionType};

fn build_params(
    forward: f64,
    strike: f64,
    rate: f64,
    vol: f64,
    expiry: f64,
) -> Result<OptionParams> {
    OptionParams::builder()
        .spot(forward)
        .strike(strike)
        .rate(rate)
        .dividend_yield(rate)
        .volatility(vol)
        .expiry(expiry)
        .build()
}

fn build_contract(forward: f64, strike: f64, rate: f64, expiry: f64) -> Result<Contract> {
    OptionParams::builder()
        .spot(forward)
        .strike(strike)
        .rate(rate)
        .dividend_yield(rate)
        .expiry(expiry)
        .build_contract()
}

/// Black-76 price of a European option on a forward/futures contract.
pub fn price(
    forward: f64,
    strike: f64,
    rate: f64,
    vol: f64,
    expiry: f64,
    kind: OptionType,
) -> Result<f64> {
    let p = build_params(forward, strike, rate, vol, expiry)?;
    Ok(bsm::price(&p, kind))
}

/// Analytic Black-76 Greeks (`delta` with respect to forward, `gamma`, `vega`,
/// `theta` per year, and `rho = -T * price`).
pub fn greeks(
    forward: f64,
    strike: f64,
    rate: f64,
    vol: f64,
    expiry: f64,
    kind: OptionType,
) -> Result<Greeks> {
    let p = build_params(forward, strike, rate, vol, expiry)?;
    let mut g = greeks::analytic(&p, kind);
    g.rho = -expiry * bsm::price(&p, kind);
    Ok(g)
}

/// Black-76 implied volatility with default [`SolverConfig`].
pub fn implied_vol(
    forward: f64,
    strike: f64,
    rate: f64,
    expiry: f64,
    kind: OptionType,
    market_price: f64,
) -> Result<f64> {
    Ok(implied_vol_detailed(
        forward,
        strike,
        rate,
        expiry,
        kind,
        market_price,
        SolverConfig::default(),
    )?
    .vol)
}

/// Black-76 implied volatility with full solver diagnostics.
pub fn implied_vol_detailed(
    forward: f64,
    strike: f64,
    rate: f64,
    expiry: f64,
    kind: OptionType,
    market_price: f64,
    config: SolverConfig,
) -> Result<IvSolution> {
    check_finite("market_price", market_price)?;
    let c = build_contract(forward, strike, rate, expiry)?;
    implied_vol::solve_detailed(&c, kind, market_price, config).map_err(|e| match e {
        QuantError::PriceOutOfBounds {
            price,
            lower,
            upper,
        } => QuantError::PriceOutOfBounds {
            price,
            lower,
            upper,
        },
        other => other,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn put_call_parity_and_iv_round_trip() {
        let (f, k, r, vol, t) = (102.5, 100.0, 0.04, 0.25, 0.75);
        let c = price(f, k, r, vol, t, OptionType::Call).unwrap();
        let p = price(f, k, r, vol, t, OptionType::Put).unwrap();
        let df = (-r * t).exp();
        assert!((c - p - df * (f - k)).abs() < 1e-12);
        let iv_c = implied_vol(f, k, r, t, OptionType::Call, c).unwrap();
        let iv_p = implied_vol(f, k, r, t, OptionType::Put, p).unwrap();
        assert!((iv_c - vol).abs() < 1e-12);
        assert!((iv_p - vol).abs() < 1e-12);
    }

    #[test]
    fn greeks_match_finite_differences() {
        let (f, k, r, vol, t) = (100.0, 105.0, 0.05, 0.3, 1.2);
        let g = greeks(f, k, r, vol, t, OptionType::Call).unwrap();
        let h = 1e-5;
        let dr = 1e-5;
        let num_delta = (price(f + h, k, r, vol, t, OptionType::Call).unwrap()
            - price(f - h, k, r, vol, t, OptionType::Call).unwrap())
            / (2.0 * h);
        let num_rho = (price(f, k, r + dr, vol, t, OptionType::Call).unwrap()
            - price(f, k, r - dr, vol, t, OptionType::Call).unwrap())
            / (2.0 * dr);
        assert!((g.delta - num_delta).abs() < 1e-6);
        assert!((g.rho - num_rho).abs() < 1e-6);
    }
}
