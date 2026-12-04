//! Bachelier (normal) model pricing, Greeks, and implied volatility.
//!
//! Supports positive, zero, and negative forwards and strikes, making it
//! suitable for interest-rate options, spread options, and commodity spreads.

use crate::dist::{norm_cdf, norm_pdf};
use crate::error::{check_finite, check_positive, QuantError, Result};
use crate::greeks::Greeks;
use crate::implied_vol::{IvSolution, SolverConfig};
use crate::limits::{MAX_ABS_RATE, MAX_EXPIRY, MAX_RATE_TIME, MIN_EXPIRY};
use crate::option::OptionType;

fn validate_common(forward: f64, strike: f64, rate: f64, expiry: f64) -> Result<()> {
    check_finite("forward", forward)?;
    check_finite("strike", strike)?;
    check_finite("rate", rate)?;
    check_finite("expiry", expiry)?;
    if rate.abs() > MAX_ABS_RATE {
        return Err(QuantError::InvalidInput {
            name: "rate",
            reason: "rate magnitude exceeds supported limit",
        });
    }
    if !(MIN_EXPIRY..=MAX_EXPIRY).contains(&expiry) {
        return Err(QuantError::InvalidInput {
            name: "expiry",
            reason: "expiry outside supported range",
        });
    }
    if (rate * expiry).abs() > MAX_RATE_TIME {
        return Err(QuantError::InvalidInput {
            name: "rate",
            reason: "|rate * expiry| exceeds supported limit",
        });
    }
    Ok(())
}

fn undiscounted_price(diff: f64, s: f64, kind: OptionType) -> f64 {
    let signed_diff = match kind {
        OptionType::Call => diff,
        OptionType::Put => -diff,
    };
    let d = signed_diff / s;
    let val = signed_diff * norm_cdf(d) + s * norm_pdf(d);
    val.max(0.0)
}

/// Bachelier (normal) European option price.
///
/// `normal_vol` is in absolute price/rate units per `sqrt(year)` (`> 0`).
pub fn price(
    forward: f64,
    strike: f64,
    rate: f64,
    normal_vol: f64,
    expiry: f64,
    kind: OptionType,
) -> Result<f64> {
    validate_common(forward, strike, rate, expiry)?;
    check_positive("normal_vol", normal_vol)?;
    let s = normal_vol * expiry.sqrt();
    let df = libm::exp(-rate * expiry);
    let p = df * undiscounted_price(forward - strike, s, kind);
    check_finite("price", p)?;
    Ok(p)
}

/// Analytic Bachelier (normal) Greeks.
pub fn greeks(
    forward: f64,
    strike: f64,
    rate: f64,
    normal_vol: f64,
    expiry: f64,
    kind: OptionType,
) -> Result<Greeks> {
    validate_common(forward, strike, rate, expiry)?;
    check_positive("normal_vol", normal_vol)?;
    let sqrt_t = expiry.sqrt();
    let s = normal_vol * sqrt_t;
    let df = libm::exp(-rate * expiry);
    let diff = forward - strike;
    let d = diff / s;
    let pdf = norm_pdf(d);
    let p = df * undiscounted_price(diff, s, kind);
    let delta = match kind {
        OptionType::Call => df * norm_cdf(d),
        OptionType::Put => -df * norm_cdf(-d),
    };
    let gamma = df * pdf / s;
    let vega = df * sqrt_t * pdf;
    let theta = rate * p - df * (normal_vol / (2.0 * sqrt_t)) * pdf;
    let rho = -expiry * p;
    Ok(Greeks {
        delta,
        gamma,
        vega,
        theta,
        rho,
    })
}

/// Bachelier (normal) implied volatility with default [`SolverConfig`].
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

/// Bachelier (normal) implied volatility with full solver diagnostics.
pub fn implied_vol_detailed(
    forward: f64,
    strike: f64,
    rate: f64,
    expiry: f64,
    kind: OptionType,
    market_price: f64,
    config: SolverConfig,
) -> Result<IvSolution> {
    validate_common(forward, strike, rate, expiry)?;
    check_finite("market_price", market_price)?;
    if !(config.tolerance > 0.0 && config.tolerance.is_finite()) {
        return Err(QuantError::InvalidInput {
            name: "tolerance",
            reason: "must be finite and strictly positive",
        });
    }
    if config.max_iterations == 0 {
        return Err(QuantError::InvalidInput {
            name: "max_iterations",
            reason: "must be at least 1",
        });
    }

    let sqrt_t = expiry.sqrt();
    let df = libm::exp(-rate * expiry);
    let diff = forward - strike;
    let intrinsic = df
        * match kind {
            OptionType::Call => diff.max(0.0),
            OptionType::Put => (-diff).max(0.0),
        };
    if market_price <= intrinsic {
        return Err(QuantError::PriceOutOfBounds {
            price: market_price,
            lower: intrinsic,
            upper: f64::INFINITY,
        });
    }

    let time_val = (market_price - intrinsic) / df;
    let resolution = 8.0 * f64::EPSILON * market_price;
    if market_price - intrinsic < resolution {
        return Err(QuantError::PriceOutOfBounds {
            price: market_price,
            lower: intrinsic + resolution,
            upper: f64::INFINITY,
        });
    }
    let target = market_price / df;
    let scale = (2.0 * std::f64::consts::PI).sqrt() * time_val.max(1e-30);
    let mut s = (scale + diff.abs()).max(1e-12);
    let mut lo = 1e-15_f64;
    let mut hi = (s * 4.0 + diff.abs() * 2.0 + 1.0).max(1.0);
    while undiscounted_price(diff, hi, kind) <= target {
        lo = hi;
        hi *= 2.0;
        if !hi.is_finite() {
            return Err(QuantError::NoConvergence {
                iterations: 0,
                residual: f64::INFINITY,
            });
        }
    }
    s = s.clamp(lo, hi);

    let tol = config.tolerance.max(8.0 * f64::EPSILON);
    let (mut newton_steps, mut bisection_steps) = (0usize, 0usize);
    for _ in 0..config.max_iterations {
        let model = undiscounted_price(diff, s, kind);
        let f = model - target;
        let residual = (df * model - market_price).abs();
        if residual <= tol * market_price.max(1e-30) {
            let vol = s / sqrt_t;
            let vega = df * sqrt_t * norm_pdf(diff / s);
            let elasticity = vega * vol / market_price;
            return Ok(IvSolution {
                vol,
                residual,
                iterations: newton_steps + bisection_steps,
                newton_steps,
                bisection_steps,
                vega,
                elasticity,
            });
        }
        if f > 0.0 {
            hi = s;
        } else {
            lo = s;
        }
        let d = diff / s;
        let vega_s = norm_pdf(d);
        let d2_ratio = (d * d) / s;
        let halley_denom = vega_s * (1.0 - 0.5 * (f / vega_s) * d2_ratio);
        let candidate = if halley_denom.is_finite() && halley_denom > 0.0 {
            s - f / halley_denom
        } else {
            s - f / vega_s
        };
        if vega_s > 0.0 && candidate.is_finite() && candidate > lo && candidate < hi {
            s = candidate;
            newton_steps += 1;
        } else {
            s = (lo * hi).sqrt();
            bisection_steps += 1;
        }
        if hi - lo <= 4.0 * f64::EPSILON * hi {
            let vol = s / sqrt_t;
            let final_res = (df * undiscounted_price(diff, s, kind) - market_price).abs();
            if final_res <= (tol * 16.0) * market_price.max(1e-30) {
                let vega = df * sqrt_t * norm_pdf(diff / s);
                return Ok(IvSolution {
                    vol,
                    residual: final_res,
                    iterations: newton_steps + bisection_steps,
                    newton_steps,
                    bisection_steps,
                    vega,
                    elasticity: vega * vol / market_price,
                });
            }
            return Err(QuantError::NoConvergence {
                iterations: newton_steps + bisection_steps,
                residual: final_res,
            });
        }
    }
    Err(QuantError::NoConvergence {
        iterations: config.max_iterations,
        residual: (df * undiscounted_price(diff, s, kind) - market_price).abs(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supports_negative_forwards_and_strikes() {
        let (f, k, r, vol, t) = (-0.01, -0.005, 0.02, 0.008, 1.0);
        let c = price(f, k, r, vol, t, OptionType::Call).unwrap();
        let p = price(f, k, r, vol, t, OptionType::Put).unwrap();
        let df = (-r * t).exp();
        assert!((c - p - df * (f - k)).abs() < 1e-14);
        let iv_c = implied_vol(f, k, r, t, OptionType::Call, c).unwrap();
        let iv_p = implied_vol(f, k, r, t, OptionType::Put, p).unwrap();
        assert!((iv_c - vol).abs() < 1e-12);
        assert!((iv_p - vol).abs() < 1e-12);
    }

    #[test]
    fn greeks_match_finite_differences() {
        let (f, k, r, vol, t) = (0.03, 0.025, 0.03, 0.01, 2.0);
        let g = greeks(f, k, r, vol, t, OptionType::Put).unwrap();
        let h = 1e-6;
        let num_delta = (price(f + h, k, r, vol, t, OptionType::Put).unwrap()
            - price(f - h, k, r, vol, t, OptionType::Put).unwrap())
            / (2.0 * h);
        let num_vega = (price(f, k, r, vol + h, t, OptionType::Put).unwrap()
            - price(f, k, r, vol - h, t, OptionType::Put).unwrap())
            / (2.0 * h);
        assert!((g.delta - num_delta).abs() < 1e-6);
        assert!((g.vega - num_vega).abs() < 1e-6);
    }
}
