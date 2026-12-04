//! Exotic options: analytical Reiner-Rubinstein barriers, discrete geometric
//! Asian closed form, and arithmetic Asian Monte Carlo with geometric control
//! variate.

use crate::bsm;
use crate::dist::norm_cdf;
use crate::error::{check_finite, check_positive, QuantError, Result};
use crate::mc::{derive_seed, McConfig, McResult, Rng};
use crate::option::{OptionParams, OptionType};

/// Barrier monitoring direction and knock type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BarrierType {
    /// Knock-out if spot rises to or above `barrier`.
    UpAndOut,
    /// Knock-in if spot rises to or above `barrier`.
    UpAndIn,
    /// Knock-out if spot falls to or below `barrier`.
    DownAndOut,
    /// Knock-in if spot falls to or below `barrier`.
    DownAndIn,
}

/// Analytical Reiner-Rubinstein continuous-monitoring European barrier option price.
pub fn barrier_price(
    p: &OptionParams,
    kind: OptionType,
    barrier: f64,
    rebate: f64,
    barrier_type: BarrierType,
) -> Result<f64> {
    check_positive("barrier", barrier)?;
    check_finite("rebate", rebate)?;
    if rebate < 0.0 {
        return Err(QuantError::InvalidInput {
            name: "rebate",
            reason: "must be non-negative",
        });
    }

    let (s, k, r, q, v, t) = (
        p.spot(),
        p.strike(),
        p.rate(),
        p.dividend_yield(),
        p.volatility(),
        p.expiry(),
    );
    let df_r = libm::exp(-r * t);
    let df_q = libm::exp(-q * t);

    // Immediate hit at t = 0.
    match barrier_type {
        BarrierType::DownAndOut if s <= barrier => return Ok(rebate),
        BarrierType::UpAndOut if s >= barrier => return Ok(rebate),
        BarrierType::DownAndIn if s <= barrier => return Ok(bsm::price(p, kind)),
        BarrierType::UpAndIn if s >= barrier => return Ok(bsm::price(p, kind)),
        _ => {}
    }

    let vsqrt = v * t.sqrt();
    let mu = (r - q - 0.5 * v * v) / (v * v);
    let x1 = (s / k).ln() / vsqrt + (1.0 + mu) * vsqrt;
    let x2 = (s / barrier).ln() / vsqrt + (1.0 + mu) * vsqrt;
    let y1 = (barrier * barrier / (s * k)).ln() / vsqrt + (1.0 + mu) * vsqrt;
    let y2 = (barrier / s).ln() / vsqrt + (1.0 + mu) * vsqrt;

    let pow_mu = (barrier / s).powf(2.0 * mu);
    let pow_mu2 = (barrier / s).powf(2.0 * (mu + 1.0));

    let phi = match kind {
        OptionType::Call => 1.0,
        OptionType::Put => -1.0,
    };
    let eta = match barrier_type {
        BarrierType::DownAndIn | BarrierType::DownAndOut => 1.0,
        BarrierType::UpAndIn | BarrierType::UpAndOut => -1.0,
    };

    let term_a =
        phi * s * df_q * norm_cdf(phi * x1) - phi * k * df_r * norm_cdf(phi * (x1 - vsqrt));
    let term_b =
        phi * s * df_q * norm_cdf(phi * x2) - phi * k * df_r * norm_cdf(phi * (x2 - vsqrt));
    let term_c = phi * s * df_q * pow_mu2 * norm_cdf(eta * y1)
        - phi * k * df_r * pow_mu * norm_cdf(eta * (y1 - vsqrt));
    let term_d = phi * s * df_q * pow_mu2 * norm_cdf(eta * y2)
        - phi * k * df_r * pow_mu * norm_cdf(eta * (y2 - vsqrt));
    let term_e = if rebate == 0.0 {
        0.0
    } else {
        rebate * df_r * (norm_cdf(eta * (x2 - vsqrt)) - pow_mu * norm_cdf(eta * (y2 - vsqrt)))
    };
    let term_f = if rebate == 0.0 {
        0.0
    } else {
        let disc = mu * mu + 2.0 * r / (v * v);
        if disc < 0.0 {
            return Err(QuantError::InvalidInput {
                name: "rate",
                reason: "rebate valuation undefined when mu^2 + 2r/vol^2 < 0",
            });
        }
        let lambda = disc.sqrt();
        let z = (barrier / s).ln() / vsqrt + lambda * vsqrt;
        rebate
            * ((barrier / s).powf(mu + lambda) * norm_cdf(eta * z)
                + (barrier / s).powf(mu - lambda) * norm_cdf(eta * (z - 2.0 * lambda * vsqrt)))
    };

    let price = match (kind, barrier_type) {
        (OptionType::Call, BarrierType::DownAndIn) => {
            if k >= barrier {
                term_c + term_e
            } else {
                term_a - term_b + term_d + term_e
            }
        }
        (OptionType::Call, BarrierType::UpAndIn) => {
            if k >= barrier {
                term_a + term_e
            } else {
                term_b - term_c + term_d + term_e
            }
        }
        (OptionType::Put, BarrierType::DownAndIn) => {
            if k >= barrier {
                term_b - term_c + term_d + term_e
            } else {
                term_a + term_e
            }
        }
        (OptionType::Put, BarrierType::UpAndIn) => {
            if k >= barrier {
                term_a - term_b + term_d + term_e
            } else {
                term_c + term_e
            }
        }
        (OptionType::Call, BarrierType::DownAndOut) => {
            if k >= barrier {
                term_a - term_c + term_f
            } else {
                term_b - term_d + term_f
            }
        }
        (OptionType::Call, BarrierType::UpAndOut) => {
            if k >= barrier {
                term_f
            } else {
                term_a - term_b + term_c - term_d + term_f
            }
        }
        (OptionType::Put, BarrierType::DownAndOut) => {
            if k >= barrier {
                term_a - term_b + term_c - term_d + term_f
            } else {
                term_f
            }
        }
        (OptionType::Put, BarrierType::UpAndOut) => {
            if k >= barrier {
                term_b - term_d + term_f
            } else {
                term_a - term_c + term_f
            }
        }
    };

    check_finite("barrier_price", price)?;
    Ok(price.max(0.0))
}

/// Closed-form Kemna-Vorst price for a discrete-fixing geometric average Asian option.
pub fn asian_geometric_price(p: &OptionParams, kind: OptionType, fixings: usize) -> Result<f64> {
    if fixings == 0 {
        return Err(QuantError::InvalidInput {
            name: "fixings",
            reason: "must be at least 1",
        });
    }
    let (s, k, r, q, v, t) = (
        p.spot(),
        p.strike(),
        p.rate(),
        p.dividend_yield(),
        p.volatility(),
        p.expiry(),
    );
    let n = fixings as f64;
    let time_factor = (n + 1.0) / (2.0 * n);
    let var_factor = (n + 1.0) * (2.0 * n + 1.0) / (6.0 * n * n);

    let sigma_g = v * var_factor.sqrt();
    let s_std = sigma_g * t.sqrt();
    let mean_log = s.ln() + (r - q - 0.5 * v * v) * t * time_factor;
    let fwd_g = (mean_log + 0.5 * s_std * s_std).exp();
    let df = libm::exp(-r * t);

    let d1 = (fwd_g / k).ln() / s_std + 0.5 * s_std;
    let d2 = d1 - s_std;
    let price = match kind {
        OptionType::Call => df * (fwd_g * norm_cdf(d1) - k * norm_cdf(d2)),
        OptionType::Put => df * (k * norm_cdf(-d2) - fwd_g * norm_cdf(-d1)),
    };
    check_finite("asian_geometric_price", price)?;
    Ok(price.max(0.0))
}

/// Monte Carlo price for a discrete-fixing arithmetic average Asian option using
/// the closed-form geometric Asian option as a control variate.
pub fn asian_arithmetic_mc(
    p: &OptionParams,
    kind: OptionType,
    fixings: usize,
    cfg: McConfig,
) -> Result<McResult> {
    if fixings == 0 {
        return Err(QuantError::InvalidInput {
            name: "fixings",
            reason: "must be at least 1",
        });
    }
    if cfg.paths == 0 {
        return Err(QuantError::InvalidInput {
            name: "paths",
            reason: "must be at least 1",
        });
    }
    let (s, k, r, q, v, t) = (
        p.spot(),
        p.strike(),
        p.rate(),
        p.dividend_yield(),
        p.volatility(),
        p.expiry(),
    );
    let dt = t / fixings as f64;
    let drift = (r - q - 0.5 * v * v) * dt;
    let vol_dt = v * dt.sqrt();
    let df = libm::exp(-r * t);
    let geom_exact = asian_geometric_price(p, kind, fixings)?;

    let samples = if cfg.antithetic {
        cfg.paths.div_ceil(2)
    } else {
        cfg.paths
    };

    let payoff = |avg: f64| -> f64 {
        match kind {
            OptionType::Call => (avg - k).max(0.0),
            OptionType::Put => (k - avg).max(0.0),
        }
    };

    let indices: Vec<usize> = (0..samples).collect();
    let sample_vals = crate::batch::map(&indices, |&i| {
        let mut rng = Rng::new(derive_seed(cfg.seed, i as u64));
        let mut s_pos = s;
        let mut s_neg = s;
        let mut sum_pos = 0.0;
        let mut log_pos = 0.0;
        let mut sum_neg = 0.0;
        let mut log_neg = 0.0;
        for _ in 0..fixings {
            let z = rng.next_normal();
            s_pos *= (drift + vol_dt * z).exp();
            sum_pos += s_pos;
            log_pos += s_pos.ln();
            if cfg.antithetic {
                s_neg *= (drift - vol_dt * z).exp();
                sum_neg += s_neg;
                log_neg += s_neg.ln();
            }
        }
        let inv_n = 1.0 / fixings as f64;
        let arith_pos = df * payoff(sum_pos * inv_n);
        let geom_pos = df * payoff((log_pos * inv_n).exp());
        let cv_pos = arith_pos - (geom_pos - geom_exact);

        if cfg.antithetic {
            let arith_neg = df * payoff(sum_neg * inv_n);
            let geom_neg = df * payoff((log_neg * inv_n).exp());
            let cv_neg = arith_neg - (geom_neg - geom_exact);
            0.5 * (cv_pos + cv_neg)
        } else {
            cv_pos
        }
    });

    let mut mean = 0.0;
    let mut m2 = 0.0;
    for (idx, sample_val) in sample_vals.into_iter().enumerate() {
        let count = (idx + 1) as f64;
        let delta = sample_val - mean;
        mean += delta / count;
        m2 += delta * (sample_val - mean);
    }

    let variance = if samples > 1 {
        m2 / (samples - 1) as f64
    } else {
        0.0
    };
    let std_error = (variance / samples as f64).sqrt();
    check_finite("asian_arithmetic_mc.price", mean)?;
    check_finite("asian_arithmetic_mc.std_error", std_error)?;
    Ok(McResult {
        price: mean.max(0.0),
        std_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barrier_in_out_parity_holds() {
        let p = OptionParams::builder()
            .spot(100.0)
            .strike(105.0)
            .rate(0.04)
            .dividend_yield(0.01)
            .volatility(0.25)
            .expiry(1.0)
            .build()
            .unwrap();
        let van_c = bsm::price(&p, OptionType::Call);
        let van_p = bsm::price(&p, OptionType::Put);

        let c_di = barrier_price(&p, OptionType::Call, 85.0, 0.0, BarrierType::DownAndIn).unwrap();
        let c_do = barrier_price(&p, OptionType::Call, 85.0, 0.0, BarrierType::DownAndOut).unwrap();
        assert!((c_di + c_do - van_c).abs() < 1e-12);

        let p_ui = barrier_price(&p, OptionType::Put, 120.0, 0.0, BarrierType::UpAndIn).unwrap();
        let p_uo = barrier_price(&p, OptionType::Put, 120.0, 0.0, BarrierType::UpAndOut).unwrap();
        assert!((p_ui + p_uo - van_p).abs() < 1e-12);

        // Negative rate with zero rebate must not produce NaN from mu^2 + 2r/v^2 < 0.
        let p_neg = p.with_rate(-0.05).unwrap();
        let c_neg =
            barrier_price(&p_neg, OptionType::Call, 85.0, 0.0, BarrierType::DownAndOut).unwrap();
        assert!(c_neg.is_finite() && c_neg >= 0.0);
    }

    #[test]
    fn asian_arithmetic_is_bounded_above_by_geometric_plus_spread_and_below_european() {
        let p = OptionParams::builder()
            .spot(100.0)
            .strike(100.0)
            .rate(0.05)
            .volatility(0.25)
            .expiry(1.0)
            .build()
            .unwrap();
        let geom = asian_geometric_price(&p, OptionType::Call, 12).unwrap();
        let euro = bsm::price(&p, OptionType::Call);
        let arith = asian_arithmetic_mc(
            &p,
            OptionType::Call,
            12,
            McConfig {
                paths: 20_000,
                seed: 42,
                antithetic: true,
            },
        )
        .unwrap();
        assert!(arith.price >= geom - 3.0 * arith.std_error);
        assert!(arith.price <= euro + 3.0 * arith.std_error);
        assert!(
            arith.std_error < 0.02,
            "control variate se = {}",
            arith.std_error
        );
    }
}
