//! Multi-asset basket option pricing: Levy-style lognormal moment matching
//! and correlated Cholesky Monte Carlo.

use crate::black76;
use crate::error::{check_finite, check_positive, QuantError, Result};
use crate::limits::{MAX_ABS_RATE, MAX_EXPIRY, MAX_RATE_TIME, MIN_EXPIRY, MIN_VOL};
use crate::mc::{derive_seed, McConfig, McResult, Rng};
use crate::option::OptionType;

fn cholesky_psd(corr: &[f64], n: usize) -> Result<Vec<f64>> {
    if corr.len() != n * n {
        return Err(QuantError::InvalidInput {
            name: "corr",
            reason: "correlation matrix must have length n * n",
        });
    }
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        if (corr[i * n + i] - 1.0).abs() > 1e-10 {
            return Err(QuantError::InvalidInput {
                name: "corr",
                reason: "diagonal entries must be 1.0",
            });
        }
        for j in 0..=i {
            let cij = corr[i * n + j];
            let cji = corr[j * n + i];
            check_finite("corr", cij)?;
            if !(-1.0 - 1e-12..=1.0 + 1e-12).contains(&cij) {
                return Err(QuantError::InvalidInput {
                    name: "corr",
                    reason: "correlation entries must lie in [-1, 1]",
                });
            }
            if (cij - cji).abs() > 1e-10 {
                return Err(QuantError::InvalidInput {
                    name: "corr",
                    reason: "correlation matrix must be symmetric",
                });
            }
            let mut sum = cij;
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum < -1e-12 {
                    return Err(QuantError::InvalidInput {
                        name: "corr",
                        reason: "correlation matrix is not positive semi-definite",
                    });
                }
                l[i * n + j] = sum.max(0.0).sqrt();
            } else {
                let diag = l[j * n + j];
                if diag > 1e-15 {
                    l[i * n + j] = sum / diag;
                } else if sum.abs() > 1e-10 {
                    return Err(QuantError::InvalidInput {
                        name: "corr",
                        reason: "correlation matrix is not positive semi-definite",
                    });
                }
            }
        }
    }
    Ok(l)
}

#[allow(clippy::too_many_arguments)]
fn validate_basket(
    spots: &[f64],
    weights: &[f64],
    vols: &[f64],
    div_yields: &[f64],
    strike: f64,
    rate: f64,
    expiry: f64,
) -> Result<()> {
    let n = spots.len();
    if n == 0 {
        return Err(QuantError::InvalidInput {
            name: "spots",
            reason: "basket must contain at least one asset",
        });
    }
    if weights.len() != n || vols.len() != n || div_yields.len() != n {
        return Err(QuantError::InvalidInput {
            name: "basket",
            reason: "spots, weights, vols, and div_yields must have the same length",
        });
    }
    check_positive("strike", strike)?;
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
    let mut weight_sum = 0.0;
    for i in 0..n {
        check_positive("spot", spots[i])?;
        check_positive("vol", vols[i])?;
        check_finite("weight", weights[i])?;
        check_finite("div_yield", div_yields[i])?;
        if weights[i] < 0.0 {
            return Err(QuantError::InvalidInput {
                name: "weights",
                reason: "basket weights must be non-negative",
            });
        }
        if div_yields[i].abs() > MAX_ABS_RATE || (div_yields[i] * expiry).abs() > MAX_RATE_TIME {
            return Err(QuantError::InvalidInput {
                name: "div_yield",
                reason: "dividend yield outside supported range",
            });
        }
        weight_sum += weights[i];
    }
    if weight_sum <= 0.0 {
        return Err(QuantError::InvalidInput {
            name: "weights",
            reason: "at least one weight must be strictly positive",
        });
    }
    Ok(())
}

/// Analytical Levy-style lognormal moment-matching price for a European basket option.
///
/// Matches the exact first and second moments `M1` and `M2` of the weighted
/// basket `sum_i w_i S_i(T)` and prices via Black-76 with effective volatility
/// `sqrt(ln(M2 / M1^2) / T)`.
#[allow(clippy::too_many_arguments)]
pub fn moment_matched_price(
    spots: &[f64],
    weights: &[f64],
    vols: &[f64],
    corr: &[f64],
    strike: f64,
    rate: f64,
    div_yields: &[f64],
    expiry: f64,
    kind: OptionType,
) -> Result<f64> {
    validate_basket(spots, weights, vols, div_yields, strike, rate, expiry)?;
    let n = spots.len();
    let _ = cholesky_psd(corr, n)?;

    let mut fwds = Vec::with_capacity(n);
    let mut m1 = 0.0;
    for i in 0..n {
        let wf = weights[i] * spots[i] * libm::exp((rate - div_yields[i]) * expiry);
        fwds.push(wf);
        m1 += wf;
    }
    let mut m2 = 0.0;
    for i in 0..n {
        for j in 0..n {
            let expo = corr[i * n + j] * vols[i] * vols[j] * expiry;
            m2 += fwds[i] * fwds[j] * libm::exp(expo);
        }
    }
    let var_t = (m2 / (m1 * m1)).ln().max(MIN_VOL * MIN_VOL * expiry);
    let vol_eff = (var_t / expiry).sqrt().max(MIN_VOL);
    black76::price(m1, strike, rate, vol_eff, expiry, kind)
}

/// Correlated multi-asset Monte Carlo price for a European basket option.
#[allow(clippy::too_many_arguments)]
pub fn mc(
    spots: &[f64],
    weights: &[f64],
    vols: &[f64],
    corr: &[f64],
    strike: f64,
    rate: f64,
    div_yields: &[f64],
    expiry: f64,
    kind: OptionType,
    cfg: McConfig,
) -> Result<McResult> {
    validate_basket(spots, weights, vols, div_yields, strike, rate, expiry)?;
    if cfg.paths == 0 {
        return Err(QuantError::InvalidInput {
            name: "paths",
            reason: "must be at least 1",
        });
    }
    let n = spots.len();
    let chol = cholesky_psd(corr, n)?;
    let sqrt_t = expiry.sqrt();
    let df = libm::exp(-rate * expiry);
    let drifts: Vec<f64> = (0..n)
        .map(|i| (rate - div_yields[i] - 0.5 * vols[i] * vols[i]) * expiry)
        .collect();
    let vol_sqrts: Vec<f64> = vols.iter().map(|&v| v * sqrt_t).collect();

    let samples = if cfg.antithetic {
        cfg.paths.div_ceil(2)
    } else {
        cfg.paths
    };

    let payoff = |basket_val: f64| -> f64 {
        match kind {
            OptionType::Call => (basket_val - strike).max(0.0),
            OptionType::Put => (strike - basket_val).max(0.0),
        }
    };

    let indices: Vec<usize> = (0..samples).collect();
    let vals = crate::batch::map(&indices, |&idx| {
        let mut rng = Rng::new(derive_seed(cfg.seed, idx as u64));
        let mut z = vec![0.0_f64; n];
        for zi in &mut z {
            *zi = rng.next_normal();
        }
        let mut b_pos = 0.0;
        let mut b_neg = 0.0;
        for i in 0..n {
            let mut cz = 0.0;
            for k in 0..=i {
                cz += chol[i * n + k] * z[k];
            }
            b_pos += weights[i] * spots[i] * libm::exp(drifts[i] + vol_sqrts[i] * cz);
            if cfg.antithetic {
                b_neg += weights[i] * spots[i] * libm::exp(drifts[i] - vol_sqrts[i] * cz);
            }
        }
        if cfg.antithetic {
            0.5 * df * (payoff(b_pos) + payoff(b_neg))
        } else {
            df * payoff(b_pos)
        }
    });

    let mut mean = 0.0;
    let mut m2 = 0.0;
    for (idx, val) in vals.into_iter().enumerate() {
        let count = (idx + 1) as f64;
        let delta = val - mean;
        mean += delta / count;
        m2 += delta * (val - mean);
    }
    let variance = if samples > 1 {
        m2 / (samples - 1) as f64
    } else {
        0.0
    };
    let std_error = (variance / samples as f64).sqrt();
    check_finite("basket::mc.price", mean)?;
    check_finite("basket::mc.std_error", std_error)?;
    Ok(McResult {
        price: mean.max(0.0),
        std_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsm;
    use crate::option::OptionParams;

    #[test]
    fn single_asset_basket_matches_bsm() {
        let p = OptionParams::builder()
            .spot(100.0)
            .strike(105.0)
            .rate(0.04)
            .dividend_yield(0.01)
            .volatility(0.25)
            .expiry(1.0)
            .build()
            .unwrap();
        let bsm_p = bsm::price(&p, OptionType::Call);
        let mm = moment_matched_price(
            &[100.0],
            &[1.0],
            &[0.25],
            &[1.0],
            105.0,
            0.04,
            &[0.01],
            1.0,
            OptionType::Call,
        )
        .unwrap();
        assert!((mm - bsm_p).abs() < 1e-12);
    }

    #[test]
    fn two_asset_basket_mc_agrees_with_moment_matching() {
        let spots = [100.0, 100.0];
        let weights = [0.5, 0.5];
        let vols = [0.20, 0.30];
        let corr = [1.0, 0.4, 0.4, 1.0];
        let divs = [0.01, 0.02];
        let mm = moment_matched_price(
            &spots,
            &weights,
            &vols,
            &corr,
            100.0,
            0.05,
            &divs,
            1.0,
            OptionType::Call,
        )
        .unwrap();
        let mc_res = mc(
            &spots,
            &weights,
            &vols,
            &corr,
            100.0,
            0.05,
            &divs,
            1.0,
            OptionType::Call,
            McConfig {
                paths: 50_000,
                seed: 7,
                antithetic: true,
            },
        )
        .unwrap();
        assert!(
            (mc_res.price - mm).abs() < 0.25,
            "mc={}, mm={}",
            mc_res.price,
            mm
        );
    }
}
