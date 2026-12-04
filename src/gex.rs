//! Chain-level Dealer Gamma Exposure (GEX), Vanna Exposure, Charm Exposure,
//! call/put walls, and gamma-flip estimation.

use crate::error::{check_finite, check_positive, QuantError, Result};
use crate::greeks::{analytic, analytic_second_order};
use crate::option::{OptionParams, OptionType};

/// Summary of dealer positioning across an option chain.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GexSummary {
    /// Total net dollar gamma exposure across all valid contracts (per 1% spot move).
    pub net_gex: f64,
    /// Total net vanna exposure across all valid contracts.
    pub net_vanna_exposure: f64,
    /// Total net charm exposure across all valid contracts.
    pub net_charm_exposure: f64,
    /// Strike with the largest positive net GEX (call wall), if any positive GEX strike exists.
    pub call_wall: Option<f64>,
    /// Strike with the most negative net GEX (put wall), if any negative GEX strike exists.
    pub put_wall: Option<f64>,
    /// Linearly interpolated strike where net strike-level GEX crosses zero.
    pub gamma_flip: Option<f64>,
    /// Number of rows that failed parameter validation (isolated, not fatal).
    pub invalid_rows: usize,
}

/// Computes chain-level dealer GEX, Vanna/Charm exposures, call/put walls, and
/// gamma-flip strike.
///
/// Standard dealer positioning convention: dealers are net long calls (`+1`)
/// and net short puts (`-1`), with dollar gamma per 1% spot move equal to:
/// `sign * gamma * open_interest * contract_multiplier * spot^2 * 0.01`.
///
/// Invalid individual contracts (e.g. non-positive vol or expiry) are skipped
/// and counted in `invalid_rows` rather than failing the entire chain.
#[allow(clippy::too_many_arguments)]
pub fn dealer_gex(
    spot: f64,
    rate: f64,
    dividend_yield: f64,
    strikes: &[f64],
    vols: &[f64],
    expiries: &[f64],
    open_interest: &[f64],
    is_call: &[bool],
    contract_multiplier: f64,
) -> Result<GexSummary> {
    check_positive("spot", spot)?;
    check_finite("rate", rate)?;
    check_finite("dividend_yield", dividend_yield)?;
    check_positive("contract_multiplier", contract_multiplier)?;
    let n = strikes.len();
    if vols.len() != n || expiries.len() != n || open_interest.len() != n || is_call.len() != n {
        return Err(QuantError::InvalidInput {
            name: "chain_columns",
            reason: "all chain slices must have the same length",
        });
    }

    let mut per_strike: Vec<(f64, f64)> = Vec::with_capacity(n);
    let mut net_gex = 0.0;
    let mut net_vanna_exposure = 0.0;
    let mut net_charm_exposure = 0.0;
    let mut invalid_rows = 0usize;
    let gex_scale = contract_multiplier * spot * spot * 0.01;

    for i in 0..n {
        let oi = open_interest[i];
        if !(oi.is_finite() && oi >= 0.0) {
            invalid_rows += 1;
            continue;
        }
        let params = match OptionParams::builder()
            .spot(spot)
            .strike(strikes[i])
            .rate(rate)
            .dividend_yield(dividend_yield)
            .volatility(vols[i])
            .expiry(expiries[i])
            .build()
        {
            Ok(p) => p,
            Err(_) => {
                invalid_rows += 1;
                continue;
            }
        };
        let kind = if is_call[i] {
            OptionType::Call
        } else {
            OptionType::Put
        };
        let sign = if is_call[i] { 1.0 } else { -1.0 };
        let g1 = analytic(&params, kind);
        let g2 = analytic_second_order(&params, kind);

        let row_gex = sign * g1.gamma * oi * gex_scale;
        let row_vanna = sign * g2.vanna * oi * contract_multiplier * spot;
        let row_charm = sign * g2.charm * oi * contract_multiplier * spot;

        net_gex += row_gex;
        net_vanna_exposure += row_vanna;
        net_charm_exposure += row_charm;
        per_strike.push((strikes[i], row_gex));
    }

    per_strike.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut agg: Vec<(f64, f64)> = Vec::new();
    for (k, g) in per_strike {
        if let Some(last) = agg.last_mut() {
            if (last.0 - k).abs() <= 1e-12 {
                last.1 += g;
                continue;
            }
        }
        agg.push((k, g));
    }

    let call_wall = agg
        .iter()
        .filter(|(_, g)| *g > 0.0)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(k, _)| *k);
    let put_wall = agg
        .iter()
        .filter(|(_, g)| *g < 0.0)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(k, _)| *k);

    let mut gamma_flip = None;
    for pair in agg.windows(2) {
        let (k0, g0) = pair[0];
        let (k1, g1) = pair[1];
        if (g0 < 0.0 && g1 > 0.0) || (g0 > 0.0 && g1 < 0.0) {
            let t = -g0 / (g1 - g0);
            gamma_flip = Some(k0 + t * (k1 - k0));
            break;
        } else if g0 == 0.0 {
            gamma_flip = Some(k0);
            break;
        }
    }

    Ok(GexSummary {
        net_gex,
        net_vanna_exposure,
        net_charm_exposure,
        call_wall,
        put_wall,
        gamma_flip,
        invalid_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dealer_gex_finds_walls_and_flip() {
        let strikes = [90.0, 100.0, 110.0, 110.0];
        let vols = [0.25, 0.20, 0.22, 0.22];
        let expiries = [0.25; 4];
        let oi = [1000.0, 500.0, 1200.0, 200.0];
        let is_call = [false, true, true, false];
        let summary = dealer_gex(
            100.0, 0.02, 0.0, &strikes, &vols, &expiries, &oi, &is_call, 100.0,
        )
        .unwrap();
        assert_eq!(summary.invalid_rows, 0);
        assert_eq!(summary.put_wall, Some(90.0));
        assert_eq!(summary.call_wall, Some(110.0));
        let flip = summary.gamma_flip.unwrap();
        assert!(flip > 90.0 && flip < 100.0, "flip = {flip}");
    }
}
