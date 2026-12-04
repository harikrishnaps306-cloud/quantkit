//! # quantkit
//!
//! Options pricing, Greeks, implied volatility and portfolio risk metrics.
//!
//! * [`bsm`]: Black-Scholes-Merton European prices with a continuous dividend yield
//! * [`black`]: numerically stable normalised Black function in the log-domain
//! * [`black76`]: Black-76 pricing, Greeks, and implied volatility for forwards/futures
//! * [`bachelier`]: normal-model pricing, Greeks, and implied volatility (including negative strikes/forwards)
//! * [`binomial`]: Cox-Ross-Rubinstein tree for American (and European) options
//! * [`exotics`]: analytical Reiner-Rubinstein barriers and geometric/arithmetic Asian options
//! * [`basket`]: multi-asset basket pricing (Levy moment matching and Cholesky Monte Carlo)
//! * [`mc`]: seeded European and Longstaff-Schwartz American Monte Carlo
//! * [`greeks`]: analytic BSM first/second-order Greeks and bump-and-reprice numerical Greeks
//! * [`gex`]: chain-level dealer gamma/vanna/charm exposure, walls, and gamma flip
//! * [`implied_vol`]: log-domain Halley/Newton solver with bisection fallback
//! * [`surface`]: volatility surfaces, arbitrage checks, Dupire local vol, surface Greeks, SABR, SVI, and SSVI
//! * [`batch`]: vectorised batch pricing, Greeks, and implied volatility
//! * [`detailed`]: per-row batch diagnostics with status codes
//! * [`dataset`]: reproducible, self-auditing synthetic option-pricing datasets
//! * [`risk`]: VaR, CVaR, VaR/ES backtesting (Kupiec/Christoffersen), Sharpe, Sortino, max drawdown, volatility
//! * [`dist`]: standard normal pdf, cdf and inverse cdf
//! * [`limits`]: documented supported input domain bounds
//!
//! Inputs are validated once, when an [`OptionParams`] is built. Fallible
//! functions return [`Result`] with a [`QuantError`]; nothing panics on bad
//! input (negative volatility, zero expiry, NaN, empty return series).
//!
//! # Example
//!
//! ```
//! use quantkit::{bsm, greeks, OptionParams, OptionType};
//!
//! // Hull's textbook example.
//! let p = OptionParams::builder()
//!     .spot(42.0).strike(40.0).rate(0.10).volatility(0.20).expiry(0.5)
//!     .build()?;
//! let call = bsm::price(&p, OptionType::Call);
//! assert!((call - 4.76).abs() < 0.005);
//!
//! let g = greeks::analytic(&p, OptionType::Call);
//! assert!(g.delta > 0.0 && g.delta < 1.0);
//! # Ok::<(), quantkit::QuantError>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod bachelier;
pub mod basket;
pub mod batch;
pub mod binomial;
pub mod black;
pub mod black76;
pub mod bsm;
pub mod dataset;
pub mod detailed;
pub mod dist;
mod error;
pub mod exotics;
pub mod gex;
pub mod greeks;
pub mod implied_vol;
pub mod limits;
mod linalg;
pub mod mc;
mod option;
pub mod risk;
pub mod surface;

pub use error::{QuantError, Result, StatusCode};
pub use option::{Contract, ExerciseStyle, OptionBuilder, OptionParams, OptionType};
