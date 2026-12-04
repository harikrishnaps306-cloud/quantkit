# quantkit 0.2.1 (experimental)

Published to PyPI as `quantkit-rs` 0.2.1 on 2026-12-04; not published to
crates.io. Tag `v0.2.1` is commit `7e6d724`. Per `docs/VERSIONING.md`, this is
a **patch** release: every change below is additive or non-breaking.

Install: `pip install quantkit-rs` (then `import quantkit`). Wheels for Linux
x86-64, macOS arm64 and Windows x86-64; other platforms build the sdist and
are unsupported.

## Please read before using

Still experimental, `0.x`, never used outside its own tests. Do not rely on
it for trading, risk limits, or any decision with financial consequences.

## What's new since 0.2.0

* `bachelier`: normal-model pricing, Greeks and implied volatility, including
  negative strikes and forwards.
* `basket`: multi-asset basket pricing via Levy moment matching and Cholesky
  Monte Carlo.
* `black76`: Black-76 pricing, Greeks and implied volatility for forwards and
  futures.
* `exotics`: analytical Reiner-Rubinstein barrier options and
  geometric/arithmetic Asian options.
* `gex`: chain-level dealer gamma/vanna/charm exposure, walls and gamma flip.
* `greeks::analytic_second_order` / `SecondOrderGreeks`: closed-form vanna,
  volga, charm, speed, color.
* `risk::backtest_var` / `VarBacktestReport`: out-of-sample VaR/ES
  backtesting with Kupiec POF and Christoffersen independence / conditional
  coverage tests.
* `mc::Rng::jump` / `long_jump` / `jumped`: independent RNG sub-streams.
* `dataset::generate_with_svi`: SVI-smile-consistent synthetic dataset
  generation.
* `implied_vol`: the log-domain solver now takes Halley's-method steps
  (falling back to Newton, then bisection); public signatures are unchanged.
* Python bindings and a `.pyi` stub for all of the above, plus
  `quantkit.export` / `quantkit.polars_ext` helpers.

None of this changes any publicly documented accuracy or complexity
guarantee from 0.2.0; see `CHANGELOG.md` for the full list, including the
0.2.0-era fixes also carried in this release.

## Verification

Full `cargo build` / `cargo clippy --all-targets -- -D warnings` / `cargo
test --all-targets` (186 Rust tests) and the Python test suite (28 tests,
built with `maturin build --release` against a clean virtualenv) all pass.
A line-by-line audit of every module (including the new ones) and the PyO3
binding layer found no `unsafe` code, no reachable panics outside test code,
no integer overflow, and no numerical defects.
