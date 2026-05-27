# Modifications

This repository is a source snapshot of the AutoBNN spinoff from TensorFlow
Probability, modified for the `barrier-extraction` paper workflow.

## Upstream Source

Upstream repository:

```text
https://github.com/tensorflow/probability.git
```

This snapshot is based on upstream TensorFlow Probability commit:

```text
3ea485c26cca15eaf0f13507f10f33785cae52b3
```

Upstream commit description:

```text
Export default tracing functions in `mcmc` module
```

The copied upstream subdirectory is:

```text
spinoffs/autobnn
```

## Modified Files

The barrier-extraction modifications are limited to:

```text
autobnn/estimators.py
autobnn/likelihoods.py
autobnn/training_util.py
```

## Summary Of Changes

1. Extended `AutoBnnMCMCEstimator` with MCMC sampler controls:
   - `num_warmup`
   - `distributed`

2. Added optional third-derivative penalty controls:
   - `penalty_x_grid`
   - `penalty_lambda`
   - `penalty_use_sigma_space`
   - `penalty_y_scale`
   - `penalty_y_shift`

3. Added `training_util.third_derivative_penalty_on_grid`, which evaluates a
   finite-difference third-derivative penalty on a fixed one-dimensional grid.

4. Modified MCMC log-density construction so the optional third-derivative
   penalty is subtracted from the model log density when `penalty_lambda > 0`.

5. Added `normal_likelihood_known_noise`, a Gaussian likelihood for data with
   known heteroscedastic per-point noise.

6. Exposed a simple `distributed` compatibility argument mapping to Bayeux /
   NumPyro chain methods:
   - `0`: `sequential`
   - `1`: `vectorized`
   - `2`: `parallel`

## License

The upstream AutoBNN code is licensed under Apache License 2.0 by the
TensorFlow Probability Authors. This modified snapshot preserves the upstream
license and copyright notices.

