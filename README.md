# AutoBNN Barrier

This repository is a source snapshot of the AutoBNN spinoff from TensorFlow
Probability, with small modifications for the `barrier-extraction` paper
workflow.

Upstream source:

```text
https://github.com/tensorflow/probability.git
```

Upstream TensorFlow Probability commit:

```text
3ea485c26cca15eaf0f13507f10f33785cae52b3
```

The copied upstream subdirectory is:

```text
spinoffs/autobnn
```

See `MODIFICATIONS.md` for the full list of changes from upstream.

The upstream AutoBNN library contains code to specify BNNs that correspond to
various useful GP kernels and assemble them into models using operators such as
Addition, Multiplication and Changepoint.

It is based on the ideas in the following papers:

* Lassi Meronen, Martin Trapp, Arno Solin. _Periodic Activation Functions
Induce Stationarity_. NeurIPS 2021.

* Tim Pearce, Russell Tsuchida, Mohamed Zaki, Alexandra Brintrup, Andy Neely.
_Expressive Priors in Bayesian Neural Networks: Kernel Combinations and
Periodic Functions_. UAI 2019.

* Feras A. Saad, Brian J. Patton, Matthew D. Hoffman, Rif A. Saurous,
Vikash K. Mansinghka.  _Sequential Monte Carlo Learning for Time Series
Structure Discovery_. ICML 2023.


## Installation

For the barrier-extraction paper workflow, install this fork from its pinned git
tag or commit:

```bash
pip install "autobnn @ git+https://github.com/aaron-philip/autobnn-barrier.git@barrier-paper-v0.1"
```

During private testing, SSH may be preferable:

```bash
pip install "autobnn @ git+ssh://git@github.com/aaron-philip/autobnn-barrier.git@barrier-paper-v0.1"
```

The upstream AutoBNN package can be installed with pip:

```
pip install autobnn
```

or it can be installed by source by following [these instructions]
(https://github.com/tensorflow/probability?tab=readme-ov-file#installing-from-source).
