# Self-Pruning Network Report

## Why an L1 Penalty on Sigmoid Gates Encourages Sparsity

In this architecture, learnable `gate_scores` are passed through a `sigmoid` function, constraining their values to the $(0, 1)$ range. The effective weight used in the forward pass is the product of the base weight and this sigmoid gate.

Applying an L1 penalty to these gates corresponds to minimizing the sum of their values. Unlike an L2 penalty, which produces a diminishing gradient as values approach zero, the L1 norm provides a constant, unyielding gradient that pushes all gates toward exactly $0$. The optimizer is forced to balance this sparsity penalty against the cross-entropy loss. Only connections that significantly improve the network's predictive accuracy receive a strong enough positive gradient to overcome the L1 penalty. As a result, redundant or unimportant weights have their gates driven to $0$, effectively pruning them from the network.

## Results Summary

The models were trained with varying sparsity regularization strengths ($\lambda$). As expected, increasing the penalty ($\lambda$) increases the sparsity of the network at the cost of some test accuracy.

| Lambda ($\lambda$) | Test Accuracy (%) | Sparsity Level (%) |
|--------------------|-------------------|--------------------|
| 1e-04              | 57.96             | 98.23              |
| 5e-04              | 55.50             | 99.10              |
| 1e-03              | 53.57             | 99.97              |

## Gate Distribution for Best Model

The following plot illustrates the distribution of final gate values for the best performing model ($\lambda = 10^{-4}$).

![Best Model Gate Distribution](gate_distribution_0.0001.png)

A successful self-pruning training run should naturally result in a bimodal distribution. As the plot demonstrates, there is a massive spike exactly at $0$ representing the majority of the weights that were successfully pruned by the L1 penalty. Conversely, there is a distinct secondary cluster spread away from $0$ (closer to $1.0$), representing the critical subset of weights the network learned to keep open to maintain its classification accuracy.
