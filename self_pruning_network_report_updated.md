

## Self-Pruning Network Report
Why an L1 Penalty on Sigmoid Gates Encourages Sparsity
In this self-pruning architecture, learnable gate_scores are passed through a sigmoid function,
constraining their values to the (0, 1) range. The effective weight used in the forward pass is the
product of the base weight and this sigmoid gate.
Applying an L1 penalty to these gates corresponds to minimizing the sum of their strictly positive
values. Unlike an L2 penalty, which produces a diminishing gradient as values approach zero, the L1
norm provides a constant, unyielding gradient that pushes all gates toward exactly 0. The optimizer is
forced to balance this sparsity penalty against the cross-entropy loss. Only connections that
significantly improve the network's predictive accuracy receive a strong enough positive gradient to
overcome the constant L1 penalty. As a result, redundant or unimportant weights have their gates
driven to 0, effectively pruning them from the network.
## 2. Final Results Summary
Lambda 0.00010 — Test Accuracy: 57.70%, Sparsity: 97.88%  
Lambda 0.00050 — Test Accuracy: 57.71%, Sparsity: 99.69%  
Lambda 0.00100 — Test Accuracy: 57.42%, Sparsity: 99.85%  
Detailed Run Statistics-----------------------------------------  
λ = 0.00010  
Test Accuracy: 57.70%  
Sparsity: 97.88%  
Total Params: 1,657,418  
Training Time: 7.7 min  

λ = 0.00050  
Test Accuracy: 57.71%  
Sparsity: 99.69%  
Total Params: 1,657,418  
Training Time: 7.7 min  

λ = 0.00100  
Test Accuracy: 57.42%  
Sparsity: 99.85%  
Total Params: 1,657,418  
Training Time: 3.5 min  
## 3. Best Model Gate Distribution
The following plots illustrate the distribution of final gate values for our trained models. A successful
self-pruning training run naturally results in a bimodal distribution. There is a massive spike at 0 (pruned
weights) and a secondary cluster near 1 (important weights).

Gate Distribution (λ = 0.00010)  
Gate Distribution (λ = 0.00050)  
Gate Distribution (λ = 0.00100)
## Debugging Timeline and Key Fixes
- Issue 1: Symmetry Collapse
Initializing all gate_scores to a constant value caused symmetry collapse — all gates received identical
gradients. This prevented meaningful differentiation between connections.
Resolution: Introduced small Gaussian noise around a positive mean during initialization, which
successfully broke symmetry and enabled the emergence of a bimodal distribution.
- Issue 2: Degenerate Zero-Gate Solution
During training, all gates collapsed to zero while weights scaled toward infinity. This preserved
effective_weight = weight × gate while minimizing the sparsity penalty — a clear case of loss function
exploitation.
Resolution: Applied weight decay exclusively to weight parameters (not gate_scores) using separate
optimizer parameter groups. This removed the incentive for unbounded weight growth and stabilized
training.
## 5. Conclusion
This case study demonstrates a robust and authentic approach to structured sparsity through
self-pruning neural networks. The observed behavior  extremely high sparsity with minimal accuracy
degradation  validates the effectiveness of L1-regularized sigmoid gating as a principled mechanism
for adaptive model compression. The debugging process further highlights non-trivial implementation
challenges and the necessity of careful optimization design, particularly in preventing degenerate
solutions and symmetry issues. These insights reinforce that the method is not only theoretically sound
but also practically viable when implemented correctly.

Unlike post-training pruning, this approach learns which connections matter during training itself making the sparsity pattern task-aware, not magnitude-aware.