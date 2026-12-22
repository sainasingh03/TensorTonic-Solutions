# Implement the AlphaGo Policy-Value Loss

Self-play supplies two training signals for a position. Search estimates how much attention each action deserves, while the finished game gives an outcome. The policy and value losses teach these different predictions using the same batch of boards.

## Search gives a distribution

A search target $\pi$ can favour more than one move. For a predicted distribution $p$, a position's cross-entropy is

$$
-\sum_a \pi_a \log p_a.
$$

With a target $(0.75,0.25)$, both moves contribute. Predicting $(0.5,0.5)$ gives a loss of $\log 2$ because the weights sum to one. Discarding the less popular move would remove the penalty for assigning it almost no probability.

## Very unlikely actions still have finite log scores

For logits of $0$ and $-1000$, the second probability can round to zero even though its log probability is close to $-1000$. In log space, subtracting a shared log normalization from each score preserves this information. Measuring the logits relative to the largest in each board also keeps the exponential sum bounded.

## The outcome and parameter penalties

The value loss averages the squared difference between prediction and outcome across boards. A prediction of $0.4$ against an outcome of $1$ contributes $0.36$ before averaging.

Regularization penalizes the squared size of every supplied parameter, scaled by a coefficient. Duplicating a batch should leave both data averages unchanged and should have no effect on this parameter penalty. Training requires a differentiable connection from the combined loss back to the predictions and parameters.

## Common mistakes to avoid

- **Reducing targets to winners.** Search uncertainty disappears from the training signal.
- **Averaging over actions.** The policy term shrinks as the board grows.
- **Dividing the penalty by batch size.** The same parameters would receive different penalties across batches.
- **Breaking the gradient path.** A correct scalar value alone cannot train a model.