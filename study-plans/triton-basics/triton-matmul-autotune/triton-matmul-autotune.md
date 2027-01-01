# Autotuned Matrix Multiplication

The same matrix multiplication can run at different speeds depending on how a GPU divides it into tiles. A large tile may reuse inputs efficiently, while a smaller tile may fit an irregular shape better. Autotuning compares a small set of configurations so that the choice can depend on the workload.

## What stays the same

For $A$ of shape $(M,K)$ and $B$ of shape $(K,N)$, the output $C$ has $M$ rows and $N$ columns. Its entry at row $i$ and column $j$ is

$$
C[i, j] = \sum_{k=0}^{K-1} A[i, k] \cdot B[k, j]
$$

The reduction always includes all $K$ terms. A configuration changes how much of the output each program owns and how many terms it processes per step. It cannot change which pairs of values contribute to an entry.

The starter separates these decisions. The launcher describes the output grid for a candidate, and the kernel body computes one tile. During tuning, the same body must produce the right product for every candidate.

## Reading the three supplied configurations

The tile height is the number of rows a program covers. Its width is the number of output columns. Its reduction depth is the number of terms processed together along $K$.

| Candidate | Output tile | Reduction depth | Warps | Stages |
|---|---|---|---|---|
| 1 | $64\times64$ | 32 | 4 | 2 |
| 2 | $128\times64$ | 32 | 4 | 2 |
| 3 | $64\times128$ | 32 | 4 | 2 |

All three use the same pipeline depth. They isolate a useful question first. Does this shape benefit more from increasing the number of rows or the number of columns handled together?

You can add one or two candidates. Changing just one property makes the timing easier to interpret. For example, a smaller output tile might reduce wasted work on narrow matrices. A different number of pipeline stages might change how memory transfers overlap with arithmetic. Neither experiment requires rewriting the mathematical operation.

## Why the launch grid depends on the candidate

Take an output with 130 rows and 70 columns. Every program owns one rectangular tile, including the programs whose tiles extend past an edge.

| Tile | Row tiles | Column tiles | Programs |
|---|---|---|---|
| $64\times64$ | 3 | 2 | 6 |
| $128\times64$ | 2 | 2 | 4 |
| $64\times128$ | 3 | 1 | 3 |

The first candidate starts row tiles at 0, 64 and 128. Only two rows are valid in its last tile. The second candidate starts row tiles at 0 and 128. Its last tile also has two valid rows but many more unused positions.

The starter derives the grid from the current candidate. A grid fixed to the third candidate would launch just one column tile. If the first candidate then ran on that grid, columns 64 through 69 would have no owner. A store mask cannot recover work that was never launched.

## The reduction has its own boundary

For $K=33$ and a reduction depth of 32, the first step processes terms 0 through 31. Only term 32 is real in the second step. The remaining positions must contribute zero, even if the output tile fits exactly within its row and column boundaries.

The row and column checks protect the edges of the output. The reduction check protects the arithmetic inside each valid output. Checking the store alone cannot prevent a bad input term from changing a valid dot product.

## What changes the cost of a tile

A full $64\times64$ tile has 4,096 output values. A $128\times64$ tile has 8,192. The larger tile gives each loaded value from $B$ twice as many output rows to contribute to, but it also doubles the number of partial sums a program must keep available.

The wider candidate makes a different tradeoff. Each loaded value from $A$ can contribute to twice as many output columns. How much of that reuse is useful depends on the actual width of the matrix.

Keeping more partial sums live can increase register pressure. More pipeline stages can overlap input loads with computation but also require more storage. The GPU may then have room for fewer resident programs. These effects compete, which is why the number of launched programs alone cannot predict the fastest choice.

## Tuning a new shape

The starter uses $M$, $N$ and $K$ as the tuning key. On a new key, the tuner can evaluate the candidate implementations, including any compilation needed, and retain the fastest measured choice. A repeated call with the same key can reuse that choice while the cached result is available.

Changing $K$ matters even when the output grid stays the same. For $K=32$ the starter candidates need one reduction step. For $K=512$ they need sixteen. A configuration that handles a long sequence of loads and products efficiently may offer little advantage for a single step.

The first call includes work that a later call can avoid. When comparing performance, separate the time spent finding a configuration from the time spent running the selected kernel. Use between three and five candidates in this exercise.

## Common mistakes to avoid

- **Hardcoding a tile dimension.** Offsets that work for one configuration can overlap or leave gaps for another.
- **Testing only square outputs.** A thin rectangle makes a swapped row and column dimension easier to spot.
- **Relying on the tuner for correctness.** Timing compares speed. A fast candidate can still compute the wrong result.
- **Changing the input between candidates.** Every candidate needs the same matrices to make the comparison meaningful.