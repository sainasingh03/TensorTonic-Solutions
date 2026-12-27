# LayerNorm Backward

Changing one input feature changes the mean and variance used by every feature in its row. Changing the scale of that feature affects the same column in every row. These two kinds of dependence explain why the backward pass has to combine values in two different directions.

## Where each gradient comes from

A forward pass normalizes each row independently. It subtracts the row mean, rescales the centered values and then applies a learned scale and bias to each feature. For row $i$ and feature $j$, the normalized value $\hat{x}_{ij}$ becomes the output

$$
y_{ij}=\gamma_j\hat{x}_{ij}+\beta_j.
$$

The upstream gradient $dy_{ij}$ measures how sensitive the loss is to a small change in that output. Each input to the expression has a different effect.

| Quantity that changes | Effect on this output per unit change | Contribution to its gradient |
| --- | --- | --- |
| Bias $\beta_j$ | $1$ | $dy_{ij}$ |
| Scale $\gamma_j$ | $\hat{x}_{ij}$ | $dy_{ij}\hat{x}_{ij}$ |
| Normalized feature $\hat{x}_{ij}$ | $\gamma_j$ | $dy_{ij}\gamma_j$ |

A single scale value appears in every row of its column, so every row contributes to that scale gradient. The same reasoning applies to the bias. The bias value itself can be absent from the backward pass because the derivative of adding a bias is always one.

The final row of the table gives the gradient with respect to the normalized features. Getting back to the original input requires accounting for the shared row statistics.

## Why a change spreads across the row

Focus on one row of $N$ features and drop the row index. Write $\mu$ for its mean, $c_j=x_j-\mu$ for its centered values and $v$ for the average of their squares. The inverse standard deviation is $r=(v+\epsilon)^{-1/2}$, where the positive constant $\epsilon$ keeps the denominator away from zero.

Increasing one input $x_j$ by a small amount increases the mean by one $N$th of that amount. Every centered value shifts as a result. If $g_k$ is the gradient arriving at normalized feature $k$, this shared shift accounts for the subtraction of the row average of $g$.

The scale factor $r$ also changes. To see how much, differentiate the variance with respect to $x_j$. The centered values sum to zero, so the terms from differentiating the mean cancel.

$$
\frac{\partial v}{\partial x_j}=\frac{2c_j}{N},
\qquad
\frac{\partial r}{\partial x_j}=-\frac{r^3c_j}{N}.
$$

Each normalized feature $\hat{x}_k=c_k r$ picks up a contribution from this change in $r$. For the loss, all those contributions combine into

$$
-\frac{r^3 c_j}{N}\sum_k g_k c_k
= -r\hat{x}_j\,\frac{1}{N}\sum_k g_k\hat{x}_k.
$$

This explains the second row average. It measures how closely the incoming gradient follows the pattern of normalized values. All $N$ outputs in the row can use the same two averages, even though their individual gradients differ.

## A row with unequal scales

Take the input row $[1,2,3]$ with $\epsilon=1/12$. Its mean is $2$, and its centered values are $[-1,0,1]$. Their squared values average to $2/3$. Adding $1/12$ gives $3/4$, so $r=2/\sqrt{3}\approx1.1547$.

Use scales $[2,-1,0.5]$ and an upstream gradient of $[1,2,-1]$. The negative scale reverses the direction of the gradient arriving at the middle normalized feature.

| Feature | Normalized value | Upstream gradient | Scaled gradient $g$ | Product $g\hat{x}$ |
| --- | ---: | ---: | ---: | ---: |
| 0 | −1.1547 | 1 | 2 | −2.3094 |
| 1 | 0 | 2 | −2 | 0 |
| 2 | 1.1547 | −1 | −0.5 | −0.5774 |

The scaled gradients average to about $-0.1667$. The last column averages to about $-0.9623$. At the middle feature, the normalized value is zero, so the variance term drops out. Its input gradient is approximately $1.1547(-2+0.1667)=-2.1170$.

With unrounded intermediates, the full input gradient rounds to $[1.2189,-2.1170,0.8981]$. Its entries sum to zero up to rounding. Adding a constant to every input in a row leaves the normalized values unchanged, so the loss has zero sensitivity to that common shift.

## What a second row changes

Add the input row $[6,5,4]$ with upstream gradient $[0,1,2]$. Its centered values have the opposite signs to the first row. The variance is unchanged, so the new normalized row is approximately $[1.1547,0,-1.1547]$.

The first row keeps its input gradient. Both rows now contribute to the gradients of the same three scales and biases.

| Source | Scale gradient contribution | Bias gradient contribution |
| --- | --- | --- |
| First row | $[-1.1547,0,-1.1547]$ | $[1,2,-1]$ |
| Second row | $[0,0,-2.3094]$ | $[0,1,2]$ |
| Total, rounded | $[-1.1547,0,-3.4641]$ | $[1,3,1]$ |

The middle scale receives no gradient because the normalized middle feature is zero in both rows. The middle bias still receives the largest gradient. Multiplying the upstream gradient by the scale before computing the parameter gradients would change these results.

## How the programs share work

A program that owns a row can finish its entire input gradient without waiting for other rows. Its output addresses are disjoint from those belonging to every other program. The two parameter vectors behave differently because the row index disappears from their output addresses.

For example, the two contributions to the middle bias above are $2$ and $1$. If both programs read an initial zero before either writes, an ordinary update can leave just one contribution in memory. An atomic addition makes each update indivisible at that address. Both contributions survive regardless of which arrives first.

With many rows, several programs may compete to update the same address. Float32 addition also rounds after each operation, so changing the order can change low bits in the total. Atomic updates protect against lost contributions while still allowing the order to vary.

A different design could collect partial gradients for groups of rows and combine those groups later. That can reduce contention at the cost of temporary storage and additional work. Which design is faster depends on the row count, the width and the GPU.

## Counting the data involved

For each valid feature, the row program reads three float32 values, writes one input gradient and contributes two float32 values to shared sums. Each float32 value occupies four bytes.

| Per-row operation | Values | Bytes |
| --- | ---: | ---: |
| Read the input and upstream gradient | $2N$ | $8N$ |
| Read the scale vector | $N$ | $4N$ |
| Write the input gradient | $N$ | $4N$ |
| Supply scale and bias contributions | $2N$ | $8N$ |
| Total | $6N$ | $24N$ |

For a width of 256, this adds up to 6,144 bytes per row. The count describes the values a program consumes and supplies. Each atomic contribution is counted once. The hardware must also combine it with the previous value at its destination. The launcher separately initializes the two gradient vectors, writing $8N$ bytes once for the whole call.

Actual traffic to GPU device memory can differ considerably. Programs may reuse the same scale values from cache, and repeated updates to a parameter may reach a cached location. A hardware measurement is needed to tell how much data crosses the memory interface.

## Three useful checks

* **Partial rows.** A width of three may occupy a tile of four positions. For the first example, subtracting the mean from a padded zero would turn it into $-2$. Squaring that extra entry would add four to a sum that should be two.
* **Constant rows.** Every normalized value is zero. Such a row contributes nothing to the scale gradient. Its input gradient can still be nonzero when the scaled gradients differ, because centering removes only their average in this case.
* **One feature.** With a single column, the scaled gradient equals its own row average. The input gradient vanishes and the bias gradient can still accumulate across rows.