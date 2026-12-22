# Simulate Distributed Collectives

Training a large model spreads the work over many GPUs, and those GPUs constantly exchange tensors through a small set of standard operations called collectives. Data, tensor, sharded and expert parallelism are all built largely from the same four of them. The core of this exercise is getting each collective's output exactly right, including the order of chunks, by simulating the communication on a single machine.

## Ranks and collectives

Each participating worker, usually one GPU, is called a rank, numbered from 0 to $R - 1$. In a collective every rank contributes one tensor and every rank receives a result, and all ranks take part at the same time. NVIDIA's NCCL library implements these operations efficiently over the links between GPUs. Because no rank can finish a collective until every rank has joined it, one slow GPU holds up all the others, which is why distributed training tries hard to give every rank the same amount of work.

Here $x_r$ is rank $r$'s input of length $L$, $y_r$ is its output, and $s$ indexes the ranks that send data. On real hardware each rank's result lives in its own GPU's memory, so a simulation should give every rank its own copy of its output.

## All-gather copies every shard to every rank

All-gather gives every rank a copy of everyone's data, placed side by side in rank order:

$$
y_r = \operatorname{concat}(x_0, \ldots, x_{R-1})
$$

It is used whenever each rank holds a piece of a tensor and everyone needs the whole thing, for example to reassemble parameters that were sharded across GPUs just before a layer uses them.

## All-reduce gives everyone the same sum

All-reduce gives every rank the elementwise sum of all inputs:

$$
y_r = \sum_{s=0}^{R-1} x_s
$$

Data-parallel training uses it to add up the gradients computed on different slices of the batch, so every rank can apply the same update and the model copies stay identical.

## Reduce-scatter leaves each rank one chunk of the sum

Reduce-scatter computes the same sum but leaves each rank holding only its own contiguous piece of it, with rank $r$ getting piece $r$. No rank ever holds the whole sum, which saves both memory and communication.

All-reduce can be built as a reduce-scatter followed by an all-gather. Efficient ring implementations, in which ranks pass chunks around a circle to their neighbours, work exactly this way. Sharded optimizers such as ZeRO, which split optimizer state across ranks, use the two halves separately, since each rank only needs the gradient piece for the parameters it owns.

## All-to-all sends a different chunk to each rank

All-to-all is a personalized exchange. Each rank cuts its input into $R$ pieces and sends piece $r$ to rank $r$, and each rank lines up what it receives in the order of the sending ranks. Unlike all-gather, no data is duplicated, and every rank ends up with the same amount of data it started with.

Mixture-of-experts layers use all-to-all to send each token to the GPU that holds its expert and to bring the results back.

## Three ranks, four collectives

Take $R = 3$ ranks with inputs

$$
x_0 = [1, 2, 3], \qquad x_1 = [4, 5, 6], \qquad x_2 = [7, 8, 9]
$$

All-gather gives every rank $[1, 2, 3, 4, 5, 6, 7, 8, 9]$. All-reduce gives every rank the sum $[12, 15, 18]$. Reduce-scatter cuts that sum into pieces of length 1, so rank 0 gets $[12]$, rank 1 gets $[15]$ and rank 2 gets $[18]$.

For all-to-all, each piece is a single element. Rank 0 receives the first element from every rank, $[1, 4, 7]$. Rank 1 receives $[2, 5, 8]$ and rank 2 receives $[3, 6, 9]$. Viewing the inputs as the rows of a $3 \times 3$ matrix, all-to-all transposes it.

Concatenating the reduce-scatter outputs in rank order gives back the all-reduce result, which shows the two-phase construction of all-reduce directly.

## Common mistakes to avoid

- **Concatenating in the wrong order.** All-gather and all-to-all both follow source-rank order.
- **Returning the whole sum from reduce-scatter.** Each rank gets only its own piece of the sum.
- **Confusing all-to-all with all-gather.** All-to-all sends a different piece to each destination, so no data is duplicated.
- **Interleaving chunks.** Taking every $R$-th element sends rank $r$ the wrong slice of the sum, so the outputs no longer concatenate back to the all-reduce result.
- **Sharing one output tensor across ranks.** Each rank's result must be an independent copy, as it would be in its own GPU's memory.
