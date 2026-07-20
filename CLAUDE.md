# CUPIQP Benchmark Guidelines

## Project Overview

This repository aims to provide a systematic implementation to benchmark the performance of cuPIQP against other state-of-the-art Quadratic Programming (QP) solvers, including:

- The performance on solving large batch of small-to-medium scale problems.
- The performance on solving single large-scale problems.

## Abstraction
- Try to make unified interface for all solvers for each benchmark purpose (e.g., one interface for benchmarking batched problems, one interface for benchmarking large-scale problems).


## Git
- Never commit and push by yourself. Leave it to me!

## Others
- Only access the exposed-to-public attributes and methods of classes.
- Treat `CuPy`, `torch` and `jax` as default needed libraries. Do not over-engineer their import!
- For all the bash files, run the plotting (if there is any) at the end of the benchmarks. Save the figure as pdf files.
- Use only typeable ASCII characters in comments; avoid Unicode symbols, emojis, and special punctuation.
- When writting docstrings, remember that the docstring are written for users, not developers. They should allow users to understand the purpose and usage of the class or function.