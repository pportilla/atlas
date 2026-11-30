# Device linear algebra and resultants

On an RTX 5060 Ti, the GPU computed exact 120 × 120 rational matrix analyses 48 times faster than the Atlas CPU. It computed 2048 × 2048 echelon forms modulo a prime 4.4 to 6.0 times faster, products of 2048 × 2048 matrices 7 to 12 times faster, and a trivariate resultant 43 times faster. Every GPU answer equaled the CPU answer. The tables give median wall times in milliseconds of three trials after one warm-up, with `compute="cpu"` and `compute="gpu"` on the same inputs. [Device layers](../native/DEVICE.md) · [Driver](device_layers.py) · [Trials](device-layers-rtx5060ti.json)

## Modular linear algebra (layer L2)

Through the native entry `atlas_device_matrix`, with random matrices generated natively. The CPU column is FLINT. The GPU column includes packing, transfers and unpacking.

| Case | 31-bit prime: CPU | GPU | 62-bit prime: CPU | GPU |
|---|---:|---:|---:|---:|
| Echelon form, 512 × 512 | 25.8 | 14.5 | 48.1 | 28.0 |
| Echelon form, 1024 × 1024 | 148.1 | 52.7 | 326.5 | 98.4 |
| Echelon form, 2048 × 2048 | 925.7 | 209.2 | 2273.6 | 379.6 |
| 64 echelon forms, 64 × 64 | 9.8 | 3.3 | 11.9 | 4.0 |
| 64 echelon forms, 128 × 128 | 44.7 | 10.2 | 68.3 | 37.5 |
| 32 echelon forms, 256 × 256 | 123.1 | 21.2 | 222.2 | 86.7 |
| Product, 512³ | 17.4 | 2.5 | 48.5 | 3.4 |
| Product, 1024³ | 116.5 | 18.8 | 337.9 | 26.7 |
| Product, 2048³ | 853.1 | 120.5 | 2408.5 | 195.4 |

A lone 256 × 256 matrix stays on the CPU under `gpu`, because the blocked device form starts at about 5·10⁷ products. A single echelon form is computed in panels of 64 columns. One device program finds a panel's pivots. One matrix product then clears the panel in every other row and normalizes its pivot rows. Batches run one program per matrix.

## Exact matrices over Q (layer L3)

Through the public `matrix_analysis`, which returns the exact rank, determinant, echelon form, kernel and image.

| Matrix | CPU | GPU |
|---|---:|---:|
| 120 × 120, entries below 10⁶ | 2690.1 | 56.0 |
| 200 × 200, entries below 10 | 4256.4 | 130.5 |
| 150 × 140 of rank 40, rational entries | 930.5 | 76.7 |
| 60 × 60, entries below 10⁶ | 153.0 | 156.8 |

The CPU path eliminates over the rationals. The GPU path reduces the matrix modulo batches of 16 primes in one launch, combines the residues and certifies the echelon form over Q with one integer matrix product. Determinants use enough primes to exceed twice the Hadamard bound. The 60 × 60 case is below the multimodular threshold. Only its existing row witness ran on the device, so its times match.

## Resultants (layer L4)

Through the public `resultant`. Requests run in algebra workers: the CPU column in fresh workers running FLINT's `fmpq_mpoly_resultant`, the GPU column in the warm device worker after its one warm-up request.

| Inputs | CPU | GPU |
|---|---:|---:|
| Two trivariate polynomials of degree 8, 60 terms each | 12881.5 | 301.5 |
| Two bivariate polynomials of degree 25, 80 terms each | 3586.5 | 812.4 |
| Two bivariate polynomials of degree 12, 40 terms each | 145.7 | 20.9 |
| Two trivariate polynomials of degree 5, 30 terms each | 132.2 | 58.4 |

The GPU computes the Sylvester determinants at every point of a grid, modulo every prime the coefficient bound requires, as one batch. It then interpolates by inverse-Vandermonde products. The degree-5 trivariate pair is below the device minimum and ran FLINT inside the warm worker. Its GPU time is shorter only because that worker skips starting a fresh process. Before the warm worker, every GPU request paid about 2 seconds of device start-up, and the degree-12 pair took 2212.5 ms.

## Repeated requests and the warm device worker

Explicit `gpu` algebra requests share a warm worker that keeps the device initialized ([engine/device_worker.py](../engine/device_worker.py)). The table compares four consecutive requests in one Python process, through the public session functions, before and after that worker. Times are in milliseconds. "Later" is the median of requests two to four. [Driver](device_worker.py)

| Request | Before: each GPU request | After: first | After: later | CPU, later (before → after) | `auto`, later (before → after) |
|---|---:|---:|---:|---:|---:|
| Resultant, bivariate degree 12 | 2320.5 | 2115.9 | 21.2 | 160.2 → 161.6 | 155.5 → 155.7 |
| Lex Gröbner basis, two generators | 2281.9 | 19.2 | 2.1 | 72.2 → 73.2 | 80.6 → 80.6 |
| Resultant below the device minimum | 79.5 | 0.8 | 0.5 | 75.3 → 75.6 | 81.0 → 81.3 |

The first GPU request of a process still initializes the device. The Gröbner and small resultant requests reused the worker that the first resultant started. `cpu` and `auto` requests use fresh workers, as before, and their times did not change.

## Conditions

Ryzen 7 7800X3D, GeForce RTX 5060 Ti (sm_120, CUDA driver 595.99, CUDA 13.2), PyTorch 2.15.0, Triton 3.9.0, FLINT 3.6.0, Python 3.14.4. Singular was not installed on this host, so this report has no Singular column.

```sh
python3 benchmarks/device_layers.py --trials 3 --output benchmarks/device-layers-rtx5060ti.json
make test-triton test-device-parity
```
