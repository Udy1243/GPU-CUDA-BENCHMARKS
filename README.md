# CUDA GPU Benchmarks — FP32 vs FP16 vs INT8

Benchmarking matrix multiplication across three precision formats
on a Tesla T4 GPU to understand how quantization affects real
hardware throughput. Connects directly to the GEAR-inspired INT4
quantizer built in the ai-accelerator-verification project.

---

## Motivation

Standard neural network training uses FP32. Modern inference uses
FP16 or INT8. The GEAR quantization technique (implemented in RTL
in my ai-accelerator-verification repo) compresses weights to INT4
before they reach the compute units. This benchmark measures what
that compression actually buys in terms of GPU throughput.

---

## Results — Tesla T4

| N | FP32 (GFLOPS) | FP16 (GFLOPS) | INT8 (GFLOPS) | FP16/FP32 | INT8/FP32 |
|---|---------------|---------------|---------------|-----------|-----------|
| 512 | 2,532 | 9,204 | 4,726 | 3.6x | 1.9x |
| 1024 | 3,042 | 17,052 | 9,979 | 5.6x | 3.3x |
| 2048 | 3,356 | 21,130 | 12,966 | 6.3x | 3.9x |
| 4096 | 3,990 | 21,643 | 18,034 | 5.4x | 4.5x |

---

## Key findings

**FP16 tensor cores deliver 3.6–6.3x speedup over FP32 CUDA cores.**
The speedup grows with matrix size because larger matrices keep the
tensor cores busy long enough to amortize kernel launch overhead.

**INT8 speedup grows monotonically (1.9x → 4.5x) while FP16 plateaus.**
FP16 hits the T4's HBM memory bandwidth ceiling around N=2048
(~21,000 GFLOPS). INT8 moves half the data per element so it
scales better as matrix size increases and memory bandwidth
becomes the bottleneck. At N=8192, INT8 would likely match or
exceed FP16 throughput.

**Naive INT8 doesn't automatically beat FP16.**
Production inference engines like TensorRT use carefully optimized
INT8 kernels with quantization scaling fused into the matmul.
`torch._int_mm` is functional but not peak-optimized — the T4's
theoretical INT8 tensor core peak (130 TOPS) is roughly 2x its
FP16 peak (65 TFLOPS), but realizing that gap requires proper
kernel optimization beyond what this benchmark demonstrates.

---

## Connection to hardware verification work

The weight matrices in a production LLM are thousands × thousands —
well into the regime where this benchmark shows INT8/INT4
quantization giving real throughput benefits. The GEAR-inspired
outlier quantizer in my
[ai-accelerator-verification](https://github.com/Udy1243/ai-accelerator-verification)
repo implements in synthesizable RTL exactly what this benchmark
measures at the software level:

- Compress weights from FP16 → INT4 before they hit the compute units
- Route outlier values to a full-precision sideband to preserve accuracy
- The result: 4x less data movement through HBM on every inference pass

---

## How to run

Open `cuda-gpu-benchmarks.ipynb` in Google Colab with a T4 GPU
runtime (Runtime → Change runtime type → T4 GPU) and run all cells.

---

## Tools

- Python 3.x + PyTorch
- Google Colab — Tesla T4 GPU (free tier)
- CUDA tensor cores via `torch.matmul` (FP16) and `torch._int_mm` (INT8)
