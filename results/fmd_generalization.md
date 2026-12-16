# Public Benchmark Generalization: MIT Flickr Material Database (FMD, 10 Material Classes, N=1,000)

## Protocol A: 16-Shot Few-Shot Generalization (5 Random Seeds, 800 Test Images/Seed)

| Method | Params (M) | Top-1 Acc (%) ↑ | Fabric Acc (%) ↑ | Metal Acc (%) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Zero-shot SigLIP-2 | 0.000 | 95.40 ± 0.52 | 97.50 | 92.75 |
| Linear Probe (Vision-Only) | 0.008 | 94.72 ± 0.64 | 98.00 | 88.50 |
| Tip-Adapter (ECCV'22) | 0.000 | 93.17 ± 1.18 | 95.50 | 82.75 |
| CoOp-Style Adapter (No Region, No Freq) | 0.158 | 95.75 ± 0.67 | 97.25 | 91.75 |
| Region-Adapter w/o FS-DGA (No Freq) | 0.158 | 95.30 ± 1.21 | 96.75 | 91.25 |
| FS-DGA (Ours: Region + 2D-DWT/FFT Freq) | 0.181 | 94.90 ± 1.54 | 96.25 | 88.50 |

## Protocol B: 5-Fold Stratified Cross-Validation (N=1,000)

| Method | Params (M) | Top-1 Acc (%) ↑ | Fabric Acc (%) ↑ | Metal Acc (%) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Zero-shot SigLIP-2 | 0.000 | 95.40 ± 0.97 | 97.00 | 93.00 |
| Linear Probe (Vision-Only) | 0.008 | 97.50 ± 0.63 | 98.00 | 97.00 |
| Tip-Adapter (ECCV'22) | 0.000 | 86.00 ± 1.05 | 92.00 | 56.00 |
| CoOp-Style Adapter (No Region, No Freq) | 0.158 | 98.00 ± 0.45 | 98.00 | 97.00 |
| Region-Adapter w/o FS-DGA (No Freq) | 0.158 | 98.00 ± 0.77 | 98.00 | 96.00 |
| FS-DGA (Ours: Region + 2D-DWT/FFT Freq) | 0.181 | 98.00 ± 0.71 | 98.00 | 95.00 |
