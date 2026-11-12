# Real-photograph evaluation

Created 2026-11-12T09:53:07; config `results/tuned_config.yaml`; resolution: longer side at most 512 px (area downscale); at most all image(s) per subset.

Means over the images of a subset. Masked values: mean over the images with a non-empty mask `|I - T| > 5/255`. LMSE: lower is better; everything else: higher is better.

## sir2_objects

200 image(s), 200 with a non-empty mask, mean mask fraction 0.896.

| Method | PSNR | SSIM | PSNR_masked | SSIM_masked | SI | NCC | LMSE | PSNR_outside | SSIM_outside | runtime_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 23.70 | 0.8948 | 23.21 | 0.8856 | 0.9587 | 0.9837 | 0.0035 | 39.10 | 0.9649 | 0.00 |
| RSGAR | 23.51 | 0.8937 | 23.07 | 0.8847 | 0.9579 | 0.9820 | 0.0036 | 37.24 | 0.9641 | 21.62 |
| Uniform RSGAR-ops S≡0.5 | 23.13 | 0.8915 | 22.82 | 0.8832 | 0.9550 | 0.9812 | 0.0040 | 31.24 | 0.9577 | 2.91 |
| Li & Brown 2014 | 18.76 | 0.7817 | 18.96 | 0.7729 | 0.9551 | 0.9734 | 0.0054 | 18.17 | 0.8091 | 0.44 |
| Yang 2019 | 22.79 | 0.8639 | 22.48 | 0.8570 | 0.9405 | 0.9824 | 0.0052 | 28.41 | 0.9173 | 0.09 |

## sir2_postcard

199 image(s), 199 with a non-empty mask, mean mask fraction 0.887.

| Method | PSNR | SSIM | PSNR_masked | SSIM_masked | SI | NCC | LMSE | PSNR_outside | SSIM_outside | runtime_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 20.99 | 0.8951 | 20.46 | 0.8849 | 0.9103 | 0.9284 | 0.0060 | 39.31 | 0.9705 | 0.00 |
| RSGAR | 20.36 | 0.8869 | 19.90 | 0.8765 | 0.9073 | 0.8859 | 0.0064 | 31.68 | 0.9622 | 22.89 |
| Uniform RSGAR-ops S≡0.5 | 21.26 | 0.8937 | 20.86 | 0.8843 | 0.9077 | 0.9219 | 0.0060 | 28.40 | 0.9626 | 2.74 |
| Li & Brown 2014 | 14.14 | 0.7994 | 14.38 | 0.7908 | 0.9144 | 0.9221 | 0.0077 | 12.63 | 0.8614 | 0.42 |
| Yang 2019 | 20.87 | 0.8743 | 20.37 | 0.8646 | 0.8969 | 0.9322 | 0.0064 | 32.49 | 0.9499 | 0.08 |

## sir2_wild

55 image(s), 55 with a non-empty mask, mean mask fraction 0.631.

| Method | PSNR | SSIM | PSNR_masked | SSIM_masked | SI | NCC | LMSE | PSNR_outside | SSIM_outside | runtime_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 26.08 | 0.9045 | 24.04 | 0.8747 | 0.9443 | 0.9242 | 0.0051 | 39.51 | 0.9606 | 0.00 |
| RSGAR | 26.01 | 0.9045 | 24.02 | 0.8747 | 0.9443 | 0.9239 | 0.0051 | 39.09 | 0.9605 | 19.49 |
| Uniform RSGAR-ops S≡0.5 | 24.65 | 0.9019 | 23.33 | 0.8733 | 0.9403 | 0.9190 | 0.0055 | 31.86 | 0.9550 | 3.13 |
| Li & Brown 2014 | 18.71 | 0.7587 | 18.92 | 0.7638 | 0.9404 | 0.8970 | 0.0136 | 19.20 | 0.7535 | 0.46 |
| Yang 2019 | 24.48 | 0.8777 | 23.16 | 0.8558 | 0.9309 | 0.9192 | 0.0066 | 30.67 | 0.9183 | 0.09 |

## real20

20 image(s), 20 with a non-empty mask, mean mask fraction 0.867.

| Method | PSNR | SSIM | PSNR_masked | SSIM_masked | SI | NCC | LMSE | PSNR_outside | SSIM_outside | runtime_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 19.00 | 0.7598 | 18.35 | 0.7378 | 0.8825 | 0.8338 | 0.0238 | 40.16 | 0.9242 | 0.00 |
| RSGAR | 19.31 | 0.7605 | 18.68 | 0.7389 | 0.8818 | 0.8346 | 0.0238 | 36.11 | 0.9215 | 26.58 |
| Uniform RSGAR-ops S≡0.5 | 19.23 | 0.7612 | 18.62 | 0.7399 | 0.8821 | 0.8355 | 0.0239 | 34.25 | 0.9206 | 4.04 |
| Li & Brown 2014 | 18.44 | 0.7169 | 18.33 | 0.7117 | 0.8762 | 0.8097 | 0.0281 | 19.80 | 0.7465 | 0.52 |
| Yang 2019 | 18.56 | 0.7285 | 17.97 | 0.7089 | 0.8593 | 0.8280 | 0.0271 | 30.31 | 0.8590 | 0.10 |

## nature

20 image(s), 20 with a non-empty mask, mean mask fraction 0.849.

| Method | PSNR | SSIM | PSNR_masked | SSIM_masked | SI | NCC | LMSE | PSNR_outside | SSIM_outside | runtime_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 20.66 | 0.8112 | 19.94 | 0.7940 | 0.8660 | 0.8720 | 0.0104 | 39.92 | 0.9004 | 0.00 |
| RSGAR | 20.68 | 0.8103 | 19.98 | 0.7932 | 0.8646 | 0.8726 | 0.0105 | 38.50 | 0.8997 | 19.81 |
| Uniform RSGAR-ops S≡0.5 | 20.66 | 0.8096 | 20.11 | 0.7935 | 0.8626 | 0.8697 | 0.0108 | 30.71 | 0.8927 | 2.79 |
| Li & Brown 2014 | 17.40 | 0.7226 | 17.33 | 0.7199 | 0.8576 | 0.8359 | 0.0163 | 17.59 | 0.7271 | 0.40 |
| Yang 2019 | 20.17 | 0.7869 | 19.55 | 0.7718 | 0.8494 | 0.8596 | 0.0126 | 29.81 | 0.8668 | 0.06 |

## pooled: sir2 (sir2_objects, sir2_postcard, sir2_wild)

454 image(s), 454 with a non-empty mask, mean mask fraction 0.860.

| Method | PSNR | SSIM | PSNR_masked | SSIM_masked | SI | NCC | LMSE | PSNR_outside | SSIM_outside | runtime_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 22.80 | 0.8961 | 22.10 | 0.8840 | 0.9357 | 0.9523 | 0.0048 | 39.24 | 0.9668 | 0.00 |
| RSGAR | 22.43 | 0.8920 | 21.80 | 0.8799 | 0.9341 | 0.9328 | 0.0050 | 35.02 | 0.9628 | 21.92 |
| Uniform RSGAR-ops S≡0.5 | 22.50 | 0.8937 | 22.02 | 0.8825 | 0.9325 | 0.9477 | 0.0050 | 30.07 | 0.9595 | 2.86 |
| Li & Brown 2014 | 16.73 | 0.7867 | 16.95 | 0.7797 | 0.9355 | 0.9416 | 0.0074 | 15.87 | 0.8253 | 0.43 |
| Yang 2019 | 22.15 | 0.8702 | 21.64 | 0.8602 | 0.9202 | 0.9528 | 0.0059 | 30.47 | 0.9318 | 0.09 |

## pooled: all (sir2_objects, sir2_postcard, sir2_wild, real20, nature)

494 image(s), 494 with a non-empty mask, mean mask fraction 0.860.

| Method | PSNR | SSIM | PSNR_masked | SSIM_masked | SI | NCC | LMSE | PSNR_outside | SSIM_outside | runtime_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 22.56 | 0.8872 | 21.86 | 0.8744 | 0.9308 | 0.9442 | 0.0058 | 39.30 | 0.9624 | 0.00 |
| RSGAR | 22.24 | 0.8834 | 21.60 | 0.8707 | 0.9292 | 0.9264 | 0.0060 | 35.21 | 0.9586 | 22.02 |
| Uniform RSGAR-ops S≡0.5 | 22.29 | 0.8850 | 21.81 | 0.8731 | 0.9276 | 0.9400 | 0.0060 | 30.27 | 0.9552 | 2.91 |
| Li & Brown 2014 | 16.83 | 0.7813 | 17.02 | 0.7745 | 0.9299 | 0.9320 | 0.0086 | 16.10 | 0.8181 | 0.44 |
| Yang 2019 | 21.93 | 0.8611 | 21.40 | 0.8505 | 0.9149 | 0.9439 | 0.0070 | 30.44 | 0.9262 | 0.09 |

