# Deep-fusion selection on openrr_dev (real, out-of-fold, 5-fold over 100 photographs)

S1 = RSGAR's classical map (`results/replication/openrr_dev/maps`) or the real-fine-tuned network r3 (`maps_real_r3`); S2 = Dong et al.'s reflection map. All 100 pairs contain a reflection, so 'comp' = 'all'. Rule fixed before any openrr_test result: highest mean full-image PSNR over every network × S1 × variant fitted here → **dong2021, S1 = classical RSGAR map, colour_iso (28.091 dB; raw Dong 27.88, input 26.20)**. `colour_iso_smooth` ties at 28.092; within 0.01 dB the variant with fewer components is taken.

```

## zhu2024__S-classical+dong2021_reflection__openrr_dev
variant            compPSNR d_const   d_raw | allPSNR d_const   d_raw |  harm%  idPSNR negPSNR
input                 26.20   -0.80   -0.45 |   26.20    +nan    +nan |    0.0     nan     nan
raw                   26.65   -0.35   +0.00 |   26.65   -0.35   +0.00 |   15.0     nan     nan
const                 27.00   +0.00   +0.35 |   27.00   +0.00   +0.35 |    3.0     nan     nan
iso                   27.43   +0.43   +0.78 |   27.43   +0.43   +0.78 |    3.0     nan     nan
logistic              27.43   +0.43   +0.78 |   27.43   +0.43   +0.78 |    3.0     nan     nan
iso_asym              27.37   +0.37   +0.72 |   27.37   +0.37   +0.72 |    2.0     nan     nan
iso_smooth            27.46   +0.46   +0.81 |   27.46   +0.46   +0.81 |    3.0     nan     nan
colour_only           27.26   +0.26   +0.61 |   27.26   +0.26   +0.61 |    8.0     nan     nan
colour_iso            27.52   +0.52   +0.87 |   27.52   +0.52   +0.87 |    4.0     nan     nan
colour_iso_smooth     27.53   +0.53   +0.88 |   27.53   +0.53   +0.88 |    4.0     nan     nan
freq_low              26.82   -0.18   +0.17 |   26.82   -0.18   +0.17 |   13.0     nan     nan
freq_iso              26.94   -0.07   +0.28 |   26.94   -0.07   +0.28 |   12.0     nan     nan
s2_iso                27.92   +0.92   +1.27 |   27.92   +0.92   +1.27 |    2.0     nan     nan
max_iso               27.92   +0.92   +1.27 |   27.92   +0.92   +1.27 |    3.0     nan     nan
mean_iso              27.93   +0.93   +1.28 |   27.93   +0.93   +1.28 |    3.0     nan     nan
iso2d                 27.96   +0.96   +1.31 |   27.96   +0.96   +1.31 |    3.0     nan     nan

## zhu2024__S-real_r3+dong2021_reflection__openrr_dev
variant            compPSNR d_const   d_raw | allPSNR d_const   d_raw |  harm%  idPSNR negPSNR
input                 26.20   -0.80   -0.45 |   26.20    +nan    +nan |    0.0     nan     nan
raw                   26.65   -0.35   +0.00 |   26.65   -0.35   +0.00 |   15.0     nan     nan
const                 27.00   +0.00   +0.35 |   27.00   +0.00   +0.35 |    3.0     nan     nan
iso                   27.53   +0.53   +0.88 |   27.53   +0.53   +0.88 |    3.0     nan     nan
logistic              27.49   +0.49   +0.84 |   27.49   +0.49   +0.84 |    2.0     nan     nan
iso_asym              27.53   +0.53   +0.88 |   27.53   +0.53   +0.88 |    3.0     nan     nan
iso_smooth            27.55   +0.55   +0.90 |   27.55   +0.55   +0.90 |    3.0     nan     nan
colour_only           26.89   -0.11   +0.24 |   26.89   -0.11   +0.24 |   10.0     nan     nan
colour_iso            27.59   +0.59   +0.94 |   27.59   +0.59   +0.94 |    4.0     nan     nan
colour_iso_smooth     27.62   +0.62   +0.97 |   27.62   +0.62   +0.97 |    4.0     nan     nan
freq_low              26.82   -0.18   +0.17 |   26.82   -0.18   +0.17 |   13.0     nan     nan
freq_iso              26.92   -0.08   +0.27 |   26.92   -0.08   +0.27 |   13.0     nan     nan
s2_iso                27.92   +0.92   +1.27 |   27.92   +0.92   +1.27 |    2.0     nan     nan
max_iso               27.67   +0.67   +1.02 |   27.67   +0.67   +1.02 |    2.0     nan     nan
mean_iso              27.69   +0.68   +1.03 |   27.69   +0.68   +1.03 |    2.0     nan     nan
iso2d                 27.91   +0.91   +1.26 |   27.91   +0.91   +1.26 |    2.0     nan     nan

## dsrnet__S-classical+dong2021_reflection__openrr_dev
variant            compPSNR d_const   d_raw | allPSNR d_const   d_raw |  harm%  idPSNR negPSNR
input                 26.20   +0.04   +1.12 |   26.20    +nan    +nan |    0.0     nan     nan
raw                   25.08   -1.08   +0.00 |   25.08   -1.08   +0.00 |   32.0     nan     nan
const                 26.16   +0.00   +1.08 |   26.16   +0.00   +1.08 |   16.0     nan     nan
iso                   26.97   +0.82   +1.89 |   26.97   +0.82   +1.89 |    6.0     nan     nan
logistic              26.94   +0.78   +1.86 |   26.94   +0.78   +1.86 |    7.0     nan     nan
iso_asym              27.02   +0.86   +1.93 |   27.02   +0.86   +1.93 |    2.0     nan     nan
iso_smooth            27.01   +0.85   +1.93 |   27.01   +0.85   +1.93 |    6.0     nan     nan
colour_only           26.05   -0.11   +0.96 |   26.05   -0.11   +0.96 |   22.0     nan     nan
colour_iso            26.83   +0.67   +1.75 |   26.83   +0.67   +1.75 |   10.0     nan     nan
colour_iso_smooth     26.85   +0.69   +1.76 |   26.85   +0.69   +1.76 |   10.0     nan     nan
freq_low              25.34   -0.82   +0.26 |   25.34   -0.82   +0.26 |   28.0     nan     nan
freq_iso              25.41   -0.75   +0.33 |   25.41   -0.75   +0.33 |   28.0     nan     nan
s2_iso                27.34   +1.18   +2.25 |   27.34   +1.18   +2.25 |    4.0     nan     nan
max_iso               27.33   +1.18   +2.25 |   27.33   +1.18   +2.25 |    4.0     nan     nan
mean_iso              27.36   +1.20   +2.27 |   27.36   +1.20   +2.27 |    4.0     nan     nan
iso2d                 27.40   +1.24   +2.32 |   27.40   +1.24   +2.32 |    3.0     nan     nan

## dsrnet__S-real_r3+dong2021_reflection__openrr_dev
variant            compPSNR d_const   d_raw | allPSNR d_const   d_raw |  harm%  idPSNR negPSNR
input                 26.20   +0.04   +1.12 |   26.20    +nan    +nan |    0.0     nan     nan
raw                   25.08   -1.08   +0.00 |   25.08   -1.08   +0.00 |   32.0     nan     nan
const                 26.16   +0.00   +1.08 |   26.16   +0.00   +1.08 |   16.0     nan     nan
iso                   26.79   +0.63   +1.70 |   26.79   +0.63   +1.70 |   12.0     nan     nan
logistic              26.77   +0.61   +1.68 |   26.77   +0.61   +1.68 |   11.0     nan     nan
iso_asym              26.79   +0.63   +1.70 |   26.79   +0.63   +1.70 |   12.0     nan     nan
iso_smooth            26.82   +0.66   +1.74 |   26.82   +0.66   +1.74 |   12.0     nan     nan
colour_only           25.44   -0.72   +0.36 |   25.44   -0.72   +0.36 |   28.0     nan     nan
colour_iso            26.66   +0.51   +1.58 |   26.66   +0.51   +1.58 |   11.0     nan     nan
colour_iso_smooth     26.70   +0.54   +1.61 |   26.70   +0.54   +1.61 |   11.0     nan     nan
freq_low              25.34   -0.82   +0.26 |   25.34   -0.82   +0.26 |   28.0     nan     nan
freq_iso              25.41   -0.75   +0.32 |   25.41   -0.75   +0.32 |   28.0     nan     nan
s2_iso                27.34   +1.18   +2.25 |   27.34   +1.18   +2.25 |    4.0     nan     nan
max_iso               26.95   +0.79   +1.87 |   26.95   +0.79   +1.87 |   10.0     nan     nan
mean_iso              27.06   +0.90   +1.98 |   27.06   +0.90   +1.98 |    9.0     nan     nan
iso2d                 27.34   +1.18   +2.25 |   27.34   +1.18   +2.25 |    7.0     nan     nan

## dong2021__S-classical+dong2021_reflection__openrr_dev
variant            compPSNR d_const   d_raw | allPSNR d_const   d_raw |  harm%  idPSNR negPSNR
input                 26.20   -1.71   -1.68 |   26.20    +nan    +nan |    0.0     nan     nan
raw                   27.88   -0.03   +0.00 |   27.88   -0.03   +0.00 |   11.0     nan     nan
const                 27.91   +0.00   +0.03 |   27.91   +0.00   +0.03 |   11.0     nan     nan
iso                   27.99   +0.08   +0.11 |   27.99   +0.08   +0.11 |    9.0     nan     nan
logistic              27.99   +0.09   +0.12 |   27.99   +0.09   +0.12 |    9.0     nan     nan
iso_asym              27.93   +0.02   +0.05 |   27.93   +0.02   +0.05 |    4.0     nan     nan
iso_smooth            27.99   +0.09   +0.12 |   27.99   +0.09   +0.12 |    9.0     nan     nan
colour_only           28.02   +0.12   +0.15 |   28.02   +0.12   +0.15 |    5.0     nan     nan
colour_iso            28.09   +0.18   +0.21 |   28.09   +0.18   +0.21 |    4.0     nan     nan
colour_iso_smooth     28.09   +0.19   +0.21 |   28.09   +0.19   +0.21 |    4.0     nan     nan
freq_low              27.67   -0.24   -0.21 |   27.67   -0.24   -0.21 |   11.0     nan     nan
freq_iso              27.97   +0.06   +0.09 |   27.97   +0.06   +0.09 |   10.0     nan     nan
s2_iso                27.95   +0.04   +0.07 |   27.95   +0.04   +0.07 |   10.0     nan     nan
max_iso               27.97   +0.06   +0.09 |   27.97   +0.06   +0.09 |   10.0     nan     nan
mean_iso              27.98   +0.08   +0.11 |   27.98   +0.08   +0.11 |   10.0     nan     nan
iso2d                 27.99   +0.08   +0.11 |   27.99   +0.08   +0.11 |   10.0     nan     nan

## dong2021__S-real_r3+dong2021_reflection__openrr_dev
variant            compPSNR d_const   d_raw | allPSNR d_const   d_raw |  harm%  idPSNR negPSNR
input                 26.20   -1.71   -1.68 |   26.20    +nan    +nan |    0.0     nan     nan
raw                   27.88   -0.03   +0.00 |   27.88   -0.03   +0.00 |   11.0     nan     nan
const                 27.91   +0.00   +0.03 |   27.91   +0.00   +0.03 |   11.0     nan     nan
iso                   27.93   +0.02   +0.05 |   27.93   +0.02   +0.05 |    9.0     nan     nan
logistic              27.92   +0.02   +0.05 |   27.92   +0.02   +0.05 |   11.0     nan     nan
iso_asym              27.93   +0.02   +0.05 |   27.93   +0.02   +0.05 |    9.0     nan     nan
iso_smooth            27.93   +0.03   +0.06 |   27.93   +0.03   +0.06 |    9.0     nan     nan
colour_only           27.57   -0.34   -0.31 |   27.57   -0.34   -0.31 |   10.0     nan     nan
colour_iso            27.84   -0.07   -0.04 |   27.84   -0.07   -0.04 |    6.0     nan     nan
colour_iso_smooth     27.85   -0.06   -0.03 |   27.85   -0.06   -0.03 |    6.0     nan     nan
freq_low              27.67   -0.24   -0.21 |   27.67   -0.24   -0.21 |   11.0     nan     nan
freq_iso              27.96   +0.05   +0.08 |   27.96   +0.05   +0.08 |   10.0     nan     nan
s2_iso                27.95   +0.04   +0.07 |   27.95   +0.04   +0.07 |   10.0     nan     nan
max_iso               27.92   +0.01   +0.04 |   27.92   +0.01   +0.04 |   11.0     nan     nan
mean_iso              27.95   +0.04   +0.07 |   27.95   +0.04   +0.07 |    9.0     nan     nan
iso2d                 27.99   +0.09   +0.12 |   27.99   +0.09   +0.12 |    9.0     nan     nan
```
