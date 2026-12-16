### Bratu-type, network weight 10

| Method | Device | Size | Runs | Ended by a test | Other exits | Median time (s) | Median solver time (s) | Median L2 error | Median H2 error |
|---|---|---|---|---|---|---|---|---|---|
| NiL-N (L-BFGS) | cpu | 25 | 5 | 5 | - | 17.7 | 17.7 | 0.0408 | 0.169 |
| NiL-N (L-BFGS) | cpu | 100 | 5 | 5 | - | 37.5 | 37.4 | 0.00328 | 0.0223 |
| NiL-N (L-BFGS) | cpu | 225 | 5 | 5 | - | 38.9 | 38.9 | 0.00114 | 0.00496 |
| NiL-N (L-BFGS) | cpu | 400 | 5 | 5 | - | 81.7 | 81.4 | 0.000962 | 0.00843 |
| NiL-N (L-BFGS) | cpu | 625 | 5 | 5 | - | 75.2 | 75 | 0.000699 | 0.0058 |
| NiL-N (L-BFGS) | cpu | 2500 | 1 | 1 | - | 382 | 382 | 0.000519 | 0.00424 |
| NiL-N (L-BFGS) | cpu | 8x20 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.00124 | 0.0102 |
| NiL-N (L-BFGS) | cuda | 25 | 5 | 5 | - | 25.7 | 25.7 | 0.0465 | 0.175 |
| NiL-N (L-BFGS) | cuda | 100 | 5 | 5 | - | 64.4 | 64.4 | 0.0023 | 0.0139 |
| NiL-N (L-BFGS) | cuda | 225 | 5 | 5 | - | 52.1 | 52.1 | 0.000887 | 0.00526 |
| NiL-N (L-BFGS) | cuda | 400 | 5 | 5 | - | 51.1 | 51.1 | 0.000926 | 0.00585 |
| NiL-N (L-BFGS) | cuda | 625 | 5 | 5 | - | 56.1 | 56.1 | 0.000828 | 0.00513 |
| NiL-N (L-BFGS) | cuda | 2500 | 3 | 3 | - | 51 | 50.9 | 0.000515 | 0.0051 |
| NiL-N (L-BFGS) | cuda | 8x20 | 3 | 3 | - | 125 | 125 | 0.000741 | 0.00519 |
| NiL-N (Adam, then L-BFGS) | cpu | 25 | 5 | 5 | - | 58 | 58 | 0.0212 | 0.096 |
| NiL-N (Adam, then L-BFGS) | cpu | 100 | 5 | 5 | - | 67.5 | 67.4 | 0.00107 | 0.00675 |
| NiL-N (Adam, then L-BFGS) | cpu | 225 | 5 | 5 | - | 85.2 | 85.1 | 0.000749 | 0.00588 |
| NiL-N (Adam, then L-BFGS) | cpu | 400 | 5 | 5 | - | 163 | 163 | 0.000562 | 0.00514 |
| NiL-N (Adam, then L-BFGS) | cpu | 625 | 5 | 5 | - | 220 | 220 | 0.000487 | 0.00378 |
| NiL-N (Adam, then L-BFGS) | cuda | 25 | 5 | 5 | - | 92.1 | 92.1 | 0.0189 | 0.0929 |
| NiL-N (Adam, then L-BFGS) | cuda | 100 | 5 | 5 | - | 93.2 | 93.1 | 0.0011 | 0.00655 |
| NiL-N (Adam, then L-BFGS) | cuda | 225 | 5 | 5 | - | 78.1 | 78.1 | 0.000742 | 0.00567 |
| NiL-N (Adam, then L-BFGS) | cuda | 400 | 5 | 5 | - | 75.5 | 75.5 | 0.000504 | 0.00495 |
| NiL-N (Adam, then L-BFGS) | cuda | 625 | 5 | 5 | - | 83.1 | 82.8 | 0.000447 | 0.00364 |
| NiL-N (Adam, then L-BFGS) | cuda | 2500 | 3 | 3 | - | 94.1 | 94.1 | 0.000301 | 0.00413 |
| NiL-N (Adam, then L-BFGS) | cuda | 8x20 | 3 | 3 | - | 171 | 171 | 0.000505 | 0.00369 |
| NiL-Q (L-BFGS) | cpu | 25 | 5 | 5 | - | 22.8 | 22.7 | 0.0421 | 0.149 |
| NiL-Q (L-BFGS) | cpu | 100 | 5 | 5 | - | 50.6 | 50.6 | 0.00176 | 0.00933 |
| NiL-Q (L-BFGS) | cpu | 225 | 5 | 5 | - | 35 | 35 | 0.00108 | 0.00732 |
| NiL-Q (L-BFGS) | cpu | 400 | 5 | 5 | - | 68.5 | 68.5 | 0.000602 | 0.00446 |
| NiL-Q (L-BFGS) | cpu | 625 | 5 | 5 | - | 89.7 | 89.6 | 0.000585 | 0.00532 |
| NiL-Q (L-BFGS) | cuda | 25 | 5 | 5 | - | 37.3 | 37.3 | 0.048 | 0.182 |
| NiL-Q (L-BFGS) | cuda | 100 | 5 | 5 | - | 105 | 105 | 0.00251 | 0.0136 |
| NiL-Q (L-BFGS) | cuda | 225 | 5 | 5 | - | 67.9 | 67.8 | 0.000842 | 0.00567 |
| NiL-Q (L-BFGS) | cuda | 400 | 5 | 5 | - | 57.8 | 57.7 | 0.000571 | 0.0045 |
| NiL-Q (L-BFGS) | cuda | 625 | 5 | 5 | - | 60.6 | 60.6 | 0.000921 | 0.0062 |
| NiL-N (Levenberg-Marquardt) | cuda | 25 | 5 | 5 | - | 126 | 126 | 0.403 | 1.07 |
| NiL-N (Levenberg-Marquardt) | cuda | 100 | 5 | 1 | budget 4 | 1.2e+03 | 1.2e+03 | 3.61e-05 | 0.000495 |
| NiL-N (Levenberg-Marquardt) | cuda | 225 | 5 | 2 | budget 3 | 1.2e+03 | 1.2e+03 | 2.21e-07 | 5.33e-06 |
| NiL-N (Levenberg-Marquardt) | cuda | 400 | 5 | 3 | budget 2 | 1.06e+03 | 1.06e+03 | 1.38e-07 | 4.27e-06 |
| NiL-N (Levenberg-Marquardt) | cuda | 625 | 5 | 3 | budget 2 | 697 | 697 | 1.76e-08 | 9.34e-07 |
| NiL-N (Levenberg-Marquardt) | cuda | 2500 | 3 | 2 | budget 1 | 396 | 396 | 2.64e-08 | 2.17e-06 |
| NiL-N (Levenberg-Marquardt) | cuda | 8x20 | 3 | 1 | budget 2 | 1.2e+03 | 1.2e+03 | 2.89e-08 | 1.61e-06 |
| NiL-N (library trust region, cross-check) | cpu | 25 | 1 | 1 | - | 17.7 | 17.7 | 0.013 | 0.0707 |
| NiL-N (library trust region, cross-check) | cpu | 100 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 2.77e-05 | 0.000298 |
| NiL-N (library trust region, cross-check) | cpu | 225 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 7.24e-07 | 1.83e-05 |
| NiL-N (library trust region, cross-check) | cpu | 400 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 2.2e-07 | 6.31e-06 |
| NiL-N (library trust region, cross-check) | cpu | 625 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 1.03e-07 | 5.9e-06 |
| NiL-N (library trust region, cross-check) | cpu | 2500 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 3.11e-05 | 0.000776 |
| NiL-N (library trust region, cross-check) | cpu | 8x20 | 1 | 0 | budget 1 | 1.21e+03 | 1.21e+03 | 0.000108 | 0.00214 |

### Bratu-type, the LiL-Q weight, 10000

| Method | Device | Size | Runs | Ended by a test | Other exits | Median time (s) | Median solver time (s) | Median L2 error | Median H2 error |
|---|---|---|---|---|---|---|---|---|---|
| LiL-Q | cpu | 25 | 1 | 1 | - | 0.00105 | 0.00105 | 0.249 | 0.581 |
| LiL-Q | cpu | 81 | 1 | 1 | - | 0.0269 | 0.0269 | 0.00731 | 0.0975 |
| LiL-Q | cpu | 169 | 1 | 1 | - | 0.0972 | 0.0972 | 0.000328 | 0.0113 |
| LiL-Q | cpu | 289 | 1 | 1 | - | 0.275 | 0.275 | 1.72e-05 | 0.00106 |
| LiL-Q | cpu | 441 | 1 | 1 | - | 0.482 | 0.482 | 9.18e-07 | 8.85e-05 |
| LiL-Q | cpu | 625 | 1 | 1 | - | 0.855 | 0.855 | 4.94e-08 | 6.87e-06 |
| LiL-Q | cpu | 841 | 1 | 1 | - | 2.09 | 2.09 | 2.67e-09 | 5.06e-07 |
| LiL-Q | cpu | 1089 | 1 | 1 | - | 3.7 | 3.7 | 1.45e-10 | 3.59e-08 |
| LiL-Q, library solver (trf) | cpu | 25 | 1 | 1 | - | 0.00827 | 0.00404 | 0.249 | 0.581 |
| LiL-Q, library solver (trf) | cpu | 81 | 1 | 1 | - | 0.0968 | 0.0857 | 0.00731 | 0.0975 |
| LiL-Q, library solver (trf) | cpu | 169 | 1 | 1 | - | 0.27 | 0.245 | 0.000328 | 0.0113 |
| LiL-Q, library solver (trf) | cpu | 289 | 1 | 1 | - | 0.689 | 0.641 | 1.72e-05 | 0.00106 |
| LiL-Q, library solver (trf) | cpu | 441 | 1 | 1 | - | 1.29 | 1.2 | 9.18e-07 | 8.85e-05 |
| LiL-Q, library solver (trf) | cpu | 625 | 1 | 1 | - | 2.69 | 2.54 | 4.94e-08 | 6.87e-06 |
| LiL-Q, library solver (trf) | cpu | 841 | 1 | 1 | - | 4.12 | 3.89 | 2.67e-09 | 5.06e-07 |
| LiL-Q, library solver (trf) | cpu | 1089 | 1 | 1 | - | 6.62 | 6.19 | 1.45e-10 | 3.59e-08 |
| LiL-N (L-BFGS) | cpu | 25 | 1 | 1 | - | 1.07 | 1.07 | 0.249 | 0.581 |
| LiL-N (L-BFGS) | cpu | 81 | 1 | 1 | - | 0.329 | 0.318 | 0.00731 | 0.0975 |
| LiL-N (L-BFGS) | cpu | 169 | 1 | 1 | - | 1.85 | 1.82 | 0.000328 | 0.0113 |
| LiL-N (L-BFGS) | cpu | 289 | 1 | 1 | - | 5.1 | 5.04 | 0.000106 | 0.00108 |
| LiL-N (L-BFGS) | cpu | 441 | 1 | 1 | - | 12.3 | 12.2 | 0.000123 | 0.000228 |
| LiL-N (L-BFGS) | cpu | 625 | 1 | 1 | - | 46.8 | 46.6 | 0.000169 | 0.000264 |
| LiL-N (L-BFGS) | cpu | 841 | 1 | 1 | - | 126 | 126 | 0.00244 | 0.00211 |
| LiL-N (L-BFGS) | cpu | 1089 | 1 | 1 | - | 248 | 247 | 0.000307 | 0.00613 |
| NiL-N (L-BFGS) | cpu | 25 | 5 | 5 | - | 55.3 | 55.2 | 0.0328 | 0.0908 |
| NiL-N (L-BFGS) | cpu | 100 | 5 | 5 | - | 107 | 107 | 0.00194 | 0.0089 |
| NiL-N (L-BFGS) | cpu | 225 | 5 | 5 | - | 103 | 103 | 0.000639 | 0.00415 |
| NiL-N (L-BFGS) | cpu | 400 | 5 | 5 | - | 177 | 177 | 0.000649 | 0.00338 |
| NiL-N (L-BFGS) | cpu | 625 | 5 | 5 | - | 258 | 258 | 0.000391 | 0.00345 |
| NiL-N (L-BFGS) | cpu | 2500 | 1 | 1 | - | 785 | 785 | 0.000612 | 0.00312 |
| NiL-N (L-BFGS) | cpu | 8x20 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.00364 | 0.00439 |
| NiL-N (L-BFGS) | cuda | 25 | 5 | 5 | - | 128 | 128 | 0.0322 | 0.161 |
| NiL-N (L-BFGS) | cuda | 100 | 5 | 5 | - | 175 | 175 | 0.00125 | 0.00796 |
| NiL-N (L-BFGS) | cuda | 225 | 5 | 5 | - | 181 | 181 | 0.000613 | 0.00399 |
| NiL-N (L-BFGS) | cuda | 400 | 5 | 5 | - | 136 | 136 | 0.000514 | 0.00342 |
| NiL-N (L-BFGS) | cuda | 625 | 5 | 5 | - | 174 | 174 | 0.000394 | 0.00291 |
| NiL-N (L-BFGS) | cuda | 2500 | 3 | 3 | - | 220 | 220 | 0.000308 | 0.00346 |
| NiL-N (L-BFGS) | cuda | 8x20 | 3 | 3 | - | 283 | 282 | 0.00113 | 0.00521 |
| NiL-N (Adam, then L-BFGS) | cpu | 25 | 5 | 5 | - | 99.6 | 99.6 | 0.0364 | 0.117 |
| NiL-N (Adam, then L-BFGS) | cpu | 100 | 5 | 5 | - | 143 | 143 | 0.00176 | 0.00461 |
| NiL-N (Adam, then L-BFGS) | cpu | 225 | 5 | 5 | - | 141 | 141 | 0.00175 | 0.00386 |
| NiL-N (Adam, then L-BFGS) | cpu | 400 | 5 | 5 | - | 354 | 354 | 0.000397 | 0.00272 |
| NiL-N (Adam, then L-BFGS) | cpu | 625 | 5 | 5 | - | 329 | 328 | 0.000482 | 0.0032 |
| NiL-N (Adam, then L-BFGS) | cuda | 25 | 5 | 5 | - | 183 | 183 | 0.0304 | 0.142 |
| NiL-N (Adam, then L-BFGS) | cuda | 100 | 5 | 5 | - | 179 | 179 | 0.00123 | 0.00606 |
| NiL-N (Adam, then L-BFGS) | cuda | 225 | 5 | 5 | - | 249 | 249 | 0.000792 | 0.00294 |
| NiL-N (Adam, then L-BFGS) | cuda | 400 | 5 | 5 | - | 213 | 212 | 0.000275 | 0.00288 |
| NiL-N (Adam, then L-BFGS) | cuda | 625 | 5 | 5 | - | 218 | 217 | 0.000329 | 0.00284 |
| NiL-N (Adam, then L-BFGS) | cuda | 2500 | 3 | 3 | - | 187 | 187 | 0.000312 | 0.00289 |
| NiL-N (Adam, then L-BFGS) | cuda | 8x20 | 3 | 3 | - | 330 | 330 | 0.000577 | 0.00268 |
| NiL-Q (L-BFGS) | cpu | 25 | 5 | 5 | - | 19 | 19 | 0.0661 | 0.146 |
| NiL-Q (L-BFGS) | cpu | 100 | 5 | 5 | - | 107 | 107 | 0.000735 | 0.00677 |
| NiL-Q (L-BFGS) | cpu | 225 | 5 | 5 | - | 157 | 157 | 0.000494 | 0.00326 |
| NiL-Q (L-BFGS) | cpu | 400 | 5 | 5 | - | 176 | 176 | 0.00057 | 0.00345 |
| NiL-Q (L-BFGS) | cpu | 625 | 5 | 5 | - | 286 | 286 | 0.000258 | 0.00267 |
| NiL-Q (L-BFGS) | cuda | 25 | 5 | 5 | - | 66 | 66 | 0.115 | 0.149 |
| NiL-Q (L-BFGS) | cuda | 100 | 5 | 5 | - | 143 | 143 | 0.00124 | 0.00641 |
| NiL-Q (L-BFGS) | cuda | 225 | 5 | 5 | - | 202 | 202 | 0.00043 | 0.00387 |
| NiL-Q (L-BFGS) | cuda | 400 | 5 | 5 | - | 171 | 171 | 0.000332 | 0.00284 |
| NiL-Q (L-BFGS) | cuda | 625 | 5 | 5 | - | 161 | 161 | 0.000466 | 0.00276 |
| NiL-N (Levenberg-Marquardt) | cuda | 25 | 5 | 4 | budget 1 | 350 | 350 | 0.0353 | 0.136 |
| NiL-N (Levenberg-Marquardt) | cuda | 100 | 5 | 0 | budget 5 | 1.2e+03 | 1.2e+03 | 6.55e-06 | 0.000137 |
| NiL-N (Levenberg-Marquardt) | cuda | 225 | 5 | 1 | budget 4 | 1.2e+03 | 1.2e+03 | 3.44e-07 | 3.74e-06 |
| NiL-N (Levenberg-Marquardt) | cuda | 400 | 5 | 0 | budget 5 | 1.2e+03 | 1.2e+03 | 2.51e-08 | 1e-06 |
| NiL-N (Levenberg-Marquardt) | cuda | 625 | 5 | 0 | budget 5 | 1.2e+03 | 1.2e+03 | 9.07e-09 | 3.99e-07 |
| NiL-N (Levenberg-Marquardt) | cuda | 2500 | 3 | 0 | budget 3 | 1.2e+03 | 1.2e+03 | 1.91e-08 | 8.03e-07 |
| NiL-N (Levenberg-Marquardt) | cuda | 8x20 | 3 | 0 | budget 3 | 1.2e+03 | 1.2e+03 | 4.28e-08 | 9.8e-07 |
| NiL-N (library trust region, cross-check) | cpu | 25 | 1 | 1 | - | 91.3 | 91.3 | 0.111 | 0.147 |
| NiL-N (library trust region, cross-check) | cpu | 100 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 3.64e-06 | 6.94e-05 |
| NiL-N (library trust region, cross-check) | cpu | 225 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 1.38e-06 | 1.36e-05 |
| NiL-N (library trust region, cross-check) | cpu | 400 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 4.38e-07 | 8.31e-06 |
| NiL-N (library trust region, cross-check) | cpu | 625 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 3.92e-07 | 6.26e-06 |
| NiL-N (library trust region, cross-check) | cpu | 2500 | 1 | 0 | budget 1 | 1.21e+03 | 1.21e+03 | 5.88e-05 | 0.000343 |
| NiL-N (library trust region, cross-check) | cpu | 8x20 | 1 | 0 | budget 1 | 1.21e+03 | 1.21e+03 | 0.000176 | 0.00224 |

### Buckley-Leverett, viscous, network weight 10

| Method | Device | Size | Runs | Ended by a test | Other exits | Median time (s) | Median solver time (s) | Median L2 error | Median H^{2,1} error |
|---|---|---|---|---|---|---|---|---|---|
| NiL-N (L-BFGS) | cpu | 64 | 5 | 5 | - | 22.6 | 22.5 | 0.00414 | 0.127 |
| NiL-N (L-BFGS) | cpu | 256 | 5 | 5 | - | 48.8 | 48.7 | 0.00288 | 0.0705 |
| NiL-N (L-BFGS) | cpu | 576 | 5 | 5 | - | 72.8 | 72.4 | 0.00301 | 0.0642 |
| NiL-N (L-BFGS) | cpu | 1024 | 5 | 5 | - | 147 | 147 | 0.00282 | 0.066 |
| NiL-N (L-BFGS) | cpu | 2500 | 1 | 1 | - | 538 | 537 | 0.00119 | 0.0696 |
| NiL-N (L-BFGS) | cpu | 8x20 | 1 | 1 | - | 741 | 740 | 0.00238 | 0.0468 |
| NiL-N (L-BFGS) | cuda | 64 | 5 | 5 | - | 43.3 | 43.1 | 0.00443 | 0.114 |
| NiL-N (L-BFGS) | cuda | 256 | 5 | 5 | - | 55.5 | 55.4 | 0.00699 | 0.101 |
| NiL-N (L-BFGS) | cuda | 576 | 5 | 5 | - | 87.1 | 86.9 | 0.00171 | 0.0535 |
| NiL-N (L-BFGS) | cuda | 1024 | 5 | 5 | - | 63.6 | 63.3 | 0.00184 | 0.0518 |
| NiL-N (L-BFGS) | cuda | 2500 | 3 | 3 | - | 80.7 | 80.4 | 0.00153 | 0.051 |
| NiL-N (L-BFGS) | cuda | 8x20 | 3 | 3 | - | 71 | 70.8 | 0.00261 | 0.0509 |
| NiL-N (Adam, then L-BFGS) | cpu | 64 | 5 | 5 | - | 57.6 | 57.5 | 0.00484 | 0.103 |
| NiL-N (Adam, then L-BFGS) | cpu | 256 | 5 | 5 | - | 114 | 114 | 0.00181 | 0.0706 |
| NiL-N (Adam, then L-BFGS) | cpu | 576 | 5 | 5 | - | 261 | 261 | 0.00102 | 0.0541 |
| NiL-N (Adam, then L-BFGS) | cpu | 1024 | 5 | 5 | - | 437 | 437 | 0.00191 | 0.0594 |
| NiL-N (Adam, then L-BFGS) | cuda | 64 | 5 | 5 | - | 90.9 | 90.6 | 0.00454 | 0.114 |
| NiL-N (Adam, then L-BFGS) | cuda | 256 | 5 | 5 | - | 149 | 149 | 0.00156 | 0.0531 |
| NiL-N (Adam, then L-BFGS) | cuda | 576 | 5 | 5 | - | 141 | 141 | 0.00125 | 0.056 |
| NiL-N (Adam, then L-BFGS) | cuda | 1024 | 5 | 5 | - | 128 | 127 | 0.00184 | 0.0567 |
| NiL-N (Adam, then L-BFGS) | cuda | 2500 | 3 | 3 | - | 162 | 161 | 0.00149 | 0.0565 |
| NiL-N (Adam, then L-BFGS) | cuda | 8x20 | 3 | 3 | - | 148 | 148 | 0.0027 | 0.051 |
| NiL-Q (L-BFGS) | cpu | 64 | 5 | 5 | - | 16.2 | 16 | 0.00844 | 0.186 |
| NiL-Q (L-BFGS) | cpu | 256 | 5 | 5 | - | 51.2 | 51 | 0.00382 | 0.0768 |
| NiL-Q (L-BFGS) | cpu | 576 | 5 | 5 | - | 124 | 124 | 0.0013 | 0.0729 |
| NiL-Q (L-BFGS) | cpu | 1024 | 5 | 5 | - | 191 | 191 | 0.00248 | 0.0754 |
| NiL-Q (L-BFGS) | cuda | 64 | 5 | 5 | - | 38.4 | 38.3 | 0.00565 | 0.11 |
| NiL-Q (L-BFGS) | cuda | 256 | 5 | 5 | - | 63.1 | 62.9 | 0.00344 | 0.0826 |
| NiL-Q (L-BFGS) | cuda | 576 | 5 | 5 | - | 80.5 | 80.1 | 0.00384 | 0.0895 |
| NiL-Q (L-BFGS) | cuda | 1024 | 5 | 5 | - | 84.3 | 84.2 | 0.00272 | 0.0614 |
| NiL-N (Levenberg-Marquardt) | cuda | 64 | 5 | 2 | budget 3 | 1.2e+03 | 1.2e+03 | 0.00309 | 1.9 |
| NiL-N (Levenberg-Marquardt) | cuda | 256 | 5 | 3 | budget 2 | 884 | 884 | 0.00564 | 321 |
| NiL-N (Levenberg-Marquardt) | cuda | 576 | 5 | 3 | budget 2 | 581 | 580 | 0.00057 | 0.0669 |
| NiL-N (Levenberg-Marquardt) | cuda | 1024 | 5 | 3 | budget 2 | 1.03e+03 | 1.03e+03 | 0.000321 | 0.0314 |
| NiL-N (Levenberg-Marquardt) | cuda | 2500 | 3 | 2 | budget 1 | 732 | 732 | 0.0139 | 0.32 |
| NiL-N (Levenberg-Marquardt) | cuda | 8x20 | 3 | 1 | budget 2 | 1.2e+03 | 1.2e+03 | 8.07e-05 | 0.019 |
| NiL-N (library trust region, cross-check) | cpu | 64 | 1 | 1 | - | 159 | 159 | 0.00361 | 0.184 |
| NiL-N (library trust region, cross-check) | cpu | 256 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.000117 | 0.0632 |
| NiL-N (library trust region, cross-check) | cpu | 576 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 5.93e-05 | 0.0257 |
| NiL-N (library trust region, cross-check) | cpu | 1024 | 1 | 1 | - | 3.23 | 2.65 | 0.436 | 1.67 |
| NiL-N (library trust region, cross-check) | cpu | 2500 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 8.52e-05 | 0.0233 |
| NiL-N (library trust region, cross-check) | cpu | 8x20 | 1 | 0 | budget 1 | 1.21e+03 | 1.21e+03 | 8.43e-05 | 0.0215 |

### Buckley-Leverett, viscous, the LiL-Q weight, 10000

| Method | Device | Size | Runs | Ended by a test | Other exits | Median time (s) | Median solver time (s) | Median L2 error | Median H^{2,1} error |
|---|---|---|---|---|---|---|---|---|---|
| LiL-Q | cpu | 64 | 1 | 1 | - | 0.0405 | 0.0405 | 0.014 | 0.406 |
| LiL-Q | cpu | 256 | 1 | 1 | - | 0.368 | 0.368 | 0.000608 | 0.0887 |
| LiL-Q | cpu | 576 | 1 | 1 | - | 1.23 | 1.23 | 0.000103 | 0.0362 |
| LiL-Q | cpu | 1024 | 1 | 1 | - | 4.58 | 4.58 | 4.84e-05 | 0.0224 |
| LiL-Q | cpu | 1600 | 1 | 1 | - | 15.8 | 15.8 | 2.78e-05 | 0.0156 |
| LiL-Q | cpu | 2304 | 1 | 1 | - | 51.3 | 51.3 | 1.77e-05 | 0.0114 |
| LiL-Q, library solver (trf) | cpu | 64 | 1 | 1 | - | 0.212 | 0.193 | 0.0151 | 0.408 |
| LiL-Q, library solver (trf) | cpu | 256 | 1 | 1 | - | 1.39 | 1.31 | 0.000609 | 0.0887 |
| LiL-Q, library solver (trf) | cpu | 576 | 1 | 1 | - | 5.07 | 4.89 | 0.000103 | 0.0362 |
| LiL-Q, library solver (trf) | cpu | 1024 | 1 | 1 | - | 15.4 | 15.1 | 4.84e-05 | 0.0224 |
| LiL-Q, library solver (trf) | cpu | 1600 | 1 | 1 | - | 35.5 | 34.7 | 2.78e-05 | 0.0156 |
| LiL-Q, library solver (trf) | cpu | 2304 | 1 | 1 | - | 76.1 | 74.4 | 1.77e-05 | 0.0114 |
| LiL-N (L-BFGS) | cpu | 64 | 1 | 1 | - | 0.22 | 0.201 | 0.0151 | 0.408 |
| LiL-N (L-BFGS) | cpu | 256 | 1 | 1 | - | 1.18 | 1.1 | 0.000607 | 0.0887 |
| LiL-N (L-BFGS) | cpu | 576 | 1 | 1 | - | 4.7 | 4.12 | 0.000107 | 0.0362 |
| LiL-N (L-BFGS) | cpu | 1024 | 1 | 1 | - | 18.3 | 17.9 | 0.000126 | 0.0225 |
| LiL-N (L-BFGS) | cpu | 1600 | 1 | 1 | - | 60.2 | 59.4 | 9.38e-05 | 0.0156 |
| LiL-N (L-BFGS) | cpu | 2304 | 1 | 1 | - | 119 | 117 | 5.39e-05 | 0.0114 |
| NiL-N (L-BFGS) | cpu | 64 | 5 | 5 | - | 59.5 | 59.4 | 0.00856 | 0.214 |
| NiL-N (L-BFGS) | cpu | 256 | 5 | 5 | - | 120 | 119 | 0.0101 | 0.244 |
| NiL-N (L-BFGS) | cpu | 576 | 5 | 5 | - | 276 | 276 | 0.0031 | 0.0862 |
| NiL-N (L-BFGS) | cpu | 1024 | 5 | 5 | - | 663 | 663 | 0.00233 | 0.0582 |
| NiL-N (L-BFGS) | cpu | 2500 | 1 | 1 | - | 971 | 970 | 0.00141 | 0.0458 |
| NiL-N (L-BFGS) | cpu | 8x20 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.0198 | 0.146 |
| NiL-N (L-BFGS) | cuda | 64 | 5 | 5 | - | 122 | 121 | 0.0124 | 0.344 |
| NiL-N (L-BFGS) | cuda | 256 | 5 | 5 | - | 157 | 157 | 0.0118 | 0.134 |
| NiL-N (L-BFGS) | cuda | 576 | 5 | 5 | - | 203 | 203 | 0.00323 | 0.096 |
| NiL-N (L-BFGS) | cuda | 1024 | 5 | 5 | - | 244 | 244 | 0.0016 | 0.0533 |
| NiL-N (L-BFGS) | cuda | 2500 | 3 | 3 | - | 382 | 382 | 0.00344 | 0.0553 |
| NiL-N (L-BFGS) | cuda | 8x20 | 3 | 3 | - | 352 | 352 | 0.00262 | 0.0661 |
| NiL-N (Adam, then L-BFGS) | cpu | 64 | 5 | 5 | - | 108 | 108 | 0.00523 | 0.19 |
| NiL-N (Adam, then L-BFGS) | cpu | 256 | 5 | 5 | - | 190 | 190 | 0.00878 | 0.124 |
| NiL-N (Adam, then L-BFGS) | cpu | 576 | 5 | 5 | - | 513 | 512 | 0.00422 | 0.0771 |
| NiL-N (Adam, then L-BFGS) | cpu | 1024 | 5 | 4 | budget 1 | 1.03e+03 | 1.03e+03 | 0.00193 | 0.0524 |
| NiL-N (Adam, then L-BFGS) | cuda | 64 | 5 | 5 | - | 159 | 159 | 0.00601 | 0.126 |
| NiL-N (Adam, then L-BFGS) | cuda | 256 | 5 | 5 | - | 288 | 288 | 0.00762 | 0.125 |
| NiL-N (Adam, then L-BFGS) | cuda | 576 | 5 | 5 | - | 369 | 369 | 0.003 | 0.0793 |
| NiL-N (Adam, then L-BFGS) | cuda | 1024 | 5 | 5 | - | 330 | 329 | 0.00425 | 0.0624 |
| NiL-N (Adam, then L-BFGS) | cuda | 2500 | 3 | 3 | - | 293 | 292 | 0.00165 | 0.0504 |
| NiL-N (Adam, then L-BFGS) | cuda | 8x20 | 3 | 3 | - | 794 | 794 | 0.00124 | 0.0323 |
| NiL-Q (L-BFGS) | cpu | 64 | 5 | 5 | - | 22.5 | 22.4 | 0.0151 | 0.275 |
| NiL-Q (L-BFGS) | cpu | 256 | 5 | 5 | - | 66.2 | 66 | 0.011 | 0.177 |
| NiL-Q (L-BFGS) | cpu | 576 | 5 | 5 | - | 175 | 174 | 0.00768 | 0.126 |
| NiL-Q (L-BFGS) | cpu | 1024 | 5 | 5 | - | 402 | 402 | 0.00226 | 0.0572 |
| NiL-Q (L-BFGS) | cuda | 64 | 5 | 5 | - | 34.5 | 34.4 | 0.0251 | 0.366 |
| NiL-Q (L-BFGS) | cuda | 256 | 5 | 5 | - | 93.4 | 93.2 | 0.0137 | 0.177 |
| NiL-Q (L-BFGS) | cuda | 576 | 5 | 5 | - | 176 | 176 | 0.00387 | 0.118 |
| NiL-Q (L-BFGS) | cuda | 1024 | 5 | 5 | - | 224 | 223 | 0.00119 | 0.0477 |
| NiL-N (Levenberg-Marquardt) | cuda | 64 | 5 | 2 | budget 3 | 1.2e+03 | 1.2e+03 | 0.00266 | 0.207 |
| NiL-N (Levenberg-Marquardt) | cuda | 256 | 5 | 0 | budget 5 | 1.2e+03 | 1.2e+03 | 0.0104 | 0.428 |
| NiL-N (Levenberg-Marquardt) | cuda | 576 | 5 | 1 | budget 4 | 1.2e+03 | 1.2e+03 | 0.00283 | 0.0716 |
| NiL-N (Levenberg-Marquardt) | cuda | 1024 | 5 | 1 | budget 4 | 1.2e+03 | 1.2e+03 | 0.00246 | 1.22 |
| NiL-N (Levenberg-Marquardt) | cuda | 2500 | 3 | 0 | budget 3 | 1.2e+03 | 1.2e+03 | 0.0155 | 1.08 |
| NiL-N (Levenberg-Marquardt) | cuda | 8x20 | 3 | 0 | budget 3 | 1.2e+03 | 1.2e+03 | 0.000578 | 0.0433 |
| NiL-N (library trust region, cross-check) | cpu | 64 | 1 | 1 | - | 922 | 922 | 0.00345 | 0.108 |
| NiL-N (library trust region, cross-check) | cpu | 256 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.000224 | 0.0352 |
| NiL-N (library trust region, cross-check) | cpu | 576 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.000158 | 0.044 |
| NiL-N (library trust region, cross-check) | cpu | 1024 | 1 | 1 | - | 3.68 | 3 | 0.581 | 2.37 |
| NiL-N (library trust region, cross-check) | cpu | 2500 | 1 | 0 | budget 1 | 1.21e+03 | 1.2e+03 | 0.00491 | 0.0931 |
| NiL-N (library trust region, cross-check) | cpu | 8x20 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.0064 | 0.0682 |

### Buckley-Leverett, gravity, network weight 10

| Method | Device | Size | Runs | Ended by a test | Other exits | Median time (s) | Median solver time (s) | Median L2 error | Median H^{2,1} error |
|---|---|---|---|---|---|---|---|---|---|
| NiL-N (L-BFGS) | cpu | 64 | 5 | 5 | - | 32.9 | 32.9 | 0.0502 | 0.78 |
| NiL-N (L-BFGS) | cpu | 256 | 5 | 5 | - | 98.6 | 98.6 | 0.00622 | 0.245 |
| NiL-N (L-BFGS) | cpu | 576 | 5 | 5 | - | 277 | 277 | 0.00611 | 0.225 |
| NiL-N (L-BFGS) | cpu | 1024 | 5 | 5 | - | 698 | 698 | 0.00298 | 0.169 |
| NiL-N (L-BFGS) | cpu | 2500 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.00341 | 0.207 |
| NiL-N (L-BFGS) | cpu | 8x20 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.00211 | 0.0599 |
| NiL-N (L-BFGS) | cuda | 64 | 5 | 5 | - | 39.1 | 39.1 | 0.0608 | 0.883 |
| NiL-N (L-BFGS) | cuda | 256 | 5 | 5 | - | 141 | 141 | 0.00541 | 0.272 |
| NiL-N (L-BFGS) | cuda | 576 | 5 | 5 | - | 222 | 222 | 0.00747 | 0.198 |
| NiL-N (L-BFGS) | cuda | 1024 | 5 | 5 | - | 344 | 344 | 0.00346 | 0.187 |
| NiL-N (L-BFGS) | cuda | 2500 | 3 | 3 | - | 484 | 484 | 0.00212 | 0.16 |
| NiL-N (L-BFGS) | cuda | 8x20 | 3 | 3 | - | 194 | 194 | 0.000193 | 0.0196 |
| NiL-N (Adam, then L-BFGS) | cpu | 64 | 5 | 5 | - | 81.7 | 81.6 | 0.0276 | 0.436 |
| NiL-N (Adam, then L-BFGS) | cpu | 256 | 5 | 5 | - | 174 | 174 | 0.00536 | 0.131 |
| NiL-N (Adam, then L-BFGS) | cpu | 576 | 5 | 5 | - | 516 | 516 | 0.00133 | 0.107 |
| NiL-N (Adam, then L-BFGS) | cpu | 1024 | 5 | 5 | - | 909 | 909 | 0.00134 | 0.114 |
| NiL-N (Adam, then L-BFGS) | cuda | 64 | 5 | 5 | - | 135 | 135 | 0.0358 | 0.556 |
| NiL-N (Adam, then L-BFGS) | cuda | 256 | 5 | 5 | - | 235 | 234 | 0.0052 | 0.135 |
| NiL-N (Adam, then L-BFGS) | cuda | 576 | 5 | 5 | - | 454 | 454 | 0.00154 | 0.119 |
| NiL-N (Adam, then L-BFGS) | cuda | 1024 | 5 | 5 | - | 313 | 313 | 0.00134 | 0.11 |
| NiL-N (Adam, then L-BFGS) | cuda | 2500 | 3 | 3 | - | 475 | 474 | 0.000527 | 0.0635 |
| NiL-N (Adam, then L-BFGS) | cuda | 8x20 | 3 | 3 | - | 274 | 273 | 0.000397 | 0.0325 |
| NiL-Q (L-BFGS) | cpu | 64 | 5 | 5 | - | 13.4 | 13.4 | 0.0716 | 0.93 |
| NiL-Q (L-BFGS) | cpu | 256 | 5 | 5 | - | 69.6 | 69.6 | 0.00855 | 0.235 |
| NiL-Q (L-BFGS) | cpu | 576 | 5 | 5 | - | 166 | 166 | 0.0049 | 0.199 |
| NiL-Q (L-BFGS) | cpu | 1024 | 5 | 5 | - | 448 | 446 | 0.00374 | 0.197 |
| NiL-Q (L-BFGS) | cuda | 64 | 5 | 5 | - | 39.5 | 39.5 | 0.0601 | 0.869 |
| NiL-Q (L-BFGS) | cuda | 256 | 5 | 5 | - | 118 | 118 | 0.00636 | 0.257 |
| NiL-Q (L-BFGS) | cuda | 576 | 5 | 5 | - | 151 | 151 | 0.00713 | 0.232 |
| NiL-Q (L-BFGS) | cuda | 1024 | 5 | 5 | - | 203 | 203 | 0.00415 | 0.167 |
| NiL-N (Levenberg-Marquardt) | cuda | 64 | 5 | 3 | budget 2 | 380 | 379 | 0.0636 | 3.11e+03 |
| NiL-N (Levenberg-Marquardt) | cuda | 256 | 5 | 2 | budget 3 | 1.2e+03 | 1.2e+03 | 0.00285 | 0.484 |
| NiL-N (Levenberg-Marquardt) | cuda | 576 | 5 | 1 | budget 4 | 1.2e+03 | 1.2e+03 | 0.00223 | 0.278 |
| NiL-N (Levenberg-Marquardt) | cuda | 1024 | 5 | 4 | budget 1 | 114 | 114 | 0.000709 | 0.0119 |
| NiL-N (Levenberg-Marquardt) | cuda | 2500 | 3 | 3 | - | 1.06e+03 | 1.06e+03 | 3.63e-05 | 0.00233 |
| NiL-N (Levenberg-Marquardt) | cuda | 8x20 | 3 | 0 | budget 3 | 1.2e+03 | 1.2e+03 | 7.56e-07 | 0.000211 |
| NiL-N (library trust region, cross-check) | cpu | 64 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.00819 | 0.141 |
| NiL-N (library trust region, cross-check) | cpu | 256 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.000664 | 0.00984 |
| NiL-N (library trust region, cross-check) | cpu | 576 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.000114 | 0.00348 |
| NiL-N (library trust region, cross-check) | cpu | 1024 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 4.93e-05 | 0.004 |
| NiL-N (library trust region, cross-check) | cpu | 2500 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 7.34e-05 | 0.00697 |
| NiL-N (library trust region, cross-check) | cpu | 8x20 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 7.77e-05 | 0.00646 |

### Buckley-Leverett, gravity, the LiL-Q weight, 10000

| Method | Device | Size | Runs | Ended by a test | Other exits | Median time (s) | Median solver time (s) | Median L2 error | Median H^{2,1} error |
|---|---|---|---|---|---|---|---|---|---|
| LiL-Q | cpu | 64 | 1 | 1 | - | 0.0295 | 0.0295 | 0.0262 | 0.566 |
| LiL-Q | cpu | 256 | 1 | 1 | - | 0.348 | 0.348 | 0.00359 | 0.179 |
| LiL-Q | cpu | 576 | 1 | 1 | - | 1.21 | 1.21 | 0.000277 | 0.0506 |
| LiL-Q | cpu | 1024 | 1 | 1 | - | 4.53 | 4.53 | 2.76e-05 | 0.014 |
| LiL-Q | cpu | 1600 | 1 | 1 | - | 12.7 | 12.7 | 4.31e-06 | 0.00391 |
| LiL-Q | cpu | 2304 | 1 | 1 | - | 43.3 | 43.3 | 8.66e-07 | 0.00114 |
| LiL-Q | cpu | 3136 | 1 | 1 | - | 98.8 | 98.8 | 2.15e-07 | 0.000342 |
| LiL-Q | cpu | 4096 | 1 | 1 | - | 278 | 278 | 1.06e-07 | 0.000103 |
| LiL-Q, library solver (trf) | cpu | 64 | 1 | 1 | - | 0.861 | 0.857 | 0.0255 | 0.564 |
| LiL-Q, library solver (trf) | cpu | 256 | 1 | 1 | - | 1.09 | 1.07 | 0.00357 | 0.179 |
| LiL-Q, library solver (trf) | cpu | 576 | 1 | 1 | - | 2.91 | 2.84 | 0.000277 | 0.0506 |
| LiL-Q, library solver (trf) | cpu | 1024 | 1 | 1 | - | 9.44 | 9.25 | 2.76e-05 | 0.014 |
| LiL-Q, library solver (trf) | cpu | 1600 | 1 | 1 | - | 17 | 16.6 | 4.31e-06 | 0.00391 |
| LiL-Q, library solver (trf) | cpu | 2304 | 1 | 1 | - | 39.5 | 38.7 | 8.66e-07 | 0.00114 |
| LiL-N (L-BFGS) | cpu | 64 | 1 | 1 | - | 0.191 | 0.186 | 0.0255 | 0.564 |
| LiL-N (L-BFGS) | cpu | 256 | 1 | 1 | - | 0.915 | 0.895 | 0.00357 | 0.179 |
| LiL-N (L-BFGS) | cpu | 576 | 1 | 1 | - | 3.06 | 2.99 | 0.000281 | 0.0506 |
| LiL-N (L-BFGS) | cpu | 1024 | 1 | 1 | - | 12.2 | 12 | 2.94e-05 | 0.014 |
| LiL-N (L-BFGS) | cpu | 1600 | 1 | 1 | - | 26.1 | 25.6 | 3.25e-05 | 0.00392 |
| LiL-N (L-BFGS) | cpu | 2304 | 1 | 1 | - | 55.8 | 54.9 | 3.48e-05 | 0.00116 |
| NiL-N (L-BFGS) | cpu | 64 | 5 | 5 | - | 32.5 | 32.5 | 0.0301 | 0.503 |
| NiL-N (L-BFGS) | cpu | 256 | 5 | 5 | - | 170 | 170 | 0.00584 | 0.127 |
| NiL-N (L-BFGS) | cpu | 576 | 5 | 5 | - | 310 | 310 | 0.0125 | 0.173 |
| NiL-N (L-BFGS) | cpu | 1024 | 5 | 3 | budget 2 | 712 | 712 | 0.0117 | 0.18 |
| NiL-N (L-BFGS) | cpu | 2500 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.0245 | 0.314 |
| NiL-N (L-BFGS) | cpu | 8x20 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.0098 | 0.147 |
| NiL-N (L-BFGS) | cuda | 64 | 5 | 5 | - | 128 | 128 | 0.0174 | 0.528 |
| NiL-N (L-BFGS) | cuda | 256 | 5 | 5 | - | 448 | 448 | 0.0196 | 0.218 |
| NiL-N (L-BFGS) | cuda | 576 | 5 | 5 | - | 407 | 406 | 0.0143 | 0.194 |
| NiL-N (L-BFGS) | cuda | 1024 | 5 | 5 | - | 320 | 319 | 0.00972 | 0.146 |
| NiL-N (L-BFGS) | cuda | 2500 | 3 | 2 | budget 1 | 949 | 948 | 0.00715 | 0.106 |
| NiL-N (L-BFGS) | cuda | 8x20 | 3 | 3 | - | 701 | 701 | 0.000321 | 0.0165 |
| NiL-N (Adam, then L-BFGS) | cpu | 64 | 5 | 5 | - | 89.7 | 89.6 | 0.0123 | 0.234 |
| NiL-N (Adam, then L-BFGS) | cpu | 256 | 5 | 5 | - | 428 | 428 | 0.00611 | 0.183 |
| NiL-N (Adam, then L-BFGS) | cpu | 576 | 5 | 4 | budget 1 | 954 | 953 | 0.00914 | 0.136 |
| NiL-N (Adam, then L-BFGS) | cpu | 1024 | 5 | 0 | budget 5 | 1.2e+03 | 1.2e+03 | 0.00623 | 0.129 |
| NiL-N (Adam, then L-BFGS) | cpu | 2500 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.0299 | 0.312 |
| NiL-N (Adam, then L-BFGS) | cuda | 64 | 5 | 5 | - | 114 | 114 | 0.0198 | 0.424 |
| NiL-N (Adam, then L-BFGS) | cuda | 256 | 5 | 5 | - | 590 | 590 | 0.00376 | 0.116 |
| NiL-N (Adam, then L-BFGS) | cuda | 576 | 5 | 4 | budget 1 | 663 | 663 | 0.00499 | 0.135 |
| NiL-N (Adam, then L-BFGS) | cuda | 1024 | 5 | 4 | budget 1 | 981 | 981 | 0.00294 | 0.0823 |
| NiL-N (Adam, then L-BFGS) | cuda | 2500 | 3 | 1 | budget 2 | 1.2e+03 | 1.2e+03 | 0.00444 | 0.08 |
| NiL-N (Adam, then L-BFGS) | cuda | 8x20 | 3 | 3 | - | 557 | 557 | 0.000182 | 0.00864 |
| NiL-Q (L-BFGS) | cpu | 64 | 5 | 5 | - | 18.6 | 18.6 | 0.0264 | 0.453 |
| NiL-Q (L-BFGS) | cpu | 256 | 5 | 5 | - | 72 | 72 | 0.0194 | 0.323 |
| NiL-Q (L-BFGS) | cpu | 576 | 5 | 5 | - | 168 | 168 | 0.00637 | 0.196 |
| NiL-Q (L-BFGS) | cpu | 1024 | 5 | 5 | - | 461 | 460 | 0.00825 | 0.171 |
| NiL-Q (L-BFGS) | cuda | 64 | 5 | 5 | - | 35.4 | 35.4 | 0.0119 | 0.296 |
| NiL-Q (L-BFGS) | cuda | 256 | 5 | 5 | - | 122 | 122 | 0.0246 | 0.367 |
| NiL-Q (L-BFGS) | cuda | 576 | 5 | 5 | - | 171 | 171 | 0.0156 | 0.237 |
| NiL-Q (L-BFGS) | cuda | 1024 | 5 | 5 | - | 232 | 232 | 0.00837 | 0.15 |
| NiL-N (Levenberg-Marquardt) | cuda | 64 | 5 | 3 | budget 2 | 127 | 127 | 0.0183 | 6.12 |
| NiL-N (Levenberg-Marquardt) | cuda | 256 | 5 | 2 | budget 3 | 1.2e+03 | 1.2e+03 | 0.0031 | 0.0579 |
| NiL-N (Levenberg-Marquardt) | cuda | 576 | 5 | 4 | budget 1 | 79 | 79 | 0.000206 | 0.588 |
| NiL-N (Levenberg-Marquardt) | cuda | 1024 | 5 | 2 | budget 3 | 1.2e+03 | 1.2e+03 | 0.000254 | 0.0741 |
| NiL-N (Levenberg-Marquardt) | cuda | 2500 | 3 | 1 | budget 2 | 1.2e+03 | 1.2e+03 | 0.000148 | 0.00858 |
| NiL-N (Levenberg-Marquardt) | cuda | 8x20 | 3 | 2 | budget 1 | 301 | 301 | 0.000262 | 133 |
| NiL-N (library trust region, cross-check) | cpu | 64 | 1 | 1 | - | 239 | 239 | 0.00352 | 0.143 |
| NiL-N (library trust region, cross-check) | cpu | 256 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.00392 | 0.107 |
| NiL-N (library trust region, cross-check) | cpu | 576 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 3.63e-05 | 0.00252 |
| NiL-N (library trust region, cross-check) | cpu | 1024 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 6.87e-05 | 0.0029 |
| NiL-N (library trust region, cross-check) | cpu | 2500 | 1 | 0 | budget 1 | 1.21e+03 | 1.2e+03 | 8.59e-05 | 0.00704 |
| NiL-N (library trust region, cross-check) | cpu | 8x20 | 1 | 0 | budget 1 | 1.21e+03 | 1.2e+03 | 8.15e-05 | 0.0138 |

### Poisson-Boltzmann with inclusions, network weight 10

| Method | Device | Size | Runs | Ended by a test | Other exits | Median time (s) | Median solver time (s) | Median L2 error | Median H2 error |
|---|---|---|---|---|---|---|---|---|---|
| NiL-N (L-BFGS) | cpu | 100 | 5 | 5 | - | 85.5 | 85.1 | 0.00618 | 0.0186 |
| NiL-N (L-BFGS) | cpu | 225 | 5 | 5 | - | 127 | 127 | 0.00114 | 0.00725 |
| NiL-N (L-BFGS) | cpu | 400 | 5 | 5 | - | 130 | 130 | 0.00115 | 0.00754 |
| NiL-N (L-BFGS) | cpu | 625 | 5 | 5 | - | 164 | 164 | 0.000666 | 0.0052 |
| NiL-N (L-BFGS) | cpu | 2500 | 1 | 1 | - | 482 | 482 | 0.000563 | 0.0031 |
| NiL-N (L-BFGS) | cpu | 8x20 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.00433 | 0.0153 |
| NiL-N (L-BFGS) | cuda | 100 | 5 | 5 | - | 171 | 171 | 0.00601 | 0.0158 |
| NiL-N (L-BFGS) | cuda | 225 | 5 | 5 | - | 166 | 166 | 0.00108 | 0.00582 |
| NiL-N (L-BFGS) | cuda | 400 | 5 | 5 | - | 136 | 136 | 0.000906 | 0.00592 |
| NiL-N (L-BFGS) | cuda | 625 | 5 | 5 | - | 108 | 108 | 0.0008 | 0.00543 |
| NiL-N (L-BFGS) | cuda | 2500 | 3 | 3 | - | 88.7 | 88.3 | 0.000647 | 0.00544 |
| NiL-N (L-BFGS) | cuda | 8x20 | 3 | 3 | - | 210 | 210 | 0.000927 | 0.00406 |
| NiL-N (Adam, then L-BFGS) | cpu | 100 | 5 | 5 | - | 139 | 139 | 0.00482 | 0.0213 |
| NiL-N (Adam, then L-BFGS) | cpu | 225 | 5 | 5 | - | 146 | 146 | 0.000738 | 0.00528 |
| NiL-N (Adam, then L-BFGS) | cpu | 400 | 5 | 5 | - | 221 | 221 | 0.000572 | 0.00402 |
| NiL-N (Adam, then L-BFGS) | cpu | 625 | 5 | 5 | - | 274 | 274 | 0.000602 | 0.00406 |
| NiL-N (Adam, then L-BFGS) | cuda | 100 | 5 | 5 | - | 300 | 300 | 0.00495 | 0.021 |
| NiL-N (Adam, then L-BFGS) | cuda | 225 | 5 | 5 | - | 156 | 156 | 0.00076 | 0.00531 |
| NiL-N (Adam, then L-BFGS) | cuda | 400 | 5 | 5 | - | 121 | 121 | 0.000576 | 0.00395 |
| NiL-N (Adam, then L-BFGS) | cuda | 625 | 5 | 5 | - | 108 | 108 | 0.000527 | 0.00347 |
| NiL-N (Adam, then L-BFGS) | cuda | 2500 | 3 | 3 | - | 91.5 | 91.3 | 0.000433 | 0.0031 |
| NiL-N (Adam, then L-BFGS) | cuda | 8x20 | 3 | 3 | - | 198 | 198 | 0.000824 | 0.00304 |
| NiL-Q (L-BFGS) | cpu | 100 | 5 | 5 | - | 61.8 | 61.8 | 0.00643 | 0.0214 |
| NiL-Q (L-BFGS) | cpu | 225 | 5 | 5 | - | 121 | 121 | 0.00102 | 0.0058 |
| NiL-Q (L-BFGS) | cpu | 400 | 5 | 5 | - | 181 | 181 | 0.000754 | 0.00522 |
| NiL-Q (L-BFGS) | cpu | 625 | 5 | 5 | - | 187 | 187 | 0.000656 | 0.00423 |
| NiL-Q (L-BFGS) | cuda | 100 | 5 | 5 | - | 116 | 116 | 0.0133 | 0.0212 |
| NiL-Q (L-BFGS) | cuda | 225 | 5 | 5 | - | 202 | 202 | 0.000807 | 0.00512 |
| NiL-Q (L-BFGS) | cuda | 400 | 5 | 5 | - | 175 | 175 | 0.000685 | 0.00446 |
| NiL-Q (L-BFGS) | cuda | 625 | 5 | 5 | - | 145 | 145 | 0.000587 | 0.00381 |
| NiL-N (Levenberg-Marquardt) | cuda | 100 | 5 | 2 | budget 3 | 1.2e+03 | 1.2e+03 | 0.0111 | 0.033 |
| NiL-N (Levenberg-Marquardt) | cuda | 225 | 5 | 1 | budget 4 | 1.2e+03 | 1.2e+03 | 0.000245 | 0.00215 |
| NiL-N (Levenberg-Marquardt) | cuda | 400 | 5 | 1 | budget 4 | 1.2e+03 | 1.2e+03 | 0.000108 | 0.00158 |
| NiL-N (Levenberg-Marquardt) | cuda | 625 | 5 | 3 | budget 2 | 717 | 717 | 1.25e-05 | 0.000216 |
| NiL-N (Levenberg-Marquardt) | cuda | 2500 | 3 | 2 | budget 1 | 388 | 388 | 7.04e-08 | 3.48e-06 |
| NiL-N (Levenberg-Marquardt) | cuda | 8x20 | 3 | 0 | budget 3 | 1.2e+03 | 1.2e+03 | 8.5e-08 | 1.8e-06 |
| NiL-N (library trust region, cross-check) | cpu | 100 | 1 | 1 | - | 69.1 | 69 | 0.00818 | 0.037 |
| NiL-N (library trust region, cross-check) | cpu | 225 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 1.16e-05 | 0.000248 |
| NiL-N (library trust region, cross-check) | cpu | 400 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 9.54e-07 | 2.87e-05 |
| NiL-N (library trust region, cross-check) | cpu | 625 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 8.06e-07 | 1.84e-05 |
| NiL-N (library trust region, cross-check) | cpu | 2500 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 9.81e-06 | 0.000227 |
| NiL-N (library trust region, cross-check) | cpu | 8x20 | 1 | 0 | budget 1 | 1.21e+03 | 1.2e+03 | 0.00012 | 0.00109 |

### Poisson-Boltzmann with inclusions, the LiL-Q weight, 1000

| Method | Device | Size | Runs | Ended by a test | Other exits | Median time (s) | Median solver time (s) | Median L2 error | Median H2 error |
|---|---|---|---|---|---|---|---|---|---|
| LiL-Q | cpu | 100 | 1 | 1 | - | 0.0306 | 0.0306 | 0.0485 | 0.37 |
| LiL-Q | cpu | 196 | 1 | 1 | - | 0.144 | 0.144 | 0.00396 | 0.0704 |
| LiL-Q | cpu | 324 | 1 | 1 | - | 0.289 | 0.289 | 0.000345 | 0.00818 |
| LiL-Q | cpu | 484 | 1 | 1 | - | 0.738 | 0.738 | 1.89e-05 | 0.000754 |
| LiL-Q | cpu | 676 | 1 | 1 | - | 1.39 | 1.39 | 8.25e-07 | 3.73e-05 |
| LiL-Q | cpu | 900 | 1 | 1 | - | 2.7 | 2.7 | 1.9e-08 | 1.12e-06 |
| LiL-Q | cpu | 1156 | 1 | 1 | - | 4.71 | 4.71 | 1.75e-10 | 1.67e-08 |
| LiL-Q | cpu | 1444 | 1 | 1 | - | 8.43 | 8.43 | 3.04e-12 | 1.79e-10 |
| LiL-Q | cpu | 1764 | 1 | 1 | - | 19.5 | 19.5 | 6.46e-14 | 5.15e-12 |
| LiL-Q, library solver (trf) | cpu | 100 | 1 | 1 | - | 0.299 | 0.295 | 0.0485 | 0.37 |
| LiL-Q, library solver (trf) | cpu | 196 | 1 | 1 | - | 1.15 | 1.14 | 0.00396 | 0.0704 |
| LiL-Q, library solver (trf) | cpu | 324 | 1 | 1 | - | 2.78 | 2.74 | 0.000345 | 0.00818 |
| LiL-Q, library solver (trf) | cpu | 484 | 1 | 1 | - | 1.17 | 1.13 | 1.94e-05 | 0.000529 |
| LiL-Q, library solver (trf) | cpu | 676 | 1 | 1 | - | 1.66 | 1.6 | 8.34e-07 | 3.14e-05 |
| LiL-Q, library solver (trf) | cpu | 900 | 1 | 1 | - | 3.63 | 3.54 | 1.9e-08 | 1.1e-06 |
| LiL-N (L-BFGS) | cpu | 100 | 1 | 1 | - | 30.2 | 30.2 | 0.0487 | 0.367 |
| LiL-N (L-BFGS) | cpu | 196 | 1 | 1 | - | 366 | 366 | 0.00403 | 0.0655 |
| LiL-N (L-BFGS) | cpu | 324 | 1 | 1 | - | 31.6 | 31.6 | 0.000375 | 0.00686 |
| LiL-N (L-BFGS) | cpu | 484 | 1 | 1 | - | 14.9 | 14.8 | 2.89e-05 | 0.00114 |
| LiL-N (L-BFGS) | cpu | 676 | 1 | 1 | - | 19.6 | 19.5 | 2.11e-05 | 0.00161 |
| LiL-N (L-BFGS) | cpu | 900 | 1 | 1 | - | 42.6 | 42.5 | 2.72e-05 | 0.00307 |
| NiL-N (L-BFGS) | cpu | 100 | 5 | 5 | - | 109 | 109 | 0.00208 | 0.0199 |
| NiL-N (L-BFGS) | cpu | 225 | 5 | 5 | - | 174 | 174 | 0.00014 | 0.00235 |
| NiL-N (L-BFGS) | cpu | 400 | 5 | 5 | - | 237 | 236 | 9.43e-05 | 0.00174 |
| NiL-N (L-BFGS) | cpu | 625 | 5 | 5 | - | 271 | 271 | 7.88e-05 | 0.00149 |
| NiL-N (L-BFGS) | cpu | 2500 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 9.28e-05 | 0.00179 |
| NiL-N (L-BFGS) | cpu | 8x20 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 0.000449 | 0.00465 |
| NiL-N (L-BFGS) | cuda | 100 | 5 | 5 | - | 191 | 191 | 0.00155 | 0.0151 |
| NiL-N (L-BFGS) | cuda | 225 | 5 | 5 | - | 264 | 263 | 0.000163 | 0.00257 |
| NiL-N (L-BFGS) | cuda | 400 | 5 | 5 | - | 210 | 210 | 0.000108 | 0.00181 |
| NiL-N (L-BFGS) | cuda | 625 | 5 | 5 | - | 174 | 174 | 9.05e-05 | 0.00155 |
| NiL-N (L-BFGS) | cuda | 2500 | 3 | 3 | - | 156 | 155 | 6.38e-05 | 0.00119 |
| NiL-N (L-BFGS) | cuda | 8x20 | 3 | 3 | - | 242 | 242 | 0.000158 | 0.00191 |
| NiL-N (Adam, then L-BFGS) | cpu | 100 | 5 | 5 | - | 174 | 174 | 0.000548 | 0.00664 |
| NiL-N (Adam, then L-BFGS) | cpu | 225 | 5 | 5 | - | 183 | 183 | 0.000113 | 0.00189 |
| NiL-N (Adam, then L-BFGS) | cpu | 400 | 5 | 5 | - | 289 | 288 | 9.09e-05 | 0.00159 |
| NiL-N (Adam, then L-BFGS) | cpu | 625 | 5 | 5 | - | 360 | 360 | 6.21e-05 | 0.00116 |
| NiL-N (Adam, then L-BFGS) | cuda | 100 | 5 | 5 | - | 341 | 341 | 0.000511 | 0.00665 |
| NiL-N (Adam, then L-BFGS) | cuda | 225 | 5 | 5 | - | 221 | 221 | 0.000111 | 0.00183 |
| NiL-N (Adam, then L-BFGS) | cuda | 400 | 5 | 5 | - | 178 | 178 | 7.29e-05 | 0.00133 |
| NiL-N (Adam, then L-BFGS) | cuda | 625 | 5 | 5 | - | 150 | 148 | 6.58e-05 | 0.00123 |
| NiL-N (Adam, then L-BFGS) | cuda | 2500 | 3 | 3 | - | 164 | 164 | 6.51e-05 | 0.00132 |
| NiL-N (Adam, then L-BFGS) | cuda | 8x20 | 3 | 3 | - | 246 | 244 | 7.28e-05 | 0.000986 |
| NiL-Q (L-BFGS) | cpu | 100 | 5 | 5 | - | 83.1 | 83.1 | 0.00191 | 0.0188 |
| NiL-Q (L-BFGS) | cpu | 225 | 5 | 5 | - | 177 | 177 | 0.000164 | 0.00262 |
| NiL-Q (L-BFGS) | cpu | 400 | 5 | 5 | - | 231 | 231 | 8.59e-05 | 0.00158 |
| NiL-Q (L-BFGS) | cpu | 625 | 5 | 5 | - | 336 | 336 | 7.88e-05 | 0.00133 |
| NiL-Q (L-BFGS) | cuda | 100 | 5 | 5 | - | 159 | 159 | 0.00142 | 0.0149 |
| NiL-Q (L-BFGS) | cuda | 225 | 5 | 5 | - | 212 | 212 | 0.000215 | 0.00314 |
| NiL-Q (L-BFGS) | cuda | 400 | 5 | 5 | - | 224 | 224 | 8.94e-05 | 0.0016 |
| NiL-Q (L-BFGS) | cuda | 625 | 5 | 5 | - | 206 | 206 | 8.64e-05 | 0.00163 |
| NiL-N (Levenberg-Marquardt) | cuda | 100 | 5 | 3 | budget 2 | 147 | 147 | 0.000906 | 0.025 |
| NiL-N (Levenberg-Marquardt) | cuda | 225 | 5 | 0 | budget 5 | 1.2e+03 | 1.2e+03 | 1.75e-06 | 6.28e-05 |
| NiL-N (Levenberg-Marquardt) | cuda | 400 | 5 | 2 | budget 3 | 1.2e+03 | 1.2e+03 | 9.45e-05 | 0.00209 |
| NiL-N (Levenberg-Marquardt) | cuda | 625 | 5 | 3 | budget 2 | 1.13e+03 | 1.13e+03 | 1.32e-05 | 0.000544 |
| NiL-N (Levenberg-Marquardt) | cuda | 2500 | 3 | 2 | budget 1 | 327 | 326 | 5.75e-08 | 3.08e-06 |
| NiL-N (Levenberg-Marquardt) | cuda | 8x20 | 3 | 0 | budget 3 | 1.2e+03 | 1.2e+03 | 1.57e-08 | 6.99e-07 |
| NiL-N (library trust region, cross-check) | cpu | 100 | 1 | 1 | - | 167 | 167 | 0.00091 | 0.0104 |
| NiL-N (library trust region, cross-check) | cpu | 225 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 1.15e-06 | 4.09e-05 |
| NiL-N (library trust region, cross-check) | cpu | 400 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 2.26e-07 | 9.61e-06 |
| NiL-N (library trust region, cross-check) | cpu | 625 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 1.71e-07 | 6.79e-06 |
| NiL-N (library trust region, cross-check) | cpu | 2500 | 1 | 0 | budget 1 | 1.21e+03 | 1.21e+03 | 2.84e-06 | 0.000112 |
| NiL-N (library trust region, cross-check) | cpu | 8x20 | 1 | 0 | budget 1 | 1.2e+03 | 1.2e+03 | 1.02e-05 | 0.000161 |

Times: with setup (and pretraining and the Adam steps, networks) and of the solver alone; medians over the seeds. Errors: relative, at the exit. LiL-Q: the delivered runs 8.3 reuses, timed to the rule by the paper protocol (median of three, setup not timed).

### Poisson-Boltzmann, one hidden layer on the random features (8.4), boundary weight 1,000

| m | Method | Device | Runs | Ended by a test | Other exits | Median time (s) | Median solver time (s) | Median L2 error | Median H2 error |
|---|---|---|---|---|---|---|---|---|---|
| 100 | LiL-Q on the random features (item 4b, re-timed) | cpu | 3 | 3 | - | 0.0366 | 0.0366 | 0.0166 | 0.159 |
| 100 | NiL-N (L-BFGS), one hidden layer on the random features | cpu | 3 | 3 | - | 81.2 | 81.2 | 9.82e-05 | 0.00224 |
| 100 | NiL-N (L-BFGS), one hidden layer on the random features | cuda | 3 | 3 | - | 148 | 148 | 9.55e-05 | 0.00231 |
| 100 | NiL-N (Adam, then L-BFGS), one hidden layer on the random features | cpu | 3 | 3 | - | 125 | 125 | 7.19e-05 | 0.00187 |
| 100 | NiL-N (Adam, then L-BFGS), one hidden layer on the random features | cuda | 3 | 3 | - | 172 | 172 | 6.94e-05 | 0.00193 |
| 100 | NiL-N (Levenberg-Marquardt), one hidden layer on the random features | cuda | 3 | 1 | budget 2 | 1.2e+03 | 1.2e+03 | 4.04e-06 | 0.00413 |
| 200 | LiL-Q on the random features (item 4b, re-timed) | cpu | 3 | 3 | - | 0.16 | 0.16 | 0.0008 | 0.0177 |
| 200 | NiL-N (L-BFGS), one hidden layer on the random features | cpu | 3 | 3 | - | 90.7 | 90.7 | 6.31e-05 | 0.00183 |
| 200 | NiL-N (L-BFGS), one hidden layer on the random features | cuda | 3 | 3 | - | 125 | 125 | 5.72e-05 | 0.00159 |
| 200 | NiL-N (Adam, then L-BFGS), one hidden layer on the random features | cpu | 3 | 3 | - | 116 | 116 | 6.96e-05 | 0.00179 |
| 200 | NiL-N (Adam, then L-BFGS), one hidden layer on the random features | cuda | 3 | 3 | - | 144 | 143 | 6.63e-05 | 0.00173 |
| 200 | NiL-N (Levenberg-Marquardt), one hidden layer on the random features | cuda | 3 | 3 | - | 44.5 | 44.5 | 8.83e-08 | 6.87e-06 |
| 400 | LiL-Q on the random features (item 4b, re-timed) | cpu | 3 | 3 | - | 0.525 | 0.525 | 1.03e-05 | 0.000403 |
| 400 | NiL-N (L-BFGS), one hidden layer on the random features | cpu | 3 | 3 | - | 126 | 126 | 5.65e-05 | 0.00143 |
| 400 | NiL-N (L-BFGS), one hidden layer on the random features | cuda | 3 | 3 | - | 105 | 105 | 6.07e-05 | 0.00144 |
| 400 | NiL-N (Adam, then L-BFGS), one hidden layer on the random features | cpu | 3 | 3 | - | 233 | 233 | 5.68e-05 | 0.00141 |
| 400 | NiL-N (Adam, then L-BFGS), one hidden layer on the random features | cuda | 3 | 3 | - | 120 | 120 | 4.83e-05 | 0.00138 |
| 400 | NiL-N (Levenberg-Marquardt), one hidden layer on the random features | cuda | 3 | 2 | budget 1 | 131 | 131 | 3.06e-07 | 3.52e-05 |
| 800 | LiL-Q on the random features (item 4b, re-timed) | cpu | 3 | 3 | - | 2.86 | 2.86 | 2.06e-08 | 1.59e-06 |
| 800 | NiL-N (L-BFGS), one hidden layer on the random features | cpu | 3 | 3 | - | 508 | 508 | 4.58e-05 | 0.00135 |
| 800 | NiL-N (L-BFGS), one hidden layer on the random features | cuda | 3 | 3 | - | 114 | 114 | 5.08e-05 | 0.0014 |
| 800 | NiL-N (Adam, then L-BFGS), one hidden layer on the random features | cpu | 3 | 3 | - | 745 | 745 | 4.18e-05 | 0.00113 |
| 800 | NiL-N (Adam, then L-BFGS), one hidden layer on the random features | cuda | 3 | 3 | - | 110 | 110 | 3.83e-05 | 0.00106 |
| 800 | NiL-N (Levenberg-Marquardt), one hidden layer on the random features | cuda | 3 | 3 | - | 66.8 | 66.2 | 1.4e-08 | 1.01e-06 |

Medians over the draws 0, 1, 2. LiL-Q: the item 4b run in the frozen space of the same draw, re-timed (the system built inside the timed region); its errors are the re-timed iterate's.
