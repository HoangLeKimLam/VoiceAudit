# Phân tích chia nhỏ (disaggregated) — `p3_v5`

## Theo nguồn dữ liệu

| bộ | nhãn | nguồn | đúng | n | tỉ lệ |
|---|---|---|---:|---:|---:|
| v6naten | 01_that | ami | 49 | 49 | 1.000 |
| v6naten | 01_that | edacc | 166 | 182 | 0.912 |
| v6naten | 01_that | voxp | 389 | 392 | 0.992 |
| v6naten | 02 | ami | 128 | 158 | 0.810 |
| v6naten | 02 | edacc | 374 | 501 | 0.747 |
| v6naten | 02 | voxp | 724 | 845 | 0.857 |
| v6naten | 03 | ami | 113 | 186 | 0.608 |
| v6naten | 03 | edacc | 319 | 582 | 0.548 |
| v6naten | 03 | voxp | 451 | 742 | 0.608 |
| v6natvi | 01_that | celeb | 231 | 241 | 0.959 |
| v6natvi | 01_that | vox | 75 | 76 | 0.987 |
| v6natvi | 01_that | vsasv | 192 | 193 | 0.995 |
| v6natvi | 01_that | vss | 278 | 314 | 0.885 |
| v6natvi | 02 | celeb | 413 | 635 | 0.650 |
| v6natvi | 02 | vox | 188 | 291 | 0.646 |
| v6natvi | 02 | vsasv | 214 | 255 | 0.839 |
| v6natvi | 02 | vss | 478 | 731 | 0.654 |
| v6natvi | 03 | celeb | 220 | 814 | 0.270 |
| v6natvi | 03 | vox | 187 | 548 | 0.341 |
| v6natvi | 03 | vss | 436 | 949 | 0.459 |

## Theo từng fold (0..4)

| bộ | nhãn | fold | đúng | n | tỉ lệ |
|---|---|---:|---:|---:|---:|
| v6naten | 01_that | 0 | 134 | 138 | 0.971 |
| v6naten | 01_that | 1 | 107 | 109 | 0.982 |
| v6naten | 01_that | 2 | 118 | 119 | 0.992 |
| v6naten | 01_that | 3 | 138 | 142 | 0.972 |
| v6naten | 01_that | 4 | 107 | 115 | 0.930 |
| v6naten | 02 | 0 | 312 | 367 | 0.850 |
| v6naten | 02 | 1 | 182 | 222 | 0.820 |
| v6naten | 02 | 2 | 251 | 301 | 0.834 |
| v6naten | 02 | 3 | 275 | 346 | 0.795 |
| v6naten | 02 | 4 | 206 | 268 | 0.769 |
| v6naten | 03 | 0 | 166 | 306 | 0.542 |
| v6naten | 03 | 1 | 170 | 252 | 0.675 |
| v6naten | 03 | 2 | 156 | 300 | 0.520 |
| v6naten | 03 | 3 | 211 | 361 | 0.584 |
| v6naten | 03 | 4 | 180 | 291 | 0.619 |
| v6natvi | 01_that | 0 | 404 | 443 | 0.912 |
| v6natvi | 01_that | 1 | 55 | 55 | 1.000 |
| v6natvi | 01_that | 2 | 127 | 127 | 1.000 |
| v6natvi | 01_that | 3 | 68 | 72 | 0.944 |
| v6natvi | 01_that | 4 | 122 | 127 | 0.961 |
| v6natvi | 02 | 0 | 718 | 1071 | 0.670 |
| v6natvi | 02 | 1 | 144 | 205 | 0.702 |
| v6natvi | 02 | 2 | 193 | 254 | 0.760 |
| v6natvi | 02 | 3 | 128 | 226 | 0.566 |
| v6natvi | 02 | 4 | 110 | 156 | 0.705 |
| v6natvi | 03 | 0 | 551 | 1343 | 0.410 |
| v6natvi | 03 | 1 | 74 | 273 | 0.271 |
| v6natvi | 03 | 2 | 83 | 243 | 0.342 |
| v6natvi | 03 | 3 | 55 | 212 | 0.259 |
| v6natvi | 03 | 4 | 80 | 240 | 0.333 |
