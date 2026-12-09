# Phân tích chia nhỏ (disaggregated) — `p3_v4`

## Theo nguồn dữ liệu

| bộ | nhãn | nguồn | đúng | n | tỉ lệ |
|---|---|---|---:|---:|---:|
| v6naten | 01_that | ami | 52 | 53 | 0.981 |
| v6naten | 01_that | edacc | 172 | 192 | 0.896 |
| v6naten | 01_that | voxp | 412 | 415 | 0.993 |
| v6naten | 02 | ami | 121 | 154 | 0.786 |
| v6naten | 02 | edacc | 361 | 491 | 0.735 |
| v6naten | 02 | voxp | 679 | 822 | 0.826 |
| v6naten | 03 | ami | 113 | 186 | 0.608 |
| v6naten | 03 | edacc | 324 | 582 | 0.557 |
| v6naten | 03 | voxp | 456 | 742 | 0.615 |
| v6natvi | 01_that | celeb | 257 | 266 | 0.966 |
| v6natvi | 01_that | vox | 105 | 111 | 0.946 |
| v6natvi | 01_that | vsasv | 191 | 193 | 0.990 |
| v6natvi | 01_that | vss | 310 | 354 | 0.876 |
| v6natvi | 02 | celeb | 339 | 610 | 0.556 |
| v6natvi | 02 | vox | 127 | 256 | 0.496 |
| v6natvi | 02 | vsasv | 214 | 255 | 0.839 |
| v6natvi | 02 | vss | 442 | 691 | 0.640 |
| v6natvi | 03 | celeb | 223 | 814 | 0.274 |
| v6natvi | 03 | vox | 187 | 548 | 0.341 |
| v6natvi | 03 | vss | 456 | 949 | 0.481 |

## Theo từng fold (0..4)

| bộ | nhãn | fold | đúng | n | tỉ lệ |
|---|---|---:|---:|---:|---:|
| v6naten | 01_that | 0 | 144 | 148 | 0.973 |
| v6naten | 01_that | 1 | 111 | 114 | 0.974 |
| v6naten | 01_that | 2 | 126 | 128 | 0.984 |
| v6naten | 01_that | 3 | 144 | 149 | 0.966 |
| v6naten | 01_that | 4 | 111 | 121 | 0.917 |
| v6naten | 02 | 0 | 293 | 357 | 0.821 |
| v6naten | 02 | 1 | 176 | 217 | 0.811 |
| v6naten | 02 | 2 | 232 | 292 | 0.795 |
| v6naten | 02 | 3 | 260 | 339 | 0.767 |
| v6naten | 02 | 4 | 200 | 262 | 0.763 |
| v6naten | 03 | 0 | 167 | 306 | 0.546 |
| v6naten | 03 | 1 | 176 | 252 | 0.698 |
| v6naten | 03 | 2 | 156 | 300 | 0.520 |
| v6naten | 03 | 3 | 212 | 361 | 0.587 |
| v6naten | 03 | 4 | 182 | 291 | 0.625 |
| v6natvi | 01_that | 0 | 450 | 500 | 0.900 |
| v6natvi | 01_that | 1 | 66 | 66 | 1.000 |
| v6natvi | 01_that | 2 | 139 | 139 | 1.000 |
| v6natvi | 01_that | 3 | 77 | 80 | 0.963 |
| v6natvi | 01_that | 4 | 131 | 139 | 0.942 |
| v6natvi | 02 | 0 | 657 | 1014 | 0.648 |
| v6natvi | 02 | 1 | 126 | 194 | 0.649 |
| v6natvi | 02 | 2 | 163 | 242 | 0.674 |
| v6natvi | 02 | 3 | 94 | 218 | 0.431 |
| v6natvi | 02 | 4 | 82 | 144 | 0.569 |
| v6natvi | 03 | 0 | 575 | 1343 | 0.428 |
| v6natvi | 03 | 1 | 75 | 273 | 0.275 |
| v6natvi | 03 | 2 | 80 | 243 | 0.329 |
| v6natvi | 03 | 3 | 54 | 212 | 0.255 |
| v6natvi | 03 | 4 | 82 | 240 | 0.342 |
