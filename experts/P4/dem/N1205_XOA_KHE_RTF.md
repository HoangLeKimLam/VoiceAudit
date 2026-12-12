# N1205 xoá vi — RTF căn chỉnh CTC (wav2vec2-base-vietnamese-250h), CPU 4 luồng

Âm thanh 300 s (nối tệp natvi), khúc 30 s. Tải máy lúc đo (loadavg): ['38.57', '36.14', '37.58'] / 40 nhân — máy chung đang tải nặng nên số này BI QUAN so với máy rỗng của P0.

| bản | giây | RTF |
|---|---|---|
| fp32 | 93.6 | 0.3119 |
| int8 động | 60.0 | 0.2001 |
