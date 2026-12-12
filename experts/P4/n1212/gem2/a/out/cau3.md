# Câu hỏi 3 + M6 nhánh A — mối xoá vi bị sót KHÔNG có đề cử ±0,5 s (nền W45)

| nền | xoá sót | không đề cử | phẳng (không cực đại ±0,5 s) | hạng ≤ K (NMS khác dinh) | K+1..K+4 | K+5..K+10 | > K+10 | cross-fade > 5 ms |
|---|---|---|---|---|---|---|---|---|
| vft4v | 242 | 129 | 106 | 0 | 23 | 0 | 0 | 0.58 |
| vft4vs1 | 243 | 118 | 105 | 0 | 13 | 0 | 0 | 0.64 |
| vft4vs2 | 240 | 113 | 97 | 0 | 16 | 0 | 0 | 0.65 |

Phủ thêm theo số đỉnh nới / tệp (TB 3 nền): +1: 13.3, +2: 17.3, +4: 17.3, +6: 17.3, +8: 17.3, +10: 17.3

**M6 A cổng #600: phủ thêm ≥ 25 với ≤ 4 cửa sổ thêm / tệp: 17.3 ⇒ TRƯỢT**
(script `run_part_a_proposal_audit`: hit_rank ≤ K + 4; K = số đỉnh sau NMS có c0 ≥ 0,02; phần đỉnh cross-fade không có trong script, không tính)
