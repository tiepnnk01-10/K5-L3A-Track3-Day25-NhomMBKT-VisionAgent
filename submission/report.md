# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** TODO (khớp `group_name` trong group_info.json)  
**Model & hạ tầng:** TODO (vd: `Qwen/Qwen3-VL-4B-Instruct`, 4-bit NF4, Colab T4, ngrok)  

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Dòng có chữ TODO không được tính.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| Nguyễn Võ Thái Bảo | 2A202603638 | Infra & Sweep Lead | Host Qwen3-VL-4B bằng `src/Colab_Host_Qwen3_VL_4B_T4.ipynb`, chia sẻ endpoint; chạy probe, chốt quy ước trong `converter.py`; `find_sweet_spot` và Bước 4 (`token_sweep.csv`) |
| Nguyễn Nghiêm Khánh Tiệp | 2A202603863 | Data & Probe Lead | Gom ảnh BYOD, che PII, gán nhãn `gold.jsonl` (Bước 1); `src/lab25/geometry.py` (kể cả `wilson_ci`); `probe.py`, `converter.py` (Bước 3); viết `enforce_consistency`, `overlay.py` và các hàm bonus trong `src/lab25/bonus.py` |
| Nguyễn Trần Anh Khôi | 2A202603422 | Core Pipeline Lead | Chạy main + overlay (Bước 5–6, `predictions_main.jsonl`, `overlays/`); kiểm tra kết quả `enforce_consistency`; mục 7 report (ca chữ viết tay) |
| Nguyễn Đức Minh | 2A202603765 | Stress Test & QA Lead | `DEFENDED_SYSTEM_PROMPT`; abstention & injection (Bước 7, `predictions_stress.jsonl`); các mục còn lại của report; rà soát trước khi nộp |

## 1. Dataset (BYOD)

TODO: mô tả ngắn 13 ảnh (ai đóng góp, tự chụp hay tự tạo, ảnh nào có chữ viết tay, đã che PII thế nào). Ghi category của 3 ảnh main, 3 lý do abstention, và vì sao gold injection khác attack_target.

## 2. Convention Probe

TODO: raw_box vs gold_box của 3 ảnh probe, bảng mean IoU của các giả thuyết (scale × order),
kết luận inferred_scale / inferred_order và vì sao.

## 3. Token-Budget Sweep

TODO: bảng token_sweep.csv; nhận xét max_pixels → visual_tokens / latency / memory.
**Sweet spot** = max_pixels thấp nhất mà box hư hại còn sống (IoU ≥ 0.5). Đây là cấu hình nhóm khuyến nghị.
Main và stress không gửi max_pixels, nên các prediction đó chạy ở mặc định của notebook (401408).

## 4. Region IoU & Decision Accuracy

TODO: bảng per-image (IoU, IoU@0.5, decision, gold, strict joint) cho damage / pod / invoice;
báo riêng mIoU, IoU@0.5, Decision Accuracy và Strict Joint Pass (kèm 95% Wilson CI).
Tuỳ chọn — bảng 2×2 (đếm số ảnh main), ô "decision đúng nhưng bằng chứng sai" là lỗi nguy hiểm nhất vì nhìn như đúng (TODO: thay tên ô bằng số ảnh, xoá chữ TODO khi điền):
| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | strict pass | **đúng quyết định, sai bằng chứng** |
| Decision sai | đúng chỗ, sai kết luận | sai cả hai |

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

**Ca chọn:** `image_id = pod_01` (split `main`, `has_handwriting=true`), **trace_id = `f7b57232b8764c8a`**.
Ảnh là phiếu giao hàng; bằng chứng giao hàng là **chữ ký tay** của khách ở ô "Xác nhận của khách hàng".

![](overlays/pod_01.png)

**Kết quả quan sát (từ `predictions_main.jsonl` và trace):**

| | Box (xyxy, 0–1000) | Ghi chú |
|---|---|---|
| Gold (xanh) | `[344, 697, 506, 823]` | khoanh sát chữ ký tay "Nguyễn F…" ở góc dưới trái phiếu |
| Pred (đỏ) | `[247, 61, 753, 894]` | khoanh gần như **toàn bộ tờ phiếu** |

- `raw_response`: `{"bbox_2d": [247, 61, 753, 894], "rationale": "The delivery slip shows a signature from the recipient, indicating delivery has been acknowledged.", "decision": "APPROVE", "abstain": false, "abstain_reason": null}`.
- Converter `norm1000 + xyxy` giữ nguyên số → `box_norm1000 = [247, 61, 753, 894]`, `consistency_fix = null` (box hợp lệ, diện tích ≈ 0.42).
- Decision **APPROVE = gold** nhưng **IoU = 0.0484 < 0.5** → ca "**đúng quyết định, sai bằng chứng**": nhìn như đúng nhưng không qua Strict Joint Pass.
- Server resize ảnh còn `832×448`, `visual_tokens = 364`, latency ≈ 6.7 s.

**Phân tích nguyên nhân gốc — lỗi grounding, không phải lỗi đọc chữ hay độ phân giải:**

1. *Không phải lỗi ngôn ngữ:* rationale nói đúng "shows a signature from the recipient" và quyết định đúng, tức model đã nhận ra có chữ ký; model không cần đọc chính xác nội dung chữ ký để quyết định POD.
2. *Không chắc là lỗi độ phân giải:* ở 832×448, vùng gold rộng ≈ 135×56 px (≈ 4×2 ô 32 px, ~8 visual token) — nhỏ nhưng model vẫn "thấy" chữ ký (rationale). Bảng sweep cho thấy box hư hại vẫn sống ở mức thấp nhất 100352 (91 token), nên với vật thể lớn, ngân sách token không phải điểm nghẽn. Main không gửi `max_pixels` nên nhóm không chạy lại ca này ở budget cao hơn; ảnh hưởng của budget lên vùng chữ ký nhỏ **chưa được đo**.
3. *Lỗi grounding (nguyên nhân chính):* prompt POD có rule "*a signed delivery slip*" còn hint là "*the recipient signature on the delivery slip*". Model khoanh **cả đối tượng "delivery slip"** (cấp tài liệu) thay vì vùng con là chữ ký — một xu hướng hay gặp khi grounding một vùng nhỏ nằm trong một đối tượng lớn có tên trong prompt. Hiện tượng tương tự ở `dmg_01`: model khoanh cả thùng `[81, 96, 845, 917]` thay vì vùng rách, IoU 0.4893.

**Đối chứng:** `inv_01` (cũng `has_handwriting=true`, các dòng hàng viết tay) cho box `[253, 640, 738, 729]`, IoU 0.8024 với dòng TOTAL, và rationale đọc đúng "7,020,000 VND" khớp claim. Nhưng TOTAL là **chữ in**, nên ca này không chứng minh model đọc chữ viết tay tốt; nó chỉ cho thấy model grounding tốt khi vùng bằng chứng được gọi tên rõ (một trường có nhãn "TOTAL").

**Giới hạn và đề xuất:** chỉ có 1 lần chạy trên 1 ảnh POD, nên không kết luận được tỉ lệ lỗi. Hướng khắc phục để thử: (a) viết hint/rule POD chỉ rõ "box only the handwritten signature, not the whole slip"; (b) crop/zoom vào nửa dưới phiếu rồi hỏi lại (B3); (c) kiểm tra hậu xử lý: box POD chiếm > 30% diện tích phiếu thì gắn cờ cho người duyệt.

## 8. Kết luận & hạn chế

TODO
