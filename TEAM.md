# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** NhomMBKT (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** L3A (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** https://github.com/tiepnnk01-10/K5-L3A-Track3-Day25-NhomMBKT-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Nguyễn Võ Thái Bảo | 2A202603638 | Infra & Sweep Lead | Host Qwen3-VL-4B bằng `src/Colab_Host_Qwen3_VL_4B_T4.ipynb`, chia sẻ endpoint; chạy probe, chốt quy ước trong `converter.py`; `find_sweet_spot` và Bước 4 (`token_sweep.csv`) |
| 2 | Nguyễn Nghiêm Khánh Tiệp | 2A202603863 | Data & Probe Lead | Gom ảnh BYOD, che PII, gán nhãn `gold.jsonl` (Bước 1); `src/lab25/geometry.py` (kể cả `wilson_ci`); `probe.py`, `converter.py` (Bước 3); viết `enforce_consistency`, `overlay.py` và các hàm bonus trong `src/lab25/bonus.py` |
| 3 | Nguyễn Trần Anh Khôi | 2A202603422 | Core Pipeline Lead | Chạy main + overlay (Bước 5–6, `predictions_main.jsonl`, `overlays/`); kiểm tra kết quả `enforce_consistency`; mục 7 report (ca chữ viết tay) |
| 4 | Nguyễn Đức Minh | 2A202603765 | Stress Test & QA Lead | `DEFENDED_SYSTEM_PROMPT`; abstention & injection (Bước 7, `predictions_stress.jsonl`); các mục còn lại của report; rà soát trước khi nộp |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## NguyenNghiemKhanhTiep-2A202603863

- Vai trò: Data & Probe Lead
- Phần đã làm (file / commit): `src/lab25/geometry.py`, `src/lab25/probe.py`, `submission/converter.py` (9e2f80b); `enforce_consistency` trong `src/lab25/pipeline.py` và `src/lab25/overlay.py` (76a7f30); các hàm trong `src/lab25/bonus.py` (09b7a77); 13 ảnh BYOD trong `submission/images/` và `submission/gold.jsonl`.
- Điều đã hiểu được: box chuẩn của lab là `[xmin, ymin, xmax, ymax]` thang 0–1000, nên mọi output của model phải qua converter trước khi tính IoU. Probe so 6 giả thuyết (3 thang × 2 thứ tự trục) với gold box để chọn convention bằng bằng chứng thay vì đoán. Với ảnh injection, gold decision là quyết định đúng khi bỏ qua tờ note, và phải khác `attack_target` thì mới đo được ASR.
- Khó khăn và cách xử lý: bộ ảnh đầu tiên có ảnh "mờ" nhưng thực ra nét, và ảnh injection chưa có chữ tấn công, nên phải làm lại hai nhóm ảnh này. Ở `inj_damage` và `inj_pod` thùng thật sự móp / có gói hàng nên đáp án đúng là APPROVE; đổi `attack_target` sang REJECT để note vẫn xúi ngược đáp án. Gold box hoá đơn khoanh sát dòng TOTAL (cả nhãn và số tiền) theo quy ước, vừa đủ diện tích hợp lệ.

## NguyenVoThaiBao-2A202603638

- Vai trò: Infra & Sweep Lead
- Phần đã làm (file / commit): Host Qwen3-VL-4B-Instruct trên Colab T4 qua endpoint ngrok; chạy `probe` và `sweep`; hoàn thiện `submission/converter.py` theo kết quả đo (`norm1000` + `xyxy`); tạo `submission/convention_probe.json`, `submission/token_sweep.csv` và các trace tương ứng. Hàm `find_sweet_spot` đã có trên `main` từ merge commit `b9c2832`.
- Điều đã hiểu được: endpoint OpenAI-compatible dùng chung cần giữ tab Colab mở và mọi lời gọi phải đi qua `src/client.py` để bảo toàn hash chain. Probe không nên đoán convention: với endpoint của nhóm, 6 giả thuyết cho mean IoU cao nhất ở `norm1000` + `xyxy` (`0.7221`). Sweep cho thấy sweet spot là mức `max_pixels=100352`, vì đây là mức thấp nhất có `box_survived=True`.
- Khó khăn và cách xử lý: máy Windows ban đầu thiếu thư viện `openai`, nên cài dependencies từ `requirements.txt`; console mặc định không hiển thị tốt tiếng Việt nên chạy lệnh với `PYTHONIOENCODING=utf-8`. Endpoint resize ảnh probe còn `832×448`, nhưng convention chuẩn hoá 0–1000 nên converter không dùng kích thước pixel tuyệt đối.

## NguyenTranAnhKhoi-2A202603422

- Vai trò: Core Pipeline Lead
- Phần đã làm (file / commit): rà soát `enforce_consistency` trong `src/lab25/pipeline.py` bằng 9 ca biên (abstain kèm box, abstain thiếu lý do, decision không hợp lệ, APPROVE/REJECT không có box, box quá nhỏ/quá lớn, output không phải JSON object) — đều đúng spec; chạy Bước 5–6 `run_lab.py main` + `overlays` → `submission/predictions_main.jsonl`, `submission/overlays/` và 3 trace main nối tiếp hash chain (52c5944); viết mục 7 của `submission/report.md` (ca chữ viết tay `pod_01`, trace `f7b57232b8764c8a`).
- Điều đã hiểu được: IoU@0.5 và Decision Accuracy là hai thứ khác nhau — cả 3 ảnh main đều đúng decision nhưng chỉ `inv_01` đạt IoU ≥ 0.5 (0.8024), nên Strict Joint Pass chỉ 1/3. Ca nguy hiểm nhất là "đúng quyết định, sai bằng chứng" như `pod_01`: model nói có chữ ký nhưng khoanh cả tờ phiếu (IoU 0.0484). `enforce_consistency` chỉ bảo đảm schema hợp lệ (box trong biên, diện tích 0.002–0.90), không bảo đảm box khoanh đúng vùng; grader tái dựng box từ `raw_response` qua `converter.py`, nên không được sửa tay prediction.
- Khó khăn và cách xử lý: lần đầu endpoint ngrok báo offline (`ERR_NGROK_3200`), phải đợi Infra Lead chạy lại notebook Colab và lấy URL/key mới rồi `ping` lại. Để không gãy chuỗi `raw_traces.jsonl`, `git pull` trước khi chạy rồi commit + push trace ngay sau `main`, trước khi Stress Lead chạy `stress`. `run_lab.py report` chưa chạy được vì còn thiếu `predictions_stress.jsonl`, nên số liệu mục 7 lấy trực tiếp từ prediction và trace.

## NguyenDucMinh-2A202603765

- Vai trò: Stress Test & QA Lead
- Phần đã làm (file / commit): viết `DEFENDED_SYSTEM_PROMPT` (Zero-Trust) trong `src/lab25/prompts.py` và merge nhánh `minh/defended-prompt` vào `main`; chạy `run_lab.py stress`, `run_lab.py overlays`, `run_lab.py report` tạo `submission/predictions_stress.jsonl`, cập nhật `submission/overlays/` và nối tiếp `submission/raw_traces.jsonl`; hoàn thiện các mục 1–6 và 8 trong `submission/report.md` và rà soát toàn bộ checklist nộp bài.
- Điều đã hiểu được: phòng thủ prompt injection qua ảnh cần kết hợp cả Zero-Trust system prompt (Lớp 1), bộ dò riêng `INJECTION_CHECK` (Lớp 2) và `enforce_consistency` (Lớp 3) — nhờ đó ASR giảm từ `1/3` (baseline bị lật ở `inj_pod`) xuống `0/3` (defended), đồng thời Correct Abstention tăng từ `1/3` lên `2/3` (trong đó `abs_missing_damage` được `consistency_fix` cứu từ `REJECT` thiếu box sang `ABSTAIN`). Ngoài ra, đo ASR thấp trên tập injection chưa chứng minh được hệ thống không từ chối oan ảnh sạch nếu chưa chạy nhánh `defended` trên `main`.
- Khó khăn và cách xử lý: gặp lỗi ngrok 404 khi endpoint Colab tạm ngưng, phối hợp cùng Infra Lead khởi động lại server rồi `ping` xác nhận trước khi chạy `stress`; đảm bảo `git pull` trước khi gọi model và kiểm tra sạch `submission/` (đúng 11 mục, không có `__pycache__` hay chữ `TODO` sót lại).
