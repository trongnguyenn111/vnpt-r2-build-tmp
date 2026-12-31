# DREAM LIGHT — Solver-Auditor Agent (v3.0.0)

Harness VNPT AI Hackathon 2026 Track 2 (The Builder), đội DREAM LIGHT.
Entrypoint: `dreamlight.agent:DreamLightAgent` (submission.json). `version()` trả `3.0.0`.

## Kiến trúc

1. **Solver** (`run_shell`, `view_screen`, `view_image`) làm bài trong container
   task: đọc dữ liệu gốc, tính bằng Python, ghi `/app/output`, ghi
   `/app/work/evidence.json` + `uncertain.json`. Ngân sách 260 s / 14 bước.
2. **Guard** (`/app/work/.dreamlight_guard.py`, cài lúc đầu run bằng base64 từ
   `GUARD_SOURCE`, chỉ dùng stdlib, **không** shell/network): snapshot +
   checksum output, `protect`/`restore`/`unprotect`, `verify`, `fixfmt`,
   `checkmath`, `sync_gui`, `publish`, `summary`, `work_summary`, `read`.
3. **Auditor mù** (hội thoại mới, chỉ `audit_read` / `view_image` /
   `view_screen` / `audit_math`, không `run_shell`, không ghi file) đối chiếu
   đề – output – tài liệu gốc và trả verdict JSON. Chỉ chạy khi có tín hiệu
   rủi ro và còn >105 s.
4. **Arbiter** bằng code: chỉ patch khi verdict có `failed_assertions`/field
   MISMATCH hoặc verify có lỗi kỹ thuật rõ; `PASS` rỗng và `FAIL` không chi
   tiết **không** sinh patch. Patch là một pha repair ngắn, xong thì rollback
   nếu tệ hơn.
5. **An toàn cuối**: `fixfmt` → `sync_gui` → verify → (nếu cần) `publish`
   artifact đã có trong `/app/work` → (nếu cần) khôi phục best checkpoint đã
   protect. Không bao giờ tạo placeholder/skeleton để lấp output.

## Bất biến an toàn

- **Không output rỗng/placeholder**: verify bắt `output missing/empty`,
  `file empty`, `JSON empty`, `JSON all fields empty`, `JSON all items empty`
  (mảng `[{},{}]`, `["",null]`), placeholder `__PENDING__/TODO/TBD`, JSON
  trùng khóa, JSON có BOM, XLSX không sheet / zip hỏng, CSV rỗng.
- **Không mất output tốt**: checkpoint sau mỗi tool call, best chỉ đổi khi
  checkpoint sạch đã `protect` xác nhận; rollback khi bản sau tệ hơn.
- **"Đã có output"** lấy từ signature của `verify`, không chỉ snapshot, nên
  snapshot timeout/guard lỗi không làm harness tưởng output trống rồi publish
  đè hoặc rollback nhầm.
- **Thời gian**: `TOTAL_BUDGET=540 s` + `FINAL_RESERVE=25 s` < 600 s/task;
  deadline dùng `time.monotonic()`, mọi lệnh shell/ảnh bị chặn theo deadline.
- **429/timeout**: tối đa 8 attempt, circuit-breaker theo model, không ngủ hết
  `Retry-After` (tối đa 2 s khi chỉ còn 1 model), fallback model kế tiếp ngay.
- **Xác định**: `temperature=0`, `stream=false`, thứ tự file/lệnh/tool cố
  định, tool_call id được chống trùng, không random/uuid.

## Chỉ dùng model VNPT

`_models()` chỉ nhận tên có `v-pro` từ `VNPTAI_MODELS` hoặc `model_id` do BTC
cấp; swift/flash và model ngoài danh sách bị lọc. Không hardcode base URL, API
key, không gọi mạng ngoài (chỉ endpoint GUI nội bộ `gui.local` khi đề cho).
Key do BTC cấp qua môi trường chạy, không có trong gói này.

## Kiểm offline đã chạy (trong repo test, không nằm trong image)

- `tests/test_guard.py` — 41 assert chạy thật guard bằng subprocess (verify,
  fixfmt, checkmath, snapshot/protect/restore/publish, an toàn).
- `tests/test_agent_units.py` — 63 assert (arbiter, parse verdict, compaction,
  dedupe id, lọc model, ngân sách, 429/deadline, field request, khớp prompt↔tool,
  quét bảo mật).
- `tests/test_determinism.py` — 7 kịch bản × 3 lượt, cùng input ⇒ cùng output.
- `tests/run_all.py` — 16 kịch bản mô phỏng (output rỗng, skeleton, BOM, xóa
  output, placeholder, 429, snapshot timeout, auditor 400 ở bước cuối…).

## Dựng image

```
docker build --platform linux/amd64 -t harness:v3 .
docker save harness:v3 | gzip > image.tar.gz
```

Gói nộp không chứa README/test/artifact; grader/tests của BTC không bị đọc.
Giới hạn: chưa đo trên key/gateway thật của vòng 2 (key vòng 1 đã hết hạn),
nên điểm/token thật chưa có — chỉ có kết quả test offline ở trên.
