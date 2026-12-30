# DREAM LIGHT — Solver-Auditor Agent

Harness VNPT AI Hackathon 2026 Track 2 (The Builder), đội DREAM LIGHT.

Kiến trúc Solver-Auditor Agent: solver (v-pro) làm bài và ghi evidence,
auditor mù (hội thoại mới, không xem suy luận solver) tự tính lại bằng
check.py, arbiter bằng code phân xử và chỉ patch đúng failed_assertions.
Chỉ dùng model VNPT v-pro qua gateway BTC, không model ngoài danh sách. Công cụ: run_shell trong container task, view_screen
(GUI qua màn hình), view_image (ảnh chứng từ). Ghi trajectory.json mỗi bước.

Dựng image: `docker build --platform linux/amd64 -t harness:v1 .`
Xuất: `docker save harness:v1 | gzip > image.tar.gz`
Entrypoint: `dreamlight.agent:DreamLightAgent` (submission.json).
Key do BTC cấp qua môi trường chạy, không nằm trong gói này.
