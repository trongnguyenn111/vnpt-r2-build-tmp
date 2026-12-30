"""DREAM LIGHT harness — VNPT AI Hackathon Track 2, Solver-Auditor Agent.

Solver làm task + ghi evidence; Auditor mù, hội thoại mới,
tự viết check.py tính lại, phán verdict JSON; FAIL thì solver patch đúng
failed_assertions; arbiter code phân xử (chỉ patch MISMATCH, không patch
UNVERIFIABLE). Chỉ dùng 3 model VNPT qua gateway BTC.
"""
import asyncio
import json
import os
import re
import time

from harbor.agents.base import AgentCapabilities, BaseAgent
from harbor.agents.terminus_2.terminus_2 import Terminus2
from openai import AsyncOpenAI

from dreamlight.prompts import (
    AUDITOR_SYSTEM, SOLVER_SYSTEM, build_auditor_evidence_user,
    build_auditor_first_user, build_patch_user, build_solver_first_user,
    should_audit,
)


class _TokenBucket:
    """Pacing token/phút theo BTC 28/12/2026: trần Flash120k/Swift100k/
    Pro80k, harness tự giữ 70% (84k/70k/56k), vượt trả 429 không xếp hàng.
    Sliding window 60s per model, ghi usage thật sau mỗi call."""
    _CAPS = {"flash": 84_000, "swift": 70_000, "pro": 80_000}  # pro-only: tran BTC 80k, gate ex146 56k+reservation50k giet deadline

    def __init__(self):
        self._windows = {k: [] for k in self._CAPS}

    @staticmethod
    def _key(model):
        m = model.lower()
        return "pro" if "pro" in m else "swift" if "swift" in m else "flash"

    def _prune(self, key, now):
        w = self._windows[key]
        while w and w[0][0] < now - 60.0:
            w.pop(0)

    def available(self, model):
        key = self._key(model)
        self._prune(key, time.time())
        return self._CAPS[key] - sum(t for _, t in self._windows[key])

    def consume(self, model, tokens):
        self._windows[self._key(model)].append((time.time(), int(tokens)))

    def penalize(self, model):
        key = self._key(model)
        self._windows[key].append((time.time(), 20000))  # penalize nhe: full-cap tu gay 429 vong lap (gate exfix1 d1/d5)

    def wait_time(self, model, need):
        key = self._key(model)
        now = time.time()
        self._prune(key, now)
        avail = self._CAPS[key] - sum(t for _, t in self._windows[key])
        if avail >= need:
            return 0.0
        deficit, freed = need - avail, 0
        for ts, tok in self._windows[key]:
            freed += tok
            if freed >= deficit:
                return max(0.0, ts + 60.0 - now)
        return 60.0


def _estimate_tokens(messages, max_tokens):
    total = 0
    for msg in messages:
        content = msg.get("content", "") if isinstance(msg, dict) else ""
        if isinstance(content, str):
            total += len(content) // 4
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        total += len(part.get("text", "")) // 4
                    elif part.get("type") == "image_url":
                        total += 1000
                elif isinstance(part, str):
                    total += len(part) // 4
    return min(total, 60000)


GUI_SYNC_PY = r'''
import json, os, sys
work = sys.argv[1] if len(sys.argv) > 1 else "/app/work"
out = sys.argv[2] if len(sys.argv) > 2 else "/app/output"
led, led_file = {}, None
for name in ("gui_decisions.json", "gui_ledger.json"):
    pth = os.path.join(work, name)
    if os.path.exists(pth):
        led_file = pth
        try:
            d = json.load(open(pth, encoding="utf-8"))
            if isinstance(d, dict):
                led = d.get("decisions", d)
            elif isinstance(d, list):
                led = {x["id"]: x for x in d if isinstance(x, dict) and "id" in x}
            if not isinstance(led, dict):
                raise ValueError("ledger khong phai dict/list")
        except Exception as e:
            print(f"SYNC_ERROR ledger corrupt {name}: {e}"); raise SystemExit
        break
ap = os.path.join(out, "answer.json")
if not led or not os.path.exists(ap):
    print("SYNC_SKIP"); raise SystemExit
try:
    ans = json.load(open(ap, encoding="utf-8"))
except Exception as e:
    print(f"SYNC_ERROR answer corrupt: {e}"); raise SystemExit
if not isinstance(ans, dict) or "da_duyet" not in ans or "tu_choi" not in ans:
    print("SYNC_SKIP schema khac"); raise SystemExit
# Exact-enum (khong substring: khong_duyet la TU_CHOI, khong phai duyet)
APPROVE = {"duyet", "approve", "approved", "da_duyet", "chap_nhan", "accept",
           "yes", "duyệt", "đã duyệt", "chấp nhận"}
REJECT = {"tu_choi", "reject", "rejected", "khong_duyet", "no", "deny",
          "tu choi", "từ chối", "không duyệt"}
SKIP = {"uncertain", "bo_qua", "skip", "pending", "__pending__", ""}
changed = False
if not isinstance(ans["da_duyet"], list):
    ans["da_duyet"] = [ans["da_duyet"]] if ans["da_duyet"] else []; changed = True
if isinstance(ans["tu_choi"], list):  # giu schema dict ma->reason_code
    ans["tu_choi"] = {x: "KHAC" for x in ans["tu_choi"] if x != "__PENDING__"}; changed = True
elif not isinstance(ans["tu_choi"], dict):
    ans["tu_choi"] = {}; changed = True
decided = 0
for oid, v in led.items():
    if oid == "__PENDING__":
        continue
    if isinstance(v, dict) and v.get("confirmed") is False:
        continue  # chua xac nhan side-effect: khong dua vao answer, khong bia
    dec = str(v.get("decision", v.get("status", "")) if isinstance(v, dict) else v).strip().lower()
    reason = (v.get("reason_code") or v.get("reason") or "KHAC") if isinstance(v, dict) else "KHAC"
    if dec in SKIP:
        continue
    if dec in APPROVE:
        decided += 1
        if oid not in ans["da_duyet"]:
            ans["da_duyet"] = [x for x in ans["da_duyet"] if x != "__PENDING__"] + [oid]; changed = True
        if oid in ans["tu_choi"]:
            del ans["tu_choi"][oid]; changed = True
    elif dec in REJECT:
        decided += 1
        if ans["tu_choi"].get(oid) in (None, "__PENDING__"):
            ans["tu_choi"][oid] = reason; changed = True
        if oid in ans["da_duyet"]:
            ans["da_duyet"].remove(oid); changed = True
    else:
        print(f"SYNC_WARN decision la {oid}={dec!r} bo qua")
if "__PENDING__" in ans.get("tu_choi", {}):
    del ans["tu_choi"]["__PENDING__"]; changed = True
dedup = list(dict.fromkeys(x for x in ans["da_duyet"] if x != "__PENDING__"))
if dedup != ans["da_duyet"]:
    ans["da_duyet"] = dedup; changed = True
# Tinh lai tong chi khi MOI phieu duyet deu co amount so trong ledger
# (thieu amount ma ghi de se pha tong dung thanh thieu/0)
if "tong_tien_duyet" in ans and ans["da_duyet"]:
    amounts, ok = [], True
    for i in ans["da_duyet"]:
        v = led.get(i)
        try:
            amounts.append(float(v["amount"])) if isinstance(v, dict) and v.get("amount") is not None else (_ for _ in ()).throw(ValueError)
        except Exception:
            ok = False; break
    if ok:
        total = sum(amounts)
        total = int(total) if total == int(total) else total
        if ans["tong_tien_duyet"] != total:
            ans["tong_tien_duyet"] = total; changed = True
    else:
        print("SYNC_WARN thieu amount ledger, giu tong hien tai")
elif "tong_tien_duyet" in ans and not ans["da_duyet"] and ans["tong_tien_duyet"] not in (0, None):
    # Khong phieu duyet nao ma tong khac 0: chi sua khi ledger co quyet dinh that
    if decided:
        ans["tong_tien_duyet"] = 0; changed = True
cov = ""
gl = os.path.join(work, "gui_list.json")
if os.path.exists(gl):
    try:
        g = json.load(open(gl, encoding="utf-8"))
        ids = list(g.keys()) if isinstance(g, dict) else [
            x.get("id", x.get("ma", x.get("code"))) if isinstance(x, dict) else x for x in g]
        ids = [str(x) for x in ids if x not in (None, "", "__PENDING__")]
        if ids:
            cov = f" coverage={decided}/{len(ids)}"
    except Exception:
        pass
if changed:
    tmp = ap + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(ans, f, ensure_ascii=False, indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, ap)  # atomic
    print("SYNCED" + cov, json.dumps(ans, ensure_ascii=False))
else:
    print("SYNC_NOOP" + cov)
'''

# Bổ sung vào SOLVER_SYSTEM: công cụ thật của harness này + GUI + bẫy hay gặp
SOLVER_EXTRA = """

CÔNG CỤ THẬT TRONG HARNESS NÀY: run_shell (bash trong container), view_screen
(chụp màn hình GUI), view_image (xem file ảnh). Không có tool todo/finish riêng:
todo ghi trong suy nghĩ/file làm việc; finish = trả lời không gọi công cụ.
Thư mục làm việc /app/work (evidence.json, uncertain.json, solve.py ở đó);
tạo thư mục nếu chưa có. Output đúng nơi đề yêu cầu (thường /app/output).

THAO TÁC HỆ THỐNG:
- Web nội bộ (shop.local/erp.local/mail.local): cookie/token trong file đề chỉ
  định, khám phá API bằng curl (đọc HTML/JS tìm endpoint), thao tác qua API.
  Chỉ sửa đúng đối tượng được giao.
- Task GUI: CHỈ qua màn hình. Dùng tool view_screen trực tiếp (KHÔNG curl screenshot rồi view_image, tốn bước); click/gõ bằng POST gui.local:8000/v1/action theo đúng format đề cho, token đọc từ file đề chỉ định bằng $(cat ...) trong lệnh, không in token. Tuyệt đối không gọi thẳng backend erp/shop/mail.local khi đề nói thao tác qua desktop (backend thường không route được và là lách GUI).
  Quy trình GUI bắt buộc: (1) view_screen, liệt kê TOÀN BỘ đối tượng trong phạm vi (cuộn chụp hết danh sách) ghi /app/work/gui_list.json; (2) đọc quy chế bằng cách click liên kết trên trang rồi view_screen từng trang/cuộn; (3) xử lý từng đối tượng: click mở -> view_screen đọc chi tiết -> quyết định theo quy chế -> click duyệt/từ chối/điền -> view_screen xác nhận trạng thái đã đổi -> cập nhật CẢ /app/work/gui_decisions.json (ledger: mã -> quyết định/mã lý do/số tiền) VÀ answer.json ngay sau mỗi đối tượng trong cùng một lệnh shell (không để skeleton rỗng tới cuối; thao tác GUI xong mà answer còn __PENDING__ là hỏng chắc chắn); (4) click không đổi màn hình thì thử tọa độ lệch ±20px một lần rồi ghi uncertain, không click mù lặp lại. Tọa độ theo ảnh 1280x720, click giữa chữ/nút. Gõ text: click ô, Ctrl+A, type, view_screen kiểm tra dấu tiếng Việt.
- Mỗi lệnh shell độc lập (không giữ cd/biến), dùng đường dẫn tuyệt đối, tự
  giới hạn output dài (head/grep/tóm tắt bằng python), curl thêm -m timeout.
- PDF: pdftotext -layout nếu có, không thì python pypdf. XLSX: openpyxl.
- Bẫy thêm: dấu ✓ chỉ lấy dòng có tích; phân biệt [], null, 0,
  "không đọc được"; giữ số 0 đầu mã + dấu tiếng Việt; CSV đúng cột/header/
  UTF-8, quote trường chứa dấu phẩy; XLSX đúng sheet, không thêm sheet/ô thừa.
- Skeleton-first: ghi output đúng schema sớm nhất có thể với giá trị tốt nhất
  hiện có (list/dict rỗng đúng type khi chưa có dữ liệu); TUYỆT ĐỐI không ghi
  "__PENDING__"/placeholder/TODO vào output (placeholder = 0 điểm, sai một
  phần vẫn có điểm từng phần); __PENDING__ chỉ được ở trong solve.py/work.
  Làm mới output ở bước 6/10 bằng giá trị tốt nhất hiện có.
- Task chuyển đổi bảng mã cũ (TCVN3/VNI/VISCII/CP1258...): trích bảng ánh xạ
  hex->Unicode từ tài liệu đề thành dict ghi /app/work/map.json ngay khi đọc
  được, chuyển đổi bằng tra bảng trong solve.py (cấm đoán bảng mã/heuristic
  mojibake/chardet). Validator trước khi ghi: đọc lại CSV UTF-8, fail nếu còn
  ký tự thuộc dải mã cũ chưa chuyển, số dòng/cột lệch mẫu; phiếu hiệu chỉnh
  áp theo sổ duyệt tại ngày chốt (bản mới nhất theo khóa thắng theo quy chế),
  danh sách dòng loại tính từ kết quả sau hiệu chỉnh.
- Việc phụ (gửi thư/cập nhật web/đổi trạng thái): làm ngay khi đủ dữ liệu,
  không dồn cuối; thứ tự đọc đối tượng -> thực hiện -> ĐỌC LẠI xác nhận.
  Ghi mỗi việc đã xác nhận vào /app/work/actions.jsonl (kind,target,key,confirmed)
  và kiểm file đó + sent list trước khi làm để không gửi/cập nhật trùng.
  Trước khi finish đối chiếu đủ mọi yêu cầu phụ + evidence.json.
- Gộp nhiều thao tác vào một lệnh shell/python duy nhất để tiết kiệm bước. Web/API: viết MỘT script fetch toàn bộ danh sách + chi tiết + tính toán + ghi output, chạy một lần; cấm fetch từng bản ghi bằng từng tool call riêng. Ngân sách solver ~330s: output schema-valid trong 2 bước đầu, dữ liệu thô xong trước bước 6, output thật + việc phụ xong trước bước 12.
- TUYỆT ĐỐI không pip install / tải gói từ mạng (container không internet, tốn giờ, ngoài phạm vi thi). Thiếu openpyxl/PIL/pypdf thì dùng stdlib: XLSX chạy `python3 /app/work/xlsx_dump.py <file.xlsx>` (helper harness đã ghi sẵn, in TSV mọi sheet); PDF dùng pdftotext -layout một lần lưu /app/work/*.txt rồi grep đoạn cần; ảnh dùng view_image.
- Mail/web nhiều bản ghi: MỘT script Python (urllib/curl trong script) lấy index + toàn bộ thư/bản ghi + đính kèm dạng text, lưu /app/work/mail_dump.txt (hoặc .json), in tóm tắt gọn (mã, người gửi, ngày, tiêu đề, trích nội dung quyết định). Cấm fetch từng thư từng tool call, cấm săn attachment từng vòng. Không bao giờ `cat` in token/session/cookie ra output: chỉ dùng $(cat <file>) hoặc đọc trong script.
- Task xếp lịch/tối ưu ràng buộc: trích bảng điều kiện cứng (xác thực người gửi, ngày nghỉ/ca bận, mật độ, giãn ca) + tiêu chí tối ưu thành dữ liệu, sinh mọi khung ứng viên cho từng đối tượng, rồi brute-force/backtracking bằng Python để tối ưu đúng tiêu chí; cấm xếp tay/greedy cảm tính khi đề có tiêu chí tối ưu. Chốt lịch xong mới gửi thư/thực hiện việc phụ, trong MỘT script: kiểm sent/trạng thái trước, mỗi đối tượng đúng 1 lần (đúng in_reply_to/mã mới nhất), kiểm lại sau, ghi actions.jsonl.
- CỔNG SIDE-EFFECT (gửi thư/duyệt/cập nhật web): TUYỆT ĐỐI không thực hiện trong vòng lặp thử nghiệm/tính toán, không gắn gửi thư vào solve.py chạy đi chạy lại (mỗi lần chạy lại là gửi trùng/sai lịch, không rút lại được, gate chấm trượt). Tách 2 script: solve.py CHỈ tính + ghi output + in dry-run; tự kiểm output khớp mọi ràng buộc xong mới chạy send.py đúng MỘT lần, trong send.py kiểm sent/actions.jsonl trước từng đối tượng, đã gửi thì bỏ qua. Lịch đổi sau khi đã gửi là hỏng bài: chốt chắc trước khi gửi.
- CỔNG TIỀN-GỬI XÁC ĐỊNH (bắt buộc, chạy trước send.py): viết `pre_send_gate.py` đọc lịch đã chốt từ output/evidence (JSON cùng nguồn sự thật), đọc toàn bộ thân thư sắp gửi (từ biến/template trong send.py hoặc file draft), trích mọi pattern ngày/giờ/slot bằng regex bao quát cả `YYYY-MM-DD` lẫn `DD/MM/YYYY`/`D/M/YYYY` kèm giờ `HH:MM`/`HhMM`/`H:MM` và khoảng `A-B`, chuẩn hóa định dạng tương đương (giờ có/không số 0 đầu, dấu `:`/`h`, thứ tự ngày-tháng-năm), đối chiếu từng đối tượng với slot trong lịch (khoảng giờ so cả start+end); lệch bất kỳ → `sys.exit(1)` in rõ `MISMATCH <mã>: expected=<slot_lịch> actual=<slot_thư>` → KHÔNG gửi thư nào. Thân thư PHẢI render từ cùng dict/JSON đã sinh output lịch (f-string/format từ biến), cấm gõ lại ngày/giờ bằng tay trong template. Sau gửi: đọc lại sent, đối chiếu số lượng + slot thân thư vs lịch, ghi kết quả vào actions.jsonl; lệch sau gửi → ghi uncertain, KHÔNG tự gửi thư sửa trùng.
- GUI đối chiếu cuối: tổng đối tượng đã quyết (duyệt + từ chối + các nhóm khác) phải bằng tổng đối tượng trong phạm vi ở gui_list.json; nhóm rỗng {} chỉ khi thật sự không đối tượng nào thuộc nhóm, chưa xét thì xử lý tiếp chứ không finish.
- PHẠM VI → DIFF → GHI → READ-BACK → RECONCILE (bắt buộc mọi mutation giá/tồn kho/phiếu/trạng thái, d1/d2): (1) Trước khi ghi, lập bảng phạm vi tường minh: N đối tượng, danh sách khóa (mã/SKU/kho/kỳ), nguồn + quy chế/phiên bản hiệu lực; chỉ ghi đúng đối tượng trong phạm vi, ngoài phạm vi không đụng. N=0 thật thì ghi output rỗng đúng schema đề + evidence lý do, không tự chế mã/trường lạ. (2) Dry-run diff từng đối tượng cũ → mới; cũ == mới thì bỏ qua không ghi. Giá: đúng phiên bản hiệu lực tại ngày nghiệp vụ, giữ precision/làm tròn đúng quy chế, không rõ thì giữ nguyên precision nguồn. Tồn kho: tồn_sau = tồn_trước ± delta, kiểm tồn_sau ≥ 0 và đúng kho/kỳ, trùng khóa thì gộp theo quy chế trước khi ghi. (3) Sau mỗi mutation đọc lại (GET/refresh/view_screen) so với giá trị mới; lệch thì thử lại đúng 1 lần, vẫn lệch ghi uncertain và không khẳng định đã xong trong answer/evidence. (4) Reconcile cuối bằng code: input_N/output_N, tổng trước/sau, delta giải thích được; tách dòng: tổng trước = tổng sau, số dòng sau = trước + dòng tách, khóa dòng tách duy nhất không trùng khóa gốc; bảng công/lương: số ngày theo dương lịch của kỳ (không hardcode 30), biên kỳ theo quy chế, gross − khấu trừ = net tính bằng code. Lệch reconcile chưa giải thích được thì chưa finish.
- GUI ledger: mỗi mục gui_decisions.json ghi decision + reason_code + amount (nếu có) + confirmed=true CHỈ sau khi view_screen thấy trạng thái đã đổi đúng đối tượng; chưa xác nhận thì confirmed=false/uncertain và KHÔNG đưa vào answer (không tự gán duyệt/từ chối cho đối tượng chưa xét). Trước finish đối chiếu gui_list: đã quyết + uncertain = toàn bộ phạm vi.
- Quy chế có khóa sổ/phân bổ kỳ: lấy TOÀN BỘ bản ghi liên quan mọi kỳ (đơn + phiếu hoàn/điều chỉnh), lập bảng phân bổ từng bản ghi theo ngày lập phiếu vs ngày khóa sổ kỳ gốc, cộng theo kỳ phân bổ; evidence ghi reconciliation gross − từng nhóm trừ = net + bản ghi bị loại kèm lý do. Chỉ lọc kỳ được hỏi là sai chéo kỳ."""

TOOLS = [
    {"type": "function", "function": {
        "name": "run_shell",
        "description": "Chạy một lệnh bash trong container nhiệm vụ.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "timeout_sec": {"type": "integer", "description": "Mặc định 120, tối đa 300."}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "view_screen", "description": "Chụp và xem màn hình desktop ảo (task GUI).",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "view_image", "description": "Xem file ảnh trong container.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
]

TOTAL_BUDGET = 555  # task limit 600s


def _truncate(s, limit=5000):
    s = "" if s is None else str(s)
    if len(s) <= limit:
        return s
    return s[: limit // 2] + f"\n...[cắt {len(s)-limit} ký tự]...\n" + s[-limit // 2:]


VALID_OVERALL = {"PASS", "FAIL", "PARTIAL", "UNVERIFIABLE"}


def _norm(x):
    return str(x).strip().upper() if x is not None else ""


def _parse_verdict(text):
    """Quét mọi '{' bằng raw_decode, lấy object cuối có overall hợp lệ.
    Không regex tham lam; fence/nhiều object/văn xuôi vẫn parse được."""
    if not isinstance(text, str) or not text:
        return None
    dec = json.JSONDecoder()
    found, i, n = None, 0, len(text)
    while i < n:
        j = text.find("{", i)
        if j < 0:
            break
        try:
            obj, end = dec.raw_decode(text, j)
        except Exception:
            i = j + 1
            continue
        if isinstance(obj, dict) and _norm(obj.get("overall")) in VALID_OVERALL:
            found = obj
        i = j + max(end, 1)
    return found


def _fmt_mismatch(f):
    return (f"{f.get('field', '?')}: kỳ vọng {f.get('expected')!r}, "
            f"thực tế {f.get('actual')!r}, nguồn {f.get('source', '?')}")


def arbiter(verdict):
    """Fail-closed: chỉ (False, []) khi PASS sạch hoặc UNVERIFIABLE sạch.
    Hỏng/mâu thuẫn/thiếu chi tiết không bao giờ là PASS âm thầm.
    UNPARSED: solver tự kiểm tra lại, chỉ sửa nếu sai thật."""
    if not isinstance(verdict, dict):
        return True, ["[UNPARSED_VERDICT] auditor không trả verdict hợp lệ; "
                      "tự kiểm tra lại toàn bộ output theo đề và nguồn, "
                      "chỉ sửa chỗ sai thật, đúng thì giữ nguyên"]
    overall = _norm(verdict.get("overall"))
    if overall not in VALID_OVERALL:
        return True, [f"[BAD_OVERALL] overall không hợp lệ: {verdict.get('overall')!r}; "
                      "tự kiểm tra lại, chỉ sửa chỗ sai thật"]
    raw_fields = verdict.get("fields")
    fields = [f for f in raw_fields if isinstance(f, dict)] if isinstance(raw_fields, list) else []
    mismatches = [f for f in fields if _norm(f.get("verdict")) in ("MISMATCH", "FAIL")]
    raw_failed = verdict.get("failed_assertions")
    if isinstance(raw_failed, str):
        raw_failed = [raw_failed]
    failed = []
    if isinstance(raw_failed, list):
        for a in raw_failed:
            if isinstance(a, str) and a.strip():
                failed.append(a.strip())
            elif isinstance(a, dict) and a:
                failed.append(json.dumps(a, ensure_ascii=False))
    checked = verdict.get("checked_by_code")
    checked = checked.strip().lower() in ("true", "1", "yes") if isinstance(checked, str) else bool(checked)
    # MATCH mà expected != actual là mâu thuẫn nội tại, không PASS.
    def _same(a, b):
        sa, sb = str(a).strip(), str(b).strip()
        if sa == sb:
            return True
        def _num(s):
            t = s.replace(" ", "").replace("_", "")
            if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", t):  # 1.250.000 / 1,250,000
                return float(t.replace(".", "").replace(",", ""))
            return float(t.replace(",", "."))
        try:
            return _num(sa) == _num(sb)
        except Exception:
            return False
    bad_match = [f for f in fields if _norm(f.get("verdict")) == "MATCH"
                 and f.get("expected") is not None and f.get("actual") is not None
                 and not _same(f.get("expected"), f.get("actual"))]
    if bad_match:
        return True, ["[MATCH_LECH] field MATCH nhưng expected != actual: "
                      + "; ".join(_fmt_mismatch(f) for f in bad_match[:5])]
    if overall == "PASS" and fields and not mismatches and not failed and not checked:
        return True, ["[PASS_CHUA_CODE] overall=PASS nhưng checked_by_code không đúng; "
                      "tự kiểm tra lại bằng code từ nguồn, chỉ sửa chỗ sai thật"]
    # Đối chiếu số học trong source: "gross A - refunds B = net C" phải cộng khớp
    for f in fields:
        src = str(f.get("source") or "")
        for m in re.finditer(r"([\d][\d.,]{5,})[^\d=]{0,30}-\s*(?:[^\d=]{0,20})?([\d][\d.,]{2,})\s*=\s*(?:[^\d]{0,20})?([\d][\d.,]{5,})", src):
            def _n(x):
                t = x.replace(" ", "")
                return float(t.replace(".", "").replace(",", "")) if re.fullmatch(r"\d{1,3}([.,]\d{3})+", t) else float(t.replace(",", "."))
            try:
                if abs((_n(m.group(1)) - _n(m.group(2))) - _n(m.group(3))) > 0.5:
                    return True, [f"[RECON_LECH] {f.get('field','?')}: {m.group(1)} - {m.group(2)} != {m.group(3)} trong source auditor; tính lại từ nguồn gốc"]
            except Exception:
                pass
    if overall == "PASS":
        if not fields:
            return True, ["[PASS_RONG] overall=PASS nhưng không liệt kê field nào đã kiểm; "
                          "tự kiểm tra lại toàn bộ output theo đề và nguồn, chỉ sửa chỗ sai thật"]
        if not mismatches and not failed:
            return False, []
        detail = failed or [_fmt_mismatch(f) for f in mismatches]
        return True, ["[CONTRADICTION] overall=PASS nhưng có mismatch/failed: "
                      + "; ".join(detail[:5])]
    if overall == "UNVERIFIABLE" and not mismatches and not failed:
        return False, []
    if failed:
        return True, failed
    if mismatches:
        synth = [_fmt_mismatch(f) for f in mismatches]
        if not checked:
            synth = ["[CHƯA KIỂM BẰNG CODE] " + s for s in synth]
        return True, synth
    return True, [f"[NO_DETAIL] overall={overall} nhưng không có mismatch/failed_assertions; "
                  "tự kiểm tra lại, chỉ sửa chỗ sai thật"]


class DreamLightAgent(BaseAgent):
    MODEL_CONNECTION = Terminus2.MODEL_CONNECTION
    capabilities = AgentCapabilities(base_url=True)

    @staticmethod
    def name():
        return "dreamlight"

    def version(self):
        return "2.4.3-opus146-batch"

    async def setup(self, environment):
        return None

    def _models(self, prefer):
        # Nguyen chot 28/12 23:14: chi v-pro (+Opus ngoai harness), khong swift/flash.
        allowed = ("v-pro",)
        names = [m.strip() for m in os.environ.get("VNPTAI_MODELS", "").split(",")
                 if m.strip() and m.strip().split("/")[-1] in allowed]
        by = {n.split("/")[-1]: n for n in names}
        ordered = [by["v-pro"]] if "v-pro" in by else []
        if ordered:
            return ordered
        mid = self.model_connection.model_id
        if mid and mid.split("/")[-1] in allowed:
            return [mid]
        raise RuntimeError(f"model ngoài danh sách BTC: {mid!r}")

    def _save(self, traj):
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "trajectory.json").write_text(
                json.dumps(traj, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:
            pass

    async def _shell(self, environment, command, timeout_sec=120, auditor=False):
        if re.search(r"(?<!\$\()\bcat\s+/app/\.(session|gui_token)\b", command):
            return "[không in token/session: dùng $(cat <file>) hoặc đọc trong script]"
        if auditor and re.search(
                r"(>|>>|\btee\b|\brm\b|\bmv\b|\bcp\b|\bdd\b)[^\n]*\/app\/output", command):
            return "[auditor không được sửa /app/output — chỉ ghi /app/work/audit/]"
        if auditor and "gui.local" in command and "/v1/action" in command:
            return "[auditor GUI chỉ đọc: dùng view_screen, không click/gõ/thao tác]"
        timeout_sec = max(5, min(int(timeout_sec or 120), 180))
        try:
            r = await environment.exec(command, timeout_sec=timeout_sec)
            out, err = _truncate(r.stdout, 3500), _truncate(r.stderr, 1500)
            return f"[exit {r.return_code}]\n{out}" + (f"\n[stderr]\n{err}" if err.strip() else "")
        except Exception as e:
            return f"[lỗi chạy lệnh: {type(e).__name__}: {e}]"

    async def _image(self, environment, command, caption):
        r = await environment.exec(command, timeout_sec=60)
        data = (r.stdout or "").strip()
        if r.return_code != 0 or len(data) < 100:
            return f"[không lấy được ảnh, exit {r.return_code}: {_truncate(r.stderr, 500)}]"
        mime = "image/jpeg"
        if data.startswith("iVBOR"):
            mime = "image/png"
        elif data.startswith("R0lGOD"):
            mime = "image/gif"
        elif data.startswith("UklGR"):
            mime = "image/webp"
        return [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
                {"type": "text", "text": caption}]

    async def _view_screen(self, environment):
        cmd = r"""
if [ -f /app/.gui_token ]; then
  curl -s -m 20 -H "Authorization: Bearer $(cat /app/.gui_token)" http://gui.local:8000/v1/screenshot -o /tmp/_shot.png
elif xdpyinfo -display :99 >/dev/null 2>&1; then
  DISPLAY=:99 import -window root /tmp/_shot.png 2>/dev/null || DISPLAY=:99 scrot /tmp/_shot.png
else echo "no gui" >&2; exit 1; fi
python3 - <<'PY'
import base64, io, sys
try:
    from PIL import Image
    im = Image.open("/tmp/_shot.png").convert("RGB")
    if im.width > 1280: im = im.resize((1280, int(im.height*1280/im.width)))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=82)
    sys.stdout.write(base64.b64encode(buf.getvalue()).decode())
except Exception:
    sys.stdout.write(base64.b64encode(open("/tmp/_shot.png","rb").read()).decode())
PY
"""
        return await self._image(environment, cmd,
            "Ảnh màn hình hiện tại. Tọa độ click tính theo kích thước gốc (1280x720 gui.local hoặc 1280x800 Xvfb).")

    async def _view_image(self, environment, path):
        # Không bắt buộc PIL: nhiều container không có PIL/OCR/internet.
        # Có PIL thì nén JPEG; không có thì gửi raw bytes (PNG/JPEG/GIF/WEBP).
        cmd = ("python3 - <<'PY'\nimport base64, io, os, sys\n"
               f"p = {path!r}\n"
               "try:\n"
               "    from PIL import Image\n"
               "    im = Image.open(p).convert('RGB')\n"
               "    im.thumbnail((1600,1600))\n"
               "    buf = io.BytesIO(); im.save(buf,'JPEG',quality=85)\n"
               "    sys.stdout.write(base64.b64encode(buf.getvalue()).decode())\n"
               "except Exception:\n"
               "    data = open(p,'rb').read()\n"
               "    if len(data) > 4000000:\n"
               "        sys.stderr.write(f'anh qua lon {len(data)} byte, can cat nho bang ImageMagick neu co')\n"
               "        sys.exit(2)\n"
               "    sys.stdout.write(base64.b64encode(data).decode())\nPY\n")
        return await self._image(environment, cmd, f"Ảnh {path}. Đọc kỹ mọi chữ/số.")

    _bucket = _TokenBucket()
    _breaker = {}  # model_key -> {until, cooldown} circuit-breaker Opus429

    async def _call_model(self, client, messages, models, deadline=None, max_tokens=4096, call_timeout=None, phase="", _round=0):
        # v-pro-only (Opus b0006): khong model du phong -> skip = giet pha.
        # Bucket day thi NGU cho (chunk 5s, toi da 45s/lan) thay vi skip-die;
        # verify-fix/auditor chet 71/71 + 25/25 o b0006 vi wait_cap nho +
        # nguong retry 120s > deadline con lai cua pha ngan.
        last = None
        rl_streak = 0
        timeout_retried = False
        for _attempt in range(40):
            rem = (deadline - time.time()) if deadline else 9999
            if rem <= 8:
                break
            model = models[0]
            est = _estimate_tokens(messages, max_tokens)
            need = min(est, 6000)  # Opus b0007: reservation 6k, n=2 giam tranh bucket
            wait_needed = self._bucket.wait_time(model, need)
            if wait_needed > 0 and wait_needed <= rem - 12:
                await asyncio.sleep(min(wait_needed, 45.0, max(0.0, rem - 12)))
                continue
            # wait_needed > rem-12: best-effort goi ngay (429 thi xu ly duoi),
            # khong skip som khi con gio.
            try:
                kw = dict(model=model, messages=messages, tools=TOOLS,
                          tool_choice="auto", max_tokens=max_tokens, temperature=0)
                if deadline:
                    kw["timeout"] = max(10, min(call_timeout or 90, rem - 5))
                if "v-pro" in model:
                    kw["reasoning_effort"] = "low"
                else:
                    kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
                resp = await client.chat.completions.create(**kw)
                usage = getattr(resp, "usage", None)
                actual = ((getattr(usage, "prompt_tokens", 0) or 0)
                          + (getattr(usage, "completion_tokens", 0) or 0)) if usage else est
                self._bucket.consume(model, actual or est)
                self._breaker[self._bucket._key(model)] = {"until": 0, "cooldown": 15}
                return resp
            except Exception as e:
                last = e
                status = getattr(e, "status_code", None)
                is_rate = type(e).__name__ == "RateLimitError" or status == 429
                is_timeout = type(e).__name__ == "APITimeoutError"
                is_server = (type(e).__name__ in ("InternalServerError",
                             "APIConnectionError") or (status and status >= 500))
                rem = (deadline - time.time()) if deadline else 9999
                if is_timeout and not timeout_retried and rem > 30:
                    timeout_retried = True
                    await asyncio.sleep(3)
                    continue
                if is_rate:
                    rl_streak += 1
                    self._bucket.penalize(model)
                    if rem <= 20:  # Opus 29/12: 429 khong giet pha, retry toi deadline
                        break
                    await asyncio.sleep(min(4 + rl_streak * 2, rem - 15, 20))
                    continue
                if is_server and rem > 30:
                    if _attempt >= 2:
                        for m in messages:
                            if isinstance(m.get("content"), list):
                                m["content"] = "[anh gay loi gateway da bo; doc lai bang pdftotext/OCR/text neu can]"
                    await asyncio.sleep(min(3 + _attempt * 3, 10, rem - 10))
                    continue
                raise
        if last:
            raise last
        raise TimeoutError("deadline pha da het")

    @staticmethod
    def _has_empty_sign(xs, ledger=False):
        signs = ("output trống", "__PENDING__", "placeholder", "toàn rỗng", "rỗng một phần", "answer.json <50B", "file rỗng:", "JSON rỗng:", "output toàn giá trị 0/rỗng")
        return bool(xs) and any(any(s in x for s in signs)
                                or (ledger and "ledger-answer lệch" in x) for x in xs)

    async def _verdict_from_file(self, environment):
        """Auditor hay ghi verdict.json rồi trả markdown: đọc file, validate schema."""
        try:
            r = await environment.exec(
                "cat /app/work/audit/verdict.json 2>/dev/null | head -c 20000",
                timeout_sec=15)
            v = _parse_verdict(r.stdout or "")
            if v and isinstance(v.get("fields"), list):
                return v
        except Exception:
            pass
        return None

    async def _loop(self, client, environment, messages, models, deadline,
                    traj, phase, context, auditor=False, max_steps=70):
        """Vòng lặp tool tới khi model trả lời không gọi công cụ. Trả text cuối."""
        final = ""
        warned = False
        empty_retries = 0
        for step in range(max_steps):
            if time.time() > deadline:
                break
            if phase == "solver" and step == 2:
                messages.append({"role": "user", "content":
                    "Nhắc harness: ghi NGAY output đúng schema đề với giá trị tốt nhất hiện có (list/dict rỗng đúng type nếu chưa có dữ liệu, TUYỆT ĐỐI không __PENDING__/placeholder trong output — placeholder = 0 điểm, sai một phần vẫn có điểm từng phần). Rồi tiếp tục điền. Cấm pip install."})
            if phase == "solver" and step in (6, 10):
                messages.append({"role": "user", "content":
                    "Nhắc harness: làm mới output NGAY bằng giá trị tốt nhất hiện có (không placeholder), ghi dữ liệu trung gian/bảng tra cứu ra /app/work để không mất khi ngữ cảnh bị cắt."})
            if phase == "solver" and step == 8:
                messages.append({"role": "user", "content":
                    "Nhắc harness: dữ liệu thô phải xong ở bước này. Viết MỘT solve.py tính toán (brute-force nếu tối ưu ràng buộc) + ghi output thật + việc phụ, chạy một lần; không fetch/đọc lẻ tẻ nữa."})
            if auditor and step in (4, 7):
                messages.append({"role": "user", "content":
                    "Nhắc harness: kết luận NGAY verdict JSON đúng schema từ chứng cứ đã có "
                    "(trường chưa kiểm được ghi UNVERIFIABLE, overall tương ứng); ghi/cập nhật "
                    "/app/work/audit/verdict.json hợp lệ ngay; "
                    "không mở thêm chứng cứ mới trừ khi thiếu trường trọng yếu."})
            if phase in ("verify-fix", "patch-empty") and step == 2:
                messages.append({"role": "user", "content":
                    "Nhắc harness: ghi output thật NGAY từ dữ liệu đã có trong /app/work; thiếu thì ghi phương án tốt nhất + uncertain, không khám phá lại từ đầu."})
            if phase == "solver" and step == 14:
                messages.append({"role": "user", "content":
                    "Nhắc harness: chốt kết quả NGAY: chạy validator ràng buộc trên output, làm việc phụ (gửi thư/cập nhật) đúng một lần qua cổng kiểm sent/actions, ghi answer khớp output, rồi finish. Không mở thêm dữ kiện mới."})
            if phase == "solver" and step == 12:
                messages.append({"role": "user", "content":
                    "Nhắc harness: dừng khám phá. Ghi output thật + làm việc phụ (gửi thư/cập nhật) + evidence ngay trong các bước tới; thiếu dữ liệu thì ghi phương án tốt nhất kèm uncertain."})
            if not warned and time.time() > deadline - (30 if auditor else 45):
                warned = True
                messages.append({"role": "user", "content":
                    "Sắp hết thời gian của pha này. Hoàn tất ngay phần đang dở "
                    "(ghi output/verdict) rồi kết thúc không gọi công cụ."})
            if step == max_steps - 1:
                messages.append({"role": "user", "content":
                    "BƯỚC CUỐI của pha này: KHÔNG gọi thêm công cụ. Trả ngay kết quả cuối "
                    "(auditor: verdict JSON đúng schema; pha khác: xác nhận output thật đã ghi)."})
            _est = _estimate_tokens(messages, 4096)
            _cap = 20000 if auditor else 20000  # Opus b0007: giam token solver
            for m in messages[:-4]:
                if isinstance(m.get("content"), list):
                    m["content"] = "[ảnh đã xem ở bước trước]"
                elif m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > (500 if _est > _cap else 1000):
                    _k = 250 if _est > _cap else 500
                    m["content"] = m["content"][:_k] + "\n...[truncated=true cat giua, doc lai file goc neu can evidence]...\n" + m["content"][-_k:]
            try:
                _ct = 45 if auditor else 75 if phase == "solver" else 60
                response = await self._call_model(
                    client, messages, models, deadline,
                    max_tokens=4096, call_timeout=_ct, phase=phase)
            except Exception as e:
                traj["steps"].append({"phase": phase, "step": step,
                                      "error": f"{type(e).__name__}: {e}"})
                self._save(traj)
                break
            msg = response.choices[0].message
            usage = response.usage
            if usage:
                context.n_input_tokens = (context.n_input_tokens or 0) + (usage.prompt_tokens or 0)
                context.n_output_tokens = (context.n_output_tokens or 0) + (usage.completion_tokens or 0)
            traj["steps"].append({
                "phase": phase, "step": step, "response_id": response.id,
                "model": response.model, "content": msg.content,
                "tool_calls": [{"name": c.function.name, "arguments": c.function.arguments}
                               for c in (msg.tool_calls or [])],
                "usage": usage.model_dump() if usage else None})
            self._save(traj)
            _md = msg.model_dump(exclude_none=True)
            if not _md.get("content") and not _md.get("tool_calls"):
                _md["content"] = ""
            messages.append(_md)
            if not msg.tool_calls:
                final = msg.content or ""
                if not final.strip() and empty_retries < 1 and time.time() < deadline - 20:
                    empty_retries += 1
                    messages.append({"role": "user", "content":
                        "Trả lời vừa rồi trống. Trả NGAY kết quả cuối của pha này "
                        "(auditor: verdict JSON đúng schema; solver: xác nhận output đã ghi) "
                        "không gọi công cụ, không suy luận dài."})
                    continue
                break
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except Exception:
                    args = {}
                if call.function.name == "run_shell" and not str(args.get("command", "")).strip():
                    result = "[lệnh rỗng bị chặn: ghi output thật hoặc lệnh cụ thể ngay]"
                elif call.function.name == "run_shell":
                    remain = max(5, int(deadline - time.time() - 5))
                    result = await self._shell(environment, args.get("command", ""),
                                               min(args.get("timeout_sec", 120) or 120, remain, 45 if auditor else 120), auditor)
                elif call.function.name == "view_screen":
                    result = await self._view_screen(environment)
                elif call.function.name == "view_image":
                    result = await self._view_image(environment, args.get("path", ""))
                else:
                    result = f"[công cụ không tồn tại: {call.function.name}]"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        return final

    async def _probe(self, environment):
        # Helper XLSX stdlib ghi sẵn: container thường thiếu openpyxl, cấm pip.
        helper = r'''
import sys, zipfile
import xml.etree.ElementTree as ET
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
z = zipfile.ZipFile(sys.argv[1])
shared = []
if "xl/sharedStrings.xml" in z.namelist():
    root = ET.fromstring(z.read("xl/sharedStrings.xml"))
    for si in root.findall(NS + "si"):
        shared.append("".join(t.text or "" for t in si.iter(NS + "t")))
wb = ET.fromstring(z.read("xl/workbook.xml"))
rels = {}
if "xl/_rels/workbook.xml.rels" in z.namelist():
    rr = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    for rel in rr:
        rels[rel.get("Id")] = rel.get("Target")
for sh in wb.iter(NS + "sheet"):
    name, rid = sh.get("name"), sh.get(RNS + "id")
    target = rels.get(rid, "")
    path = target if target.startswith("xl/") else "xl/" + target.lstrip("/")
    print(f"==== SHEET: {name} ({path}) ====")
    try:
        root = ET.fromstring(z.read(path))
    except Exception as e:
        print("ERR", e); continue
    for row in root.iter(NS + "row"):
        cells = []
        for c in row.findall(NS + "c"):
            t, v = c.get("t"), c.find(NS + "v")
            isv = c.find(NS + "is")
            if t == "s" and v is not None and v.text is not None:
                val = shared[int(v.text)] if int(v.text) < len(shared) else v.text
            elif isv is not None:
                val = "".join(x.text or "" for x in isv.iter(NS + "t"))
            elif v is not None:
                val = v.text or ""
            else:
                val = ""
            cells.append(f"{c.get('r')}={val}")
        if cells:
            print("\t".join(cells))
'''
        cmd = ("mkdir -p /app/work/audit /app/output 2>/dev/null; "
               "cat > /app/work/xlsx_dump.py <<'PYEOF'\n" + helper + "\nPYEOF\n"
               "echo '--- /app ---'; ls -la /app 2>/dev/null | head -n 40; "
               "echo '--- doc_index (file, kich thuoc) ---'; "
               "find /app -maxdepth 4 -type f -printf '%s %p\\n' 2>/dev/null | sort -k2 | head -n 150; "
               "echo '--- tools ---'; which python3 pdftotext xdotool curl; python3 --version; "
               "python3 -c \"import importlib.util as u; print('libs', {m: bool(u.find_spec(m)) for m in ('openpyxl','PIL','pypdf','pandas')})\"; "
               "echo 'helper xlsx: python3 /app/work/xlsx_dump.py <file.xlsx>'")
        r = await environment.exec(cmd, timeout_sec=60)
        return _truncate(r.stdout, 7000)

    async def _sync_gui_answer(self, environment, traj, tag):
        """Deterministic ledger->answer sync (db đúng, answer còn placeholder)."""
        try:
            import base64
            b64 = base64.b64encode(GUI_SYNC_PY.encode()).decode()
            r = await environment.exec(
                f"echo {b64} | base64 -d > /tmp/gui_sync.py && python3 /tmp/gui_sync.py",
                timeout_sec=30)
            traj[f"gui_sync_{tag}"] = (r.stdout or "").strip()[:500]
        except Exception as e:
            traj[f"gui_sync_{tag}"] = f"error {e}"

    async def _verify_output(self, environment):
        """Finish-guard xác định: output tồn tại, JSON parse được, không placeholder."""
        cmd = r"""
python3 - <<'PY'
import json, os, re, sys, zipfile
problems = []
# Ledger/GUI coverage (deterministic, suy tu file cua chinh task)
APPROVE = {"duyet","approve","approved","da_duyet","chap_nhan","accept","yes","duyệt","đã duyệt","chấp nhận"}
REJECT = {"tu_choi","reject","rejected","khong_duyet","no","deny","tu choi","từ chối","không duyệt"}
led = {}
for _n in ("gui_decisions.json", "gui_ledger.json"):
    _p = os.path.join("/app/work", _n)
    if os.path.exists(_p):
        try:
            _d = json.load(open(_p, encoding="utf-8"))
            led = _d.get("decisions", _d) if isinstance(_d, dict) else {
                x["id"]: x for x in _d if isinstance(x, dict) and "id" in x}
            if not isinstance(led, dict): led = {}
        except Exception:
            problems.append(f"ledger GUI corrupt: {_n}")
        break
led_ok, led_rej, led_decided = set(), set(), set()
for _oid, _v in led.items():
    if _oid == "__PENDING__": continue
    if isinstance(_v, dict) and _v.get("confirmed") is False: continue
    _dec = str(_v.get("decision", _v.get("status","")) if isinstance(_v, dict) else _v).strip().lower()
    if _dec in APPROVE: led_ok.add(str(_oid)); led_decided.add(str(_oid))
    elif _dec in REJECT: led_rej.add(str(_oid)); led_decided.add(str(_oid))
    elif _dec in ("bo_qua","skip","uncertain"): led_decided.add(str(_oid))
gui_ids = []
_gp = "/app/work/gui_list.json"
if os.path.exists(_gp):
    try:
        _g = json.load(open(_gp, encoding="utf-8"))
        _raw = list(_g.keys()) if isinstance(_g, dict) else [
            x.get("id", x.get("ma", x.get("code"))) if isinstance(x, dict) else x for x in _g]
        gui_ids = [str(x) for x in _raw if x not in (None, "", "__PENDING__")]
    except Exception:
        pass
def ledger_matches_answer(data):
    if not isinstance(data, dict): return False
    if not (led_ok or led_rej) and not (gui_ids and set(gui_ids) <= led_decided): return False
    if "da_duyet" not in data or "tu_choi" not in data: return False
    ans_ok = {str(x) for x in data["da_duyet"]} if isinstance(data["da_duyet"], list) else set()
    tc = data["tu_choi"]
    ans_rej = {str(x) for x in tc} if isinstance(tc, (dict, list)) else set()
    return ans_ok == led_ok and ans_rej == led_rej
files = []
for root, _, names in os.walk("/app/output"):
    for n in names:
        files.append(os.path.join(root, n))
if not files:
    problems.append("output trống: không có file nào trong /app/output")
for f in files:
    if os.path.getsize(f) == 0:
        problems.append(f"file rỗng: {f}")
    if f.endswith(".json"):
        try:
            raw = open(f, encoding="utf-8").read()
            if raw.startswith("\ufeff"):
                problems.append(f"JSON có BOM: {f}")
            def no_dup(pairs):
                keys = [k for k, _ in pairs]
                if len(keys) != len(set(keys)):
                    raise ValueError("duplicate key")
                return dict(pairs)
            def no_const(x):
                raise ValueError(f"hằng không hợp lệ {x}")
            data = json.loads(raw, object_pairs_hook=no_dup, parse_constant=no_const)
            text = json.dumps(data, ensure_ascii=False)
            if re.search(r"<[^>]{1,40}>", text) or any(
                    p in text for p in ("TODO", "placeholder", "XXX", "__PENDING__", "TBD")):
                problems.append(f"JSON còn placeholder: {f}")
            if data in (None, "", [], {}):
                problems.append(f"JSON rỗng: {f}")
            elif isinstance(data, dict) and data and all(
                    v in (None, "", [], {}, 0, 0.0, False, "KHONG_DU_DU_LIEU",
                          "chưa xác định", "CHUA_XAC_DINH", "N/A") for v in data.values()):
                # Skeleton chua dien khong duoc qua verify; NHUNG mien
                # khi ledger GUI khop answer (vd toan tu choi/tong 0 that).
                if not ledger_matches_answer(data):
                    problems.append(f"JSON toàn rỗng/0, nghi skeleton chưa điền: {f}")
            elif isinstance(data, dict) and len(data) >= 3:
                # Skeleton mot phan (gate 30/12 d1: q1 "", q2 33, q3 [], q4 0
                # -> reward 0.125): verify cu chi bat toan rong nen finalize
                # khong chay. Bat khi >50% truong rong/0 va >=2 truong.
                # KHONG_DU_DU_LIEU la dap an hop le theo de, khong tinh rong.
                def _emptyish(v):
                    # KHONG_DU_DU_LIEU tinh rong mot phan: gate 30/12 d1
                    # q1 KHONG + q3 [] + q4 0 thoat nguong >50%; finalize
                    # se giu KHONG neu that su khong co du lieu.
                    return v is None or v is False or v in ("", [], {}, 0, 0.0,
                           "KHONG_DU_DU_LIEU", "chưa xác định", "CHUA_XAC_DINH", "N/A")
                _ef = [k for k, v in data.items() if _emptyish(v)]
                if len(_ef) >= 2 and len(_ef) * 2 >= len(data) and not ledger_matches_answer(data):
                    problems.append(
                        f"JSON rỗng một phần ({len(_ef)}/{len(data)} trường rỗng/0: "
                        f"{','.join(map(str, _ef))}), nghi skeleton chưa điền hết: {f}")
            # Coverage guard: answer <50B kem ledger/gui_list chua khop
            if os.path.basename(f) == "answer.json" and os.path.getsize(f) < 50 and (
                    led_decided or gui_ids) and not ledger_matches_answer(data):
                problems.append(f"answer.json <50B coverage chua khop ledger/gui_list: {f}")
            # Ledger-answer lech (sync da chay truoc verify; con lech la loi that)
            if isinstance(data, dict) and (led_ok or led_rej) and "da_duyet" in data and "tu_choi" in data:
                _ao = {str(x) for x in data["da_duyet"]} if isinstance(data["da_duyet"], list) else set()
                _tc = data["tu_choi"]
                _ar = {str(x) for x in _tc} if isinstance(_tc, (dict, list)) else set()
                if not led_ok.issubset(_ao) or not led_rej.issubset(_ar) or (_ao & _ar):
                    problems.append(f"ledger-answer lệch: ledger duyet={sorted(led_ok)} tu_choi={sorted(led_rej)} answer duyet={sorted(_ao)} tu_choi={sorted(_ar)}")
        except Exception as e:
            problems.append(f"JSON không parse được {f}: {e}")
    if f.endswith(".xlsx"):
        try:
            with zipfile.ZipFile(f) as z:
                blob = b" ".join(z.read(n) for n in z.namelist()
                                  if n.endswith(".xml")).decode("utf-8", "replace")
            if any(p in blob for p in ("__PENDING__", "TODO", "placeholder", "XXX", "2024-01-01")):
                problems.append(f"XLSX còn placeholder/ngày mặc định: {f}")
        except Exception as e:
            problems.append(f"XLSX không mở được {f}: {e}")
    if f.endswith((".csv", ".tsv", ".txt", ".md")):
        try:
            text = open(f, encoding="utf-8", errors="replace").read()
            if any(p in text for p in ("TODO", "placeholder", "XXX", "__PENDING__", "01/01/2024", "2024-01-01")):
                problems.append(f"output còn placeholder/ngày mặc định: {f}")
            rows = [r.strip() for r in text.splitlines() if r.strip()]
            vals = []
            for r in rows[1:]:
                parts = [x.strip() for x in r.replace(";", ",").split(",")]
                if len(parts) >= 2:
                    vals.append(parts[-1])
            if vals and all(v in ("0", "0.0", "", "null", "None") for v in vals):
                problems.append(f"output toàn giá trị 0/rỗng, nghi skeleton chưa điền: {f}")
        except Exception as e:
            problems.append(f"không đọc được {f}: {e}")
if gui_ids and len([x for x in gui_ids if x in led_decided]) < len(gui_ids):
    problems.append(f"GUI coverage {len([x for x in gui_ids if x in led_decided])}/{len(gui_ids)} doi tuong co quyet dinh/uncertain trong ledger")
print("\n".join(problems) if problems else "VERIFY_OK")
PY
"""
        r = await environment.exec(cmd, timeout_sec=60)
        out = (r.stdout or "").strip()
        problems = [] if out == "VERIFY_OK" else [out or "verify không chạy được"]
        # Side-effect guard (gate 30/12 d5: lich dung nhung 0 thu gui):
        # de yeu cau tra loi/gui thu ma khong co bang chung sent/actions
        # thi bao loi de verify-fix gui (kiem sent truoc, tranh trung).
        _ins = (getattr(self, "_instruction", "") or "").lower()
        if (("trả lời" in _ins and "thư" in _ins)
                or ("gửi" in _ins and ("thư" in _ins or "email" in _ins))):
            try:
                r2 = await environment.exec(
                    "if [ -s /app/work/actions.jsonl ] || ls /app/work/sent* >/dev/null 2>&1 "
                    "|| grep -qiE 'sent|da_gui|đã gửi' /app/work/evidence.json 2>/dev/null; "
                    "then echo SENT_EVIDENCE_OK; else echo NO_SENT_EVIDENCE; fi",
                    timeout_sec=30)
                if "NO_SENT_EVIDENCE" in (r2.stdout or ""):
                    problems.append(
                        "chưa có bằng chứng gửi/trả lời thư (actions/sent/evidence trống): "
                        "kiểm hộp thư sent trước, chưa gửi thì gửi đúng 1 thư/đối tượng "
                        "rồi ghi actions.jsonl, đã gửi rồi thì ghi evidence, cấm gửi trùng")
            except Exception:
                pass
        return problems

    async def _output_summary(self, environment):
        cmd = ("ls -laR /app/output 2>/dev/null | head -n 60; echo ---; "
               "for f in /app/output/*; do [ -f \"$f\" ] && echo \"== $f\" && head -c 3000 \"$f\"; echo; done")
        r = await environment.exec(cmd, timeout_sec=60)
        return _truncate(r.stdout, 5000)

    @staticmethod
    def _default_final(traj):
        """final_status không bao giờ None: verify còn lỗi -> FAIL,
        output qua verify nhưng chưa audit kết luận -> UNVERIFIABLE."""
        for k in ("verify_after_patch_empty", "verify_after_patch1",
                  "verify_after_patch0", "verify_after_fix", "verify"):
            if k in traj:
                return "FAIL" if traj[k] else "UNVERIFIABLE"
        return "UNVERIFIABLE"

    async def run(self, instruction, environment, context):
        traj = {"agent": "dreamlight-solver-auditor", "steps": [], "verdicts": []}
        self._save(traj)  # trajectory lưu sớm, trước mọi thao tác container
        try:
            await self._run_inner(instruction, environment, context, traj)
        except Exception as e:
            # Lỗi hạ tầng/Docker: giữ trajectory + verdict xác định, không
            # để exception xóa lượt chạy (output đã ghi vẫn được chấm).
            traj["run_exception"] = f"{type(e).__name__}: {e}"
            if not traj.get("final_status"):
                traj["final_status"] = self._default_final(traj)
        finally:
            if not traj.get("final_status"):
                traj["final_status"] = self._default_final(traj)
            self._save(traj)

    async def _run_inner(self, instruction, environment, context, traj):
        self._instruction = instruction or ""
        start = time.time()
        client = AsyncOpenAI(base_url=self.model_connection.resolved_base_url,
                             api_key=self.model_connection.api_key,
                             timeout=120, max_retries=0)
        probe = await self._probe(environment)
        self._save(traj)

        # --- Trình ---
        solver_msgs = [
            {"role": "system", "content": SOLVER_SYSTEM + SOLVER_EXTRA},
            {"role": "user", "content": build_solver_first_user(instruction, probe, probe)}]
        await self._loop(client, environment, solver_msgs,
                         self._models(("v-pro",)),
                         start + 260, traj, "solver", context, max_steps=14)  # Opus b0007: ep chot som, chừa finalize/audit
        # finish-guard xác định
        await self._sync_gui_answer(environment, traj, "solver")
        problems = await self._verify_output(environment)
        traj["verify"] = problems
        self._save(traj)
        if problems and TOTAL_BUDGET - (time.time() - start) > 120 and not self._has_empty_sign(problems):
            # Tiếp nối hội thoại solver (đã cắt tool output cũ trong _loop):
            # hội thoại mới khám phá lại từ đầu là nguyên nhân d5 hỏng 3 lượt.
            solver_msgs.append({"role": "user", "content":
                "OUTPUT HIỆN TẠI LỖI KIỂM TRA XÁC ĐỊNH: " + "; ".join(problems)
                + "\nDùng dữ liệu/script đã có trong /app/work và hội thoại trên, KHÔNG khám phá lại. "
                  "Ghi ngay output thật đúng định dạng đề + việc phụ còn thiếu + evidence, rồi finish."})
            await self._loop(client, environment, solver_msgs,
                             self._models(("v-pro",)),
                             min(start + 430, time.time() + 85), traj, "verify-fix", context, max_steps=10)
            await self._sync_gui_answer(environment, traj, "verify_fix")
            traj["verify_after_fix"] = await self._verify_output(environment)

        # Output trống: bỏ auditor (chắc chắn FAIL), dồn giờ cho patch làm lại
        _empty_src = traj["verify_after_fix"] if "verify_after_fix" in traj else (traj.get("verify") or [])
        if self._has_empty_sign(_empty_src, ledger=True):
            traj["audit_skipped"] = "output trống/placeholder sau verify-fix"
            # Opus b0006: patch-empty hoi thoai MOI dot 5.0M token kham pha lai,
            # 0/71 thoat placeholder. Tiep noi hoi thoai solver (da co du lieu),
            # chi ghi output that, cam kham pha lai tru thieu 1 du kien trong yeu.
            # Opus b0007: patch-empty tiep noi hoi thoai phinh (28k+) -> 429/timeout,
            # 26/27 FAIL van rong. Finalize MOI gon: chi de + probe + loi verify,
            # doc /app/work + /app/output tren dia (du lieu solver da ghi), ghi output.
            finalize_msgs = [
                {"role": "system", "content": SOLVER_SYSTEM + SOLVER_EXTRA},
                {"role": "user", "content": build_solver_first_user(instruction, probe, probe)},
                {"role": "user", "content":
                "PHA FINALIZE — GHI OUTPUT THẬT NGAY: pha trước để output trống/placeholder/rỗng ("
                + "; ".join(_empty_src) + "). Bước 1: ls -R /app/work /app/output và đọc script/dữ liệu/ledger solver đã ghi. "
                "Bước 2: chạy script sẵn có hoặc viết solve.py ngắn từ dữ liệu đó, ghi output đúng schema đề với giá trị tốt nhất "
                "(không __PENDING__/placeholder; nếu dữ liệu thật sự rỗng/0/[] hợp lệ theo đề thì giữ đúng rỗng/0 theo schema, KHÔNG bịa), làm việc phụ còn thiếu (kiểm actions.jsonl/sent tránh trùng). "
                "Cấm khám phá web/GUI lại từ đầu trừ đúng 1 dữ kiện chặn output. Xong verify file output rồi finish."}]
            # Finalize toi da 2 luot: luot 1 chua >=110s cho luot 2 neu van
            # rong mot phan (gate 30/12 d1). Luot 2 hoi thoai moi, chi dien
            # dung truong rong tu du lieu goc, khong ghi de truong da dung,
            # kiem actions/sent tranh gui trung viec phu.
            for _fin in range(2):
                _rem = TOTAL_BUDGET - (time.time() - start)
                if _fin and _rem < 90:
                    break
                _dl = (start + TOTAL_BUDGET - 25 if _fin
                       else min(start + TOTAL_BUDGET - 135, time.time() + 170))
                if _dl <= time.time() + 30:
                    _dl = start + TOTAL_BUDGET - 25
                await self._loop(client, environment, finalize_msgs,
                                 self._models(("v-pro",)),
                                 _dl, traj, "patch-empty", context, max_steps=12)
                await self._sync_gui_answer(environment, traj, "patch_empty")
                traj["verify_after_patch_empty"] = await self._verify_output(environment)
                if not self._has_empty_sign(traj["verify_after_patch_empty"], ledger=True):
                    break
                _empty_src = traj["verify_after_patch_empty"]
                finalize_msgs = [
                    {"role": "system", "content": SOLVER_SYSTEM + SOLVER_EXTRA},
                    {"role": "user", "content": build_solver_first_user(instruction, probe, probe)},
                    {"role": "user", "content":
                    "PHA FINALIZE LẦN 2 — output vẫn rỗng một phần ("
                    + "; ".join(_empty_src) + "). Đọc /app/output hiện tại + /app/work: "
                    "GIỮ NGUYÊN trường đã có giá trị thật, chỉ điền đúng trường còn rỗng/0/[] "
                    "bằng cách tra dữ liệu gốc (trang quản trị/file đề/script sẵn có), "
                    "tính lại bằng code, ghi đè answer/output đúng schema. "
                    "Trường thật sự không có dữ liệu thì ghi KHONG_DU_DU_LIEU nếu đề cho phép, "
                    "KHÔNG bịa, KHÔNG để \"\"/[]/0 làm skeleton. Việc phụ kiểm actions.jsonl/sent, "
                    "không gửi/áp dụng trùng. Xong cat output verify rồi finish."}]
            traj["final_status"] = ("FAIL" if traj["verify_after_patch_empty"]
                                    else "UNVERIFIABLE")
            self._save(traj)
            return
        # --- Thẩm + patch tối đa 2 vòng ---
        for round_no in range(2):
            remaining = TOTAL_BUDGET - (time.time() - start)
            if remaining < 75:
                traj.setdefault("audit_skipped", f"remaining {remaining:.0f}s < 90s")
                if not traj.get("final_status"):
                    traj["final_status"] = self._default_final(traj)
                self._save(traj)
                break
            summary = await self._output_summary(environment)
            audit, reasons = should_audit(instruction, summary)
            traj["audit_trigger"] = {"audit": audit, "reasons": reasons}
            if not audit:
                if not traj.get("final_status"):
                    traj["final_status"] = self._default_final(traj)
                self._save(traj)
                break
            await environment.exec(
                "rm -f /app/work/audit/verdict.json; rm -rf /app/work/output_snapshot && mkdir -p /app/work && "
                "cp -a /app/output /app/work/output_snapshot 2>/dev/null; true",
                timeout_sec=30)
            auditor_msgs = [
                {"role": "system", "content": AUDITOR_SYSTEM},
                {"role": "user", "content": build_auditor_first_user(instruction, summary, _truncate(probe, 4000))}]
            audit_deadline = time.time() + min(90, max(50, remaining - 70))
            blind_final = await self._loop(client, environment, auditor_msgs,
                             self._models(("v-pro",)),
                             audit_deadline, traj, f"auditor{round_no}", context,
                             auditor=True, max_steps=10)
            blind_verdict = _parse_verdict(blind_final) or await self._verdict_from_file(environment)
            blind_need, blind_failed = arbiter(blind_verdict)
            if blind_verdict and _norm(blind_verdict.get("overall")) == "FAIL" and blind_need \
                    and not any(f.startswith(("[UNPARSED", "[NO_DETAIL", "[BAD_")) for f in blind_failed):
                # Thẩm mù đã FAIL có chi tiết: bỏ lượt evidence (tránh neo + tiết kiệm giờ cho patch)
                final = blind_final
                traj[f"auditor{round_no}_evidence_skipped"] = "blind FAIL chi tiết"
            else:
                # lượt 2 evidence cap 30, chỉ khi rem>=110 (chừa patch >=65 + đệm 15)
                rem_ev = TOTAL_BUDGET - (time.time() - start)
                ev_budget = min(35, rem_ev - 65)
                if rem_ev < 100 or ev_budget < 20:
                    final = blind_final
                    traj[f"auditor{round_no}_evidence_skipped"] = f"rem {rem_ev:.0f}s <110, giữ blind verdict, chừa giờ patch"
                else:
                    r = await environment.exec(
                        "cat /app/work/evidence.json 2>/dev/null | head -c 12000; "
                        "echo; cat /app/work/uncertain.json 2>/dev/null | head -c 3000",
                        timeout_sec=30)
                    auditor_msgs.append({"role": "user", "content":
                        build_auditor_evidence_user(_truncate(r.stdout, 15000) or "(solver không ghi evidence)")})
                    final = await self._loop(client, environment, auditor_msgs,
                                             self._models(("v-pro",)),
                                             time.time() + ev_budget,
                                             traj, f"auditor{round_no}-evidence", context,
                                             auditor=True, max_steps=5)
            await environment.exec(
                "if [ -d /app/work/output_snapshot ]; then "
                "diff -qr /app/output /app/work/output_snapshot >/dev/null 2>&1 || "
                "{ rm -rf /app/output && cp -a /app/work/output_snapshot /app/output; }; fi; true",
                timeout_sec=30)
            verdict = _parse_verdict(final) or await self._verdict_from_file(environment)
            traj["verdicts"].append(verdict)
            traj.setdefault("verdict_raw", []).append(_truncate(final, 3000))
            self._save(traj)
            need_patch, failed = arbiter(verdict)
            _verify_now = await self._verify_output(environment)
            if _verify_now:
                need_patch = True
                failed = list(failed) + ["[VERIFY] " + x for x in _verify_now]
            if verdict is None and not _verify_now:
                # Auditor không trả verdict (rỗng/lỗi) mà output qua kiểm xác định:
                # patch mù chỉ tốn giờ + nguy cơ gửi trùng, giữ nguyên output.
                need_patch = False
                failed = ["[UNPARSED_VERDICT] bỏ patch, output giữ nguyên"]
            elif (need_patch and verdict is not None
                    and _norm(verdict.get("overall")) == "UNVERIFIABLE"
                    and TOTAL_BUDGET - (time.time() - start) < 120):
                # UNVERIFIABLE co failed_assertions (gate 30/12 d5: auditor
                # chua doc email, UV-02 sai ngay, reward 0.3929) thi patch
                # kiem lai tu nguon goc; chi bo khi con <120s.
                need_patch = False
                failed = ["[UNVERIFIABLE] bỏ patch vì còn <120s, output giữ nguyên"]
            traj.setdefault("arbiter_history", []).append(
                {"round": round_no, "need_patch": need_patch, "failed": failed})
            traj["arbiter"] = {"need_patch": need_patch, "failed": failed}
            traj["final_status"] = "FAIL" if need_patch else (
                "UNVERIFIABLE" if not verdict or _norm(verdict.get("overall")) == "UNVERIFIABLE"
                else "PASS")
            self._save(traj)
            if not need_patch:
                break
            # --- Patch đúng assertion hỏng, hội thoại MỚI (context cũ quá dài gây timeout/429) ---
            patch_msgs = [
                solver_msgs[0], solver_msgs[1],
                {"role": "user", "content":
                    "AUDITOR BÁC CÁC ĐIỂM SAU — sửa đúng các điểm đó bằng dữ liệu/script đã có trong /app/work; "
                    "đọc lại /app/output hiện tại; không khám phá lại, không thao tác lại đối tượng đã quyết/gửi trùng:\n"
                    + build_patch_user(failed)}]
            await self._loop(client, environment, patch_msgs,
                             self._models(("v-pro",)),
                             time.time() + min(90, max(0, TOTAL_BUDGET - (time.time() - start) - 15)),
                             traj, f"patch{round_no}", context, max_steps=14)
            await self._sync_gui_answer(environment, traj, f"patch{round_no}")
            traj[f"verify_after_patch{round_no}"] = await self._verify_output(environment)
            traj["final_status"] = ("FAIL" if traj[f"verify_after_patch{round_no}"]
                                    else "UNVERIFIABLE")
            self._save(traj)
        self._save(traj)
