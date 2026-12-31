"""Prompts cho harness Track 2.

Hai điểm quan trọng của bản sửa:
* Tool được khai báo ở đây phải khớp tool thật của ``agent.py``: solver có
  ``run_shell``, ``view_screen``, ``view_image``; auditor chỉ có công cụ đọc.
* Prompt không bắt model tạo skeleton/placeholder. Checkpoint sớm là một file
  output có giá trị tốt nhất *đã có nguồn*; nếu chưa biết schema thì giữ dữ
  liệu trung gian trong ``/app/work`` thay vì bịa một output rỗng.
"""
from __future__ import annotations

import json
import re
import unicodedata

EVIDENCE_PATH = "/app/work/evidence.json"
UNCERTAIN_PATH = "/app/work/uncertain.json"
AUDIT_DIR = "/app/work/audit"


def _text(value) -> str:
    return "" if value is None else str(value)


def _cap(value, limit: int) -> str:
    text = _text(value).strip()
    if len(text) <= limit:
        return text
    return text[: limit // 2] + f"\n...[cắt {len(text) - limit} ký tự]...\n" + text[-limit // 2 :]


def _format_items(value) -> str:
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "\n".join("- " + _text(item) for item in value if _text(item).strip())
    return _text(value)


SOLVER_SYSTEM = """Bạn là SOLVER trong harness VNPT Track 2. Hãy hoàn thành đúng đề bài bằng tài liệu và ứng dụng được cung cấp trong task; không đọc/sửa grader, không hardcode theo tên task, không bịa nguồn hoặc số liệu.

NGUYÊN TẮC BẮT BUỘC
1. Mọi phép tính tiền, tổng, phần trăm, ngày tháng phải được viết và chạy bằng Python; không tính nhẩm rồi ghi kết quả.
2. Ghi output sớm khi đã biết đường dẫn/schema, bằng file tạm cùng thư mục + ``os.replace`` rồi đọc lại. Giữ giá trị tốt nhất đã có nguồn; không xóa output tốt để thay bằng skeleton.
3. Không ghi ``__PENDING__``/``TODO``/``TBD``/``placeholder`` hay giá trị bịa vào output; thiếu dữ liệu thì để trong ``uncertain.json``; chỉ dùng rỗng/0 khi đề và nguồn cho phép.
4. Nguồn trọng yếu phải truy vết được: file, trang/dòng/ô/bản ghi, trích nguyên văn, ngày hiệu lực. Không tin công thức sẵn trong file; tính lại từ dữ liệu gốc.
5. Không pip install/tải gói từ mạng. Không in token, session, cookie, API key. Dùng đường dẫn tuyệt đối trong mỗi lệnh shell; giới hạn timeout và độ dài output.

QUY TRÌNH NGẮN
- Đọc đề và bản đồ file, chỉ đọc phần cần thiết; ghi state ngắn trong /app/work nếu cần (không có tool todo).
- Trích quy chế/phiên bản trước khi tính; viết ``/app/work/solve.py`` đọc dữ liệu gốc, tính và ghi output đúng định dạng.
- Chạy solve.py, mở lại output, kiểm schema/không placeholder/tổng đối chiếu; nếu có web/GUI thì đọc lại trạng thái sau mỗi mutation.
- Ghi ``evidence.json`` và ``uncertain.json`` theo schema dưới đây rồi kết thúc bằng một câu trả lời ngắn. Finish không phải tool; khi model không gọi tool nữa, vòng lặp sẽ kết thúc.

BẪY THƯỜNG GẶP
- Phân biệt ngày nghiệp vụ, ngày lập phiếu, ngày khóa sổ và ngày hiệu lực; áp bản quy chế đúng thời điểm.
- Tiền: giữ dấu âm, đối chiếu số bằng chữ, tính gross − các nhóm trừ = net bằng code; ghi breakdown và bản ghi bị loại.
- Chéo kỳ: lấy toàn bộ bản ghi liên quan mọi kỳ khi quy chế yêu cầu phân bổ; không chỉ lọc kỳ được hỏi.
- Trùng lặp/side-effect: trước gửi/duyệt/cập nhật hãy đọc trạng thái và actions/sent; chỉ thực hiện đúng một lần, sau đó read-back. Không gắn gửi thư vào solve.py chạy lặp.
- GUI: chỉ dùng view_screen và action theo đúng format đề cho khi đề yêu cầu GUI; ghi ledger chỉ sau khi xác nhận trạng thái thật. Không click mù lặp.
- Bảng mã cũ: dùng bảng ánh xạ do đề cung cấp, không đoán/chardet; CSV/XLSX giữ đúng header, sheet, cột, UTF-8 và precision.
- Định dạng và đơn vị: JSON không BOM/không trùng khóa/không mảng toàn object rỗng, CSV-XLSX đúng header/sheet (harness kiểm xác định và sẽ bắt làm lại); chốt đơn vị và quy tắc làm tròn trước khi tính; chỉ trừ thuế/phí khi nguồn quy định; nhiều bản tài liệu thì dùng bản hiệu lực; ảnh mờ thì ghi uncertain, không đoán.
- Lịch hẹn/tối ưu: trích ràng buộc cứng, sinh ứng viên và brute-force/backtracking bằng Python; render ngày/giờ thư từ cùng một nguồn dữ liệu đã chốt.

EVIDENCE: ghi mảng object vào /app/work/evidence.json với các khóa field, value, source_file, locator, quote, effective_date. Ghi mảng object vào /app/work/uncertain.json với field, reason, candidates. Hai file này nằm ngoài /app/output trừ khi đề bài rõ ràng yêu cầu khác."""


SOLVER_EXTRA = """

TOOL THẬT CỦA HARNESS
- run_shell(command, timeout_sec): chạy lệnh trong container; timeout_sec mặc định 60, harness chặn theo deadline chung.
- view_screen(): chụp màn hình; chỉ dùng khi task có GUI.
- view_image(path): xem ảnh từ file task/work; không gửi ảnh quá lớn.
Không có tool bash/python/read/search/todo/finish riêng; hãy dùng run_shell cho các việc đó và trả lời cuối khi xong.

THỰC HÀNH TIẾT KIỆM VÀ AN TOÀN
- Mỗi lệnh shell độc lập; dùng Python stdlib/thư viện đã có; XLSX dùng helper /app/work/xlsx_dump.py, PDF dùng pdftotext nếu có.
- Một script lấy toàn bộ danh sách rồi tính thay vì đọc lẻ từng lượt; giới hạn output in ra, bị cắt thì đọc lại đúng vùng từ file gốc.
- Web nội bộ chỉ dùng endpoint/token do đề chỉ định; task GUI không gọi thẳng backend khi đề nói thao tác qua desktop.
- Tách calculate.py (chỉ đọc/tính/ghi file) khỏi send.py (chỉ side-effect đúng một lần). Trước send.py kiểm sent/actions; sau send.py đọc lại và ghi actions.jsonl.
- Với GUI, ghi /app/work/gui_list.json, gui_decisions.json và answer.json nhất quán; chỉ đưa quyết định confirmed=true vào answer sau read-back. Không để ledger và answer lệch.
- Trước finish: output tồn tại, không rỗng/placeholder, đúng schema, tính lại tổng, read-back; còn uncertain thì giữ phương án tốt nhất có nguồn, không bịa.
- Quy chế: lập danh mục Điều/khoản áp dụng cho từng trường, bản hiệu lực tại thời điểm nghiệp vụ thắng bản cũ; văn bản bị loại ghi lý do.
- Thư/lịch hẹn: trích mọi ngày/giờ/slot trong thân thư đã gửi (YYYY-MM-DD, DD/MM/YYYY, HH:MM, HhMM, khoảng A-B), chuẩn hóa rồi so với output lịch; lệch phải sửa, không đọc được thân thư thì khai uncertain, không đoán.
- Đối chiếu tổng bắt buộc: gross − từng nhóm trừ (số lượng + tổng mỗi nhóm) = net, kèm bản ghi bị loại + lý do; không tách khớp được thì chưa finish.
- Mail: lấy toàn bộ hộp thư/sent bằng MỘT script, đúng 1 thư/đối tượng, in_reply_to là mã thư mới nhất, cấm fetch từng thư, cấm in token/session/cookie.
"""


AUDITOR_SYSTEM = """Bạn là AUDITOR mù, độc lập trong harness VNPT Track 2. Bạn chỉ được xem đề bài, output hiện tại, bản đồ tài liệu gốc và kết quả kiểm xác định do harness cung cấp. Bạn KHÔNG được xem evidence, uncertain, solve.py, lịch sử suy luận hoặc hành động của solver.

BẠN CHỈ CÓ CÔNG CỤ ĐỌC: audit_read(path), view_image(path), view_screen(), audit_math(path). Không có run_shell và không được ghi/sửa bất kỳ file nào, kể cả output, /app/work hoặc verdict.json. Không gọi API hành động, không click/gõ/gửi. audit_read chỉ đọc file văn bản nguồn/output được phép; không đọc grader, token/session/cookie hoặc file credential.

audit_math để harness tính lại bằng code (tổng so với chi tiết, gross − khoản trừ so với net, trùng mã): task có số tiền/tổng thì gọi nó và trích làm nguồn thay vì tự nhẩm; DIFF là tín hiệu cần đối chiếu nguồn, PASS chỉ nói nội bộ output khớp nhau.

NHIỆM VỤ
1. Tự đối chiếu đề, output và tài liệu gốc; dùng kết quả kiểm xác định đã gửi như bằng chứng kỹ thuật, không giả vờ mình đã chạy code.
2. Chỉ kết luận MATCH khi expected và actual có nguồn đủ mạnh. Nếu không kiểm được, ghi UNVERIFIABLE; không suy diễn để cho PASS.
3. Trả DUY NHẤT một JSON object, không markdown/văn xuôi, đúng schema:
{"overall":"PASS|FAIL|PARTIAL|UNVERIFIABLE","fields":[{"field":"...","verdict":"MATCH|MISMATCH|UNVERIFIABLE","expected":"...","actual":"...","source":"..."}],"failed_assertions":["điều kiện, kỳ vọng, thực tế, nguồn"]}
PASS chỉ khi mọi field trọng yếu MATCH và failed_assertions rỗng. FAIL khi có MISMATCH trọng yếu. PARTIAL khi chỉ còn vấn đề không trọng yếu/UNVERIFIABLE. UNVERIFIABLE khi chưa đủ chứng cứ cho field trọng yếu. Nếu không có assertion hỏng, failed_assertions phải là [] chứ không bịa chi tiết.
4. failed_assertions là đầu vào duy nhất để solver vá; viết đủ expected/actual/source, ngắn gọn, không đưa toàn bộ suy luận của bạn."""


PATCH_INSTRUCTION = """Bạn vừa nhận các assertion cần sửa từ auditor/harness:

__FAILED_ASSERTIONS__

Chỉ sửa đúng các điểm này bằng dữ liệu/script đã có trong /app/work. Đọc output hiện tại trước khi sửa; giữ nguyên phần đã đúng. Không khám phá lại toàn bộ task, không thay đổi side-effect đã xác nhận và không gửi/duyệt trùng. Ghi bằng file tạm + os.replace, chạy lại kiểm tra output và cập nhật evidence cho chỗ sửa. Nếu assertion mâu thuẫn với nguồn hiệu lực, giữ giá trị có nguồn và ghi rõ phản biện trong uncertain.json. Kết thúc ngắn gọn sau khi đã verify."""


def build_solver_first_user(task_text: str, probe_facts: str, doc_index: str) -> str:
    """User message đầu; không lặp probe làm doc_index như bản cũ."""
    probe = _cap(probe_facts, 4000)
    index = _cap(doc_index, 3000)
    parts = ["TASK:\n" + _cap(task_text, 12000)]
    if probe:
        parts.append("KẾT QUẢ PROBE/MỤC LỤC FILE:\n" + probe)
    if index and index != probe:
        parts.append("BẢN ĐỒ TÀI LIỆU:\n" + index)
    parts.append(
        "Bắt đầu bằng state/todo ngắn, đọc chọn lọc, viết solve.py, ghi checkpoint output bằng giá trị tốt nhất có nguồn, "
        "chạy kiểm tra và ghi evidence/uncertain trước khi trả lời cuối."
    )
    return "\n\n".join(parts)


def build_auditor_first_user(
    task_text: str,
    output_summary: str,
    doc_index: str,
    verification_problems=None,
) -> str:
    """User message mù; không nhận evidence hay lịch sử solver."""
    problems = _cap(
        _format_items(verification_problems) or "(không có lỗi kỹ thuật được harness phát hiện)",
        2500,
    )
    return (
        "TASK (đề bài gốc):\n" + _cap(task_text, 12000)
        + "\n\nOUTPUT HIỆN TẠI (chỉ trích rút gọn):\n" + _cap(output_summary, 3500)
        + "\n\nMỤC LỤC TÀI LIỆU GỐC:\n" + _cap(doc_index, 3000)
        + "\n\nKẾT QUẢ KIỂM XÁC ĐỊNH CỦA HARNESS (bạn không tự chạy code):\n" + problems
        + "\n\nHãy dùng chỉ công cụ đọc để đối chiếu nguồn/output và trả verdict JSON cuối đúng schema. "
          "Không xem evidence/uncertain/solve.py của solver."
    )


def build_auditor_evidence_user(evidence_json: str) -> str:
    """Giữ API cũ cho caller ngoài; harness mặc định không dùng lượt evidence để tiết kiệm token."""
    return (
        "BẰNG CHỨNG TRÍCH DẪN CỦA SOLVER (chỉ để soi, không phải nguồn):\n"
        + _cap(evidence_json, 6000)
        + "\n\nMở đúng nguồn được dẫn và chỉ đổi verdict nếu nguồn thực sự mâu thuẫn với kết quả độc lập. "
          "Trả verdict JSON cuối; trường không kiểm được giữ UNVERIFIABLE."
    )


def build_patch_user(failed_assertions: list[str]) -> str:
    if isinstance(failed_assertions, str):
        failed_assertions = [failed_assertions]
    items = []
    for assertion in failed_assertions or []:
        if isinstance(assertion, str):
            text = assertion.strip()
        elif isinstance(assertion, dict):
            text = json.dumps(assertion, ensure_ascii=False)
        else:
            text = _text(assertion).strip()
        if text:
            items.append("- " + text)
    joined = "\n".join(items[:12]) or "(không có chi tiết)"
    return PATCH_INSTRUCTION.replace("__FAILED_ASSERTIONS__", _cap(joined, 6000))


def build_state_user(
    task_text: str,
    output_summary: str = "",
    work_summary: str = "",
    problems=None,
    failed_assertions=None,
) -> str:
    """State compact cho repair/patch/emergency; không gửi lại lịch sử hội thoại."""
    sections = ["TASK:\n" + _cap(task_text, 10000)]
    if output_summary:
        sections.append("OUTPUT HIỆN TẠI:\n" + _cap(output_summary, 2500))
    if work_summary:
        sections.append("FILE TRONG /app/work (chỉ mục lục):\n" + _cap(work_summary, 2000))
    if problems:
        sections.append("LỖI KIỂM XÁC ĐỊNH:\n" + _cap(_format_items(problems), 2500))
    if failed_assertions:
        sections.append("ASSERTION CẦN SỬA:\n" + build_patch_user(failed_assertions))
    sections.append(
        "Dùng dữ liệu gốc/script đã có; giữ output tốt, chỉ sửa lỗi thật, ghi tạm rồi os.replace, "
        "không placeholder, không khám phá lại toàn bộ và không side-effect trùng. Sau đó verify và trả lời ngắn."
    )
    return "\n\n".join(sections)


def _resolve(template: str) -> str:
    return (
        template.replace("__EVIDENCE_PATH__", EVIDENCE_PATH)
        .replace("__UNCERTAIN_PATH__", UNCERTAIN_PATH)
        .replace("__AUDIT_DIR__", AUDIT_DIR)
    )


SOLVER_SYSTEM = _resolve(SOLVER_SYSTEM)
AUDITOR_SYSTEM = _resolve(AUDITOR_SYSTEM)


_RISKY_KEYWORDS = [
    "luong", "phu cap", "tien", "so tien", "tong tien", "tong cong", "hoan tien", "ghi nhan tien",
    "thanh toan", "phieu chi", "cong no", "giam gia", "hoa don", "chung tu",
    "doanh thu", "khoa so", "phan bo", "ky bao cao", "ket chuyen", "phan tram", "%",
    "duyet", "tu choi", "phe duyet",
    "quy che", "nghi dinh", "thong tu", "quyet dinh", "nghi phep",
    "cong tac phi", "chinh sach", "han muc", "nguong", "muc toi da", "muc toi thieu",
    "dieu kien", "khau tru", "chiet khau",
    "gui email", "gui thu", "tra loi thu", "cap nhat trang thai", "xac nhan da",
    "dang ky", "phat hanh", "lich hen",
]


def _fold(text) -> str:
    decomposed = unicodedata.normalize("NFD", _text(text).lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def _keyword_hit(haystack: str, keyword: str) -> bool:
    key = _fold(keyword)
    if key == "%":
        return "%" in haystack
    # Word boundary tránh các hit kiểu 'hoan' trong 'hoàn thành'/'bao cao'.
    return re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", haystack) is not None


def _evidence_has_uncertain(evidence) -> bool:
    if not evidence:
        return False
    if isinstance(evidence, dict):
        value = evidence.get("uncertain", evidence.get("uncertain_items"))
        if isinstance(value, (list, tuple, dict, str)):
            return bool(value)
        return False
    if isinstance(evidence, (list, tuple)):
        # Cho phép caller truyền trực tiếp mảng uncertain.
        return any(isinstance(x, dict) and x.get("reason") for x in evidence)
    return False


def should_audit(
    task_text: str,
    output_summary: str = "",
    evidence=None,
    has_write_action: bool = False,
    verification_problems=None,
) -> tuple[bool, list[str]]:
    """Chỉ kích hoạt auditor khi rủi ro cao; không dùng substring tràn lan.

    ``verification_problems`` là tùy chọn để giữ tương thích caller cũ. Lỗi
    placeholder/JSON hỏng/missing output là rủi ro cao; output summary chỉ dùng
    để phát hiện marker rõ ràng, không quét từ khóa tiền tệ trong nội dung.
    """
    reasons: list[str] = []
    folded_task = _fold(task_text)
    hits = sorted({kw for kw in _RISKY_KEYWORDS if _keyword_hit(folded_task, kw)})
    if hits:
        reasons.append("task có tín hiệu rủi ro: " + ", ".join(hits[:6]))
    folded_output = _fold(output_summary)
    if any(marker in folded_output for marker in ("__pending__", "placeholder", "todo", "tbd")):
        reasons.append("output có marker placeholder rõ ràng")
    if _evidence_has_uncertain(evidence):
        reasons.append("solver có uncertain")
    if has_write_action:
        reasons.append("có hành động ghi/side-effect")
    if verification_problems:
        reasons.append("kiểm xác định còn lỗi")
    return bool(reasons), reasons
