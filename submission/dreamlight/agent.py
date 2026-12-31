"""DREAM LIGHT harness — bản sửa an toàn cho VNPT Track 2.

Thiết kế chính:
* checkpoint output trong container sau mỗi tool call và trước mỗi pha sửa;
* verifier xác định chỉ báo lỗi rõ ràng, không tự bịa schema/đáp án;
* auditor mù chỉ có tool đọc và chỉ chạy khi có tín hiệu rủi ro;
* model request chỉ dùng field OpenAI/gateway đã biết, temperature=0,
  stream=false; riêng model v-pro gửi ``reasoning_effort="low"`` (đúng như
  ``_call_model``), không gửi extra_body/field lạ khác;
* "đã có output" lấy từ signature của bước verify, không chỉ từ snapshot, để
  snapshot timeout/hết ngân sách không làm harness tưởng output trống;
* retry có backoff + circuit-breaker, deadline dùng monotonic clock.
"""
from __future__ import annotations

import asyncio
import base64
import datetime
import email.utils
import json
import os
import re
import shlex
import tempfile
import time
from typing import Any

from harbor.agents.base import AgentCapabilities, BaseAgent
from harbor.agents.terminus_2.terminus_2 import Terminus2
from openai import AsyncOpenAI

from dreamlight.prompts import (
    AUDITOR_SYSTEM,
    SOLVER_EXTRA,
    SOLVER_SYSTEM,
    build_auditor_first_user,
    build_solver_first_user,
    build_state_user,
    should_audit,
)


TOTAL_BUDGET = 540  # Ngân sách nội bộ 9 phút; chưa đối chiếu thể lệ riêng, chừa thời gian Harbor.
FINAL_RESERVE = 25
MAX_IMAGE_B64 = 500_000
CONTEXT_TOKEN_LIMIT = 11_000
HARBOR_INFRA_ERRORS = {
    "ServiceUnavailableError",
    "InternalServerError",
    "APIConnectionError",
    "RateLimitError",
}


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _return_code(result, default=0):
    value = _get(result, "return_code", None)
    if value is None:
        value = _get(result, "returncode", default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _json_safe(value: Any):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, set):
        return [_json_safe(v) for v in sorted(value, key=lambda item: str(item))]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _json_safe(model_dump(exclude_none=True))
        except Exception:
            pass
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return _json_safe(to_dict())
        except Exception:
            pass
    return str(value)


def _truncate(value, limit=5000):
    text = "" if value is None else str(value)
    limit = max(20, int(limit))
    if len(text) <= limit:
        return text
    marker = f"\n...[cắt {len(text) - limit} ký tự]...\n"
    keep = max(0, (limit - len(marker)) // 2)
    if not keep:
        return marker.strip()
    return text[:keep] + marker + text[-keep:]


def _estimate_tokens(messages, max_tokens=None):
    """Ước lượng thô để compaction; không dùng như usage thật của gateway."""
    del max_tokens  # giữ signature tương thích; không giới hạn 60k như bản cũ
    total = 0
    for message in messages or []:
        content = _get(message, "content", "")
        if isinstance(content, str):
            total += len(content.encode("utf-8", "replace")) // 4
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    total += len(part.encode("utf-8", "replace")) // 4
                    continue
                kind = _get(part, "type", "")
                if kind == "text":
                    text = _get(part, "text", "")
                    total += len(str(text).encode("utf-8", "replace")) // 4
                elif kind == "image_url":
                    total += 1000
                else:
                    total += len(json.dumps(_json_safe(part), ensure_ascii=False)) // 4
        elif content is not None:
            total += len(json.dumps(_json_safe(content), ensure_ascii=False)) // 4
        for call in _get(message, "tool_calls", []) or []:
            function = _get(call, "function", {})
            total += len(str(_get(function, "arguments", "") or "")) // 4
    return total


def _message_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif _get(part, "type", "") == "text":
                texts.append(str(_get(part, "text", "") or ""))
        return " ".join(texts)
    if content is None:
        return ""
    return json.dumps(_json_safe(content), ensure_ascii=False)


def _compact_messages(messages, token_limit=CONTEXT_TOKEN_LIMIT):
    """Giới hạn context mà không để tool_call mồ côi.

    Chỉ giữ các message trước assistant/tool đầu tiên (thường system + task),
    rồi thay toàn bộ lịch sử cũ bằng một user summary. Nếu task gốc quá lớn,
    phần fallback còn cắt cả system/task; không bao giờ giữ một assistant
    tool_call mà bỏ mất tool response.
    """
    if not messages:
        return messages
    # Cắt sớm tool output/ảnh cũ ngay cả khi chưa cần reset hội thoại.
    for message in messages[:-3]:
        role = _get(message, "role", "")
        content = _get(message, "content", "")
        if role == "tool" and isinstance(content, str) and len(content) > 1800:
            message["content"] = _truncate(content, 1800)
        elif isinstance(content, list):
            changed = []
            for part in content:
                if not isinstance(part, str) and _get(part, "type", "") == "image_url":
                    changed.append({"type": "text", "text": "[ảnh đã xem; đọc lại file nếu cần]"})
                else:
                    changed.append(part)
            message["content"] = changed
    if len(messages) <= 18 and _estimate_tokens(messages) <= token_limit:
        return messages

    prefix = []
    for message in messages:
        if _get(message, "role", "") in ("assistant", "tool"):
            break
        prefix.append(message)
    recent = messages[len(prefix):]
    summary_parts = []
    for message in recent[-8:]:
        role = _get(message, "role", "unknown")
        text = _message_text(_get(message, "content", ""))
        if text.strip():
            summary_parts.append(f"[{role}] {_truncate(text, 900)}")
    summary_text = (
        "LỊCH SỬ CŨ ĐÃ ĐƯỢC TÓM TẮT ĐỂ GIẢM CONTEXT. Không tin tóm tắt hơn file gốc; "
        "đọc lại đúng file khi cần. Tiếp tục từ trạng thái hiện tại:\n"
        + _truncate("\n".join(summary_parts), 5000)
    )
    # Copy shallow để không giữ reference tới tool_call cũ trong prefix.
    compact = [dict(message) for message in prefix]
    for message in compact:
        content = _get(message, "content", "")
        if isinstance(content, str) and len(content) > 12000:
            message["content"] = _truncate(content, 12000)
        elif isinstance(content, list):
            message["content"] = _truncate(_message_text(content), 12000)
    if recent or not compact:
        compact.append({"role": "user", "content": summary_text})
    if not compact:
        compact = [{"role": "user", "content": summary_text}]

    # Với token_limit nhỏ (test) hoặc prompt/task bất thường lớn, giảm dần
    # tới khi ước lượng nằm trong giới hạn; luôn chuyển nội dung về text.
    for _ in range(8):
        if _estimate_tokens(compact) <= token_limit:
            break
        for message in compact:
            text = _message_text(_get(message, "content", ""))
            message["content"] = _truncate(text, max(40, len(text) // 2))
    if _estimate_tokens(compact) > token_limit and len(compact) > 3:
        # Chỉ giữ system/task/summary; không để nhiều user message ban đầu
        # làm vượt cap sau khi đã cố cắt.
        system = next((m for m in compact if _get(m, "role", "") == "system"), None)
        task = next((m for m in compact if _get(m, "role", "") == "user"), None)
        compact = ([dict(system)] if system else []) + ([dict(task)] if task else [])
        compact.append({"role": "user", "content": _truncate(summary_text, 1500)})
    messages[:] = compact
    return messages


def _tool_call_id(call, index):
    return str(_get(call, "id", "") or f"call_{index}")


def _dedupe_call_ids(message, used_ids, step):
    """Bảo đảm tool_call_id không thiếu/không trùng trong cả lượt chạy.

    Gateway có thể trả id rỗng hoặc dùng lại id cũ; gửi lại history như vậy
    dễ bị 400 giữa pha và mất phần còn lại của bài. Chỉ đổi khi cần.
    """
    calls = message.get("tool_calls") or []
    for index, call in enumerate(calls):
        call_id = str(call.get("id") or "")
        if not call_id or call_id in used_ids:
            call_id = "call_%s_%s" % (step, index)
            call["id"] = call_id
        used_ids.add(call_id)
    return message


def _assistant_message(message) -> dict:
    """Whitelist field khi đưa assistant message trở lại API.

    Không dùng model_dump() nguyên xi: các field refusal/audio/function_call lạ
    của gateway có thể bị gateway từ chối ở lượt tiếp theo.
    """
    content = _get(message, "content")
    if content is None:
        content = ""
    elif isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append({"type": "text", "text": part})
                continue
            kind = _get(part, "type", "")
            if kind == "text":
                parts.append({"type": "text", "text": str(_get(part, "text", "") or "")})
            elif kind == "image_url":
                image = _get(part, "image_url", {})
                url = _get(image, "url", "") if not isinstance(image, str) else image
                if isinstance(url, str) and url.startswith("data:image/"):
                    parts.append({"type": "image_url", "image_url": {"url": url}})
        content = parts
    elif not isinstance(content, str):
        content = json.dumps(_json_safe(content), ensure_ascii=False)
    result = {"role": "assistant", "content": content}
    calls = []
    for index, call in enumerate(_get(message, "tool_calls", []) or []):
        function = _get(call, "function", {})
        name = _get(function, "name", "")
        if not name:
            continue
        arguments = _get(function, "arguments", "{}")
        if not isinstance(arguments, str):
            arguments = json.dumps(_json_safe(arguments), ensure_ascii=False)
        calls.append({
            "id": _tool_call_id(call, index),
            "type": "function",
            "function": {"name": str(name), "arguments": arguments or "{}"},
        })
    if calls:
        result["tool_calls"] = calls
    return result


VALID_OVERALL = {"PASS", "FAIL", "PARTIAL", "UNVERIFIABLE"}


def _norm(value):
    return str(value).strip().upper() if value is not None else ""


def _parse_verdict(text):
    if not isinstance(text, str) or not text.strip():
        return None
    text = text[:40000]
    decoder = json.JSONDecoder()
    found = None
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except (ValueError, TypeError):
            index = start + 1
            continue
        if isinstance(obj, dict) and _norm(obj.get("overall")) in VALID_OVERALL:
            found = obj
            # raw_decode trả về end tuyệt đối khi truyền start vào text.
            index = max(end, start + 1)
        else:
            # Nếu object ngoài không phải verdict, vẫn quét object con bên trong
            # (ví dụ {"result": {...verdict...}}) thay vì bỏ qua cả khối.
            index = start + 1
    return found


def _fmt_mismatch(field):
    return (
        f"{field.get('field', '?')}: kỳ vọng {field.get('expected')!r}, "
        f"thực tế {field.get('actual')!r}, nguồn {field.get('source', '?')}"
    )


def arbiter(verdict):
    """Trả (có_patch, assertion_hành_động_được).

    verdict rỗng/không rõ hoặc FAIL không có chi tiết không được biến thành
    một patch mù. Lý do vẫn được ghi vào trajectory nhưng có_patch=False.
    """
    if not isinstance(verdict, dict):
        return False, ["[UNPARSED_VERDICT] auditor không trả JSON hợp lệ; giữ output"]
    overall = _norm(verdict.get("overall"))
    if overall not in VALID_OVERALL:
        return False, [f"[BAD_OVERALL] overall={verdict.get('overall')!r}; giữ output"]
    raw_fields = verdict.get("fields")
    fields = [f for f in raw_fields if isinstance(f, dict)] if isinstance(raw_fields, list) else []
    mismatches = [f for f in fields if _norm(f.get("verdict")) in ("MISMATCH", "FAIL")]
    raw_failed = verdict.get("failed_assertions")
    if isinstance(raw_failed, str):
        raw_failed = [raw_failed]
    failed = []
    if isinstance(raw_failed, list):
        for item in raw_failed:
            if isinstance(item, str) and item.strip():
                failed.append(item.strip())
            elif isinstance(item, dict) and item:
                failed.append(json.dumps(item, ensure_ascii=False))
    if failed or mismatches:
        detail = failed or [_fmt_mismatch(f) for f in mismatches]
        return True, detail[:12]
    if overall == "PASS":
        if fields and all(_norm(f.get("verdict")) == "MATCH" for f in fields):
            return False, []
        if fields:
            detail = [_fmt_mismatch(f) for f in fields if _norm(f.get("verdict")) != "MATCH"]
            return True, ["[PASS_NOT_CLEAN] " + "; ".join(detail[:5])]
        return False, ["[PASS_RONG] PASS nhưng không có field; giữ output"]
    if overall == "FAIL":
        return False, ["[FAIL_NO_DETAIL] FAIL nhưng không có assertion; giữ output"]
    # PARTIAL/UNVERIFIABLE sạch: giữ output, không tiêu token patch.
    return False, []


def _status_code(error):
    status = getattr(error, "status_code", None)
    if status is None:
        status = _get(error, "status_code")
    if status is None:
        response = getattr(error, "response", None)
        status = _get(response, "status_code")
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _is_retryable_model_error(error):
    name = type(error).__name__
    status = _status_code(error)
    timeout_names = {
        "APITimeoutError", "TimeoutError", "TimeoutException", "ConnectTimeout",
        "ReadTimeout", "WriteTimeout", "PoolTimeout",
    }
    return (
        name in HARBOR_INFRA_ERRORS
        or name in timeout_names
        or isinstance(error, (TimeoutError, asyncio.TimeoutError))
        or status == 429
        or (status is not None and status >= 500)
    )


def _retry_after(error):
    response = getattr(error, "response", None)
    headers = _get(response, "headers", {}) or {}
    value = None
    if hasattr(headers, "get"):
        for key in ("retry-after", "Retry-After"):
            value = headers.get(key)
            if value is not None:
                break
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            date = email.utils.parsedate_to_datetime(str(value))
            if date.tzinfo is None:
                date = date.replace(tzinfo=datetime.timezone.utc)
            return max(0.0, date.timestamp() - time.time())
        except Exception:
            return None


def _redact(text):
    value = _truncate(text, 5000)
    value = re.sub(
        r"(?i)(token|session|cookie|api[_-]?key)(\s*[:=]\s*)[^\s,;]+",
        r"\1\2<redacted>",
        value,
    )
    return re.sub(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1<redacted>", value)


TOOLS = [
    {"type": "function", "function": {
        "name": "run_shell",
        "description": "Chạy một lệnh bash trong container nhiệm vụ.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "timeout_sec": {"type": "integer", "description": "Mặc định 60, harness chặn theo deadline."},
        }, "required": ["command"]}},
    },
    {"type": "function", "function": {
        "name": "view_screen",
        "description": "Chụp và xem màn hình desktop ảo (chỉ đọc).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "view_image",
        "description": "Xem file ảnh trong container.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
        }, "required": ["path"]},
    }},
]


AUDITOR_TOOLS = [
    {"type": "function", "function": {
        "name": "audit_read",
        "description": "Đọc một file văn bản nguồn/output; chỉ đọc, không ghi.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "max_chars": {"type": "integer"},
        }, "required": ["path"]},
    }},
    {"type": "function", "function": {
        "name": "audit_math",
        "description": "Harness tính lại số học trên output: tổng so với chi tiết, gross trừ khoản trừ so với net, trùng mã. Chỉ đọc.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File JSON trong /app/output; bỏ trống để quét tối đa 3 file."},
        }, "required": []},
    }},
    {"type": "function", "function": {
        "name": "view_screen",
        "description": "Chụp màn hình hiện tại để đọc trạng thái; không action.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "view_image",
        "description": "Xem ảnh nguồn/output; chỉ đọc.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
        }, "required": ["path"]},
    }},
]


GUARD_SOURCE = r"""
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

APP_ROOT = Path(os.environ.get("DREAMLIGHT_APP_ROOT", "/app"))
OUT = Path(os.environ.get("DREAMLIGHT_OUT", str(APP_ROOT / "output")))
WORK = Path(os.environ.get("DREAMLIGHT_WORK", str(APP_ROOT / "work")))
ROOT = WORK / ".dreamlight_checkpoints"
STATE = ROOT / "state.json"
MAX_README = 200000
# Không nhân bản output lớn vô hạn sau mỗi tool call; gói nộp vẫn có giới hạn 200 MB.
MAX_CHECKPOINT_BYTES = 50 * 1024 * 1024


def remove_path(path):
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def read_json(path, default=None):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if value is not None else default
    except Exception:
        return default


def string_list(value):
    if not isinstance(value, (list, tuple, set)):
        return []
    return [item for item in value if isinstance(item, str)]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp-" + str(os.getpid()))
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature(path=OUT):
    path = Path(path)
    if not path.exists():
        return {"exists": False, "files": 0, "bytes": 0, "sha256": "missing"}
    if not path.is_dir():
        return {"exists": True, "files": 1, "bytes": path.stat().st_size,
                "sha256": file_hash(path)}
    entries = []
    total = 0
    for item in sorted(path.rglob("*"), key=lambda p: str(p.relative_to(path))):
        rel = item.relative_to(path).as_posix()
        if item.is_symlink():
            entries.append({"path": rel, "symlink": os.readlink(item)})
        elif item.is_file():
            size = item.stat().st_size
            total += size
            entries.append({"path": rel, "bytes": size, "sha256": file_hash(item)})
    blob = json.dumps(entries, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    regular_files = sum(1 for entry in entries if "sha256" in entry)
    return {"exists": True, "files": regular_files, "bytes": total,
            "sha256": hashlib.sha256(blob).hexdigest()}


def checkpoint_valid(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
        return False
    checkpoint = ROOT / name
    meta = read_json(ROOT / (name + ".json"))
    return bool(
        checkpoint.is_dir() and isinstance(meta, dict)
        and signature(checkpoint) == meta.get("signature")
    )


def output_files(root=OUT):
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted((p for p in root.rglob("*") if p.is_file() and not p.is_symlink()),
                  key=lambda p: str(p.relative_to(root)))


def snapshot(label):
    ROOT.mkdir(parents=True, exist_ok=True)
    sig = signature()
    if OUT.exists() and not OUT.is_dir():
        return {"status": "error", "reason": "output là file thay vì thư mục", "signature": sig}
    if sig.get("bytes", 0) > MAX_CHECKPOINT_BYTES:
        return {"status": "skipped", "reason": "output vượt ngân sách checkpoint", "signature": sig}
    if not OUT.exists():
        return {"status": "skipped", "reason": "output chưa tồn tại", "signature": sig}
    state = read_json(STATE, {}) or {}
    if not isinstance(state, dict):
        state = {}
    latest = state.get("latest")
    if not isinstance(latest, str):
        latest = None
    if latest and state.get("signature") == sig and checkpoint_valid(latest):
        meta = read_json(ROOT / (latest + ".json"))
        if meta.get("signature") == sig:
            return {"status": "unchanged", "checkpoint": latest, "signature": sig}
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(label or "step"))[:60].strip("._-") or "step"
    name = "%s-%s-%s" % (safe, time.time_ns(), os.getpid())
    tmp = ROOT / (".tmp-" + name)
    final = ROOT / name
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        if OUT.is_dir():
            shutil.copytree(OUT, tmp, symlinks=True)
        else:
            tmp.mkdir(parents=True)
        # Nếu có process nền thay output trong lúc copy, bỏ checkpoint này
        # thay vì lưu một signature không khớp nội dung thực tế.
        if signature(tmp) != sig:
            raise ValueError("output thay đổi trong lúc snapshot")
        os.replace(tmp, final)
        write_json(ROOT / (name + ".json"), {"name": name, "signature": sig, "created": time.time()})
        old_names = [
            n for n in string_list(state.get("checkpoints"))
            if re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", n)
        ]
        protected = {n for n in string_list(state.get("protected")) if checkpoint_valid(n)}
        names = [n for n in old_names if n != name and checkpoint_valid(n)]
        names.append(name)
        # Giữ checkpoint được agent đánh dấu best; chỉ prune checkpoint thường.
        recent = [n for n in names[-4:] if n not in protected]
        keep = list(dict.fromkeys([*protected, *recent, name]))
        state = {"latest": name, "signature": sig, "checkpoints": keep, "protected": sorted(protected)}
        write_json(STATE, state)
        for old in set(old_names) - set(keep):
            if old != name:
                try:
                    remove_path(ROOT / old)
                except Exception:
                    pass
                try:
                    (ROOT / (old + ".json")).unlink()
                except FileNotFoundError:
                    pass
        return {"status": "ok", "checkpoint": name, "signature": sig}
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def protect(name):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", str(name or "")):
        return {"status": "error", "error": "tên checkpoint không hợp lệ"}
    if not checkpoint_valid(str(name)):
        return {"status": "error", "error": "checkpoint thiếu hoặc lệch checksum"}
    state = read_json(STATE, {}) or {}
    if not isinstance(state, dict):
        state = {}
    protected = list(dict.fromkeys([*string_list(state.get("protected")), str(name)]))
    state["protected"] = protected
    names = list(dict.fromkeys([*string_list(state.get("checkpoints")), str(name)]))
    state["checkpoints"] = names
    write_json(STATE, state)
    return {"status": "protected", "checkpoint": name}


def unprotect(name):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", str(name or "")):
        return {"status": "error", "error": "tên checkpoint không hợp lệ"}
    state = read_json(STATE, {}) or {}
    if not isinstance(state, dict):
        state = {}
    state["protected"] = [n for n in string_list(state.get("protected")) if n != str(name)]
    write_json(STATE, state)
    return {"status": "unprotected", "checkpoint": name}


def restore(name):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", str(name or "")):
        return {"status": "error", "error": "tên checkpoint không hợp lệ"}
    if not checkpoint_valid(str(name)):
        return {"status": "error", "error": "checkpoint thiếu hoặc checksum lệch; không động output"}
    meta = read_json(ROOT / (str(name) + ".json"))
    checkpoint = ROOT / str(name)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.parent / (".dreamlight_restore_" + str(os.getpid()))
    # Bản bị loại phải nằm cùng filesystem với OUT: os.replace(OUT, WORK/...)
    # lỗi EXDEV nếu output là mount riêng, đúng lúc cần rollback nhất.
    old = OUT.parent / (".dreamlight_rejected_" + str(name) + "_" + str(os.getpid()))
    if tmp.exists():
        if tmp.is_dir():
            shutil.rmtree(tmp)
        else:
            tmp.unlink()
    try:
        shutil.copytree(checkpoint, tmp, symlinks=True)
        if signature(tmp) != meta.get("signature"):
            raise ValueError("bản copy checkpoint bị lệch checksum")
        had_output = OUT.exists()
        if had_output:
            remove_path(old)
            os.replace(OUT, old)
        try:
            os.replace(tmp, OUT)
        except Exception:
            if had_output and old.exists() and not OUT.exists():
                os.replace(old, OUT)
            raise
        # Chỉ xoá output bị loại sau khi restore đã thành công; nếu rollback
        # thất bại phải giữ old để không mất bản gốc.
        try:
            remove_path(old)
        except Exception:
            pass
        return {"status": "restored", "checkpoint": name, "signature": signature()}
    finally:
        if tmp.exists():
            if tmp.is_dir():
                shutil.rmtree(tmp, ignore_errors=True)
            else:
                tmp.unlink(missing_ok=True)


def no_dup(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def no_const(value):
    raise ValueError("invalid JSON constant " + str(value))


def empty_value(value):
    return value is None or value == "" or value == [] or value == {}


def empty_item(value):
    '''Rỗng theo nghĩa skeleton: None/""/[]/{} hoặc dict/list con cũng rỗng.'''
    if isinstance(value, dict):
        return not value or all(empty_item(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return not value or all(empty_item(v) for v in value)
    return empty_value(value)


def placeholder(text):
    # Không chặn chữ "placeholder" trong một câu giải thích hợp lệ; chỉ chặn
    # marker rõ ràng hoặc giá trị placeholder đứng riêng.
    text = str(text or "")
    if re.search(r"__pending__|__todo__|\bTODO\b|\bTBD\b", text, re.I):
        return True
    return text.strip().lower() in {"placeholder", "[placeholder]", "<placeholder>"}


def contains_placeholder(value):
    if isinstance(value, str):
        return placeholder(value)
    if isinstance(value, dict):
        return any(contains_placeholder(k) or contains_placeholder(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(contains_placeholder(v) for v in value)
    return False


def redact(text):
    # Chỉ dùng cho summary/read gửi model; không sửa file gốc.
    value = re.sub(r"(?i)(token|session|cookie|api[_-]?key)(\s*[:=]\s*)[^\s,;]+",
                   r"\1\2<redacted>", str(text or ""))
    return re.sub(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1<redacted>", value)


def sync_gui():
    answer_path = OUT / "answer.json"
    if not answer_path.is_file():
        return {"status": "skipped", "reason": "thiếu answer.json"}
    try:
        answer = json.loads(answer_path.read_text(encoding="utf-8"))
    except Exception:
        return {"status": "skipped", "reason": "answer không parse được"}
    if not isinstance(answer, dict) or "da_duyet" not in answer or "tu_choi" not in answer:
        return {"status": "skipped", "reason": "schema answer khác"}
    if not isinstance(answer["da_duyet"], list) or not isinstance(answer["tu_choi"], (dict, list)):
        return {"status": "skipped", "reason": "schema da_duyet/tu_choi khác"}
    ledger = None
    for name in ("gui_decisions.json", "gui_ledger.json"):
        candidate = WORK / name
        if candidate.is_file():
            ledger = read_json(candidate)
            break
    if isinstance(ledger, dict) and isinstance(ledger.get("decisions"), (dict, list)):
        ledger = ledger["decisions"]
    if isinstance(ledger, list):
        ledger = {str(x.get("id")): x for x in ledger if isinstance(x, dict) and x.get("id") is not None}
    if not isinstance(ledger, dict):
        return {"status": "skipped", "reason": "thiếu ledger hợp lệ"}
    approve = {"duyet", "approve", "approved", "da_duyet", "chap_nhan", "accept", "yes",
               "duyệt", "đã duyệt", "chấp nhận"}
    reject = {"tu_choi", "reject", "rejected", "khong_duyet", "no", "deny",
              "tu choi", "từ chối", "không duyệt"}
    changed = False
    # Chỉ xóa marker rõ ràng; không đổi schema và không xóa quyết định thật.
    if "__PENDING__" in answer["da_duyet"]:
        answer["da_duyet"] = [x for x in answer["da_duyet"] if x != "__PENDING__"]
        changed = True
    if isinstance(answer["tu_choi"], dict) and "__PENDING__" in answer["tu_choi"]:
        del answer["tu_choi"]["__PENDING__"]
        changed = True
    elif isinstance(answer["tu_choi"], list) and "__PENDING__" in answer["tu_choi"]:
        answer["tu_choi"] = [x for x in answer["tu_choi"] if x != "__PENDING__"]
        changed = True
    for oid, value in ledger.items():
        if not isinstance(value, dict) or value.get("confirmed") is not True:
            continue
        decision = str(value.get("decision", value.get("status", ""))).strip().lower()
        oid = str(oid)
        if decision in approve:
            if oid not in {str(x) for x in answer["da_duyet"]}:
                answer["da_duyet"].append(oid)
                changed = True
            if isinstance(answer["tu_choi"], dict) and oid in answer["tu_choi"] \
                    and answer["tu_choi"][oid] in (None, "", "__PENDING__"):
                del answer["tu_choi"][oid]
                changed = True
            elif isinstance(answer["tu_choi"], list) and oid in answer["tu_choi"]:
                # Không xóa một quyết định từ chối thật; verifier sẽ báo conflict.
                pass
        elif decision in reject:
            if isinstance(answer["tu_choi"], dict):
                if oid not in answer["tu_choi"]:
                    answer["tu_choi"][oid] = value.get("reason_code") or value.get("reason") or "KHAC"
                    changed = True
                elif answer["tu_choi"][oid] in (None, "", "__PENDING__"):
                    answer["tu_choi"][oid] = value.get("reason_code") or value.get("reason") or "KHAC"
                    changed = True
            elif oid not in {str(x) for x in answer["tu_choi"]}:
                answer["tu_choi"].append(oid)
                changed = True
    if changed:
        tmp = answer_path.with_name(".answer.json.tmp-" + str(os.getpid()))
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(answer, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, answer_path)
    return {"status": "synced" if changed else "noop", "changed": changed}


def verify(root=OUT):
    root = Path(root)
    problems, warnings = [], []
    files = output_files(root)
    if not root.exists() or not files:
        problems.append("output missing/empty: không có file output")
    for path in files:
        rel = path.relative_to(root).as_posix()
        try:
            size = path.stat().st_size
            if size == 0:
                problems.append("file empty: " + rel)
                continue
            suffix = path.suffix.lower()
            if suffix == ".json":
                raw = path.read_text(encoding="utf-8")
                if raw.startswith("\ufeff"):
                    problems.append("JSON has BOM: " + rel)
                if not raw.strip():
                    problems.append("JSON empty: " + rel)
                    continue
                data = json.loads(raw, object_pairs_hook=no_dup, parse_constant=no_const)
                if contains_placeholder(data):
                    problems.append("JSON placeholder: " + rel)
                if data is None or data == "" or data == [] or data == {}:
                    problems.append("JSON document empty: " + rel)
                elif isinstance(data, dict) and data and all(empty_item(v) for v in data.values()):
                    problems.append("JSON all fields empty: " + rel)
                elif isinstance(data, list) and data and all(empty_item(v) for v in data):
                    # Skeleton dạng [{},{}] hoặc ["",null] trước đây lọt verify.
                    problems.append("JSON all items empty: " + rel)
                elif isinstance(data, dict) and len(data) >= 3:
                    n_empty = sum(empty_value(v) for v in data.values())
                    if n_empty >= 2 and n_empty * 2 >= len(data):
                        warnings.append("JSON has many empty fields (cần auditor, không tự ghi đè): " + rel)
            elif suffix in (".xlsx", ".xlsm"):
                import zipfile
                with zipfile.ZipFile(path) as archive:
                    bad = archive.testzip()
                    if bad:
                        problems.append("XLSX corrupt member: %s:%s" % (rel, bad))
                    names = archive.namelist()
                    if not any(n.startswith("xl/worksheets/") and n.endswith(".xml") for n in names):
                        problems.append("XLSX không có sheet: " + rel)
                    # Đọc xml có trần để không nạp cả file lớn vào RAM khi verify.
                    parts, total = [], 0
                    for name in names:
                        if not name.endswith(".xml"):
                            continue
                        chunk = archive.read(name)
                        parts.append(chunk)
                        total += len(chunk)
                        if total > 8 * 1024 * 1024:
                            break
                    if placeholder(b" ".join(parts).decode("utf-8", "replace")):
                        problems.append("XLSX placeholder: " + rel)
            elif suffix in (".csv", ".tsv"):
                with path.open("r", encoding="utf-8-sig", newline="") as handle:
                    rows = list(csv.reader(handle, delimiter="\t" if suffix == ".tsv" else ","))
                if not rows:
                    problems.append("CSV empty: " + rel)
                elif len(rows) == 1:
                    warnings.append("CSV chỉ có header: " + rel)
                if any(placeholder(str(cell)) for row in rows for cell in row):
                    problems.append("CSV placeholder: " + rel)
            elif suffix in (".txt", ".md", ".xml", ".html", ".js", ".py"):
                text = path.read_text(encoding="utf-8", errors="replace")
                if placeholder(text):
                    problems.append("text placeholder: " + rel)
        except Exception as exc:
            problems.append("cannot verify %s: %s: %s" % (rel, type(exc).__name__, exc))
    # Chỉ so ledger khi có quyết định confirmed=true; không biến coverage heuristic thành lỗi tự ghi đè.
    ledger = None
    for name in ("gui_decisions.json", "gui_ledger.json"):
        candidate = WORK / name
        if candidate.is_file():
            ledger = read_json(candidate)
            break
    if isinstance(ledger, dict) and isinstance(ledger.get("decisions"), (dict, list)):
        ledger = ledger["decisions"]
    if isinstance(ledger, list):
        ledger = {str(x.get("id")): x for x in ledger if isinstance(x, dict) and x.get("id") is not None}
    approved, rejected = set(), set()
    if isinstance(ledger, dict):
        approve = {"duyet", "approve", "approved", "da_duyet", "chap_nhan", "accept", "yes",
                   "duyệt", "đã duyệt", "chấp nhận"}
        reject = {"tu_choi", "reject", "rejected", "khong_duyet", "no", "deny",
                  "tu choi", "từ chối", "không duyệt"}
        for oid, value in ledger.items():
            if not isinstance(value, dict) or value.get("confirmed") is not True:
                continue
            decision = str(value.get("decision", value.get("status", ""))).strip().lower()
            if decision in approve:
                approved.add(str(oid))
            elif decision in reject:
                rejected.add(str(oid))
    answer_path = root / "answer.json"
    if (approved or rejected) and answer_path.is_file():
        try:
            answer = json.loads(answer_path.read_text(encoding="utf-8"))
            if isinstance(answer, dict) and "da_duyet" in answer and "tu_choi" in answer:
                da_duyet = answer["da_duyet"]
                if isinstance(da_duyet, list):
                    ans_ok = {str(x) for x in da_duyet}
                elif da_duyet:
                    ans_ok = {str(da_duyet)}
                else:
                    ans_ok = set()
                tc = answer["tu_choi"]
                if isinstance(tc, dict):
                    ans_rej = {str(x) for x in tc}
                elif isinstance(tc, list):
                    ans_rej = {str(x) for x in tc}
                elif tc:
                    ans_rej = {str(tc)}
                else:
                    ans_rej = set()
                if not approved.issubset(ans_ok) or not rejected.issubset(ans_rej) or (ans_ok & ans_rej):
                    problems.append("ledger-answer mismatch for confirmed GUI decisions")
        except Exception as exc:
            problems.append("cannot verify GUI answer: %s" % exc)
    return {"problems": problems, "warnings": warnings, "signature": signature(root), "files": len(files)}


def publish():
    # Chỉ xuất bản file đã có trong work khi output thiếu/rõ ràng lỗi;
    # không chạy solve.py và không bịa dữ liệu.
    OUT.parent.mkdir(parents=True, exist_ok=True)
    current = verify()
    # Bất kỳ lỗi kỹ thuật rõ ràng nào cũng cho phép thử artifact đã có;
    # candidate phải qua cùng verify trước khi được thay output.
    if not current.get("problems") and output_files():
        return {"status": "skipped", "reason": "output hiện tại không cần publish"}
    candidates = [WORK / "answer.json", WORK / "output.json", WORK / "output", WORK / "final_output"]
    for candidate in candidates:
        if not candidate.exists():
            continue
        temp = WORK / (".dreamlight_publish_tmp_" + str(os.getpid()))
        staged = OUT.parent / (".dreamlight_publish_" + str(os.getpid()))
        old = WORK / (".dreamlight_publish_rejected_" + str(os.getpid()))
        for path in (temp, staged):
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
        try:
            temp.mkdir(parents=True)
            if candidate.is_dir():
                shutil.copytree(candidate, temp, dirs_exist_ok=True, symlinks=True)
            else:
                shutil.copy2(candidate, temp / candidate.name)
            checked = verify(temp)
            if checked.get("problems"):
                continue
            shutil.copytree(temp, staged, symlinks=True)
            if verify(staged).get("problems"):
                continue
            had_output = OUT.exists()
            if had_output:
                remove_path(old)
                os.replace(OUT, old)
            try:
                os.replace(staged, OUT)
            except Exception:
                if had_output and old.exists() and not OUT.exists():
                    os.replace(old, OUT)
                raise
            try:
                remove_path(old)
            except Exception:
                pass
            return {"status": "published", "candidate": str(candidate), "signature": signature()}
        except Exception:
            continue
        finally:
            shutil.rmtree(temp, ignore_errors=True)
            shutil.rmtree(staged, ignore_errors=True)
    return {"status": "no_candidate"}


BOM = b"\xef\xbb\xbf"
FIX_SUFFIXES = (".json", ".csv", ".tsv", ".txt", ".md", ".xml", ".html")
MAX_FIX_BYTES = 20 * 1024 * 1024


def fixfmt(root=OUT):
    '''Sửa lỗi định dạng xác định được bằng code, không gọi model.

    Hiện chỉ bỏ UTF-8 BOM ở đầu file: BOM làm ``json.loads`` và nhiều bộ đọc
    CSV của grader lỗi ngay, trong khi nội dung không đổi. Ghi tạm cùng thư
    mục + ``os.replace`` để không làm hỏng file nếu lỗi giữa chừng.
    '''
    fixed, skipped = [], []
    for path in output_files(root):
        if path.suffix.lower() not in FIX_SUFFIXES:
            continue
        try:
            if path.stat().st_size > MAX_FIX_BYTES:
                continue
            data = path.read_bytes()
            if not data.startswith(BOM):
                continue
            tmp = path.with_name("." + path.name + ".fixfmt-" + str(os.getpid()))
            try:
                with tmp.open("wb") as handle:
                    handle.write(data[len(BOM):])
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, path)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
            fixed.append(path.relative_to(Path(root)).as_posix())
        except Exception as exc:
            skipped.append("%s: %s: %s" % (path.name, type(exc).__name__, exc))
    return {"status": "fixed" if fixed else "noop", "fixed": fixed,
            "skipped": skipped, "signature": signature(root)}


TOTAL_KEYS = ("tong", "tong_cong", "total", "total_amount", "sum", "cong", "tong_tien")
# Chỉ khóa mang nghĩa tiền/giá trị, KHÔNG gồm số lượng: tránh so "tổng tiền" với
# "tổng số ngày" rồi báo DIFF oan.
AMOUNT_KEYS = ("so_tien", "thanh_tien", "amount", "gia_tri", "value", "tien", "luong",
               "salary", "tien_luong")
ID_KEYS = ("id", "ma", "ma_so", "code", "ma_nv", "ma_nhan_vien", "so_hd")
GROSS_KEYS = ("gross", "tong_gross", "luong_gross", "tong_thu_nhap")
NET_KEYS = ("net", "thuc_linh", "luong_net", "thuc_nhan")
DEDUCT_KEYS = ("khau_tru", "cac_khoan_tru", "deductions", "giam_tru", "cac_khoan_giam")
MAX_MATH_ROWS = 5000


def _num(value):
    '''Chỉ nhận số thật hoặc chuỗi số thuần; không đoán định dạng 1.234,5.'''
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and re.fullmatch(r"-?\d+(\.\d+)?", value.strip()):
        return float(value.strip())
    return None


def _fmt(num):
    text = "%.6f" % float(num)
    return text.rstrip("0").rstrip(".") or "0"


def _pick(mapping, keys):
    for key in keys:
        if key in mapping:
            return key
    return None


def _amount_key(items):
    for key in AMOUNT_KEYS:
        if all(isinstance(item, dict) and _num(item.get(key)) is not None for item in items):
            return key
    return None


def _math_checks(data):
    '''Đối soát số học nội bộ output (chỉ đọc, ngưỡng chặt để không báo oan).'''
    checks = []
    pairs = list(data.items()) if isinstance(data, dict) else [(None, data)]
    if isinstance(data, dict):
        total_key = _pick(data, TOTAL_KEYS)
        container, amount_key = None, None
        for key, value in data.items():
            if isinstance(value, list) and value and len(value) <= MAX_MATH_ROWS \
                    and all(isinstance(item, dict) for item in value):
                candidate = _amount_key(value)
                if candidate:
                    container, amount_key = key, candidate
                    break
        if total_key:
            total = _num(data.get(total_key))
            if container and total is not None:
                computed = sum(_num(item.get(amount_key)) for item in data[container])
                diff = computed - total
                checks.append({
                    "name": "tong_vs_chi_tiet",
                    "status": "PASS" if abs(diff) < 0.005 else "DIFF",
                    "detail": "%s=%s; cộng %d dòng %s = %s; lệch %s"
                              % (total_key, _fmt(total), len(data[container]),
                                 amount_key, _fmt(computed), _fmt(diff)),
                })
            else:
                checks.append({"name": "tong_vs_chi_tiet", "status": "SKIP",
                               "detail": "có khóa tổng nhưng không thấy danh sách chi tiết có trường số"})
        gross_key, net_key = _pick(data, GROSS_KEYS), _pick(data, NET_KEYS)
        deduct_key = _pick(data, DEDUCT_KEYS)
        if gross_key and net_key and deduct_key:
            gross, net = _num(data.get(gross_key)), _num(data.get(net_key))
            raw = data.get(deduct_key)
            values = []
            if isinstance(raw, dict):
                values = [_num(v) for v in raw.values()]
            elif isinstance(raw, list):
                values = [_num(item.get(AMOUNT_KEYS[0]) if isinstance(item, dict) else item)
                          for item in raw]
            values = [v for v in values if v is not None]
            if gross is not None and net is not None and values:
                computed = gross - sum(values)
                diff = computed - net
                checks.append({
                    "name": "gross_tru_net",
                    "status": "PASS" if abs(diff) < 0.005 else "DIFF",
                    "detail": "%s=%s − %d khoản trừ tổng %s = %s; %s khai báo %s; lệch %s"
                              % (gross_key, _fmt(gross), len(values), _fmt(sum(values)),
                                 _fmt(computed), net_key, _fmt(net), _fmt(diff)),
                })
    for key, value in pairs:
        if not isinstance(value, list) or not value or len(value) > MAX_MATH_ROWS:
            continue
        if not all(isinstance(item, dict) for item in value):
            continue
        label = (":" + str(key)) if key else ""
        id_key = _pick(value[0], ID_KEYS)
        if id_key:
            counts = {}
            for item in value:
                item_key = str(item.get(id_key))
                counts[item_key] = counts.get(item_key, 0) + 1
            dup = sorted(name for name, count in counts.items() if count > 1)
            checks.append({
                "name": "trung_ma" + label,
                "status": "DIFF" if dup else "PASS",
                "detail": ("trùng %d mã: %s" % (len(dup), ", ".join(dup[:8]))) if dup
                          else "không trùng %s (%d dòng)" % (id_key, len(value)),
            })
        checks.append({"name": "so_dong" + label, "status": "INFO",
                       "detail": "%d bản ghi" % len(value)})
    return checks


def checkmath(path=None, root=OUT):
    '''Tính lại số học trên output cho auditor mù; chỉ đọc, không ghi.'''
    root = Path(root)
    if path:
        try:
            target = Path(path)
            if not target.is_absolute():
                target = APP_ROOT / target
            target = target.resolve()
            target.relative_to(root.resolve())
        except Exception:
            return {"status": "error", "error": "chỉ đọc file trong output", "files": [], "text": ""}
        targets = [target] if target.is_file() else []
        if not targets:
            return {"status": "error", "error": "file không tồn tại trong output", "files": [], "text": ""}
    else:
        targets = [p for p in output_files(root) if p.suffix.lower() == ".json"][:3]
    files = []
    for target in targets:
        rel = target.relative_to(root).as_posix()
        try:
            if target.stat().st_size > 2 * 1024 * 1024:
                files.append({"file": rel, "checks": [{"name": "size", "status": "SKIP",
                                                       "detail": "file lớn hơn 2MB"}]})
                continue
            data = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:
            files.append({"file": rel, "checks": [{"name": "parse", "status": "SKIP",
                                                   "detail": "%s: %s" % (type(exc).__name__, exc)}]})
            continue
        files.append({"file": rel, "checks": _math_checks(data)})
    lines = []
    for item in files:
        for check in item["checks"]:
            if check["status"] == "INFO":
                continue
            lines.append("%s | %s | %s | %s" % (item["file"], check["name"],
                                                check["status"], check["detail"]))
    return {"status": "ok", "files": files, "text": "\n".join(lines)[:1500]}


def summary():
    # 3 file × 800 ký tự là đủ để model biết output có gì; auditor đọc đầy đủ
    # bằng audit_read khi cần, nên không cần gửi excerpt dài (tiết kiệm token).
    result = {"files": [], "signature": signature()}
    for path in output_files()[:3]:
        rel = path.relative_to(OUT).as_posix()
        item = {"path": rel, "bytes": path.stat().st_size}
        if path.stat().st_size <= MAX_README and path.suffix.lower() in (
                ".json", ".txt", ".md", ".csv", ".tsv", ".xml", ".html", ".js"):
            text = path.read_text(encoding="utf-8", errors="replace")[:800]
            item["excerpt"] = redact(text)
        result["files"].append(item)
    return result


def work_summary():
    result = []
    if WORK.is_dir():
        for path in sorted(WORK.rglob("*"), key=lambda p: str(p)):
            if not path.is_file() or ".dreamlight" in path.name or "__pycache__" in path.parts:
                continue
            rel = path.relative_to(WORK).as_posix()
            if rel.startswith(".dreamlight") or rel == "xlsx_dump.py":
                continue
            result.append({"path": rel, "bytes": path.stat().st_size})
            if len(result) >= 30:
                break
    return {"files": result}


def safe_read_path(raw):
    raw_path = Path(raw)
    if not raw_path.is_absolute():
        raw_path = APP_ROOT / raw_path
    path = raw_path.resolve()
    try:
        path.relative_to(APP_ROOT.resolve())
    except ValueError:
        return None
    if path == OUT or OUT in path.parents:
        pass
    elif WORK == path or WORK in path.parents:
        # Auditor mù: không đọc solve/evidence/uncertain/action của solver.
        return None
    if any(part in {"tests", "grader", "grade", ".git"} for part in path.parts):
        return None
    if path.name.startswith(".") or re.search(r"(?i)(token|session|cookie|secret|credential|api[_-]?keys?|/\.env)", str(path)):
        return None
    if not path.is_file():
        return None
    return path


def read_file(raw, max_chars):
    path = safe_read_path(raw)
    if path is None:
        return {"ok": False, "error": "path bị chặn cho auditor mù"}
    try:
        max_chars = max(200, min(int(max_chars), 6000))
        if path.stat().st_size > MAX_README:
            return {"ok": False, "error": "file quá lớn để đọc an toàn"}
        text = path.read_text(encoding="utf-8", errors="replace")[:max_chars]
        return {"ok": True, "path": str(path), "content": redact(text)}
    except Exception as exc:
        return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}


def main(argv):
    if len(argv) < 2:
        return 2
    command = argv[1]
    try:
        if command == "snapshot" and len(argv) >= 3:
            result = snapshot(argv[2])
        elif command == "restore" and len(argv) >= 3:
            result = restore(argv[2])
        elif command == "protect" and len(argv) >= 3:
            result = protect(argv[2])
        elif command == "unprotect" and len(argv) >= 3:
            result = unprotect(argv[2])
        elif command == "verify":
            result = verify()
        elif command == "sync_gui":
            result = sync_gui()
        elif command == "fixfmt":
            result = fixfmt()
        elif command == "checkmath":
            result = checkmath(argv[2] if len(argv) > 2 and argv[2] else None)
        elif command == "publish":
            result = publish()
        elif command == "summary":
            result = summary()
        elif command == "work_summary":
            result = work_summary()
        elif command == "read" and len(argv) >= 3:
            result = read_file(argv[2], argv[3] if len(argv) > 3 else 3000)
        elif command == "status":
            result = {"signature": signature(), "state": read_json(STATE, {})}
        else:
            return 2
        sys.stdout.write(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"status": "error", "error": "%s: %s" % (type(exc).__name__, exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

"""


XLSX_HELPER = r'''
import sys, zipfile, posixpath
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
    for rel in ET.fromstring(z.read("xl/_rels/workbook.xml.rels")):
        rels[rel.get("Id")] = rel.get("Target")
for sh in wb.iter(NS + "sheet"):
    name, rid = sh.get("name"), sh.get(RNS + "id")
    target = rels.get(rid, "")
    if target.startswith("/"):
        path = posixpath.normpath(target.lstrip("/"))
    elif target.startswith("xl/"):
        path = posixpath.normpath(target)
    else:
        path = posixpath.normpath(posixpath.join("xl", target))
    try:
        root = ET.fromstring(z.read(path))
    except Exception as exc:
        print("ERR", name, exc)
        continue
    print("==== SHEET:", name, "====")
    for row in root.iter(NS + "row"):
        cells = []
        for cell in row.findall(NS + "c"):
            typ, value = cell.get("t"), cell.find(NS + "v")
            inline = cell.find(NS + "is")
            if typ == "s" and value is not None and value.text is not None:
                index = int(value.text)
                val = shared[index] if index < len(shared) else value.text
            elif inline is not None:
                val = "".join(x.text or "" for x in inline.iter(NS + "t"))
            elif value is not None:
                val = value.text or ""
            else:
                val = ""
            cells.append(str(cell.get("r")) + "=" + val)
        if cells:
            print("\t".join(cells))
'''


class DreamLightAgent(BaseAgent):
    MODEL_CONNECTION = Terminus2.MODEL_CONNECTION
    capabilities = AgentCapabilities(base_url=True)

    @staticmethod
    def name():
        return "dreamlight"

    def version(self):
        return "3.0.0"

    async def setup(self, environment):
        return None

    def _models(self, prefer=()):
        """Chỉ dùng tên model do BTC/env cung cấp; fallback theo thứ tự."""
        env_names = [m.strip() for m in os.environ.get("VNPTAI_MODELS", "").split(",")
                     if m.strip() and "v-pro" in m.strip()]  # chi v-pro, cam swift/flash
        connection = getattr(self, "model_connection", None)
        model_id = _get(connection, "model_id", "") or ""
        ordered = []
        if env_names:
            if model_id:
                match = next((m for m in env_names if m == model_id or m.split("/")[-1] == model_id.split("/")[-1]), None)
                if match:
                    ordered.append(match)
            ordered.extend(env_names)
        elif model_id and "v-pro" in model_id:
            ordered.append(model_id)
        if prefer:
            if isinstance(prefer, str):
                prefer = (prefer,)
            wanted = {str(x).lower() for x in prefer}
            ordered.sort(key=lambda m: 0 if m.split("/")[-1].lower() in wanted else 1)
        return list(dict.fromkeys(ordered))

    def _save(self, traj):
        """Ghi trajectory nguyên tử; không nuốt lỗi rồi để thiếu file bắt buộc."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(_json_safe(traj), ensure_ascii=False, indent=1)
        temporary = None
        try:
            fd, temporary = tempfile.mkstemp(prefix=".trajectory-", dir=str(self.logs_dir))
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.logs_dir / "trajectory.json")
        except Exception:
            if temporary:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
            # Fallback trực tiếp chỉ khi atomic write không khả dụng.
            (self.logs_dir / "trajectory.json").write_text(payload, encoding="utf-8")
    def _remaining(self):
        return self._global_deadline - time.monotonic()

    async def _guard_exec(self, environment, command, timeout_sec=8):
        if not self._guard_ready:
            return None
        remaining = self._remaining()
        if remaining <= 2:
            return None
        try:
            result = await environment.exec(
                "python3 /app/work/.dreamlight_guard.py " + command,
                timeout_sec=max(1, min(int(timeout_sec), int(remaining) - 1)),
            )
            if _return_code(result) != 0:
                self._guard_error = "guard exit {}: {}".format(
                    _return_code(result), _truncate(_get(result, "stderr", ""), 500)
                )
                return None
            raw = _get(result, "stdout", "") or ""
            return json.loads(raw)
        except Exception as exc:
            self._guard_error = f"{type(exc).__name__}: {exc}"
            return None
    async def _install_guard(self, environment):
        encoded = base64.b64encode(GUARD_SOURCE.encode("utf-8")).decode("ascii")
        command = (
            "mkdir -p /app/work && printf '%s' " + shlex.quote(encoded)
            + " | base64 -d > /app/work/.dreamlight_guard.py"
        )
        try:
            result = await environment.exec(command, timeout_sec=10)
            self._guard_ready = _return_code(result) == 0
            if not self._guard_ready:
                self._guard_error = "không cài được guard: " + _truncate(_get(result, "stderr", ""), 500)
        except Exception as exc:
            self._guard_ready = False
            self._guard_error = f"{type(exc).__name__}: {exc}"
    async def _checkpoint(self, environment, label):
        if not self._guard_ready:
            return None
        result = await self._guard_exec(environment, "snapshot " + shlex.quote(str(label)), 5)
        return result
    async def _restore(self, environment, checkpoint):
        if not checkpoint or not self._guard_ready:
            return None
        result = await self._guard_exec(environment, "restore " + shlex.quote(str(checkpoint)), 8)
        if isinstance(result, dict) and result.get("status") == "error":
            self._guard_error = str(result.get("error", "restore failed"))
        return result
    async def _protect_checkpoint(self, environment, checkpoint):
        if checkpoint and self._guard_ready:
            return await self._guard_exec(environment, "protect " + shlex.quote(str(checkpoint)), 4)
        return None
    async def _unprotect_checkpoint(self, environment, checkpoint):
        if checkpoint and self._guard_ready:
            return await self._guard_exec(environment, "unprotect " + shlex.quote(str(checkpoint)), 4)
        return None
    async def _verify_output(self, environment):
        result = await self._guard_exec(environment, "verify", 8)
        if not isinstance(result, dict) or not isinstance(result.get("problems"), list):
            self._verify_reliable = False
            self._guard_error = self._guard_error or "verify trả dữ liệu không hợp lệ"
            return ["verify unavailable: guard không chạy được hoặc trả dữ liệu hỏng"]
        self._verify_reliable = True
        self._last_verify_warnings = result.get("warnings", [])
        signature = result.get("signature")
        if isinstance(signature, dict):
            # Dùng làm nguồn "đã có output" khi snapshot không trả signature
            # (guard timeout/hết ngân sách) để không coi output tốt là trống.
            self._last_verify_signature = signature
        return result["problems"]
    async def _output_summary(self, environment):
        result = await self._guard_exec(environment, "summary", 5)
        if isinstance(result, dict):
            return json.dumps(result, ensure_ascii=False)
        return ""
    async def _work_summary(self, environment):
        result = await self._guard_exec(environment, "work_summary", 5)
        if isinstance(result, dict):
            return json.dumps(result, ensure_ascii=False)
        return ""
    async def _sync_gui_answer(self, environment, traj, tag):
        # Chỉ bổ sung confirmed decision còn thiếu; không ghi đè quyết định/tổng tốt.
        result = await self._guard_exec(environment, "sync_gui", 5)
        traj["gui_sync_" + tag] = result if isinstance(result, dict) else "unavailable"
    @staticmethod
    def _score(problems, exists, reliable=True, warnings=None):
        problems = problems or []
        warnings = warnings or []
        if not reliable:
            return (3, len(problems), len(warnings))
        if not exists:
            return (2, len(problems) + 1, len(warnings))
        if problems:
            return (1, len(problems), len(warnings))
        return (0, 0, len(warnings))
    @staticmethod
    def _has_empty_sign(problems, ledger=False):
        del ledger  # không còn heuristic ledger riêng; verifier đã kiểm confirmed decisions
        text = " ".join(str(x) for x in (problems or [])).lower()
        markers = (
            "output missing", "output trống", "file empty", "json empty", "json document empty",
            "json all fields empty", "json all items empty", "placeholder", "__pending__", "rỗng một phần",
            "answer.json <50b", "output toàn giá trị 0/rỗng",
        )
        return any(marker in text for marker in markers)
    @staticmethod
    def _default_final(traj):
        # Giữ API cũ cho caller/test; ưu tiên kết quả verify mới nhất.
        for key in ("final_verify", "verify_after_patch1", "verify_after_patch0",
                    "verify_patch", "verify_emergency", "verify_repair", "verify"):
            if key in traj:
                return "FAIL" if traj[key] else "UNVERIFIABLE"
        return "UNVERIFIABLE"
    async def _make_state(self, environment, label, problems=None):
        snapshot = await self._checkpoint(environment, label)
        fresh_verify = problems is None
        if problems is None:
            problems = await self._verify_output(environment)
        signature = (snapshot or {}).get("signature") or {}
        if not isinstance(signature, dict):
            signature = {}
        if not signature.get("exists") and fresh_verify and self._verify_reliable:
            fallback = getattr(self, "_last_verify_signature", None)
            if isinstance(fallback, dict) and fallback.get("exists"):
                signature = fallback
        exists = bool(signature.get("exists") and signature.get("files", 0) > 0)
        reliable = self._verify_reliable
        problems = list(problems or [])
        warnings = list(self._last_verify_warnings or [])
        state = {
            "checkpoint": (snapshot or {}).get("checkpoint"),
            "signature": signature,
            "problems": problems,
            "warnings": warnings,
            "score": self._score(problems, exists, reliable, warnings),
            "exists": exists,
            "reliable": reliable,
        }
        state["clean"] = bool(reliable and exists and not problems)
        # Best chỉ là checkpoint sạch đã verify. Khi nhiều trạng thái đều
        # sạch, giữ trạng thái mới nhất có cùng/ít warning hơn thay vì luôn
        # giữ bản bootstrap và có thể mất tiến triển đúng.
        best_clean = bool(self._best_checkpoint and getattr(self, "_best_clean", False))
        replace_best = False
        if state["clean"] and state.get("checkpoint"):
            if not best_clean:
                replace_best = True
            elif state["score"] <= self._best_score:
                replace_best = True
        if replace_best:
            old = self._best_checkpoint
            protected = await self._protect_checkpoint(environment, state["checkpoint"])
            # Chỉ đổi best sau khi guard xác nhận đã protect checkpoint mới;
            # nếu protect thất bại, giữ best cũ đang được bảo vệ.
            if isinstance(protected, dict) and protected.get("status") == "protected":
                self._best_checkpoint = state["checkpoint"]
                self._best_signature = signature
                self._best_score = state["score"]
                self._best_problems = list(problems)
                self._best_clean = True
                if old and old != self._best_checkpoint:
                    await self._unprotect_checkpoint(environment, old)
        return state
    async def _rollback_if_worse(self, environment, before, after):
        target = before
        # Ưu tiên best sạch mới nhất (có thể được tạo giữa pha bằng tool),
        # không quay về bản bootstrap nếu nó đã bị thay bằng bản tốt hơn.
        if self._best_checkpoint and getattr(self, "_best_clean", False) and (
            not before.get("clean")
            or self._best_score <= before.get("score", (9, 9, 9))
        ):
            target = {
                "checkpoint": self._best_checkpoint,
                "score": self._best_score,
                "clean": True,
                "exists": True,
            }
        if target.get("checkpoint") and target.get("exists") and (
            not after.get("exists")
            or after.get("score", (9, 9, 9)) > target.get("score", (9, 9, 9))
        ):
            await self._restore(environment, target["checkpoint"])
            return await self._make_state(environment, "rollback-" + str(target.get("checkpoint")))
        return after
    async def _probe(self, environment):
        helper = base64.b64encode(XLSX_HELPER.encode("utf-8")).decode("ascii")
        command = (
            "mkdir -p /app/work /app/output; "
            "printf '%s' " + shlex.quote(helper) + " | base64 -d > /app/work/xlsx_dump.py; "
            "echo '--- tools ---'; which python3 pdftotext curl xdotool 2>/dev/null; python3 --version; "
            "python3 -c \"import importlib.util as u; print('libs', {m: bool(u.find_spec(m)) for m in ('openpyxl','PIL','pypdf','pandas')})\"; "
            "echo '--- files (không đọc nội dung/token) ---'; "
            "find /app -maxdepth 4 -type f ! -path '/app/work/*' ! -path '/app/output/*' "
            "! -path '*/tests/*' ! -path '*/grader/*' ! -name '.env*' ! -name '*token*' "
            "! -name '*session*' ! -name '*cookie*' ! -name '*api-key*' ! -name '*credential*' "
            "-printf '%s %p\\n' 2>/dev/null | sort -k2 | head -n 100; "
            "echo 'helper: python3 /app/work/xlsx_dump.py <file.xlsx>'"
        )
        try:
            result = await environment.exec(command, timeout_sec=20)
            return _truncate(_get(result, "stdout", ""), 5000)
        except Exception as exc:
            return "probe lỗi: " + f"{type(exc).__name__}: {exc}"
    async def _shell(self, environment, command, timeout_sec=60, auditor=False):
        if auditor:
            return "[auditor chỉ dùng công cụ đọc; run_shell bị chặn]"
        if not isinstance(command, str) or not command.strip():
            return "[lệnh rỗng bị chặn]"
        # Cho phép đúng dạng $(cat ...) cần cho GUI, chặn mọi cách in đường dẫn token khác.
        safe = command.replace("$(cat /app/.gui_token)", "").replace("$(cat /app/.session)", "")
        if "/app/.gui_token" in safe or "/app/.session" in safe or "/app/api-keys" in safe:
            return "[không in token/session/API key; dùng $(cat <file>) trong lệnh API]"
        if re.search(r"(?i)/app/(?:\.env|credentials?|secrets?)(?:[/\s\"']|$)", safe):
            return "[không đọc/in file credential hoặc secret]"
        if re.search(r"/app/(?:tests|grader|grade)(?:/|\b)", command):
            return "[không đọc/sửa grader/tests]"
        try:
            requested = max(5, min(int(timeout_sec or 60), 60))
        except (TypeError, ValueError):
            requested = 60
        remaining = self._remaining()
        if remaining <= 3:
            return "[đã hết ngân sách thời gian]"
        try:
            result = await environment.exec(
                command, timeout_sec=max(1, min(requested, int(remaining) - 2))
            )
            out = _redact(_get(result, "stdout", ""))
            err = _redact(_get(result, "stderr", ""))
            return f"[exit {_return_code(result, '?')}]\n{out}" + (f"\n[stderr]\n{err}" if err.strip() else "")
        except Exception as exc:
            return f"[lỗi chạy lệnh: {type(exc).__name__}: {exc}]"
    async def _image(self, environment, command, caption):
        remaining = self._remaining()
        if remaining <= 3:
            return [{"type": "text", "text": "[đã hết thời gian để đọc ảnh]"}]
        try:
            result = await environment.exec(command, timeout_sec=max(1, min(30, int(remaining) - 2)))
            data = "".join((_get(result, "stdout", "") or "").split())
            if _return_code(result) != 0 or len(data) < 100:
                return [{"type": "text", "text": f"[không lấy được ảnh: {_truncate(_get(result, 'stderr', ''), 300)}]"}]
            if len(data) > MAX_IMAGE_B64:
                return [{"type": "text", "text": "[ảnh quá lớn; hãy crop/giảm kích thước rồi view_image lại]"}]
            try:
                raw = base64.b64decode(data, validate=True)
            except Exception:
                return [{"type": "text", "text": "[dữ liệu ảnh base64 không hợp lệ]"}]
            is_jpeg = raw.startswith(b"\xff\xd8\xff")
            is_png = raw.startswith(b"\x89PNG\r\n\x1a\n")
            is_gif = raw.startswith((b"GIF87a", b"GIF89a"))
            is_webp = raw.startswith(b"RIFF") and raw[8:12] == b"WEBP"
            if not (is_jpeg or is_png or is_gif or is_webp):
                return [{"type": "text", "text": "[file không phải ảnh hợp lệ]"}]
            mime = "image/jpeg" if is_jpeg else "image/png" if is_png else "image/gif" if is_gif else "image/webp"
            return [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
                {"type": "text", "text": caption},
            ]
        except Exception as exc:
            return [{"type": "text", "text": f"[lỗi đọc ảnh: {type(exc).__name__}: {exc}]"}]
    def _image_path_allowed(self, path, auditor=False):
        if not isinstance(path, str) or not path.strip() or "\x00" in path:
            return False
        absolute = os.path.realpath(path if os.path.isabs(path) else os.path.join("/app", path))
        try:
            if os.path.commonpath(("/app", absolute)) != "/app":
                return False
        except ValueError:
            return False
        parts = absolute.split(os.sep)
        if any(part in {"tests", "grader", "grade", ".git"} for part in parts):
            return False
        if re.search(r"(?i)(token|session|cookie|secret|credential|api[_-]?keys?|/\.env)", absolute):
            return False
        if auditor and (absolute == "/app/work" or absolute.startswith("/app/work/")):
            return False
        return True
    async def _view_screen(self, environment):
        command = r'''
rm -f /tmp/_dreamlight_shot.png
if [ -f /app/.gui_token ]; then
  curl -fsS -m 15 -H "Authorization: Bearer $(cat /app/.gui_token)" http://gui.local:8000/v1/screenshot -o /tmp/_dreamlight_shot.png || exit 1
elif xdpyinfo -display :99 >/dev/null 2>&1; then
  DISPLAY=:99 import -window root /tmp/_dreamlight_shot.png 2>/dev/null || DISPLAY=:99 scrot /tmp/_dreamlight_shot.png || exit 1
else
  echo "no gui" >&2; exit 1
fi
python3 - <<'PY'
import base64, io, sys
try:
    from PIL import Image
    im = Image.open('/tmp/_dreamlight_shot.png').convert('RGB')
    if im.width > 1280:
        im = im.resize((1280, int(im.height * 1280 / im.width)))
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=78)
    sys.stdout.write(base64.b64encode(buf.getvalue()).decode())
except Exception:
    try:
        data = open('/tmp/_dreamlight_shot.png', 'rb').read()
        if len(data) > 350000:
            sys.exit(2)
        sys.stdout.write(base64.b64encode(data).decode())
    except Exception:
        sys.exit(2)
PY
'''
        return await self._image(environment, command, "Ảnh màn hình hiện tại; chỉ đọc trạng thái.")
    async def _view_image(self, environment, path, auditor=False):
        if not self._image_path_allowed(path, auditor=auditor):
            return [{"type": "text", "text": "[path ảnh bị chặn]"}]
        command = (
            "python3 - <<'PY'\n"
            "import base64, io, sys\n"
            f"p = {path!r}\n"
            "try:\n"
            "    from PIL import Image\n"
            "    im = Image.open(p).convert('RGB')\n"
            "    im.thumbnail((1400, 1400))\n"
            "    buf = io.BytesIO(); im.save(buf, 'JPEG', quality=78)\n"
            "    sys.stdout.write(base64.b64encode(buf.getvalue()).decode())\n"
            "except Exception:\n"
            "    data = open(p, 'rb').read()\n"
            "    if len(data) > 350000:\n"
            "        sys.exit(2)\n"
            "    sys.stdout.write(base64.b64encode(data).decode())\n"
            "PY\n"
        )
        return await self._image(environment, command, f"Ảnh {path}; đọc kỹ chữ/số liên quan.")
    async def _audit_math(self, environment, path=""):
        command = "checkmath"
        if isinstance(path, str) and path.strip():
            command += " " + shlex.quote(path.strip())
        result = await self._guard_exec(environment, command, 6)
        if isinstance(result, dict):
            return _truncate(json.dumps(result, ensure_ascii=False), 2500)
        return "[audit_math không khả dụng]"
    async def _audit_read(self, environment, path, max_chars=3000):
        try:
            max_chars = max(200, min(int(max_chars or 3000), 6000))
        except (TypeError, ValueError):
            max_chars = 3000
        result = await self._guard_exec(
            environment, "read " + shlex.quote(str(path)) + " " + str(max_chars), 5
        )
        if isinstance(result, dict):
            return json.dumps(result, ensure_ascii=False)
        return "[audit_read không khả dụng]"
    async def _call_model(
        self, client, messages, models, deadline=None, max_tokens=3072,
        call_timeout=35, phase="", tools=TOOLS, tool_choice="auto", _round=0,
    ):
        """Fallback theo thứ tự, pacing có trần và circuit-breaker mềm.

        Không ngủ theo toàn bộ Retry-After khi có model khác: fallback ngay.
        Nếu mọi model đang cool-down, chỉ chờ tối đa 2 giây rồi thử model
        sớm nhất; deadline và tối đa 8 lần gọi vẫn là chặn cứng.
        """
        del _round, phase
        if not hasattr(self, "_breakers"):
            self._breakers = {}
        if not hasattr(self, "_pacer_last"):
            self._pacer_last = {}
        models = list(dict.fromkeys(models or []))
        if not models:
            raise RuntimeError("không có model nào trong VNPTAI_MODELS/model_connection")
        last_error = None
        for _attempt in range(8):
            remaining = (deadline - time.monotonic()) if deadline is not None else 9999.0
            if remaining < 4:
                break
            now = time.monotonic()
            available = [
                model for model in models
                if self._breakers.get(model, {}).get("until", 0) <= now
            ]
            if not available:
                earliest = min(
                    models,
                    key=lambda m: self._breakers.get(m, {}).get("until", now),
                )
                wait = max(0.0, self._breakers.get(earliest, {}).get("until", now) - now)
                if wait >= remaining - 4:
                    break
                if wait > 0:
                    await asyncio.sleep(min(wait, 2.0))
                    remaining = (deadline - time.monotonic()) if deadline is not None else 9999.0
                    if remaining < 4:
                        break
                # Circuit-breaker mềm: sau wait có trần, thử model sớm nhất
                # thay vì ngủ 60 giây hoặc vòng lặp retry không giới hạn.
                available = [earliest]
            model = available[0]
            last_call = self._pacer_last.get(model)
            if last_call is not None:
                delay = 0.15 - (time.monotonic() - last_call)
                if delay > 0:
                    # Ngủ trước khi gọi thay vì ``continue``: mỗi ``continue``
                    # từng ăn một trong 8 attempt, nên breaker cũ + gọi sát nhau
                    # có thể đốt hết attempt và ném "hết deadline" vô cớ.
                    await asyncio.sleep(min(delay, max(0.0, remaining - 4)))
                    if deadline is not None and (deadline - time.monotonic()) < 4:
                        break
                    remaining = (deadline - time.monotonic()) if deadline is not None else 9999.0
            kwargs = {
                "model": model,
                "messages": messages,
                "max_tokens": int(max_tokens),
                "temperature": 0,
                "stream": False,
            }
            if "v-pro" in model:
                kwargs["reasoning_effort"] = "low"
            if tools:
                kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
            self._pacer_last[model] = time.monotonic()
            try:
                response = await client.chat.completions.create(
                    **kwargs,
                    timeout=max(1, min(float(call_timeout or 35), remaining - 2)),
                )
            except Exception as exc:
                last_error = exc
                if not _is_retryable_model_error(exc):
                    # Field không được gateway chấp nhận là lỗi cấu hình, không retry mù.
                    raise
                status = _status_code(exc)
                now = time.monotonic()
                other_available = any(
                    other != model and self._breakers.get(other, {}).get("until", 0) <= now
                    for other in models
                )
                retry_after = _retry_after(exc) or 0.0
                if status == 429 or type(exc).__name__ == "RateLimitError":
                    if other_available:
                        cooldown = min(max(15.0, retry_after), 60.0)
                    else:
                        # Model cuối: pacing ngắn để vẫn có cơ hội retry,
                        # không ngủ cả Retry-After 60/3600 giây.
                        cooldown = min(max(1.0, retry_after), 2.0)
                elif type(exc).__name__ in {"APITimeoutError", "TimeoutError", "TimeoutException"}:
                    cooldown = 5.0 if other_available else 2.0
                else:
                    cooldown = 10.0 if other_available else 2.0
                self._breakers[model] = {"until": time.monotonic() + cooldown}
                # Model khác sẵn sàng thì fallback ngay, không chờ Retry-After.
                delay = 0.25 if other_available else min(cooldown, max(0.0, remaining - 4))
                if delay > 0:
                    await asyncio.sleep(delay)
                continue
            self._breakers.pop(model, None)
            return response
        if last_error is not None:
            raise last_error
        raise TimeoutError("deadline pha/model đã hết trước khi gọi thành công")
    def _record_usage(self, context, usage):
        values = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = _get(usage, key)
            if isinstance(value, int):
                values[key] = value
        if not values:
            return values
        if isinstance(context, dict):
            context["n_input_tokens"] = (context.get("n_input_tokens") or 0) + values.get("prompt_tokens", 0)
            context["n_output_tokens"] = (context.get("n_output_tokens") or 0) + values.get("completion_tokens", 0)
        else:
            try:
                context.n_input_tokens = (getattr(context, "n_input_tokens", 0) or 0) + values.get("prompt_tokens", 0)
                context.n_output_tokens = (getattr(context, "n_output_tokens", 0) or 0) + values.get("completion_tokens", 0)
            except Exception:
                pass
        return values
    async def _loop(
        self, client, environment, messages, models, deadline, traj, phase, context,
        auditor=False, max_steps=8, tools=TOOLS,
    ):
        final = ""
        last_text = ""
        empty_retries = 0
        empty_choices_retries = 0
        for step in range(max_steps):
            if deadline - time.monotonic() < 4:
                break
            if step == max_steps - 1:
                messages.append({"role": "user", "content":
                    "BƯỚC CUỐI: không gọi thêm tool; trả kết quả cuối ngắn. "
                    "Auditor phải trả đúng JSON verdict; solver phải xác nhận output đã ghi."
                })
                call_choice = None
                call_tools = []
            else:
                call_choice = "auto"
                call_tools = tools
            if step == 2 and phase in ("solver", "repair", "emergency", "patch"):
                messages.append({"role": "user", "content":
                    "Tiếp tục từ dữ liệu trên disk; ghi output bằng giá trị tốt nhất có nguồn, "
                    "không placeholder và không xóa output tốt."
                })
            if auditor and step == 2:
                messages.append({"role": "user", "content":
                    "Chốt verdict JSON ngay từ chứng cứ đã có; UNVERIFIABLE nếu chưa đủ nguồn."
                })
            _compact_messages(messages)
            try:
                response = await self._call_model(
                    client, messages, models, deadline,
                    max_tokens=2048 if auditor else 4096,
                    call_timeout=45 if auditor else 75,
                    phase=phase, tools=call_tools, tool_choice=call_choice,
                )
            except Exception as exc:
                retry = None
                # Bước cuối cố ý bỏ tools; một số gateway từ chối history có
                # tool_calls khi request không khai báo tools (400). Thử lại
                # đúng một lần với tools + tool_choice="none" để không mất câu
                # trả lời cuối của pha.
                if not call_tools and tools is not None and tools \
                        and deadline - time.monotonic() > 10:
                    try:
                        retry = await self._call_model(
                            client, messages, models, deadline,
                            max_tokens=2048 if auditor else 4096,
                            call_timeout=45 if auditor else 75,
                            phase=phase, tools=tools, tool_choice="none",
                        )
                    except Exception as exc2:
                        self._last_model_error = exc2
                        self._save(traj)
                if retry is None:
                    self._last_model_error = exc
                    traj["steps"].append({"phase": phase, "step": step,
                                          "error": f"{type(exc).__name__}: {exc}"})
                    self._save(traj)
                    break
                traj["steps"].append({"phase": phase, "step": step,
                                      "retried_with_tools": f"{type(exc).__name__}: {exc}"})
                self._save(traj)
                response = retry
            choices = _get(response, "choices", []) or []
            if not choices:
                self._last_model_error = ValueError("model trả choices rỗng")
                traj["steps"].append({"phase": phase, "step": step, "error": "choices rỗng"})
                self._save(traj)
                if empty_choices_retries < 1 and deadline - time.monotonic() > 12:
                    empty_choices_retries += 1
                    messages.append({"role": "user", "content":
                        "Kết quả model vừa rồi rỗng. Thử lại một lần với model kế tiếp; "
                        "nếu vẫn rỗng thì giữ output hiện có và kết thúc pha."
                    })
                    models = list(models[1:]) + list(models[:1])
                    continue
                break
            message = _get(choices[0], "message", {})
            text = _message_text(_get(message, "content", ""))
            if text.strip():
                last_text = text
            usage = _get(response, "usage")
            usage_values = self._record_usage(context, usage)
            step_record = {
                "phase": phase,
                "step": step,
                "response_id": str(_get(response, "id", "") or ""),
                "model": str(_get(response, "model", "") or ""),
                "content": _message_text(_get(message, "content", "")),
                "tool_calls": [
                    {"name": str(_get(_get(call, "function", {}), "name", "")),
                     "arguments": _truncate(_get(_get(call, "function", {}), "arguments", ""), 4000)}
                    for call in (_get(message, "tool_calls", []) or [])
                ],
                "usage": usage_values,
            }
            traj["steps"].append(step_record)
            self._save(traj)
            assistant_message = _assistant_message(message)
            assistant_message = _dedupe_call_ids(assistant_message, self._used_call_ids, step)
            messages.append(assistant_message)
            # Dùng chính danh sách đã whitelist/đặt ID để tool response khớp
            # tool_call; call không có function.name bị loại khỏi cả hai phía.
            calls = assistant_message.get("tool_calls", [])
            if not calls:
                if text.strip():
                    final = text
                if not text.strip() and empty_retries < 1 and deadline - time.monotonic() > 20:
                    empty_retries += 1
                    messages.append({"role": "user", "content":
                        "Câu trả lời vừa rồi trống. Trả ngay kết quả cuối, không gọi tool; "
                        "auditor trả JSON verdict, solver xác nhận output đã ghi."
                    })
                    continue
                break
            if step == max_steps - 1 and calls:
                # Lượt cuối được yêu cầu không tool; không thực thi side-effect muộn.
                step_record["ignored_tool_calls"] = [
                    str(_get(_get(call, "function", {}), "name", "") or "")
                    for call in calls
                ]
                self._save(traj)
                break
            for call in calls:
                function = _get(call, "function", {})
                name = str(_get(function, "name", "") or "")
                try:
                    args = json.loads(_get(function, "arguments", "{}") or "{}")
                    if not isinstance(args, dict):
                        args = {}
                except Exception:
                    args = {}
                tool_result = None
                image_parts = None
                if name == "run_shell" and not auditor:
                    tool_result = await self._shell(
                        environment, args.get("command", ""), args.get("timeout_sec", 60)
                    )
                elif name == "view_screen":
                    image_parts = await self._view_screen(environment)
                elif name == "view_image":
                    image_parts = await self._view_image(environment, args.get("path", ""), auditor=auditor)
                elif name == "audit_read" and auditor:
                    tool_result = await self._audit_read(
                        environment, args.get("path", ""), args.get("max_chars", 3000)
                    )
                elif name == "audit_math" and auditor:
                    tool_result = await self._audit_math(environment, args.get("path", ""))
                else:
                    tool_result = f"[công cụ không tồn tại hoặc bị chặn: {name}]"
                if image_parts is not None:
                    # Tool response luôn là text; ảnh đi kèm một user message riêng
                    # để không dựa vào schema content/list lạ của tool message.
                    tool_result = "[đã trả ảnh kèm user message tiếp theo]"
                    messages.append({"role": "tool", "tool_call_id": str(_get(call, "id", "") or ""), "content": tool_result})
                    messages.append({"role": "user", "content": image_parts})
                else:
                    messages.append({"role": "tool", "tool_call_id": str(_get(call, "id", "") or ""), "content": _truncate(_message_text(tool_result), 3000)})
                step_record.setdefault("tool_results", []).append({
                    "name": name,
                    "result": _truncate(_message_text(tool_result), 1200),
                })
                if not auditor and name == "run_shell":
                    # run_shell là nơi output có thể thay đổi: snapshot + verify
                    # ngay để best checkpoint không chỉ được cập nhật cuối pha.
                    await self._make_state(environment, f"{phase}-{step}-{name}-state")
                elif not auditor and name not in ("view_screen", "view_image"):
                    await self._checkpoint(environment, f"{phase}-{step}-{name}")
                self._save(traj)
        return final or last_text
    async def _repair_phase(
        self, client, environment, models, context, traj, instruction, probe,
        phase, duration, max_steps, failed=None,
    ):
        before = await self._make_state(environment, phase + "-before")
        output_summary = await self._output_summary(environment)
        work_summary = await self._work_summary(environment)
        messages = [
            {"role": "system", "content": SOLVER_SYSTEM + SOLVER_EXTRA},
            {"role": "user", "content": build_state_user(
                instruction, output_summary, work_summary, before["problems"], failed
            )},
        ]
        deadline = min(time.monotonic() + duration, self._global_deadline - FINAL_RESERVE)
        if deadline - time.monotonic() > 8:
            await self._loop(
                client, environment, messages, models, deadline, traj, phase, context,
                max_steps=max_steps, tools=TOOLS,
            )
        await self._sync_gui_answer(environment, traj, phase)
        after = await self._make_state(environment, phase + "-after")
        after = await self._rollback_if_worse(environment, before, after)
        traj["verify_" + phase] = after["problems"]
        self._save(traj)
        return after
    async def _final_safety(self, environment, traj):
        # Hai bước xác định, rẻ, chỉ có lợi trước khi chấm trạng thái cuối:
        # * fixfmt: bỏ BOM/lỗi định dạng do code sửa được (không gọi model);
        # * sync_gui: bổ sung quyết định GUI đã confirmed=true còn thiếu.
        if self._guard_ready and self._remaining() > 14:
            fixed = await self._guard_exec(environment, "fixfmt", 8)
            if isinstance(fixed, dict) and fixed.get("status") == "fixed":
                traj["final_fixfmt"] = fixed.get("fixed")
        if self._guard_ready and self._remaining() > 10:
            await self._sync_gui_answer(environment, traj, "final")
        current = await self._make_state(environment, "final-current")
        best_clean = bool(self._best_checkpoint and getattr(self, "_best_clean", False))
        if best_clean and (
            not current.get("clean")
            or current.get("score", (9, 9, 9)) > self._best_score
        ):
            await self._restore(environment, self._best_checkpoint)
            current = await self._make_state(environment, "final-restored")
        # Nếu output còn thiếu/lỗi kỹ thuật, chỉ publish artifact đã có trong
        # work và đã qua verify; không chạy solve.py và không bịa dữ liệu.
        if self._guard_ready and (not current.get("exists") or current.get("problems")):
            traj["final_publish"] = await self._guard_exec(environment, "publish", 8)
            current = await self._make_state(environment, "final-published")
            # Publish không thành công thì vẫn ưu tiên best sạch đã bảo vệ.
            best_clean = bool(self._best_checkpoint and getattr(self, "_best_clean", False))
            if best_clean and (
                not current.get("clean")
                or current.get("score", (9, 9, 9)) > self._best_score
            ):
                await self._restore(environment, self._best_checkpoint)
                current = await self._make_state(environment, "final-restored-after-publish")
        traj["final_verify"] = current["problems"]
        traj["final_warnings"] = current["warnings"]
        traj["final_signature"] = current["signature"]
        traj["final_checkpoint"] = current["checkpoint"]
        traj["guard_error"] = self._guard_error
        self._save(traj)
        return current
    async def run(self, instruction, environment, context):
        traj = {"agent": "dreamlight-safe-v2", "steps": [], "verdicts": []}
        self._guard_ready = False
        self._guard_error = None
        self._verify_reliable = False
        self._last_verify_warnings = []
        self._last_verify_signature = {}
        self._used_call_ids = set()
        self._best_checkpoint = None
        self._best_signature = None
        self._best_score = None
        self._best_problems = []
        self._best_clean = False
        self._last_model_error = None
        self._pacer_last = {}
        self._breakers = {}
        self._global_deadline = time.monotonic() + TOTAL_BUDGET
        self._instruction = instruction or ""
        self._save(traj)
        client = None
        fatal = None
        try:
            connection = getattr(self, "model_connection", None)
            client = AsyncOpenAI(
                base_url=_get(connection, "resolved_base_url"),
                api_key=_get(connection, "api_key"),
                timeout=30,
                max_retries=0,
            )
            await self._run_inner(instruction, environment, context, traj, client)
        except Exception as exc:
            traj["run_exception"] = f"{type(exc).__name__}: {exc}"
            # Luôn chạy safety net trước khi quyết định propagate. Nếu đã có
            # output/artifact, giữ và chấm thay vì retry có thể gửi side-effect
            # trùng; nếu không còn gì, nổi lỗi để Harbor xử lý theo README.
            try:
                final_state = await self._final_safety(environment, traj)
                final_files = (final_state or {}).get("signature", {}).get("files", 0)
            except Exception as safety_exc:
                final_files = (traj.get("final_signature") or {}).get("files", 0)
                traj["safety_exception"] = f"{type(safety_exc).__name__}: {safety_exc}"
            if not final_files:
                fatal = exc
        finally:
            if client is not None:
                try:
                    await client.close()
                except Exception:
                    pass
            if not traj.get("final_status"):
                problems = traj.get("final_verify", traj.get("verify", []))
                traj["final_status"] = "FAIL" if problems else "UNVERIFIABLE"
            self._save(traj)
        if fatal is not None:
            raise fatal
    async def _run_inner(self, instruction, environment, context, traj, client):
        instruction = instruction or ""
        self._instruction = instruction
        await self._install_guard(environment)
        if self._guard_error:
            traj["guard_error"] = self._guard_error
        probe = await self._probe(environment)
        models = self._models(())
        if not models:
            raise RuntimeError("VNPTAI_MODELS/model_connection không có model hợp lệ")
        # Bootstrap state; nếu output đã tốt từ lượt trước, nó được bảo vệ.
        current = await self._make_state(environment, "bootstrap")
        solver_messages = [
            {"role": "system", "content": SOLVER_SYSTEM + SOLVER_EXTRA},
            {"role": "user", "content": build_solver_first_user(instruction, probe, "")},
        ]
        solver_before = current
        solver_deadline = min(time.monotonic() + 260, self._global_deadline - 180)
        if solver_deadline - time.monotonic() > 8:
            await self._loop(
                client, environment, solver_messages, models, solver_deadline,
                traj, "solver", context, max_steps=14, tools=TOOLS,
            )
        await self._sync_gui_answer(environment, traj, "solver")
        current = await self._make_state(environment, "solver-end")
        current = await self._rollback_if_worse(environment, solver_before, current)
        traj["verify"] = current["problems"]
        self._save(traj)
        if current["problems"] and current["reliable"] and self._remaining() > 35:
            phase = "emergency" if (not current["exists"] or self._has_empty_sign(current["problems"])) else "repair"
            current = await self._repair_phase(
                client, environment, models, context, traj, instruction, probe,
                phase, 80 if phase == "emergency" else 60, 4 if phase == "emergency" else 5,
            )
        # Auditor mù chỉ khi rủi ro cao và còn đủ thời gian cho patch/finalize.
        remaining = self._global_deadline - time.monotonic()
        summary = await self._output_summary(environment)
        audit_problems = current["problems"] + current["warnings"]
        audit, reasons = should_audit(
            instruction, summary, has_write_action=False,
            # Warning (ví dụ CSV chỉ có header) không tự kích hoạt auditor;
            # chỉ lỗi xác định rõ hoặc tín hiệu rủi ro của task mới làm vậy.
            verification_problems=current["problems"],
        )
        traj["audit_trigger"] = {"audit": audit, "reasons": reasons}
        if audit and current["reliable"] and current["exists"] and remaining > 105:
            before_audit = await self._make_state(environment, "audit-before")
            auditor_messages = [
                {"role": "system", "content": AUDITOR_SYSTEM},
                {"role": "user", "content": build_auditor_first_user(
                    instruction, summary, _truncate(probe, 3000), audit_problems
                )},
            ]
            audit_deadline = min(time.monotonic() + 70, self._global_deadline - 90)
            if audit_deadline - time.monotonic() > 8:
                blind_final = await self._loop(
                    client, environment, auditor_messages, models, audit_deadline,
                    traj, "auditor", context, auditor=True, max_steps=5, tools=AUDITOR_TOOLS,
                )
            else:
                blind_final = ""
            # Auditor là read-only; nếu có thay đổi signature thì khôi phục snapshot trước audit.
            audit_snapshot = await self._checkpoint(environment, "audit-after")
            audit_sig = (audit_snapshot or {}).get("signature") or {}
            if before_audit.get("checkpoint") and audit_sig.get("sha256") != before_audit["signature"].get("sha256"):
                await self._restore(environment, before_audit["checkpoint"])
            current = await self._make_state(environment, "audit-end")
            verdict = _parse_verdict(blind_final)
            if verdict is not None:
                traj["verdicts"].append(verdict)
            need_patch, failed = arbiter(verdict) if verdict is not None else (False, [])
            if verdict is None and not failed:
                failed = ["[UNPARSED_VERDICT] giữ output; chỉ sửa khi verify có lỗi rõ ràng"]
            remaining = self._global_deadline - time.monotonic()
            repair_failed = list(failed) if need_patch else []
            if current["problems"] and current["reliable"]:
                verify_failed = ["[VERIFY] " + str(item) for item in current["problems"]]
                # Lỗi kỹ thuật rõ ràng vẫn là đầu vào repair kể cả khi auditor
                # không trả verdict hoặc trả PASS mâu thuẫn.
                repair_failed = (repair_failed + verify_failed[:2]) if repair_failed else verify_failed
            traj["arbiter"] = {
                "need_patch": need_patch,
                "failed": failed,
                "verification_failed": current["problems"],
            }
            if repair_failed and remaining > 70 and (need_patch or current["problems"]):
                current = await self._repair_phase(
                    client, environment, models, context, traj, instruction, probe,
                    "patch", 75, 5, failed=repair_failed,
                )
                traj["arbiter"]["repair_attempted"] = True
            traj["final_verdict"] = verdict
        # Safety net cuối: không tạo placeholder; chỉ khôi phục checkpoint tốt nhất.
        final = await self._final_safety(environment, traj)
        if not final["exists"] and isinstance(self._last_model_error, Exception) \
                and type(self._last_model_error).__name__ in HARBOR_INFRA_ERRORS:
            raise self._last_model_error
        if final["reliable"]:
            if final["problems"]:
                traj["final_status"] = "FAIL"
            elif traj.get("final_verdict") and _norm(traj["final_verdict"].get("overall")) == "PASS":
                traj["final_status"] = "PASS"
            else:
                traj["final_status"] = "UNVERIFIABLE"
        else:
            traj["final_status"] = "UNVERIFIABLE"
        self._save(traj)

