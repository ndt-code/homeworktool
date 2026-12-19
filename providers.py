"""
Modular OCR and Homework Solver Provider Adapters.
Uses only Python standard library (urllib, json, ssl) — zero external dependencies.
Configuration & API keys are loaded from .env on the backend.
"""

import json
import math
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional


class ProviderError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    method: str = "POST",
    timeout: int = 90,
    skip_retry_on_busy: bool = False,
) -> Dict[str, Any]:
    req_headers = {"Content-Type": "application/json", "User-Agent": "ImageSearchSolver/1.0"}
    if headers:
        req_headers.update(headers)

    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    ctx = ssl.create_default_context()

    # Skip retry when a fallback model is waiting right behind
    retry_delays = () if skip_retry_on_busy else (0.8, 1.6)
    last_error: Optional[ProviderError] = None

    for attempt in range(len(retry_delays) + 1):
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            detail = raw
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    err = parsed.get("error")
                    if isinstance(err, dict):
                        detail = err.get("message") or json.dumps(err)
                    elif isinstance(err, str):
                        detail = err
                    elif "message" in parsed:
                        detail = parsed["message"]
            except Exception:
                pass
            last_error = ProviderError(f"API error ({e.code}): {detail}", status_code=e.code)
            if e.code in (429, 502, 503, 504) and attempt < len(retry_delays):
                time.sleep(retry_delays[attempt])
                continue
            raise last_error
        except urllib.error.URLError as e:
            last_error = ProviderError(f"Cannot reach API: {e.reason}", status_code=502)
            if attempt < len(retry_delays):
                time.sleep(retry_delays[attempt])
                continue
            raise last_error
        except TimeoutError:
            raise ProviderError("Request timed out.", status_code=504)

    assert last_error is not None
    raise last_error


def _http_form(
    url: str,
    form_data: Dict[str, str],
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 60,
) -> Dict[str, Any]:
    encoded = urllib.parse.urlencode(form_data).encode("utf-8")
    req_headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": "ImageSearchSolver/1.0",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=encoded, headers=req_headers, method="POST")
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        raise ProviderError(f"OCR API error ({e.code}): {raw}", status_code=e.code)
    except urllib.error.URLError as e:
        raise ProviderError(f"Cannot reach OCR API: {e.reason}", status_code=502)


def _get_ocr_config() -> Dict[str, str]:
    return {
        "provider": os.environ.get("OCR_PROVIDER", "gemini").strip().lower(),
        "apiKey": os.environ.get("OCR_API_KEY", "").strip(),
        "model": os.environ.get("OCR_MODEL", "gemini-3.5-flash-lite").strip(),
        "baseUrl": os.environ.get("OCR_BASE_URL", "").strip(),
    }


def _get_solver_config() -> Dict[str, str]:
    return {
        "provider": os.environ.get("SOLVER_PROVIDER", "gemini").strip().lower(),
        "apiKey": os.environ.get("SOLVER_API_KEY", "").strip(),
        "model": os.environ.get("SOLVER_MODEL", "gemini-4-hydrogen").strip(),
        "fallbackModel": os.environ.get("SOLVER_FALLBACK_MODEL", "").strip(),
        "baseUrl": os.environ.get("SOLVER_BASE_URL", "").strip(),
    }


def _build_ocr_prompt() -> str:
    return (
        "You are an academic OCR engine. Extract ALL text, numbers, multiple-choice options, "
        "and Math/Physics/Chemistry formulas from the image.\n"
        "Rules:\n"
        "- Format all mathematical, physical, and chemical formulas/equations/symbols in standard LaTeX ($...$ inline, $$...$$ block).\n"
        "- Preserve question structure and line breaks clearly.\n"
        "- Return ONLY the extracted problem text. Do NOT solve it."
    )


def run_ocr(image_base64: str, mime_type: str = "image/png") -> Dict[str, Any]:
    cfg = _get_ocr_config()
    provider = cfg["provider"]
    api_key = cfg["apiKey"]
    model = cfg["model"]
    base_url = cfg["baseUrl"]

    if not api_key:
        raise ProviderError("OCR_API_KEY is not configured in .env on the server.", 500)
    if not image_base64:
        raise ProviderError("No image data provided for OCR.", 400)

    prompt = _build_ocr_prompt()

    if provider == "gemini":
        chosen_model = model or "gemini-3.5-flash-lite"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(chosen_model)}:generateContent?key={urllib.parse.quote(api_key)}"
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime_type, "data": image_base64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 2048},
        }
        res = _http_json(url, payload)
        candidates = res.get("candidates") or []
        if not candidates:
            raise ProviderError("Gemini OCR returned no candidates.", 502)
        cand = candidates[0]
        parts = cand.get("content", {}).get("parts", [])
        text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
        truncated = cand.get("finishReason") == "MAX_TOKENS"
        return {"text": text, "provider": provider, "model": chosen_model, "truncated": truncated}

    if provider in ("openai", "grok", "groq", "mistral", "together", "fireworks", "openrouter", "ollama", "custom_openai"):
        if provider == "openai":
            endpoint = "https://api.openai.com/v1/chat/completions"
            chosen_model = model or "gpt-4o-mini"
        elif provider == "grok":
            endpoint = "https://api.x.ai/v1/chat/completions"
            chosen_model = model or "grok-2-vision-1212"
        elif provider == "groq":
            endpoint = "https://api.groq.com/openai/v1/chat/completions"
            chosen_model = model or "meta-llama/llama-4-scout-17b-16e-instruct"
        elif provider == "mistral":
            endpoint = "https://api.mistral.ai/v1/chat/completions"
            chosen_model = model or "pixtral-12b-2409"
        elif provider == "together":
            endpoint = "https://api.together.xyz/v1/chat/completions"
            chosen_model = model or "meta-llama/Llama-Vision-Free"
        elif provider == "fireworks":
            endpoint = "https://api.fireworks.ai/inference/v1/chat/completions"
            chosen_model = model or "accounts/fireworks/models/llama-v3p2-11b-vision-instruct"
        elif provider == "openrouter":
            endpoint = "https://openrouter.ai/api/v1/chat/completions"
            chosen_model = model or "openai/gpt-4o-mini"
        elif provider == "ollama":
            endpoint = "http://localhost:11434/v1/chat/completions"
            chosen_model = model or "llama3.2-vision"
        else:
            root = (base_url or "https://api.openai.com/v1").rstrip("/")
            endpoint = root if root.endswith("/chat/completions") else f"{root}/chat/completions"
            chosen_model = model or "gpt-4o-mini"

        data_uri = f"data:{mime_type};base64,{image_base64}"
        payload = {
            "model": chosen_model,
            "temperature": 0.1,
            "max_tokens": 2048,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
        }
        res = _http_json(endpoint, payload, headers={"Authorization": f"Bearer {api_key}"})
        choices = res.get("choices") or []
        if not choices:
            raise ProviderError("OCR API returned no choices.", 502)
        text = (choices[0].get("message", {}).get("content") or "").strip()
        return {"text": text, "provider": provider, "model": chosen_model}

    if provider == "ocrspace":
        lang = model if model in ("eng", "vie", "auto") else "eng"
        data_uri = f"data:{mime_type};base64,{image_base64}"
        form = {
            "base64Image": data_uri,
            "language": lang if lang != "auto" else "eng",
            "isOverlayRequired": "false",
            "OCREngine": "2",
        }
        res = _http_form("https://api.ocr.space/parse/image", form, headers={"apikey": api_key})
        if res.get("IsErroredOnProcessing"):
            err_msg = res.get("ErrorMessage") or "OCR.space processing error"
            if isinstance(err_msg, list):
                err_msg = "; ".join(str(x) for x in err_msg)
            raise ProviderError(str(err_msg), 400)
        parsed_results = res.get("ParsedResults") or []
        text = "\n".join(r.get("ParsedText", "") for r in parsed_results).strip()
        return {"text": text, "provider": provider, "model": f"OCREngine2-{lang}"}

    raise ProviderError(f"Unsupported OCR provider: {provider}", 400)


def _call_text_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
) -> Dict[str, Any]:
    cfg = _get_solver_config()
    provider = cfg["provider"]
    api_key = cfg["apiKey"]
    model = cfg["model"]
    base_url = cfg["baseUrl"]

    if not api_key:
        raise ProviderError("SOLVER_API_KEY is not configured in .env on the server.", 500)

    if provider == "gemini":
        chosen_model = model or "gemini-4-hydrogen"
        fallback_model = cfg.get("fallbackModel", "")
        models_to_try = [chosen_model]
        if fallback_model and fallback_model != chosen_model:
            models_to_try.append(fallback_model)

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": 4096},
        }
        last_err: Optional[ProviderError] = None
        for idx, m in enumerate(models_to_try):
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{urllib.parse.quote(m)}:generateContent?key={urllib.parse.quote(api_key)}"
            )
            try:
                res = _http_json(url, payload, skip_retry_on_busy=(idx < len(models_to_try) - 1))
                candidates = res.get("candidates") or []
                if not candidates:
                    raise ProviderError("Gemini Solver returned no candidates.", 502)
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
                truncated = candidates[0].get("finishReason") == "MAX_TOKENS"
                return {"text": text, "provider": provider, "model": m, "truncated": truncated}
            except ProviderError as e:
                last_err = e
                if e.status_code in (404, 429, 503) and idx < len(models_to_try) - 1:
                    continue
                raise
        assert last_err is not None
        raise last_err

    if provider == "anthropic":
        chosen_model = model or "claude-3-5-sonnet-latest"
        url = "https://api.anthropic.com/v1/messages"
        payload = {
            "model": chosen_model,
            "max_tokens": 4096,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
        res = _http_json(url, payload, headers=headers)
        content = res.get("content") or []
        text = "\n".join(c.get("text", "") for c in content if c.get("type") == "text").strip()
        truncated = res.get("stop_reason") == "max_tokens"
        return {"text": text, "provider": provider, "model": chosen_model, "truncated": truncated}

    if provider in ("openai", "deepseek", "grok", "groq", "mistral", "cerebras", "huggingface", "sambanova", "nvidia", "together", "fireworks", "openrouter", "ollama", "custom_openai"):
        if provider == "openai":
            endpoint = "https://api.openai.com/v1/chat/completions"
            chosen_model = model or "gpt-4o-mini"
        elif provider == "deepseek":
            endpoint = "https://api.deepseek.com/v1/chat/completions"
            chosen_model = model or "deepseek-chat"
        elif provider == "grok":
            endpoint = "https://api.x.ai/v1/chat/completions"
            chosen_model = model or "grok-3-mini"
        elif provider == "groq":
            endpoint = "https://api.groq.com/openai/v1/chat/completions"
            chosen_model = model or "llama-3.3-70b-versatile"
        elif provider == "mistral":
            endpoint = "https://api.mistral.ai/v1/chat/completions"
            chosen_model = model or "mistral-small-latest"
        elif provider == "cerebras":
            endpoint = "https://api.cerebras.ai/v1/chat/completions"
            chosen_model = model or "llama-3.3-70b"
        elif provider == "huggingface":
            endpoint = "https://router.huggingface.co/v1/chat/completions"
            chosen_model = model or "deepseek-ai/DeepSeek-R1"
        elif provider == "sambanova":
            endpoint = "https://api.sambanova.ai/v1/chat/completions"
            chosen_model = model or "Meta-Llama-3.3-70B-Instruct"
        elif provider == "nvidia":
            endpoint = "https://integrate.api.nvidia.com/v1/chat/completions"
            chosen_model = model or "meta/llama-3.3-70b-instruct"
        elif provider == "together":
            endpoint = "https://api.together.xyz/v1/chat/completions"
            chosen_model = model or "meta-llama/Llama-3.3-70B-Instruct-Turbo"
        elif provider == "fireworks":
            endpoint = "https://api.fireworks.ai/inference/v1/chat/completions"
            chosen_model = model or "accounts/fireworks/models/llama-v3p3-70b-instruct"
        elif provider == "openrouter":
            endpoint = "https://openrouter.ai/api/v1/chat/completions"
            chosen_model = model or "openai/gpt-4o-mini"
        elif provider == "ollama":
            endpoint = "http://localhost:11434/v1/chat/completions"
            chosen_model = model or "qwen2.5:7b"
        else:
            root = (base_url or "https://api.openai.com/v1").rstrip("/")
            endpoint = root if root.endswith("/chat/completions") else f"{root}/chat/completions"
            chosen_model = model or "gpt-4o-mini"

        payload: Dict[str, Any] = {
            "model": chosen_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if not chosen_model.startswith(("o1", "o3")):
            payload["temperature"] = temperature
            payload["max_tokens"] = 4096
        else:
            payload["max_completion_tokens"] = 4096

        res = _http_json(endpoint, payload, headers={"Authorization": f"Bearer {api_key}"})
        choices = res.get("choices") or []
        if not choices:
            raise ProviderError("Solver API returned no choices.", 502)
        text = (choices[0].get("message", {}).get("content") or "").strip()
        truncated = choices[0].get("finish_reason") == "length"
        return {"text": text, "provider": provider, "model": chosen_model, "truncated": truncated}

    raise ProviderError(f"Unsupported Solver provider: {provider}", 400)


def _get_max_input_tokens() -> int:
    try:
        return max(1, int(os.environ.get("MAX_INPUT_TOKENS", "1000") or "1000"))
    except ValueError:
        return 1000


def _estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 3.8) if text else 0


def _enforce_token_limit(text: str) -> None:
    limit = _get_max_input_tokens()
    count = _estimate_tokens(text)
    if count > limit:
        raise ProviderError(
            f"Input text exceeds the maximum allowed limit (~{count} / {limit} tokens). Please shorten the question.",
            413,
        )


def extract_keywords(text: str) -> Dict[str, Any]:
    if not text or not text.strip():
        raise ProviderError("No problem text provided for keyword extraction.", 400)
    _enforce_token_limit(text.strip())

    system_prompt = (
        "Trích xuất các từ khóa cốt lõi, dữ kiện đã cho và câu hỏi chính từ đề bài dài sau.\n"
        "Giữ nguyên các con số và công thức Toán/Lý/Hóa ở dạng LaTeX ($...$). "
        "Trình bày ngắn gọn bằng tiếng Việt."
    )
    user_prompt = f"Đề bài:\n{text.strip()}"
    result = _call_text_llm(system_prompt, user_prompt, temperature=0.1)
    return {
        "keywords": result["text"],
        "provider": result["provider"],
        "model": result["model"],
    }


def solve_problem(text: str, keywords: str = "") -> Dict[str, Any]:
    if not text or not text.strip():
        raise ProviderError("Problem text is empty. Please scan an image or enter a question.", 400)
    _enforce_token_limit(text.strip())

    system_prompt = (
        "Bạn là gia sư AI giải bài tập có độ chính xác cao và trình bày súc tích.\n"
        "Quy tắc:\n"
        "- Kiểm tra kỹ phép tính, công thức, đơn vị và điều kiện bài toán trước khi kết luận.\n"
        "- Trả lời hoàn toàn bằng tiếng Việt, đủ ý và dễ hiểu, không dài dòng.\n"
        "- Nếu đề có nhiều câu/ý (a, b, c...), trình bày gọn từng ý để tránh bị cắt ngang.\n"
        "- Nếu đề chỉ có 1 câu dài, giải trọn vẹn và rõ ràng từng bước.\n"
        "- KHÔNG ghi tên môn học hay dòng nhận diện môn học trong phần trả lời; đi thẳng vào lời giải.\n"
        "- Chỉ dùng LaTeX ($...$ inline, $$...$$ block) cho công thức Toán/Lý/Hóa thực sự, viết đúng cú pháp KaTeX.\n"
        "- Kết thúc bằng dòng in đậm **Đáp án:** (kèm chữ cái A/B/C/D nếu là trắc nghiệm)."
    )

    if keywords and keywords.strip():
        user_prompt = (
            f"Từ khóa & tóm tắt dữ kiện:\n{keywords.strip()}\n\n"
            f"Đề bài:\n{text.strip()}"
        )
    else:
        user_prompt = f"Hãy giải bài tập sau:\n\n{text.strip()}"

    result = _call_text_llm(system_prompt, user_prompt, temperature=0.1)
    return {
        "solution": result["text"],
        "provider": result["provider"],
        "model": result["model"],
        "truncated": bool(result.get("truncated", False)),
    }
