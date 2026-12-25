import crypto from "node:crypto";

export class ProviderError extends Error {
  constructor(message, statusCode = 400) {
    super(message);
    this.statusCode = statusCode;
  }
}

export function jsonResponse(statusCode, data, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status: statusCode,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...extraHeaders,
    },
  });
}

// Signed cookie-based sliding-window quota for stateless Netlify Functions
function getQuotaConfig() {
  const limit = Math.max(1, parseInt(process.env.SOLVER_MAX_REQUESTS || "20", 10) || 20);
  const windowSeconds = Math.max(1, parseInt(process.env.SOLVER_WINDOW_SECONDS || "86400", 10) || 86400);
  const secret = process.env.QUOTA_SECRET || process.env.SOLVER_API_KEY || "imagesearch-quota-secret";
  return { limit, windowSeconds, secret };
}

function signPayload(b64, secret) {
  return crypto.createHmac("sha256", secret).update(b64).digest("base64url");
}

function parseCookies(cookieHeader) {
  const out = {};
  if (!cookieHeader) return out;
  for (const part of cookieHeader.split(";")) {
    const idx = part.indexOf("=");
    if (idx > 0) {
      out[part.slice(0, idx).trim()] = decodeURIComponent(part.slice(idx + 1).trim());
    }
  }
  return out;
}

export function readQuotaFromRequest(req) {
  const { limit, windowSeconds, secret } = getQuotaConfig();
  const cookies = parseCookies(req.headers.get("cookie") || "");
  const raw = cookies["solver_quota"];
  let timestamps = [];
  if (raw && raw.includes(".")) {
    const [b64, sig] = raw.split(".", 2);
    if (signPayload(b64, secret) === sig) {
      try {
        const parsed = JSON.parse(Buffer.from(b64, "base64url").toString("utf8"));
        if (Array.isArray(parsed)) timestamps = parsed.map(Number).filter(Boolean);
      } catch { }
    }
  }
  const now = Date.now() / 1000;
  const cutoff = now - windowSeconds;
  timestamps = timestamps.filter((t) => t > cutoff);
  const remaining = Math.max(0, limit - timestamps.length);
  const resetInSeconds = timestamps.length > 0 ? Math.max(0, Math.round(timestamps[0] + windowSeconds - now)) : 0;
  return { timestamps, status: { limit, used: timestamps.length, remaining, windowSeconds, resetInSeconds } };
}

export function buildQuotaCookie(timestamps) {
  const { windowSeconds, secret } = getQuotaConfig();
  const b64 = Buffer.from(JSON.stringify(timestamps)).toString("base64url");
  const sig = signPayload(b64, secret);
  const val = encodeURIComponent(`${b64}.${sig}`);
  return `solver_quota=${val}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${windowSeconds}`;
}

async function fetchJsonWithRetry(url, options, skipRetryOnBusy = false) {
  const delays = skipRetryOnBusy ? [] : [800, 1600];
  let lastErr;
  for (let attempt = 0; attempt <= delays.length; attempt++) {
    try {
      const res = await fetch(url, options);
      const raw = await res.text();
      let parsed = {};
      try {
        parsed = raw ? JSON.parse(raw) : {};
      } catch { }
      if (!res.ok) {
        const detail = parsed?.error?.message || parsed?.error || parsed?.message || raw;
        lastErr = new ProviderError(`API error (${res.status}): ${detail}`, res.status);
        if ([429, 502, 503, 504].includes(res.status) && attempt < delays.length) {
          await new Promise((r) => setTimeout(r, delays[attempt]));
          continue;
        }
        throw lastErr;
      }
      return parsed;
    } catch (err) {
      if (err instanceof ProviderError) throw err;
      lastErr = new ProviderError(`Cannot reach API: ${err.message}`, 502);
      if (attempt < delays.length) {
        await new Promise((r) => setTimeout(r, delays[attempt]));
        continue;
      }
      throw lastErr;
    }
  }
  throw lastErr;
}

const OCR_MAX_OUTPUT_TOKENS = 8192;

function outputLimit(provider, wanted, model = "") {
  if (provider === "openrouter" && !/:free$|^openrouter\/free$/.test(model)) return Math.min(wanted, 12000);
  if (["groq", "cloudflare", "custom_openai"].includes(provider)) return Math.min(wanted, 4096);
  return wanted;
}

function stripThinking(text) {
  return String(text || "").replace(/<think>[\s\S]*?(<\/think>|$)/g, "").trim();
}

function repairLineBreaks(text) {
  return text.replace(/(\\begin\{(cases|aligned|array|[bpvBV]?matrix)\})([\s\S]*?)(\\end\{\2\})/g, (all, open, _name, body, close) =>
    /\\\\|\\cr\b/.test(body) ? all : open + body.replace(/(?<![,;\\\s])\s*\\\s+(?=\S)/g, " \\\\ ") + close
  );
}

const UNSURE_RE = /^[ \t*`#]*<<<\s*UNSURE\s*>>>.*$/im;

function splitUnsure(raw) {
  const match = UNSURE_RE.exec(raw);
  if (!match) return { text: raw, unsure: [] };
  const text = raw.slice(0, match.index).trim();
  const unsure = [];
  for (const line of raw.slice(match.index + match[0].length).split("\n")) {
    if (!line.includes("|||")) continue;
    const [part, alt] = line.replace(/^\s*(?:[-*•]|\d+[.)])\s+/, "").split("|||").map((x) => x.replace(/`/g, "").trim());
    const at = text.indexOf(part);
    if (at < 0 || at !== text.lastIndexOf(part)) continue;
    if (!part || part === alt || part.length > 120 || unsure.some((u) => u.part === part)) continue;
    unsure.push({ part, alt: alt || "" });
  }
  return { text, unsure: unsure.slice(0, 5) };
}

function readOcrAnswer(raw) {
  const cleaned = stripThinking(raw);
  const blocks = cleaned.split(/<ocr>/i).slice(1);
  const block = blocks.findLast((b) => b.replace(/<\/ocr>/i, "").trim());
  let body = block !== undefined ? block.replace(/<\/ocr>/i, "").trim() : cleaned.split(/^[ \t*#]*(?:final )?transcription[ \t*]*:[ \t*]*$/im).pop();
  body = body.trim().replace(/^```(?:latex|markdown|md|text)?\n([\s\S]*)\n```$/, "$1");
  return splitUnsure(repairLineBreaks(body).trim());
}

function geminiModelsChain(primary, extraFallback = "") {
  const chain = [primary];
  for (const m of [extraFallback, "gemini-3.5-flash-lite", "gemini-2.5-flash"]) {
    if (m && !chain.includes(m)) chain.push(m);
  }
  return chain;
}

export async function runOcr(imageBase64, mimeType = "image/png") {
  const sharedKey = (process.env.API_KEY || "").trim();
  const sharedProvider = (process.env.API_PROVIDER || "gemini").trim().toLowerCase();
  const sharedBase = (process.env.API_BASE_URL || "").trim();
  const provider = (process.env.OCR_PROVIDER || "").trim().toLowerCase() || sharedProvider;
  const apiKey = (process.env.OCR_API_KEY || "").trim() || sharedKey || (process.env.SOLVER_API_KEY || "").trim();
  const model = (process.env.OCR_MODEL || "gemini-3.5-flash-lite").trim();
  const baseUrl = (process.env.OCR_BASE_URL || "").trim() || sharedBase;

  if (!apiKey) throw new ProviderError("API_KEY is not configured in environment variables.", 500);
  if (!imageBase64) throw new ProviderError("No image data provided for OCR.", 400);

  const prompt =
    "You are an academic OCR engine for school and university exercises in any subject.\n" +
    "Transcribe ALL text in the image, in its original language (usually Vietnamese, keep every diacritic).\n" +
    "Rules:\n" +
    "- Math and physics: LaTeX, $...$ inline and $$...$$ for separate lines. Use only commands KaTeX supports: no tikz, no tabular.\n" +
    "- Chemistry: mhchem inside math, e.g. $\\ce{2H2 + O2 ->[t^o] 2H2O}$.\n" +
    "- Tables (data, truth tables, matching columns): Markdown tables. Variation/sign tables: a LaTeX array in $$...$$.\n" +
    "- Program code: fenced code block with the language name, keep indentation.\n" +
    "- Underlined parts (pronunciation, error-finding questions): <u>...</u>. Keep bold and italic as Markdown. Keep IPA symbols.\n" +
    "- Blanks to fill in: write ____ .\n" +
    "- Figures, graphs, maps, circuits: one line [Hình: ...] listing every label, value and relation visible in it.\n" +
    "- Handwriting: equations joined by a brace use $\\begin{cases} ... \\\\ ... \\end{cases}$ with two backslashes between lines. Look closely at subscripts and superscripts.\n" +
    "- Skip notebook headers (date line, ruled lines), bleed-through text, crossed-out text, and lines cut in half by the image border.\n" +
    "- Keep abbreviations as written (no, pt, hpt, bpt, đk). Keep question numbers, options A/B/C/D and line breaks. Mark unreadable parts as [?].\n" +
    "- Do NOT solve it and do NOT correct mistakes.\n" +
    "- Write the transcription once, between <ocr> and </ocr>. No comments, no reasoning, no code block around it.\n" +
    "- Only if some characters were hard to read and you had to choose between two readings, add this at the end, just before </ocr> (at most 5 lines, nothing for parts you read clearly):\n" +
    "<<<UNSURE>>>\n" +
    "part ||| other possible reading\n" +
    '"part" must be copied verbatim from your transcription and appear only once.';

  if (provider === "gemini") {
    const primary = model || "gemini-3.5-flash-lite";
    const models = geminiModelsChain(primary, (process.env.OCR_FALLBACK_MODEL || "").trim());
    let lastErr;
    for (let i = 0; i < models.length; i++) {
      const m = models[i];
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(m)}:generateContent?key=${encodeURIComponent(apiKey)}`;
      const generationConfig = { maxOutputTokens: outputLimit("gemini", OCR_MAX_OUTPUT_TOKENS, m) };
      if (/^gemini-(helium|[3-9])/.test(m)) {
        generationConfig.thinkingConfig = { thinkingLevel: "low" };
      } else {
        generationConfig.temperature = 0.1;
      }
      try {
        const res = await fetchJsonWithRetry(
          url,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              contents: [{ parts: [{ text: prompt }, { inline_data: { mime_type: mimeType, data: imageBase64 } }] }],
              generationConfig,
            }),
          },
          i < models.length - 1
        );
        const cand = res?.candidates?.[0] || {};
        const parts = (cand?.content?.parts || []).filter((p) => !p.thought);
        const rawText = parts.map((p) => p.text || "").join("\n").trim();
        const parsed = readOcrAnswer(rawText);
        return {
          text: parsed.text,
          unsure: parsed.unsure,
          provider,
          model: m,
          requestedModel: primary,
          fellBack: i > 0,
          truncated: cand?.finishReason === "MAX_TOKENS",
        };
      } catch (err) {
        lastErr = err;
        if (err instanceof ProviderError && [404, 429, 503, 504].includes(err.statusCode) && i < models.length - 1) continue;
        throw err;
      }
    }
    throw lastErr;
  }

  if (["openai", "grok", "groq", "mistral", "together", "fireworks", "openrouter", "ollama", "custom_openai"].includes(provider)) {
    let endpoint = "https://api.openai.com/v1/chat/completions";
    let chosen = model || "gpt-4o-mini";
    if (provider === "grok") {
      endpoint = "https://api.x.ai/v1/chat/completions";
      chosen = model || "grok-2-vision-1212";
    } else if (provider === "groq") {
      endpoint = "https://api.groq.com/openai/v1/chat/completions";
      chosen = model || "meta-llama/llama-4-scout-17b-16e-instruct";
    } else if (provider === "mistral") {
      endpoint = "https://api.mistral.ai/v1/chat/completions";
      chosen = model || "pixtral-12b-2409";
    } else if (provider === "together") {
      endpoint = "https://api.together.xyz/v1/chat/completions";
      chosen = model || "meta-llama/Llama-Vision-Free";
    } else if (provider === "fireworks") {
      endpoint = "https://api.fireworks.ai/inference/v1/chat/completions";
      chosen = model || "accounts/fireworks/models/llama-v3p2-11b-vision-instruct";
    } else if (provider === "openrouter") {
      endpoint = "https://openrouter.ai/api/v1/chat/completions";
      chosen = model || "openai/gpt-4o-mini";
    } else if (provider === "ollama") {
      endpoint = "http://localhost:11434/v1/chat/completions";
      chosen = model || "llama3.2-vision";
    } else if (provider === "custom_openai") {
      const root = (baseUrl || "https://api.openai.com/v1").replace(/\/+$/, "");
      endpoint = root.endsWith("/chat/completions") ? root : `${root}/chat/completions`;
    }
    const ocrPayload = {
      model: chosen,
      max_tokens: outputLimit(provider, OCR_MAX_OUTPUT_TOKENS, chosen),
      messages: [{ role: "user", content: [{ type: "text", text: prompt }, { type: "image_url", image_url: { url: `data:${mimeType};base64,${imageBase64}` } }] }],
    };
    if (provider === "openrouter") ocrPayload.reasoning = { effort: "low" };
    else ocrPayload.temperature = 0.1;
    const res = await fetchJsonWithRetry(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
      body: JSON.stringify(ocrPayload),
    });
    const choice = res?.choices?.[0] || {};
    const rawText = (choice?.message?.content || "").trim();
    const parsed = readOcrAnswer(rawText);
    return {
      text: parsed.text,
      unsure: parsed.unsure,
      provider,
      model: chosen,
      requestedModel: chosen,
      fellBack: false,
      truncated: choice?.finish_reason === "length",
    };
  }

  if (provider === "ocrspace") {
    const lang = ["eng", "vie", "auto"].includes(model) ? (model === "auto" ? "eng" : model) : "eng";
    const form = new URLSearchParams({
      base64Image: `data:${mimeType};base64,${imageBase64}`,
      language: lang,
      isOverlayRequired: "false",
      OCREngine: "2",
    });
    const res = await fetchJsonWithRetry("https://api.ocr.space/parse/image", {
      method: "POST",
      headers: { apikey: apiKey, "Content-Type": "application/x-www-form-urlencoded" },
      body: form.toString(),
    });
    if (res.IsErroredOnProcessing) {
      throw new ProviderError(String(res.ErrorMessage || "OCR.space error"), 400);
    }
    const text = (res.ParsedResults || []).map((r) => r.ParsedText || "").join("\n").trim();
    return { text, provider, model: `OCREngine2-${lang}` };
  }

  throw new ProviderError(`Unsupported OCR provider: ${provider}`, 400);
}

async function callSolverLlm(systemPrompt, userPrompt, temperature = 0.1, imageBase64 = "", mimeType = "image/jpeg") {
  const sharedKey = (process.env.API_KEY || "").trim();
  const sharedProvider = (process.env.API_PROVIDER || "gemini").trim().toLowerCase();
  const sharedBase = (process.env.API_BASE_URL || "").trim();
  const provider = (process.env.SOLVER_PROVIDER || "").trim().toLowerCase() || sharedProvider;
  const apiKey = (process.env.SOLVER_API_KEY || "").trim() || sharedKey || (process.env.OCR_API_KEY || "").trim();
  const model = (process.env.SOLVER_MODEL || "gemini-4-hydrogen").trim();
  const fallbackModel = (process.env.SOLVER_FALLBACK_MODEL || "").trim();
  const baseUrl = (process.env.SOLVER_BASE_URL || "").trim() || sharedBase;

  if (!apiKey) throw new ProviderError("API_KEY is not configured in environment variables.", 500);

  if (provider === "gemini") {
    const primary = model || "gemini-4-hydrogen";
    const models = geminiModelsChain(primary, fallbackModel);
    const userParts = [{ text: userPrompt }];
    if (imageBase64) userParts.push({ inline_data: { mime_type: mimeType, data: imageBase64 } });
    let lastErr;
    for (let i = 0; i < models.length; i++) {
      const m = models[i];
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(m)}:generateContent?key=${encodeURIComponent(apiKey)}`;
      try {
        const res = await fetchJsonWithRetry(
          url,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              system_instruction: { parts: [{ text: systemPrompt }] },
              contents: [{ role: "user", parts: userParts }],
              generationConfig: { temperature, maxOutputTokens: 4096 },
            }),
          },
          i < models.length - 1
        );
        const cand = res?.candidates?.[0] || {};
        const parts = (cand?.content?.parts || []).filter((p) => !p.thought);
        const text = stripThinking(parts.map((p) => p.text || "").join("\n"));
        return {
          text,
          provider,
          model: m,
          requestedModel: primary,
          fellBack: i > 0,
          truncated: cand?.finishReason === "MAX_TOKENS",
        };
      } catch (err) {
        lastErr = err;
        if (err instanceof ProviderError && [404, 429, 503, 504].includes(err.statusCode) && i < models.length - 1) continue;
        throw err;
      }
    }
    throw lastErr;
  }

  if (provider === "anthropic") {
    const chosen = model || "claude-3-5-sonnet-latest";
    const userContent = imageBase64
      ? [
          { type: "image", source: { type: "base64", media_type: mimeType, data: imageBase64 } },
          { type: "text", text: userPrompt },
        ]
      : userPrompt;
    const res = await fetchJsonWithRetry("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-api-key": apiKey, "anthropic-version": "2023-06-01" },
      body: JSON.stringify({ model: chosen, max_tokens: 4096, temperature, system: systemPrompt, messages: [{ role: "user", content: userContent }] }),
    });
    const text = (res.content || []).filter((c) => c.type === "text").map((c) => c.text || "").join("\n").trim();
    return { text, provider, model: chosen, truncated: res.stop_reason === "max_tokens" };
  }

  if (["openai", "deepseek", "grok", "groq", "mistral", "cerebras", "huggingface", "sambanova", "nvidia", "together", "fireworks", "openrouter", "ollama", "custom_openai"].includes(provider)) {
    let endpoint = "https://api.openai.com/v1/chat/completions";
    let chosen = model || "gpt-4o-mini";
    if (provider === "deepseek") {
      endpoint = "https://api.deepseek.com/v1/chat/completions";
      chosen = model || "deepseek-chat";
    } else if (provider === "grok") {
      endpoint = "https://api.x.ai/v1/chat/completions";
      chosen = model || "grok-3-mini";
    } else if (provider === "groq") {
      endpoint = "https://api.groq.com/openai/v1/chat/completions";
      chosen = model || "llama-3.3-70b-versatile";
    } else if (provider === "mistral") {
      endpoint = "https://api.mistral.ai/v1/chat/completions";
      chosen = model || "mistral-small-latest";
    } else if (provider === "cerebras") {
      endpoint = "https://api.cerebras.ai/v1/chat/completions";
      chosen = model || "llama-3.3-70b";
    } else if (provider === "huggingface") {
      endpoint = "https://router.huggingface.co/v1/chat/completions";
      chosen = model || "deepseek-ai/DeepSeek-R1";
    } else if (provider === "sambanova") {
      endpoint = "https://api.sambanova.ai/v1/chat/completions";
      chosen = model || "Meta-Llama-3.3-70B-Instruct";
    } else if (provider === "nvidia") {
      endpoint = "https://integrate.api.nvidia.com/v1/chat/completions";
      chosen = model || "meta/llama-3.3-70b-instruct";
    } else if (provider === "together") {
      endpoint = "https://api.together.xyz/v1/chat/completions";
      chosen = model || "meta-llama/Llama-3.3-70B-Instruct-Turbo";
    } else if (provider === "fireworks") {
      endpoint = "https://api.fireworks.ai/inference/v1/chat/completions";
      chosen = model || "accounts/fireworks/models/llama-v3p3-70b-instruct";
    } else if (provider === "openrouter") {
      endpoint = "https://openrouter.ai/api/v1/chat/completions";
      chosen = model || "openai/gpt-4o-mini";
    } else if (provider === "ollama") {
      endpoint = "http://localhost:11434/v1/chat/completions";
      chosen = model || "qwen2.5:7b";
    } else if (provider === "custom_openai") {
      const root = (baseUrl || "https://api.openai.com/v1").replace(/\/+$/, "");
      endpoint = root.endsWith("/chat/completions") ? root : `${root}/chat/completions`;
    }
    const userContentOai = imageBase64
      ? [
          { type: "text", text: userPrompt },
          { type: "image_url", image_url: { url: `data:${mimeType};base64,${imageBase64}` } },
        ]
      : userPrompt;
    const payload = {
      model: chosen,
      messages: [{ role: "system", content: systemPrompt }, { role: "user", content: userContentOai }],
    };
    if (!chosen.startsWith("o1") && !chosen.startsWith("o3")) {
      payload.temperature = temperature;
      payload.max_tokens = 4096;
    } else {
      payload.max_completion_tokens = 4096;
    }
    const res = await fetchJsonWithRetry(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
      body: JSON.stringify(payload),
    });
    const choice = res?.choices?.[0] || {};
    const text = (choice?.message?.content || "").trim();
    return { text, provider, model: chosen, truncated: choice?.finish_reason === "length" };
  }

  throw new ProviderError(`Unsupported Solver provider: ${provider}`, 400);
}

function getMaxInputTokens() {
  return Math.max(1, parseInt(process.env.MAX_INPUT_TOKENS || "1000", 10) || 1000);
}

function estimateTokens(text) {
  return text ? Math.ceil(text.length / 3.8) : 0;
}

function enforceTokenLimit(text) {
  const limit = getMaxInputTokens();
  const count = estimateTokens(text);
  if (count > limit) {
    throw new ProviderError(
      `Input text exceeds the maximum allowed limit (~${count} / ${limit} tokens). Please shorten the question.`,
      413
    );
  }
}

export async function extractKeywords(text) {
  if (!text || !text.trim()) throw new ProviderError("No problem text provided for keyword extraction.", 400);
  enforceTokenLimit(text.trim());
  const systemPrompt =
    "Trích xuất các từ khóa cốt lõi, dữ kiện đã cho và câu hỏi chính từ đề bài dài sau.\n" +
    "Giữ nguyên các con số và công thức Toán/Lý/Hóa ở dạng LaTeX ($...$). Trình bày ngắn gọn bằng tiếng Việt.";
  const res = await callSolverLlm(systemPrompt, `Đề bài:\n${text.trim()}`, 0.1);
  return { keywords: res.text, provider: res.provider, model: res.model };
}

export async function solveProblem(text, keywords = "", imageBase64 = "", mimeType = "image/jpeg") {
  if (!text || !text.trim()) throw new ProviderError("Problem text is empty.", 400);
  enforceTokenLimit(text.trim());
  const systemPrompt =
    "Bạn là gia sư AI giải bài tập có độ chính xác cao và trình bày súc tích.\n" +
    "Quy tắc:\n" +
    "- Tự giải trước, sau đó mới so với các phương án. Nếu không phương án nào khớp, kiểm tra lại phép tính; vẫn không khớp thì nói rõ, KHÔNG chọn bừa.\n" +
    "- Trước khi kết luận, kiểm tra lại phép tính, đơn vị, điều kiện xác định và trường hợp đặc biệt.\n" +
    "- Hiểu các chữ viết tắt thường gặp khi chép tay: no = nghiệm, pt = phương trình, hpt = hệ phương trình, bpt = bất phương trình, đk = điều kiện, gt = giả thiết, kl = kết luận.\n" +
    "- Trả lời hoàn toàn bằng tiếng Việt, đủ ý và dễ hiểu, không dài dòng.\n" +
    "- Nếu đề có nhiều câu/ý (a, b, c...), trình bày gọn từng ý để tránh bị cắt ngang.\n" +
    "- Nếu đề chỉ có 1 câu dài, giải trọn vẹn và rõ ràng từng bước.\n" +
    "- KHÔNG ghi tên môn học hay dòng nhận diện môn học trong phần trả lời; đi thẳng vào lời giải.\n" +
    "- Chỉ dùng LaTeX ($...$ inline, $$...$$ block) cho công thức Toán/Lý thực sự, viết đúng cú pháp KaTeX (không dùng tikz, tabular).\n" +
    "- Phương trình, công thức Hóa: dùng $\\ce{...}$. Bảng số liệu: dùng bảng Markdown. Code: đặt trong khối ``` kèm tên ngôn ngữ.\n" +
    "- Môn Văn, Sử, Địa, Ngoại ngữ...: trình bày bằng văn bản thường, không dùng LaTeX.\n" +
    "- Đoạn [Hình: ...] là mô tả hình trong đề. Nếu thiếu dữ kiện từ hình hoặc có [?], nói rõ thay vì tự đoán.\n" +
    "- Kết thúc bằng dòng in đậm **Đáp án:** (kèm chữ cái A/B/C/D nếu là trắc nghiệm).";
  const userPrompt =
    keywords && keywords.trim()
      ? `Từ khóa & tóm tắt dữ kiện:\n${keywords.trim()}\n\nĐề bài:\n${text.strip ? text.strip() : text.trim()}`
      : `Hãy giải bài tập sau:\n\n${text.trim()}`;
  let res;
  try {
    res = await callSolverLlm(systemPrompt, userPrompt, 0.1, imageBase64, mimeType);
  } catch (err) {
    if (imageBase64 && err instanceof ProviderError && [400, 404, 415, 422].includes(err.statusCode)) {
      res = await callSolverLlm(systemPrompt, userPrompt, 0.1);
    } else {
      throw err;
    }
  }
  return {
    solution: res.text,
    provider: res.provider,
    model: res.model,
    requestedModel: res.requestedModel || res.model,
    fellBack: Boolean(res.fellBack),
    truncated: Boolean(res.truncated),
  };
}
