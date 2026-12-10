import { ProviderError, extractKeywords, jsonResponse } from "./_providers.mjs";

export default async (req) => {
  if (req.method !== "POST") {
    return jsonResponse(405, { error: "Method not allowed." });
  }
  try {
    const body = await req.json();
    const result = await extractKeywords(body?.text || "");
    return jsonResponse(200, result);
  } catch (err) {
    const code = err instanceof ProviderError ? err.statusCode : 500;
    return jsonResponse(code, { error: err.message || "Internal server error." });
  }
};
