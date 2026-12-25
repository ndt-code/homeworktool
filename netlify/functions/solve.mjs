import {
  ProviderError,
  buildQuotaCookie,
  jsonResponse,
  readQuotaFromRequest,
  solveProblem,
} from "./_providers.mjs";

export default async (req) => {
  if (req.method !== "POST") {
    return jsonResponse(405, { error: "Method not allowed." });
  }
  try {
    const { timestamps, status } = readQuotaFromRequest(req);
    if (status.remaining <= 0) {
      return jsonResponse(429, {
        error: `Solve limit reached (${status.limit}/${status.limit}). Try again later.`,
      });
    }
    const body = await req.json();
    const result = await solveProblem(
      body?.text || "",
      body?.keywords || "",
      body?.imageBase64 || "",
      body?.mimeType || "image/jpeg"
    );
    const nextTimestamps = [...timestamps, Date.now() / 1000];
    const nextQuota = {
      ...status,
      used: nextTimestamps.length,
      remaining: Math.max(0, status.limit - nextTimestamps.length),
    };
    return jsonResponse(
      200,
      { ...result, quota: nextQuota },
      { "Set-Cookie": buildQuotaCookie(nextTimestamps) }
    );
  } catch (err) {
    const code = err instanceof ProviderError ? err.statusCode : 500;
    return jsonResponse(code, { error: err.message || "Internal server error." });
  }
};
