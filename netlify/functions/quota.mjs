import { jsonResponse, readQuotaFromRequest } from "./_providers.mjs";

export default async (req) => {
  const { status } = readQuotaFromRequest(req);
  return jsonResponse(200, status);
};
