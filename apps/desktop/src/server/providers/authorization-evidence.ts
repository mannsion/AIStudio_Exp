/** Private fingerprint input, not an authentication check or a value to return to the browser. */
export function providerAuthorizationEvidence(raw: string | undefined, signedIn: boolean): { valid: boolean; proof: unknown } {
  if (!signedIn) return { valid: Boolean(raw), proof: raw || null }
  try {
    const value = JSON.parse(raw ?? '') as Record<string, unknown>
    if (typeof value.access !== 'string' || !value.access || typeof value.refresh !== 'string' || !value.refresh) return { valid: false, proof: null }
    // Token rotation is maintenance. Account claims identify a change without hashing access/refresh bytes.
    let account: unknown = null
    try {
      const claims = JSON.parse(atob(value.access.split('.')[1].replace(/-/g, '+').replace(/_/g, '/'))) as Record<string, unknown>
      account = { subject: claims.sub ?? null, issuer: claims.iss ?? null, account: claims['https://api.openai.com/auth'] ?? null }
    } catch { account = value.accountId ?? null }
    // Opaque credentials without account metadata retain the existing unknown-account semantics:
    // presence is known, but token rotation cannot be distinguished from an account switch.
    return { valid: true, proof: { signedIn: true, account } }
  } catch { return { valid: false, proof: null } }
}
