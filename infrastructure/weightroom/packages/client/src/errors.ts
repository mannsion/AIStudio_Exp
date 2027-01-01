/**
 * Every failure from the typed client surfaces as one error type so callers
 * never need to distinguish "network dropped" from "the server said no".
 */
export class WeightroomError extends Error {
  /** server-reported error code (contract.ts `ApiError`), or a client-side code when the server never answered */
  readonly code: string
  /** HTTP status, or 0 when the request never reached the server (network failure, abort) */
  readonly status: number

  constructor(message: string, options: { code: string; status: number; cause?: unknown }) {
    super(message, options.cause !== undefined ? { cause: options.cause } : undefined)
    this.name = 'WeightroomError'
    this.code = options.code
    this.status = options.status
  }
}

export function isWeightroomError(value: unknown): value is WeightroomError {
  return value instanceof WeightroomError
}
