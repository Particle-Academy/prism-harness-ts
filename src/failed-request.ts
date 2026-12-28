/** The statuses and the error types with which a provider refuses a request before it generates anything. */
const STATUSES: readonly unknown[] = [400, 401, 403, 404];
const TYPES: readonly unknown[] = ['invalid_request_error', 'authentication_error', 'permission_error', 'not_found_error'];

/**
 * Whether a failed model request shows that the provider refused it before it
 * generated anything, so that it cost nothing: one of the four statuses, and in
 * the body one of the four error types. Read by the names prism-ts's
 * `PrismError` has, `httpStatus` and `responseBody`, since this package does not
 * import it. Anything else, or a body that cannot be read, says nothing about
 * the cost. Never throws.
 *
 * @internal
 */
export function refusedBeforeGenerating(error: unknown): boolean {
  try {
    const { httpStatus, responseBody } = error as { httpStatus?: unknown; responseBody?: unknown };
    if (!STATUSES.includes(httpStatus) || typeof responseBody !== 'string') return false;
    return TYPES.includes((JSON.parse(responseBody) as { error?: { type?: unknown } } | null)?.error?.type);
  } catch {
    return false;
  }
}
