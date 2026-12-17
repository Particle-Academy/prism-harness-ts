/** The fixed text a tool result with no JSON form is recorded with (the same in every language). */
export const RESULT_NOT_SERIALISABLE = "The tool's result could not be serialised, so it was not recorded.";

export function resultText(result: unknown): string | undefined {
  try {
    return typeof result === 'string' ? result : JSON.stringify(result ?? null);
  } catch {
    return undefined;
  }
}
