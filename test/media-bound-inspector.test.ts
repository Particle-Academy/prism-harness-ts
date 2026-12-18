import { describe, expect, it } from 'vitest';
import { MAX_TOKENS, mediaInputBound, type MediaPart } from '../src/index.js';

/**
 * A host inspector or counter is ignored with a diagnostic whenever its
 * answer cannot be used, however it fails: by throwing, by a throwing getter
 * on what it returned, or by answering asynchronously.
 */
const price = { documentPageTokenBound: 100, maxDocumentPagesPerRequest: 10, contextWindowTokens: 100000 };
const doc: MediaPart = { kind: 'document', transport: 'file_id', bytes: null };

async function settle(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

describe('mediaInputBound inspector failures', () => {
  it('ignores an inspector whose result throws when its count is read', () => {
    const bound = mediaInputBound([doc], price, {
      provider: 'openai',
      baseTokens: 0,
      inspector: () => ({
        get pages(): number {
          throw new Error('getter failure');
        },
      }),
    });
    expect(bound.diagnostics).toEqual(['media_inspector_failed']);
    expect(bound.parts[0]?.source).toBe('provider_cap');
    expect(bound.parts[0]?.tokens).toBe(1000);
  });

  it('ignores an inspector whose count throws when converted to a number', () => {
    const hostile = { valueOf(): number { throw new Error('valueOf failure'); } };
    const bound = mediaInputBound([doc], price, {
      provider: 'openai',
      baseTokens: 0,
      inspector: () => ({ pages: hostile }),
    });
    expect(bound.diagnostics).toEqual(['media_inspector_failed']);
    expect(bound.parts[0]?.source).toBe('provider_cap');
  });

  it('treats an inspector that answers with a promise as failed, never as a measurement', async () => {
    const bound = mediaInputBound([doc], price, {
      provider: 'openai',
      baseTokens: 0,
      inspector: async () => ({ pages: 1 }),
    });
    expect(bound.diagnostics).toEqual(['media_inspector_failed']);
    expect(bound.parts[0]?.source).toBe('provider_cap');
    await settle();
  });

  it('treats a promise carrying a count as failed too', () => {
    const answer = Object.assign(Promise.resolve({ pages: 1 }), { pages: 1 });
    const bound = mediaInputBound([doc], price, {
      provider: 'openai',
      baseTokens: 0,
      inspector: () => answer,
    });
    expect(bound.diagnostics).toEqual(['media_inspector_failed']);
    expect(bound.parts[0]?.source).toBe('provider_cap');
  });

  it('leaves no unhandled rejection behind an inspector or counter that rejects', async () => {
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown): void => {
      unhandled.push(reason);
    };
    process.on('unhandledRejection', onUnhandled);
    try {
      const bound = mediaInputBound([doc], { ...price, countPolicy: 'provider' }, {
        provider: 'openai',
        baseTokens: 0,
        inspector: () => Promise.reject(new Error('inspector rejected')),
        counter: () => Promise.reject(new Error('counter rejected')),
      });
      expect(bound.diagnostics).toEqual(['media_inspector_failed', 'input_counter_failed']);
      await settle();
      await settle();
    } finally {
      process.off('unhandledRejection', onUnhandled);
    }
    expect(unhandled).toEqual([]);
  });
});

describe('mediaInputBound byte-rate units', () => {
  it('saturates units derived from a huge byte count at MAX_TOKENS, as the tokens do', () => {
    const bound = mediaInputBound(
      [{ kind: 'audio', transport: 'inline', bytes: Number.MAX_VALUE }],
      { audioSecondTokenBound: 32, audioMinBytesPerSecond: 1, contextWindowTokens: 1000 },
      { provider: 'openai', baseTokens: 0 },
    );
    expect(bound.parts[0]?.source).toBe('bytes');
    expect(bound.parts[0]?.units).toBe(MAX_TOKENS);
    expect(bound.parts[0]?.tokens).toBe(MAX_TOKENS);
  });
});
