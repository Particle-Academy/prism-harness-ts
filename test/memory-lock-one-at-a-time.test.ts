import { describe, expect, it } from 'vitest';
import { MemorySessionStore } from '../src/index.js';

// One key of a MemorySessionStore, three callers. Judged at the order in which
// their callbacks ran. Offline.

/** The first caller holds the lock until `end`; the second waits 20 ms for it and is refused. */
async function held() {
  const store = new MemorySessionStore();
  const order: string[] = [];
  let end!: () => void;
  const until = new Promise<void>((resolve) => { end = resolve; });
  const first = store.withLock('k', async () => { order.push('first begins'); await until; order.push('first ends'); });
  await expect(store.withLock('k', () => { order.push('second'); }, 10, 0.02)).rejects.toMatchObject({ code: 'session_locked' });
  return { store, order, end, first };
}

describe('the lock of the memory store', () => {
  it('a third caller runs once the first has ended, whether or not a second one is still waiting', async () => {
    const { store, order, end, first } = await held();
    const third = store.withLock('k', () => { order.push('third'); }, 10, 5);
    await new Promise((resolve) => { setTimeout(resolve, 20); });
    end();
    await Promise.all([first, third]);
    expect(order).toEqual(['first begins', 'first ends', 'third']);
  });

  it('a third caller whose wait ends before the first does is refused too', async () => {
    const { store, order, end, first } = await held();
    const third = await store.withLock('k', () => { order.push('third'); }, 10, 0.02).then(() => 'ran', (error: { code?: string }) => error.code);
    end();
    await first;
    expect(third).toBe('session_locked');
    expect(order).toEqual(['first begins', 'first ends']);
  });
});
