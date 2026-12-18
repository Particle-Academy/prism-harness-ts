import { describe, expect, it } from 'vitest';
import { MemorySessionStore, Session } from '../src/index.js';
import type { Plans } from '../src/plans/plans.js';

// A run that wrote no end (a late worker reporting on a run another began)
// runs none of the after-run work: it never settles the live run's plan turn.

describe('a run that wrote no end runs no after-run work', () => {
  it.each(['completeRun', 'failRun'] as const)('a superseded run finishing late never settles the live run\'s plan turn (%s)', async (end) => {
    const store = new MemorySessionStore();
    const calls: string[] = [];
    const plans = { afterTurn: async (session: Session) => { calls.push(`afterTurn:${(await session.run())?.id ?? 'none'}`); } } as unknown as Plans;
    const live = new Session({ participant: { type: 'User', id: 1 }, scope: 'plan', ephemeral: store, durable: store, plans });

    await live.beginRun('run-1', 'plan', 'anthropic', 'm');
    await live.beginRun('run-2', 'plan', 'anthropic', 'm');
    if (end === 'completeRun') await live.completeRun('run-1', 'stop');
    else await live.failRun('run-1', 'late');

    expect(await live.run()).toMatchObject({ id: 'run-2', status: 'running' });
    expect(calls).toEqual([]);
  });

  it('the run that is current still runs its after-run work', async () => {
    const store = new MemorySessionStore();
    const calls: string[] = [];
    const plans = { afterTurn: async (session: Session) => { calls.push(`afterTurn:${(await session.run())?.id ?? 'none'}`); } } as unknown as Plans;
    const live = new Session({ participant: { type: 'User', id: 1 }, scope: 'plan', ephemeral: store, durable: store, plans });

    await live.beginRun('run-1', 'plan', 'anthropic', 'm');
    await live.completeRun('run-1', 'stop');

    expect(calls).toEqual(['afterTurn:run-1']);
  });
});
