import { mkdirSync, mkdtempSync, renameSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';

// A skill file is checked by path and then opened. A folder of the skill
// swapped for a link to somewhere else between the two must not hand back
// the other place's file: what was opened is checked to be the file checked.

let swap: (() => void) | null = null;
vi.mock('node:fs', async (original) => {
  const actual = await original<typeof import('node:fs')>();
  return {
    ...actual,
    openSync: (...args: Parameters<typeof actual.openSync>) => {
      if (swap !== null) { const run = swap; swap = null; run(); }
      return actual.openSync(...args);
    },
  };
});

const { SkillRegistry } = await import('../src/index.js');

describe('a skill folder swapped between the check and the open', () => {
  it('is refused, and the file outside the skill is not read', () => {
    const root = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'skills-'));
    mkdirSync(join(root, 'research', 'notes'), { recursive: true });
    writeFileSync(join(root, 'research', 'SKILL.md'), '---\nname: research\ndescription: d\n---\nBody.');
    writeFileSync(join(root, 'research', 'notes', 'deep.md'), 'Deep note.');
    const outside = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'outside-'));
    writeFileSync(join(outside, 'deep.md'), 'OUTSIDE');
    const skills = new SkillRegistry(root);
    expect(skills.read('research', 'notes/deep.md')).toBe('Deep note.');
    swap = () => {
      renameSync(join(root, 'research', 'notes'), join(root, 'research', 'notes-old'));
      symlinkSync(outside, join(root, 'research', 'notes'), 'junction');
    };
    let read: string | null = null;
    let error: unknown = null;
    try { read = skills.read('research', 'notes/deep.md'); } catch (e) { error = e; }
    expect(read).toBeNull();
    expect((error as { code?: string } | null)?.code).toBe('skill_path_refused');
  });

  it('a folder in place of a skill file is refused', () => {
    const root = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'skills-'));
    mkdirSync(join(root, 'research', 'notes', 'deep.md'), { recursive: true });
    writeFileSync(join(root, 'research', 'SKILL.md'), '---\nname: research\ndescription: d\n---\nBody.');
    const skills = new SkillRegistry(root);
    expect(() => skills.read('research', 'notes/deep.md')).toThrowError(/skill/);
  });
});
