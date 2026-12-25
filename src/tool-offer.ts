import { byteOrder, declarationDigest } from './thread-rows.js';
import type { HarnessTool } from './tools.js';

/**
 * One run's tool offer, as it changes when a skill it reads brings tools in
 * (G-391.4).
 *
 * NOT A GRANT. The run resolves its WHOLE offer once, at start, through the
 * one pipeline every tool goes through (mode ceiling, caller narrowing,
 * authorisation, approval scope; approval gating applies per call). The tools
 * its mode's skills declare are then HELD BACK from that offer, and a
 * successful `skill_read` of a skill brings that skill's held-back tools into
 * the next request. Nothing outside the resolved offer can ever be activated:
 * a declared name is matched EXACTLY against the names the pipeline produced,
 * so a skill declaring a tool the run was never authorised for, or a padded or
 * look-alike name, activates nothing.
 *
 * A held-back tool that is already in the stored offer of the step a resume
 * acts on is active from the start: the resume offers exactly what that step
 * was offered (the G-229.1 invariant), activations included.
 *
 * @internal
 */
export class ToolOffer {
  /** The whole resolved offer, in pipeline order. */
  #all: readonly HarnessTool[] = [];
  /** By skill: the held-back names reading it activates. */
  readonly #bySkill = new Map<string, string[]>();
  /** By mode skill: the names it declares, as settled. */
  #declared: ReadonlyMap<string, readonly string[]> = new Map();
  /** Held-back names. */
  readonly #held = new Set<string>();
  /** Held-back names the run offers now. */
  readonly #applied = new Set<string>();
  /** By held-back name the run offers now: the skills that released it. */
  readonly #releasedBy = new Map<string, Set<string>>();
  /** Skills read since the last boundary, in read order. */
  readonly #read = new Set<string>();
  /**
   * Every skill read in this run, by skill, with the digest of its
   * declaration when read: the parking run's releasing reads a resume
   * carries included.
   */
  readonly #readInRun = new Map<string, string>();

  /**
   * Settle the offer once the pipeline has resolved it. Returns what the
   * first request offers.
   *
   * @param declared by mode skill: the names it declares
   * @param resumed the offer was scoped to a parked step's stored offer
   * @param readAtPark the skills the parking run read, as the runtime
   *   recorded them on the row it parked on (by skill, the digest of its
   *   declaration then): on a resume, only a skill this runtime declares
   *   among them, with the same declaration, releases what it holds back
   */
  settle(resolved: readonly HarnessTool[], declared: ReadonlyMap<string, readonly string[]>, resumed: boolean, readAtPark: ReadonlyMap<string, string> = new Map()): HarnessTool[] {
    this.#all = [...resolved];
    this.#declared = declared;
    const names = resolved.map((tool) => tool.name);
    const read = new Set(resumed ? this.#releasing(readAtPark) : []);
    for (const [skill, tools] of declared) {
      // skill_read itself is never held back: it is how a skill is read.
      const kept = tools.filter((name) => name !== 'skill_read' && names.includes(name));
      if (kept.length === 0) continue;
      this.#bySkill.set(skill, kept);
      for (const name of kept) {
        this.#held.add(name);
        if (read.has(skill)) this.#release(name, skill);
      }
    }

    return this.current();
  }

  /**
   * A resume acts on a parked step: the skills its parking run read, as the
   * runtime recorded them on that step (read under the session lock),
   * release what this runtime holds back for them.
   */
  releaseRead(readAtPark: ReadonlyMap<string, string>): void {
    for (const skill of this.#releasing(readAtPark)) {
      for (const name of this.#bySkill.get(skill) ?? []) this.#release(name, skill);
    }
  }

  /**
   * The parking run's reads this runtime honours: a skill it declares now
   * with the same declaration (its digest equal to the one recorded at the
   * park). Each is carried as this run's own read, onto the step it parks
   * on. A skill it does not declare, or declares differently, releases
   * nothing.
   */
  #releasing(readAtPark: ReadonlyMap<string, string>): string[] {
    const releasing: string[] = [];
    for (const [skill, declaration] of readAtPark) {
      const tools = this.#declared.get(skill);
      if (tools === undefined || declarationDigest(tools) !== declaration) continue;
      if (!this.#readInRun.has(skill)) this.#readInRun.set(skill, declaration);
      releasing.push(skill);
    }
    return releasing;
  }

  /**
   * Narrow the whole offer to the names `keep` admits (a resume bounded to
   * the stored offer it acts on): never widened again by an activation.
   */
  restrict(keep: (name: string) => boolean): void {
    this.#all = this.#all.filter((tool) => keep(tool.name));
  }

  /**
   * A `skill_read` of `skill` succeeded in this run; `declaration` is the
   * digest of what the skill declared when it was read (declarationDigest).
   */
  read(skill: string, declaration: string): void {
    this.#readInRun.set(skill, declaration);
    if (this.#bySkill.has(skill)) this.#read.add(skill);
  }

  /**
   * The skills read in this run (the parking run's releasing reads a resume
   * carries included), each with the digest of its declaration when read,
   * sorted by skill: the record the runtime stores on a step it parks on.
   */
  skillsRead(): { skill: string; declaration: string }[] {
    return [...this.#readInRun].filter(([skill]) => skill !== '').sort(([a], [b]) => byteOrder(a, b))
      .map(([skill, declaration]) => ({ skill, declaration }));
  }

  /**
   * Bring the tools of the skills read since the last boundary into the
   * offer. What each newly activated, by skill; empty when nothing changed.
   */
  apply(): Map<string, string[]> {
    const activated = new Map<string, string[]>();
    for (const skill of this.#read) {
      const names = this.#bySkill.get(skill)!;
      const fresh = names.filter((name) => !this.#applied.has(name));
      for (const name of names) this.#release(name, skill);
      if (fresh.length > 0) activated.set(skill, fresh);
    }
    this.#read.clear();

    return activated;
  }

  #release(name: string, skill: string): void {
    this.#applied.add(name);
    const by = this.#releasedBy.get(name) ?? new Set<string>();
    by.add(skill);
    this.#releasedBy.set(name, by);
  }

  /**
   * The held-back names released in this run (by a skill read, or by the
   * resumed step's stored offer), each with the skills that released it.
   */
  released(): ReadonlyMap<string, ReadonlySet<string>> {
    return new Map([...this.#releasedBy].map(([name, skills]) => [name, new Set(skills)]));
  }

  /** Whether `name` is a tool of the resolved offer this run holds back now (no skill read has released it). */
  withheld(name: string): boolean {
    return this.#held.has(name) && !this.#applied.has(name) && this.#all.some((tool) => tool.name === name);
  }

  /** What the run offers now: the resolved offer without the held-back tools no skill read has activated. */
  current(): HarnessTool[] {
    return this.#all.filter((tool) => !this.#held.has(tool.name) || this.#applied.has(tool.name));
  }
}
