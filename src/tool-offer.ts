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
  /** Held-back names. */
  readonly #held = new Set<string>();
  /** Held-back names the run offers now. */
  readonly #applied = new Set<string>();
  /** Skills read since the last boundary, in read order. */
  readonly #read = new Set<string>();

  /**
   * Settle the offer once the pipeline has resolved it. Returns what the
   * first request offers.
   *
   * @param declared by mode skill: the names it declares
   * @param resumed the offer was scoped to a parked step's stored offer
   */
  settle(resolved: readonly HarnessTool[], declared: ReadonlyMap<string, readonly string[]>, resumed: boolean): HarnessTool[] {
    this.#all = [...resolved];
    const names = resolved.map((tool) => tool.name);
    for (const [skill, tools] of declared) {
      // skill_read itself is never held back: it is how a skill is read.
      const kept = tools.filter((name) => name !== 'skill_read' && names.includes(name));
      if (kept.length === 0) continue;
      this.#bySkill.set(skill, kept);
      for (const name of kept) {
        this.#held.add(name);
        if (resumed) this.#applied.add(name);
      }
    }

    return this.current();
  }

  /**
   * Narrow the whole offer to the names `keep` admits (a resume bounded to
   * the stored offer it acts on): never widened again by an activation.
   */
  restrict(keep: (name: string) => boolean): void {
    this.#all = this.#all.filter((tool) => keep(tool.name));
  }

  /** A `skill_read` of `skill` succeeded in this run. */
  read(skill: string): void {
    if (this.#bySkill.has(skill)) this.#read.add(skill);
  }

  /**
   * Bring the tools of the skills read since the last boundary into the
   * offer. What each newly activated, by skill; empty when nothing changed.
   */
  apply(): Map<string, string[]> {
    const activated = new Map<string, string[]>();
    for (const skill of this.#read) {
      const fresh = this.#bySkill.get(skill)!.filter((name) => !this.#applied.has(name));
      for (const name of fresh) this.#applied.add(name);
      if (fresh.length > 0) activated.set(skill, fresh);
    }
    this.#read.clear();

    return activated;
  }

  /** The held-back names a skill read (or the resumed step's stored offer) released in this run. */
  released(): ReadonlySet<string> {
    return new Set(this.#applied);
  }

  /** What the run offers now: the resolved offer without the held-back tools no skill read has activated. */
  current(): HarnessTool[] {
    return this.#all.filter((tool) => !this.#held.has(tool.name) || this.#applied.has(tool.name));
  }
}
