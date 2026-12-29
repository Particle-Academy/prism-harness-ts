import { AsyncLocalStorage } from 'node:async_hooks';
import { readFileSync, realpathSync, statSync } from 'node:fs';
import { join, resolve, sep } from 'node:path';
import { HarnessError } from './errors.js';
import type { JsonObject } from './json.js';
import type { HarnessTool } from './tools.js';

const SKILL_NAME = /^[a-z0-9][a-z0-9_-]*$/;
const TRAVERSAL = /(^|\/)\.\.(\/|$)/;

/** The exact form a declared tool name must have: the tool policy's name rule. */
const TOOL_NAME = /^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}$/;

/** A block-list item: indented by ASCII spaces/tabs, then `-`. `[\s\S]`, never `.`, which stops at \u2028. */
const BLOCK_ITEM = /^[ \t]+-([\s\S]*)$/;

/**
 * Whose offered tool is executing (G-391.4), innermost last: the runtime
 * enters it around every tool call it makes, so a successful `skill_read`
 * inside it is told to that run. A read outside any run's tool (a host
 * calling the tool, a workflow node) is told to nobody.
 */
const executing = new AsyncLocalStorage<((skill: string) => void) | null>();

/**
 * Run one of a run's offered tools (G-391.4): while it runs, a successful
 * `skill_read` inside it is that run's. A nested run (a subagent inside a
 * tool) is innermost while its own tools run.
 *
 * @internal Entered by the runtime around each tool call.
 */
export function inRunTool<T>(skillRead: ((skill: string) => void) | null, call: () => T): T {
  return executing.run(skillRead, call);
}

/**
 * Skills a mode can load into its system prompt, read from disk.
 *
 * ## The read is GUARDED, and that is the whole of it
 *
 * A skill name and a path both arrive from configuration or, worse, from a
 * model that was told it may fetch a referenced file. Reading either without
 * checking is a path traversal with extra steps, and the file it would reach is
 * on the machine running the agent.
 *
 * Three checks, in this order, each closing something the others do not:
 *
 *  1. the NAME matches a strict pattern — this is what stops `../` in the
 *     name itself, before it is ever joined to anything;
 *  2. the relative PATH is rejected lexically if it is absolute or contains a
 *     `..` segment;
 *  3. the resolved REAL path must still sit inside the skill's own real root,
 *     which is what catches a symlink pointing out of it — the one thing the
 *     first two checks cannot see.
 *
 * The third is not redundant. A lexically innocent `notes/link.md` that is a
 * symlink to `/etc/passwd` passes both earlier checks.
 */
export class SkillRegistry {
  readonly #root: string;

  constructor(root: string) {
    this.#root = resolve(root);
  }

  /**
   * The system prompt with each named skill appended as a tagged section.
   *
   * Returns the prompt UNCHANGED when no skills are named, rather than
   * appending an empty preamble that would tell the model skills are available
   * when none are.
   */
  augmentPrompt(systemPrompt: string, names: readonly string[]): string {
    const sections = names.map(
      (name) => `<skill name="${name}">\n${this.read(name, 'SKILL.md')}\n</skill>`,
    );

    if (sections.length === 0) {
      return systemPrompt;
    }

    return `${systemPrompt}\n\nThe following Harness-owned skills are available. Follow their routing instructions. Do not copy skill files into the project workspace.\n\n${sections.join('\n\n')}`.trim();
  }

  /** Read one file from inside a skill. See the class docblock for the guard. */
  read(name: string, path: string): string {
    if (!SKILL_NAME.test(name)) {
      throw HarnessError.skillPathRefused(`the skill name [${name}] is not a valid name`);
    }

    const relative = path.replaceAll('\\', '/').trim();

    if (relative === '' || relative.startsWith('/') || TRAVERSAL.test(relative)) {
      throw HarnessError.skillPathRefused(`[${path}] must stay inside the skill`);
    }

    let skillRoot: string;
    let file: string;

    try {
      skillRoot = realpathSync.native(join(this.#root, name));
      file = realpathSync.native(join(this.#root, name, ...relative.split('/')));
    } catch {
      throw HarnessError.skillPathRefused(`[${name}/${relative}] was not found`);
    }

    // The check the lexical ones cannot make: a symlink inside the skill that
    // points out of it is lexically innocent and resolves elsewhere.
    if (!file.startsWith(skillRoot + sep) || !statSync(file).isFile()) {
      throw HarnessError.skillPathRefused(`[${name}/${relative}] resolves outside the skill`);
    }

    return readFileSync(file, 'utf8');
  }

  /**
   * The tools a skill declares in its SKILL.md front matter (G-391.4):
   *
   *     ---
   *     tools: [search, weather]
   *     ---
   *
   * or a block list (`tools:` then `  - search` lines). A DECLARATION, never a
   * grant: a declared tool reaches a run only when the run was already
   * authorised to offer it (see the README, "Skills that bring tools"). An
   * unreadable SKILL.md declares nothing.
   */
  declaredTools(name: string): string[] {
    let contents: string;
    try {
      contents = this.read(name, 'SKILL.md');
    } catch {
      return [];
    }

    return SkillRegistry.parseDeclaredTools(contents);
  }

  /**
   * Parsed by the same rules in every port (the harness-step-input corpus
   * pins them): the front matter is the lines between a first line `---` and
   * the next `---`; items are split on `,` (inline) or one per `-` line,
   * stripped of ASCII spaces and tabs only, and unquoted once. A name that is
   * not EXACTLY a tool name is dropped, never normalised, so a padded or
   * look-alike name can never stand for a real tool.
   *
   * @internal Pure, so the cross-language corpus drives it.
   */
  static parseDeclaredTools(contents: string): string[] {
    const lines = contents.split('\n');
    if (line(lines[0]!) !== '---') return [];
    let items: string[] | null = null;
    let block = false;
    let i = 1;
    for (; i < lines.length; i += 1) {
      const current = line(lines[i]!);
      if (current === '---') break;
      if (block) {
        const match = BLOCK_ITEM.exec(current);
        if (match !== null) {
          items!.push(match[1]!);
          continue;
        }
        block = false;
      }
      if (items === null && current.startsWith('tools:')) {
        const rest = strip(current.slice(6));
        if (rest === '') {
          items = [];
          block = true;
        } else if (rest.startsWith('[') && rest.endsWith(']')) {
          items = rest.slice(1, -1).split(',');
        } else {
          items = [];
        }
      }
    }
    // No closing `---`: not front matter.
    if (i >= lines.length) return [];
    const names: string[] = [];
    for (const item of items ?? []) {
      const name = unquote(strip(item));
      if (name !== '' && TOOL_NAME.test(name) && !names.includes(name)) names.push(name);
    }

    return names;
  }

  /**
   * The `skill_read` tool: a referenced file from one of `allowedSkills`. A
   * function is asked for them at each call.
   *
   * A successful read tells the run whose offered tool is executing (G-391.4):
   * the tools that skill declares may enter that run's offer at its next step,
   * if the run was authorised for them when it started. A refused or failed
   * read tells nobody anything.
   */
  readerTool(allowedSkills: readonly string[] | (() => Promise<readonly string[]>) | null = null): HarnessTool & { parameters: JsonObject } {
    const allowed = typeof allowedSkills === 'function' || allowedSkills === null ? allowedSkills : [...allowedSkills];
    const read = (names: readonly string[] | null, skill: string, path: string): string => {
      if (names !== null && !names.includes(skill)) {
        throw HarnessError.skillPathRefused(`the skill [${skill}] is not available in the active agent mode`);
      }
      const contents = this.read(skill, path);
      // Read: the tools this skill declares may enter the run's offer at
      // its next step, if the run was authorised for them (G-391.4).
      executing.getStore()?.(skill);

      return contents;
    };

    return {
      name: 'skill_read',
      description: 'Read a referenced file from a Harness-owned skill. Skill resources are capabilities, not project files.',
      parameters: {
        type: 'object',
        properties: {
          skill: { type: 'string', description: 'Registered skill name.' },
          path: { type: 'string', description: 'Path relative to that skill root, such as remotion-create/REFERENCE.md.' },
        },
        required: ['skill', 'path'],
      },
      handle: (args: JsonObject): string | Promise<string> => {
        const { skill, path } = args;
        if (typeof skill !== 'string' || typeof path !== 'string') {
          throw HarnessError.skillPathRefused('skill and path must both be strings');
        }
        return typeof allowed === 'function' ? allowed().then((names) => read(names, skill, path)) : read(allowed, skill, path);
      },
    };
  }
}

/** A line without its one trailing carriage return. */
function line(value: string): string {
  return value.endsWith('\r') ? value.slice(0, -1) : value;
}

/** Stripped of ASCII spaces and tabs only: the syntax around a name, never the name. */
function strip(value: string): string {
  let start = 0;
  let end = value.length;
  while (start < end && (value[start] === ' ' || value[start] === '\t')) start += 1;
  while (end > start && (value[end - 1] === ' ' || value[end - 1] === '\t')) end -= 1;

  return value.slice(start, end);
}

function unquote(value: string): string {
  if (value.length >= 2 && (value[0] === '"' || value[0] === "'") && value[value.length - 1] === value[0]) return value.slice(1, -1);

  return value;
}
