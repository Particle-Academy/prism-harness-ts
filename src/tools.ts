import type { ToolDeclaration, ToolTier } from './tool-policy.js';
import type { JsonObject } from './json.js';
import { HarnessError } from './errors.js';
import { markStarted } from './refusals.js';
import type { Session } from './session.js';
import type { Subagent } from './subagents.js';
import { validateAgent } from './address.js';
import { RegistrationCollision, registrationOwner } from './registration.js';
import { carryPlanApprovalGate } from './plans/gates.js';

/**
 * The shape this package needs from a tool.
 *
 * STRUCTURAL, not an import. `prism-ts`'s `Tool` satisfies it, and so does
 * anything else with a name and a handler — which keeps this package at zero
 * dependencies and lets a consumer bring their own tool type. The reference
 * imports `Prism\Prism\Tool` directly because it is already a dependency there.
 */
export interface HarnessTool {
  readonly name: string;
  readonly description?: string;
  /**
   * The MCP server this tool comes from. Absent for a native harness tool. A
   * tool policy entry without `server` never matches a tool that has one.
   *
   * For a tool that arrives through `registerProvider`, the REGISTRY sets this
   * to the provider's registered name, whatever the tool itself says: a bridge
   * that forgets to set it, or a tool that claims another server, cannot make
   * a provider's tool look native or look like it came from somewhere else.
   */
  readonly server?: string;
  /** Advisory: how much this tool can change. `destructive` is never auto-allowed. */
  readonly tier?: ToolTier;
  handle(args: JsonObject): unknown | Promise<unknown>;
}

export type ToolFactory = (session: Session) => HarnessTool;
export type ToolProvider = (session: Session) => Iterable<HarnessTool> | Promise<Iterable<HarnessTool>>;

/**
 * Which tools exist, and which a given run may be offered.
 *
 * Three ways in, because the three answer different questions: a tool that is
 * always the same (`register`), one that needs the session to build
 * (`registerFactory`), and a set discovered at resolve time — an MCP server's
 * catalogue, say (`registerProvider`).
 */
export interface ResolvedTool {
  tool: HarnessTool;
  owner: string;
  source: 'static' | 'factory' | 'provider';
}
export interface RegistryOptions { refuseDuplicates?: boolean; }

export class ToolRegistry {
  readonly #tools = new Map<string, HarnessTool>();
  readonly #factories = new Map<string, ToolFactory>();
  readonly #metadata = new Map<string, Omit<ResolvedTool, 'tool'>>();
  readonly #providers = new Map<string, { provider: ToolProvider; owner: string }>();
  readonly #agents = new Map<string, ToolRegistry>();
  readonly #staticOwners = new Map<string, string>();
  readonly #factoryOwners = new Map<string, string>();
  readonly #refuseDuplicates: boolean;
  private readonly namespace: string | null;
  private readonly root?: ToolRegistry;

  constructor(options: RegistryOptions | string | null = null, root?: ToolRegistry) {
    if (options !== null && typeof options !== 'string' && (typeof options !== 'object' || Array.isArray(options))) throw new TypeError('Registry options must be an options object, agent string or null');
    this.namespace = typeof options === 'string' ? options : null;
    this.root = root;
    const setting = options !== null && typeof options === 'object' ? options.refuseDuplicates : (root === undefined ? undefined : root.#refuseDuplicates);
    if (setting !== undefined && typeof setting !== 'boolean') throw new TypeError('refuseDuplicates must be a boolean');
    this.#refuseDuplicates = setting ?? false;
    validateAgent(this.namespace);
    for (const key of ['namespace', 'root']) Object.defineProperty(this, key, { writable: false, configurable: false });
  }

  /** Immutable namespace views share registrations, never a current-agent flag. */
  forAgent(agent: string | null): ToolRegistry {
    validateAgent(agent);
    const root = this.root ?? this;
    if (agent === null) return root;
    let view = root.#agents.get(agent);
    if (!view) { view = new ToolRegistry(agent, root); root.#agents.set(agent, view); }
    return view;
  }

  register(tool: HarnessTool, owner?: string): this {
    this.#claim(tool.name, owner, 'static');
    this.#tools.set(tool.name, tool);
    this.#staticOwners.set(tool.name, registrationOwner(owner, this.namespace));
    return this;
  }

  registerMany(tools: Iterable<HarnessTool>, owner?: string): this {
    for (const tool of tools) this.register(tool, owner);
    return this;
  }

  registerFactory(name: string, factory: ToolFactory, owner?: string): this {
    this.#claim(name, owner, 'factory');
    this.#factories.set(name, factory);
    this.#factoryOwners.set(name, registrationOwner(owner, this.namespace));
    return this;
  }

  registerProvider(provider: ToolProvider, owner?: string, name?: string): this {
    const label = registrationOwner(owner, this.namespace);
    const id = name ?? (this.namespace === null ? `provider:${this.#providers.size}` : undefined);
    if (!id) throw new TypeError('A named provider requires a registration name.');
    const previous = this.#providers.get(id);
    if (this.#strict() && previous) throw new RegistrationCollision(this.namespace, id, previous.owner, label);
    this.#providers.set(id, { provider, owner: label });
    return this;
  }

  replace(tool: HarnessTool, predecessorOwner: string, owner?: string): this {
    this.#claim(tool.name, owner, 'static', predecessorOwner);
    this.#tools.set(tool.name, tool);
    this.#staticOwners.set(tool.name, registrationOwner(owner, this.namespace));
    return this;
  }

  replaceFactory(name: string, factory: ToolFactory, predecessorOwner: string, owner?: string): this {
    this.#claim(name, owner, 'factory', predecessorOwner);
    this.#factories.set(name, factory);
    this.#factoryOwners.set(name, registrationOwner(owner, this.namespace));
    return this;
  }

  replaceProvider(name: string, provider: ToolProvider, predecessorOwner: string, owner?: string): this {
    const label = registrationOwner(owner, this.namespace), previous = this.#providers.get(name);
    if (!previous || previous.owner !== predecessorOwner) throw new Error('Replacement must name the registered predecessor owner.');
    this.#providers.set(name, { provider, owner: label });
    return this;
  }

  #claim(name: string, owner: string | undefined, source: 'static' | 'factory', predecessor?: string): void {
    const label = registrationOwner(owner, this.namespace), previous = this.#metadata.get(name);
    if (predecessor !== undefined) {
      if (!previous || previous.owner !== predecessor) throw new Error('Replacement must name the registered predecessor owner.');
    } else if (this.#strict() && previous) throw new RegistrationCollision(this.namespace, name, previous.owner, label);
    if (this.#strict() || predecessor !== undefined) {
      this.#tools.delete(name); this.#factories.delete(name); this.#staticOwners.delete(name); this.#factoryOwners.delete(name);
    }
    this.#metadata.set(name, { owner: label, source });
  }
  #strict(): boolean { return this.namespace !== null || this.#refuseDuplicates; }

  /** What the statically registered tools declare about themselves. */
  declarations(): ToolDeclaration[] {
    return [...this.#tools.values()].map((tool) => ({
      name: tool.name,
      ...(tool.server === undefined ? {} : { server: tool.server }),
      ...(tool.tier === undefined ? {} : { tier: tool.tier }),
    }));
  }

  /** Every name this registry can produce without a session. */
  names(): string[] {
    return [...new Set([...this.#tools.keys(), ...this.#factories.keys()])].sort();
  }

  /**
   * Resolve the named tools for a session.
   *
   * `'*'` means every tool this registry can produce. A name nothing
   * supplies is left out of the result, never granted (the PHP reference's
   * default). An agent namespace's registry refuses a name it does not
   * register (`tool_not_available`), as the reference's namespace does.
   */
  async resolve(names: readonly string[], session?: Session): Promise<Map<string, HarnessTool>> {
    const detailed = await this.resolveDetailed(names, session);
    return new Map([...detailed].map(([name, entry]) => [name, entry.tool]));
  }

  /** The offer path and inspection path consume the same ownership result. */
  async resolveDetailed(names: readonly string[], session?: Session): Promise<Map<string, ResolvedTool>> {
    if (session && session.agent !== this.namespace) {
      if (this.namespace !== null) throw new Error('Harness registry/session agent mismatch.');
      return this.forAgent(session.agent).resolveDetailed(names, session);
    }
    const provided = new Map<string, HarnessTool>(), metadata = new Map(this.#metadata);

    if (session !== undefined) {
      for (const [server, { provider, owner }] of this.#providers) {
        for (const tool of await provider(session)) {
          const previous = metadata.get(tool.name);
          if (this.#strict() && previous) throw new RegistrationCollision(this.namespace, tool.name, previous.owner, owner);
          provided.set(tool.name, scopedTool(tool, server)); metadata.set(tool.name, { owner, source: 'provider' });
        }
      }
    }

    const available = [
      ...new Set([...this.#tools.keys(), ...this.#factories.keys(), ...provided.keys()]),
    ];
    const selected = names.includes('*') ? available : names;

    const resolved = new Map<string, ResolvedTool>();

    for (const name of selected) {
      const tool = this.#tools.get(name) ?? provided.get(name);

      if (tool !== undefined) {
        resolved.set(name, { tool, ...(this.#tools.has(name) ? {owner:this.#staticOwners.get(name)!,source:'static' as const} : metadata.get(name)!) });
        continue;
      }

      const factory = this.#factories.get(name);

      if (factory === undefined) {
        if (this.namespace !== null) throw HarnessError.toolNotAvailable(name, available);
        continue;
      }

      if (session === undefined) {
        throw HarnessError.toolNotAvailable(`${name} (needs a session to build)`, available);
      }

      const built = factory(session);
      if (this.#strict() && built.name !== name) throw new Error(`Session-bound tool factory [${name}] returned [${built.name}].`);
      if (built.name !== name) {
        const previous = metadata.get(built.name);
        if (this.#strict() && previous) throw new RegistrationCollision(this.namespace, built.name, previous.owner, metadata.get(name)!.owner);
        metadata.set(built.name, metadata.get(name)!);
      }
      resolved.set(name, { tool: built, owner:this.#factoryOwners.get(name)!, source:'factory' });
    }

    return resolved;
  }
}

/**
 * A provider's tool, scoped to the provider's registered name (G-326).
 *
 * OVERRIDES rather than refuses a tool that claims another server: refusing
 * would let one tool with a bad claim take every tool of every provider out of
 * the run, and once overridden the claim has no effect anyway, because the tool
 * can then only match an entry that names the provider it really came from.
 *
 * A Proxy over an empty target rather than a copy, so the tool keeps every
 * field a model adapter reads (a parameter schema, say) and its methods run
 * against the original object; and an empty target so that a frozen tool that
 * claims a server cannot trip the Proxy invariants.
 */
export function scopedTool(tool: HarnessTool, server: string): HarnessTool {
  if (tool.server === server) return tool;

  const scoped = new Proxy(Object.create(Object.getPrototypeOf(tool) as object | null) as HarnessTool, {
    get(_target, key) {
      if (key === 'server') return server;
      const value: unknown = Reflect.get(tool, key, tool);
      return typeof value === 'function' ? (value as (...args: unknown[]) => unknown).bind(tool) : value;
    },
    has: (_target, key) => key === 'server' || Reflect.has(tool, key),
    ownKeys: () => [...new Set([...Reflect.ownKeys(tool), 'server'])],
    getOwnPropertyDescriptor(_target, key) {
      if (key === 'server') return { value: server, writable: false, enumerable: true, configurable: true };
      const descriptor = Reflect.getOwnPropertyDescriptor(tool, key);
      return descriptor === undefined ? undefined : { ...descriptor, configurable: true };
    },
    set: () => false,
    defineProperty: () => false,
    deleteProperty: () => false,
  });
  scopedFrom.set(scoped, tool);

  return scoped;
}

/** Each tool scoped to its provider, and the tool the provider gave. */
const scopedFrom = new WeakMap<HarnessTool, HarnessTool>();
/** The declaration each subagent tool runs, by its `handle`. */
const declarations = new WeakMap<HarnessTool['handle'], Subagent>();

/** Notes which declaration a subagent tool runs. @internal */
export function runsSubagent(tool: HarnessTool, subagent: Subagent): HarnessTool {
  declarations.set(tool.handle, subagent);

  return tool;
}

/** The declaration a subagent tool runs, also behind a policy or under its provider's name; null for any other tool. @internal */
export function subagentOf(tool: HarnessTool): Subagent | null {
  for (let at: HarnessTool | undefined = tool; at !== undefined; at = wrapped.get(at) ?? guards.get(at.handle)?.tool ?? scopedFrom.get(at)) {
    const declared = declarations.get(at.handle);
    if (declared !== undefined) return declared;
  }

  return null;
}

/** Whether a tool may be OFFERED to a run. */
export type OfferPolicy = (session: Session, tool: HarnessTool) => boolean | Promise<boolean>;

/** Whether THIS call, with THESE arguments, may proceed. */
export type CallPolicy = (
  session: Session,
  tool: HarnessTool,
  args: JsonObject,
) => boolean | Promise<boolean>;

export interface ToolAuthorizerOptions {
  agents?: Record<string, ToolAuthorizerOptions>;
  enabled?: boolean;
  offer?: OfferPolicy;
  call?: CallPolicy;
}

/**
 * The two authorization questions, kept apart.
 *
 * Whether a tool may be OFFERED to a run, and whether THIS invocation of it —
 * with these arguments, this many calls in — may proceed. At the moment the
 * toolset is assembled the arguments do not exist yet, so an offer policy can
 * say "may use delete_file" and never "only under /tmp".
 *
 * OFF BY DEFAULT, matching the reference. But a policy that is defined and
 * never consulted is REFUSED at construction rather than tolerated: it looks
 * like a control to every reader and is not one. That is the one configuration
 * not to leave in place — both at once.
 */
export class ToolAuthorizer {
  readonly enabled: boolean;

  readonly #offer?: OfferPolicy;

  readonly #call?: CallPolicy;
  readonly #agents: Record<string, ToolAuthorizerOptions>;
  readonly #scoped = new Map<string, ToolAuthorizer>();

  constructor(options: ToolAuthorizerOptions = {}, private readonly namespace: string | null = null, private readonly root?: ToolAuthorizer) {
    validateAgent(namespace);
    this.enabled = options.enabled ?? false;
    this.#offer = options.offer;
    this.#call = options.call;
    this.#agents = Object.fromEntries(Object.entries(options.agents ?? {}).map(([agent, config]) => {
      validateAgent(agent);
      return [agent, { ...config }];
    }));

    if (!this.enabled && (options.offer !== undefined || options.call !== undefined)) {
      throw HarnessError.policyDefinedButDisabled();
    }
    for (const key of ['enabled', 'namespace', 'root']) Object.defineProperty(this, key, { writable: false, configurable: false });
  }

  forAgent(agent: string | null): ToolAuthorizer {
    validateAgent(agent);
    const root = this.root ?? this;
    if (agent === null) return root;
    let scoped = root.#scoped.get(agent);
    if (!scoped) {
      const overrides = root.#agents[agent] ?? {};
      const options = { enabled: root.enabled, offer: root.#offer, call: root.#call, ...overrides, agents: {} };
      if (typeof options.enabled !== 'boolean' || (options.offer !== undefined && typeof options.offer !== 'function') || (options.call !== undefined && typeof options.call !== 'function')) throw new TypeError('Malformed agent tool authorization options.');
      scoped = new ToolAuthorizer(options, agent, root);
      root.#scoped.set(agent, scoped);
    }
    return scoped;
  }

  hasCallPolicy(): boolean { return this.#call !== undefined; }

  /** The tools a run may be offered, each wrapped so the call policy is asked again. */
  async allowed(session: Session, tools: Map<string, HarnessTool>): Promise<HarnessTool[]> {
    if (session.agent !== this.namespace) {
      if (this.namespace !== null) throw new Error('Harness authorizer/session agent mismatch.');
      return this.forAgent(session.agent).allowed(session, tools);
    }
    if (!this.enabled) {
      return [...tools.values()];
    }

    const allowed: HarnessTool[] = [];

    for (const tool of tools.values()) {
      if (this.#offer === undefined || (await this.#offer(session, tool))) {
        // Wrapped so the SAME policy is asked when the tool is actually called,
        // with arguments. Offer-time filtering alone cannot bound how a tool is
        // used, only whether it is present.
        allowed.push(authorizedTool(tool, session, this));
      }
    }

    return allowed;
  }

  /** Whether a tool this authorizer offered may still be offered: the policy that decided the offer, asked again. @internal */
  async stillOffers(session: Session, tool: HarnessTool): Promise<boolean> {
    if (session.agent !== this.namespace) {
      if (this.namespace !== null) throw new Error('Harness authorizer/session agent mismatch.');
      return this.forAgent(session.agent).stillOffers(session, tool);
    }
    return !this.enabled || this.#offer === undefined || await this.#offer(session, wrapped.get(tool) ?? tool);
  }

  /** Whether both are one authorizer, whichever agent each was scoped to. @internal */
  isOneWith(other: ToolAuthorizer | undefined): boolean {
    return (this.root ?? this) === (other?.root ?? other);
  }

  /**
   * Whether this call may proceed.
   *
   * True when the authorizer is disabled, matching `allowed()` — the
   * constructor has already refused the configuration where that silence would
   * be mistaken for enforcement.
   */
  async allowsCall(session: Session, tool: HarnessTool, args: JsonObject): Promise<boolean> {
    if (session.agent !== this.namespace) {
      if (this.namespace !== null) throw new Error('Harness authorizer/session agent mismatch.');
      return this.forAgent(session.agent).allowsCall(session, tool, args);
    }
    if (!this.enabled || this.#call === undefined) {
      return true;
    }

    // Its own copy: what the policy does to it changes neither what the tool receives nor what another policy sees.
    let own: JsonObject;
    try {
      own = structuredClone(args);
    } catch {
      throw new TypeError(`The arguments for [${tool.name}] could not be copied, so the call did not run.`);
    }
    return this.#call(session, tool, own);
  }
}

/** Each authorized tool, and the tool it asks its policy for. */
const wrapped = new WeakMap<HarnessTool, HarnessTool>();
/** Each refusal the call-time policy raised: the authorized tool that raised it. */
const refusals = new WeakMap<object, HarnessTool>();
/** What each authorized tool asks, by its `handle`: a copy of the tool asks the same, and one given another `handle` asks when it runs. */
const guards = new WeakMap<HarnessTool['handle'], { tool: HarnessTool; session: Session; authorizer: ToolAuthorizer }>();

/**
 * Asks the policies of every authorized tool around `tool`, the outer one
 * first and each once, whether this call may run, before it counts as started.
 * What a policy throws is thrown here. Returns the tool behind them, which
 * asks nothing again, or which policy said no. The offer policy of `asked` is
 * left out: the runtime has asked it for this call.
 *
 * @internal
 */
export async function behindPolicies(tool: HarnessTool, args: JsonObject, asked: ToolAuthorizer | undefined): Promise<HarnessTool | 'not offered' | 'not authorized'> {
  let at = tool;
  for (let guard = guards.get(at.handle); guard !== undefined; guard = guards.get(at.handle)) {
    const { authorizer, session } = guard;
    if (!authorizer.isOneWith(asked) && !(await authorizer.stillOffers(session, guard.tool))) return 'not offered';
    if (!(await authorizer.allowsCall(session, guard.tool, args))) return 'not authorized';
    at = guard.tool;
  }
  return at;
}

/**
 * Whether `error` is the call-time policy refusing this very call of `tool`,
 * before its handler started. The same refusal raised from inside a handler,
 * by a tool it called or by the handler itself, is not: the handler may have
 * done work by then.
 *
 * @internal
 */
export function refusedBeforeStart(error: unknown, tool: HarnessTool, started: boolean): boolean {
  const by = typeof error === 'object' && error !== null ? refusals.get(error) : undefined;
  if (by === undefined || started) return false;
  for (let at: HarnessTool | undefined = tool; at !== undefined; at = wrapped.get(at)) if (at === by) return true;
  return false;
}

/**
 * A tool that asks the policy again, at call time, with the arguments.
 *
 * Refuses by THROWING rather than returning an error string: a refusal handed
 * back as a tool result reads to the model as a failure it might retry
 * differently, and a denied action being retried is the opposite of what a
 * guard is for.
 */
export function authorizedTool(
  tool: HarnessTool,
  session: Session,
  authorizer: ToolAuthorizer,
): HarnessTool {
  const authorized: HarnessTool = {
    name: tool.name,
    description: tool.description,
    // Carried through, because the host tool policy decides on them: a wrapper
    // that dropped `server` would let an unscoped entry match an MCP tool, and
    // one that dropped `tier` would let a destructive tool run unasked.
    ...(tool.server === undefined ? {} : { server: tool.server }),
    ...(tool.tier === undefined ? {} : { tier: tool.tier }),
    async handle(args: JsonObject): Promise<unknown> {
      if (!(await authorizer.allowsCall(session, tool, args))) {
        const refusal = HarnessError.callNotAuthorized(tool.name);
        refusals.set(refusal, authorized);
        throw refusal;
      }

      // Another authorized tool asks its own policy before the handler starts.
      if (!wrapped.has(tool)) markStarted();
      return tool.handle(args);
    },
  };
  // A plan tool keeps its own approval gate through this wrapper (G-360).
  carryPlanApprovalGate(tool, authorized);
  wrapped.set(authorized, tool);
  guards.set(authorized.handle, { tool, session, authorizer });

  return authorized;
}
