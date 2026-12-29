import { execFile } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { win32 } from 'node:path';
import type { LockIdentity } from './file-lock-identity.js';

/**
 * Which start of THIS machine a lock owner belongs to, by the machine's own
 * system records.
 *
 * - 'current': the running system start. The owner's PID can be probed.
 * - 'earlier': a start this machine itself recorded and has since ended. On
 *   Linux the PID must be probed as well: a container that shares this PID
 *   namespace can carry a boot_id of its own.
 * - 'unknown': the records do not show it. It may be another machine's, and
 *   its owner may be alive.
 */
export type OwnerBoot = 'current' | 'earlier' | 'unknown';

export interface BootHistory { classify(bootId: string): OwnerBoot; }

/** Beyond this the lookup is given up and the lock stays held. */
const QUERY_TIMEOUT_MS = 10000;
const OUTPUT_LIMIT = 4194304;
const RETRY_MS = 60000;
let history: BootHistory = { classify: () => 'unknown' };
let sampledAt: number | null = null;
let sampling = false;

/**
 * The PID namespace a machine starts with. Its number is fixed by the kernel,
 * so it is the same after a restart. Only there does a boot_id name a machine
 * start: a container can carry a boot_id of its own, which ends with nothing.
 */
const INITIAL_REALM: Partial<Record<LockIdentity['platform'], string>> = { linux: 'pid:[4026531836]', win32: 'win32:kernel' };

/**
 * Never consulted for an owner whose whole identity equals the local one, so
 * ordinary contention runs no query. One caller at a time asks the system and
 * may exceed its own wait by the query's time; others meanwhile get 'unknown'
 * and go on waiting for as long as they asked to.
 */
export async function ownerBoot(owner: LockIdentity, local: LockIdentity): Promise<OwnerBoot> {
  // An identity without an established realm proves nothing, on either side.
  if (owner.platform !== local.platform || owner.pid_namespace === null || local.pid_namespace === null) return 'unknown';
  if (owner.boot_id === local.boot_id) return 'current';
  const initial = INITIAL_REALM[local.platform];
  if (initial === undefined || owner.pid_namespace !== initial || local.pid_namespace !== initial) return 'unknown';
  if (local.platform === 'win32' ? windowsTicks(owner.boot_id) === null : !UUID.test(owner.boot_id)) return 'unknown';
  const known = history.classify(owner.boot_id);
  if (known !== 'unknown' || sampling) return known;
  // A clock correction after the last sample adds a value, so a miss is asked
  // again, at most once a minute.
  if (sampledAt !== null && performance.now() - sampledAt < RETRY_MS) return known;
  sampling = true;
  try {
    history = await (local.platform === 'win32' ? windowsHistory() : linuxHistory(local.boot_id)).catch(() => null) ?? history;
  } finally { sampledAt = performance.now(); sampling = false; }
  return history.classify(owner.boot_id);
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

/**
 * Whether /proc shows the kernel's own boot_id. systemd-nspawn and LXC mount a
 * random one over it, and a journal then lists containers that still run.
 */
export function showsKernelBootId(mountinfo: string): boolean {
  let proc = false;
  for (const line of mountinfo.split('\n')) {
    if (line === '') continue;
    const [mount, source, extra] = line.split(' - ');
    const fields = mount!.split(' '), type = source?.split(' ')[0];
    if (extra !== undefined || fields.length < 6 || !type) return false;
    const root = fields[3], point = fields[4]!;
    if (point === '/proc') {
      if (type !== 'proc' || root !== '/') return false;
      proc = true;
    } else if (/^\/proc\/sys(?:\/kernel(?:\/random(?:\/boot_id.*)?)?)?$/.test(point)) return false;
  }
  return proc;
}

/** `journalctl --list-boots`: the boots in this machine's own journal, as 32 hex digits. */
export function parseLinuxBoots(stdout: string, currentBootId: string): BootHistory | null {
  const lines = stdout.split('\n');
  if (stdout.length > OUTPUT_LIMIT || lines.pop() !== '') return null;
  const boots = new Set<string>();
  for (const line of lines) {
    if (/^ *IDX +BOOT ID +FIRST ENTRY +LAST ENTRY *$/.test(line)) continue;
    const match = /^ *-?[0-9]+ ([0-9a-f]{32}) [^\u0000-\u001f\u007f\ufffd]+$/.exec(line);
    if (!match) return null;
    boots.add(match[1]!);
  }
  const current = currentBootId.replaceAll('-', '');
  // A journal without the running boot is not evidence about this machine.
  if (!boots.has(current)) return null;
  return { classify: bootId => {
    const id = bootId.replaceAll('-', '');
    return id === current ? 'current' : boots.has(id) ? 'earlier' : 'unknown';
  } };
}

async function linuxHistory(currentBootId: string): Promise<BootHistory | null> {
  if (!showsKernelBootId(readFileSync('/proc/self/mountinfo', 'utf8'))) return null;
  const result = await run('/usr/bin/journalctl', ['--list-boots', '--no-pager', '--quiet'], { LC_ALL: 'C' });
  return parseLinuxBoots(result.stdout, currentBootId);
}

function windowsTicks(bootId: string): bigint | null {
  const match = /^cim-utc-ticks:([1-9][0-9]{0,18})$/.exec(bootId);
  return match ? BigInt(match[1]!) : null;
}

/** CIM reports microseconds, the event log 100 ns: 1 ms covers the rounding and nothing else. */
const ROUNDING = 10000n;

function eventTicks(value: string): bigint | null {
  const match = /^([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})(?:\.([0-9]{1,9}))?Z$/.exec(value);
  const ms = match ? Date.parse(match[1] + 'Z') : NaN;
  // Date.parse also reads dates that do not exist, and hour 24, as the day after.
  if (!match || !Number.isFinite(ms) || match[1]!.startsWith('0000') || !new Date(ms).toISOString().startsWith(match[1]!)) return null;
  return 621355968000000000n + BigInt(ms) * 10000n + BigInt((match[2] ?? '').padEnd(7, '0').slice(0, 7));
}

const VALUE_LIMIT = 200000;

/**
 * Windows moves LastBootUpTime with every clock correction, without limit, so
 * two processes of one boot record different values and no tolerance is right.
 * Every correction is logged, though: a boot's start plus its corrections so
 * far gives each value that boot ever reported.
 *
 * Only a start logged as a cold one (boot type 0) ends the start before it.
 * Any other, as after hibernation or Fast Startup, may be the same kernel going
 * on, so its values join that start's and the PID decides.
 *
 * Whether the step after a sleep (reasons 2 and 3) moves the value is not
 * documented; both readings are kept. A wrong one matches nothing.
 */
export function parseWindowsBoots(stdout: string): BootHistory | null {
  const lines = stdout.split(/\r?\n/);
  if (stdout.length > OUTPUT_LIMIT || lines.pop() !== '') return null;
  const now = windowsTicks('cim-utc-ticks:' + (/^now ([0-9]+)$/.exec(lines.shift() ?? '')?.[1] ?? ''));
  const starts: { ticks: bigint; type: string | null; steps: { sleep: boolean; by: bigint }[] }[] = [];
  for (const line of lines) {
    const boot = /^boot ([0-9TZ:.-]+)$/.exec(line), type = /^type ([0-9]*)$/.exec(line);
    const step = /^step ([0-9]*) ([0-9TZ:.-]+) ([0-9TZ:.-]+)$/.exec(line), last = starts.at(-1);
    if (boot) {
      const ticks = eventTicks(boot[1]!);
      if (ticks === null) return null;
      starts.push({ ticks, type: null, steps: [] });
    } else if (type) {
      if (last) last.type ??= type[1]!;
    } else if (step) {
      const from = eventTicks(step[2]!), to = eventTicks(step[3]!);
      if (from === null || to === null) return null;
      // Without a start before it, its boot is older than the log.
      last?.steps.push({ sleep: step[1] === '2' || step[1] === '3', by: to - from });
    } else return null;
  }
  const kernels: { running: { every: bigint; set: bigint }[]; values: bigint[] }[] = [];
  let count = 0;
  for (const { ticks, type, steps } of starts) {
    if (type === '0' || kernels.length === 0) kernels.push({ running: [], values: [] });
    const kernel = kernels.at(-1)!;
    kernel.running.push({ every: ticks, set: ticks });
    kernel.values.push(ticks);
    for (const { sleep, by } of steps) {
      if ((count += kernel.running.length) > VALUE_LIMIT) return null;
      for (const value of kernel.running) {
        value.every += by;
        if (!sleep) value.set += by;
        kernel.values.push(value.every, value.set);
      }
    }
  }
  const holds = (values: readonly bigint[], ticks: bigint): boolean =>
    values.some(value => value - ticks <= ROUNDING && ticks - value <= ROUNDING);
  const current = kernels.pop();
  // The records must explain the running boot before they may speak for another.
  if (now === null || current === undefined || !holds(current.values, now)) return null;
  return { classify: bootId => {
    const ticks = windowsTicks(bootId);
    if (ticks === null) return 'unknown';
    // First: a value that both starts reported may be a live owner's.
    if (holds(current.values, ticks)) return 'current';
    return kernels.some(kernel => holds(kernel.values, ticks)) ? 'earlier' : 'unknown';
  } };
}

// Fixed first-party metadata only, under the same boundary as the identity
// query: absolute binary, constant script, no caller input, read only.
const COMMAND = String.raw`
$ErrorActionPreference = 'Stop'
$PSModuleAutoloadingPreference = 'None'
try {
  Import-Module -Name ($PSHOME + '\Modules\Microsoft.PowerShell.Utility\Microsoft.PowerShell.Utility.psd1') -ErrorAction Stop
  Import-Module -Name ($PSHOME + '\Modules\CimCmdlets\CimCmdlets.psd1') -ErrorAction Stop
  $boot = (CimCmdlets\Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop).LastBootUpTime
  if ($null -eq $boot) { throw 'Missing boot identity' }
  [Console]::Out.WriteLine('now ' + $boot.ToUniversalTime().Ticks.ToString([Globalization.CultureInfo]::InvariantCulture))
  $filter = "*[System[(Provider[@Name='Microsoft-Windows-Kernel-General'] and (EventID=1 or EventID=12)) or (Provider[@Name='Microsoft-Windows-Kernel-Boot'] and EventID=27)]]"
  $query = New-Object System.Diagnostics.Eventing.Reader.EventLogQuery('System', [System.Diagnostics.Eventing.Reader.PathType]::LogName, $filter)
  $reader = New-Object System.Diagnostics.Eventing.Reader.EventLogReader($query)
  try {
    while ($null -ne ($record = $reader.ReadEvent())) {
      try {
        $data = @{}
        foreach ($item in ([xml]$record.ToXml()).Event.EventData.Data) { $data[$item.Name] = $item.'#text' }
        if ($record.Id -eq 12) { [Console]::Out.WriteLine('boot ' + $data['StartTime']) }
        elseif ($record.Id -eq 27) { [Console]::Out.WriteLine('type ' + $data['BootType']) }
        else { [Console]::Out.WriteLine('step ' + $data['Reason'] + ' ' + $data['OldTime'] + ' ' + $data['NewTime']) }
      } finally { $record.Dispose() }
    }
  } finally { $reader.Dispose() }
} catch { exit 1 }
`;

async function windowsHistory(): Promise<BootHistory | null> {
  const root = process.env.SystemRoot;
  if (!root || !/^[a-z]:[\\/]/i.test(root) || !win32.isAbsolute(root)) return null;
  const env: NodeJS.ProcessEnv = { SystemRoot: root, windir: root };
  for (const key of ['TEMP', 'TMP'] as const) if (process.env[key]) env[key] = process.env[key];
  const result = await run(win32.join(root, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe'),
    ['-NoProfile', '-NonInteractive', '-NoLogo', '-Command', COMMAND], env);
  return result.stderr === '' ? parseWindowsBoots(result.stdout) : null;
}

function run(binary: string, args: string[], env: NodeJS.ProcessEnv): Promise<{ stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    execFile(binary, args, { env, encoding: 'utf8', timeout: QUERY_TIMEOUT_MS, maxBuffer: OUTPUT_LIMIT, windowsHide: true, shell: false },
      (error, stdout, stderr) => { if (error !== null) reject(error); else resolve({ stdout, stderr }); });
  });
}
