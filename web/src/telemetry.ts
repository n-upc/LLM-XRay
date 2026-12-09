export type Mode = 'local' | 'localhost' | 'lan' | 'replay'
export type RunMode = Exclude<Mode, 'replay'> | 'compare'
export type Role = 'A' | 'B'
export type Status = 'running' | 'complete' | 'failed'
export type Node = { role: Role; host: string; pid: number; platform: string; cpu_threads: number }
export type Target = { kind: 'localhost' | 'lan'; host?: string; port?: number; key?: string }
export type Pulse = { host?: string; port?: number; node: Node; rtt_ms: number; rss_bytes: number; cpu_pct: number }
export type Cache = { tokens: number; bytes: number; shape: number[]; layers: number }
export type Stats = { compute_ms: number; cache: Cache; rss_bytes: number; cpu_pct: number }
export type Piece = { id: number; text: string }
export type Candidate = Piece & { logit: number; probability: number }
export type Metrics = {
  ttft_ms: number; tpot_ms: number | null; tokens_per_second: number; wire_ms: number | null
  bytes: number; tensor_bytes: number; elapsed_ms: number; a_ms: number; b_ms: number | null
}
export type Summary = Metrics & { mode: RunMode; text: string; ids: number[] }
export type Header = { id: string; created: string; mode: RunMode; prompt: string; status: Status }
export type System = { node: Node; revision: string; local_worker: 'loading' | 'ready' | 'stopped' }

type Frame = { t_ms: number; seq: number; mode?: RunMode }
export type Layer = Frame & { type: 'layer'; layer: number; node: Role; duration_ms: number; shape: number[]; rms: number; step: number }
export type Attention = Frame & {
  type: 'attention'; layer: number; head: number; shape: number[]; values: number[][]
  query_offset: number; key_offset: number; step: number
}
export type Transfer = Frame & {
  type: 'transfer'; step: number; wire_ms: number; delay_ms: number
  sent_bytes: number; received_bytes: number; tensor_bytes: number
}
export type Comparison = Frame & { type: 'comparison'; local: Summary; distributed: Summary; same_ids: boolean }
export type Telemetry = Layer | Attention | Transfer | Comparison | (Frame & (
  | { type: 'start'; node_a: Node; node_b: Node | null; heartbeat: Pulse | null }
  | { type: 'preparing' }
  | { type: 'tokenization'; tokens: Piece[] }
  | { type: 'embedding'; shape: number[]; dtype: string; sample: number[] }
  | { type: 'step'; step: number; phase: 'prefill' | 'decode'; position: number; count: number }
  | { type: 'delay'; step: number; delay_ms: number }
  | { type: 'delay_done'; step: number; actual_ms: number }
  | { type: 'transfer_start'; step: number; shape: number[]; tensor_bytes: number; sent_bytes: number }
  | ({ type: 'node'; node: Role; step: number } & Stats)
  | { type: 'token'; id: number; text: string; step: number; candidates: Candidate[]; metrics: Metrics }
  | ({ type: 'summary' } & Summary)
  | { type: 'warning' | 'error'; message: string }
  | { type: 'terminal'; status: Status }
))
export type Trace = Header & { revision: string; events: Telemetry[] }

export const MODES = { local: 'Local', localhost: 'Distributed localhost', lan: 'Distributed LAN', replay: 'Replay', compare: 'Comparación' } as const
export const fmt = (n: number | null | undefined, decimals = 1) =>
  n == null ? '—' : new Intl.NumberFormat('es-ES', { maximumFractionDigits: decimals }).format(n)

export function bytes(n: number | null | undefined) {
  if (n == null) return '—'
  if (n >= 1024 ** 2) return `${fmt(n / 1024 ** 2, 1)} MiB`
  if (n >= 1024) return `${fmt(n / 1024, 1)} KiB`
  return `${n} B`
}

export function tokenText(text: string) {
  return text.replaceAll('Ġ', '·').replaceAll('Ċ', '↵').replaceAll('▁', '·')
}

export async function api<T>(url: string, method = 'GET', body?: unknown): Promise<T> {
  const response = await fetch(url, {
    method,
    ...(body === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  })
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw new Error(typeof data.detail === 'string' ? data.detail : `Solicitud rechazada (${response.status}).`)
  }
  return response.json()
}

export function collect(events: Telemetry[]) {
  let start: Extract<Telemetry, { type: 'start' }> | undefined
  let step: Extract<Telemetry, { type: 'step' }> | undefined
  let token: Extract<Telemetry, { type: 'token' }> | undefined
  let tokens: Piece[] = []
  let embedding: Extract<Telemetry, { type: 'embedding' }> | undefined
  let transfer: Transfer | undefined
  let sending: Extract<Telemetry, { type: 'transfer_start' }> | undefined
  let comparison: Comparison | undefined
  let error = ''
  let warning = ''
  let status: Status = 'running'
  let layers: Record<number, Layer> = {}
  let maps: Record<number, Attention> = {}
  let prefillMaps: Record<number, Attention> = {}
  let nodes: Partial<Record<Role, Stats>> = {}
  let cacheHistory: Record<Role, Cache[]> = { A: [], B: [] }
  for (const event of events) {
    switch (event.type) {
      case 'start':
        start = event
        layers = {}
        maps = {}
        prefillMaps = {}
        nodes = {}
        cacheHistory = { A: [], B: [] }
        tokens = []
        token = step = embedding = transfer = sending = undefined
        break
      case 'step': step = event; break
      case 'tokenization': tokens = event.tokens; break
      case 'embedding': embedding = event; break
      case 'layer': layers[event.layer] = event; break
      case 'attention':
        maps[event.layer] = event
        if (event.step === 0) prefillMaps[event.layer] = event
        break
      case 'transfer_start': sending = event; break
      case 'transfer': transfer = event; break
      case 'node':
        nodes[event.node] = event
        cacheHistory[event.node].push(event.cache)
        break
      case 'token': token = event; break
      case 'comparison': comparison = event; break
      case 'error': error = event.message; break
      case 'warning': warning = event.message; break
      case 'terminal': status = event.status; break
    }
  }
  return { start, step, tokens, token, embedding, layers, maps, prefillMaps, nodes, transfer, sending, comparison,
    cacheHistory, error, warning, status }
}

export type View = ReturnType<typeof collect>
