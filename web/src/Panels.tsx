import { useEffect, useState } from 'react'
import type { CSSProperties, ReactNode } from 'react'
import {
  Activity, ArrowLeftRight, ArrowRight, Binary, Braces, Check, ChevronDown, Clock3, Cpu, Database,
  Gauge, Layers3, Network, ScanLine, Server, Timer, Waves, Zap,
} from 'lucide-react'
import { bytes, fmt, MODES, tokenText } from './telemetry'
import type { Cache, Comparison, Metrics, Node, Pulse, Role, RunMode, Stats, System, Telemetry, View } from './telemetry'

export function MetricsRow({ metrics, rtt }: { metrics?: Metrics; rtt?: number }) {
  const cards = [
    { title: 'TTFT', value: fmt(metrics?.ttft_ms), unit: 'ms', hint: 'Hasta el primer token', icon: Timer, color: 'mint' },
    { title: 'TPOT', value: fmt(metrics?.tpot_ms), unit: 'ms', hint: 'Por token tras el primero', icon: Clock3, color: 'blue' },
    { title: 'Rendimiento', value: fmt(metrics?.tokens_per_second), unit: 'tok/s', hint: 'Tokens generados por segundo', icon: Gauge, color: 'mint' },
    { title: 'Latencia TCP', value: fmt(metrics?.wire_ms ?? rtt, 2), unit: 'ms', hint: metrics?.wire_ms != null ? 'Intercambio medio sin cómputo B' : 'RTT de diagnóstico', icon: Network, color: 'violet' },
    { title: 'Datos transferidos', value: bytes(metrics?.bytes).split(' ')[0], unit: bytes(metrics?.bytes).split(' ')[1] ?? 'B', hint: 'Tramas de inferencia A ↔ B', icon: ArrowLeftRight, color: 'blue' },
  ]
  return <section className="metrics-grid" aria-label="Métricas de rendimiento">
    {cards.map(({ title, value, unit, hint, icon: Icon, color }) => <article className={`panel metric ${color}`} key={title}>
      <div className="metric-label"><Icon size={15} />{title}</div>
      <div className="metric-value mono">{value}<span>{unit}</span></div>
      <div className="metric-hint">{hint}</div>
    </article>)}
  </section>
}

function CacheBars({ history }: { history: Cache[] }) {
  const samples = history.slice(-16)
  const max = samples.at(-1)?.bytes || 1
  return <div className="cache-bars" aria-hidden="true">
    {Array.from({ length: 16 }, (_, index) => {
      const sample = samples[index - (16 - samples.length)]
      const height = sample ? 100 * sample.bytes / max : 10
      return <i className={sample ? 'filled' : ''} key={index} style={{ height: `${height}%` }} />
    })}
  </div>
}

function NodeCard({ role, node, stats, history, view, layer, setLayer, active, isLocal, offline }: {
  role: Role; node?: Node | null; stats?: Stats; history: Cache[]; view: View; layer: number
  setLayer: (layer: number) => void; active: boolean; isLocal?: boolean; offline?: boolean
}) {
  const from = role === 'A' ? 0 : 15
  const to = role === 'B' || isLocal ? 29 : 14
  const scope = isLocal ? 'Embeddings → logits' : role === 'A' ? 'Embeddings → tensor oculto' : 'Tensor oculto → logits'
  return <article className={`node-card node-${role.toLowerCase()} ${node ? 'node-present' : ''}`}>
    <div className="node-head">
      <div className="node-icon">{role === 'A' ? <Cpu size={20} /> : <Server size={20} />}</div>
      <div className="node-title"><h3>Nodo {role}</h3><span>{role === 'A' ? 'Coordinador' : 'Worker'}</span></div>
      <span className={`node-status ${node && !offline ? 'available' : ''}`} title={node && !offline ? 'Identificado' : 'Sin conexión'} />
    </div>
    <div className="node-identity mono" title={node ? `${node.platform} · ${node.cpu_threads} hilos CPU` : undefined}>
      {node ? `${node.host} / PID ${node.pid}` : offline ? 'Proceso detenido' : 'Sin identificar'}
    </div>
    <div className="node-layer-label"><span>{scope}</span><b className="mono">{String(from).padStart(2, '0')}–{String(to).padStart(2, '0')}</b></div>
    <div className={`layer-grid ${isLocal ? 'layer-grid-local' : ''}`} aria-label={`Capas del nodo ${role}`}>
      {Array.from({ length: to - from + 1 }, (_, idx) => {
        const index = idx + from
        const sample = view.layers[index]
        const current = active && sample && sample.step === view.step?.step
        return <button type="button" className={`layer-button mono ${sample ? 'measured' : ''} ${current ? 'processing' : ''} ${index === layer ? 'inspecting' : ''}`}
          key={index} aria-label={`Inspeccionar capa ${index}`} aria-pressed={index === layer}
          title={sample ? `Capa ${index} · ${fmt(sample.duration_ms, 3)} ms` : `Capa ${index}`}
          onClick={() => setLayer(index)}>{String(index).padStart(2, '0')}</button>
      })}
    </div>
    <div className="node-cache" title={stats ? `${stats.cache.layers} capas · K y V de forma ${stats.cache.shape.join(' × ')}` : undefined}>
      <div className="node-cache-info"><Database size={14} /><span>KV cache</span><strong className="mono">{bytes(stats?.cache.bytes)}</strong></div>
      <CacheBars history={history} />
      <div className="node-cache-count mono">{stats ? `${stats.cache.tokens} posiciones` : '— posiciones'}</div>
    </div>
    <div className="node-resource mono" title="CPU del proceso como porcentaje de todos los hilos lógicos. RAM residente del proceso. Cómputo del último paso.">
      <span>CPU <strong>{stats ? `${fmt(stats.cpu_pct)} %` : '—'}</strong></span>
      <span>RAM <strong>{bytes(stats?.rss_bytes)}</strong></span>
      <span>Paso <strong>{fmt(stats?.compute_ms)} ms</strong></span>
    </div>
  </article>
}

export function Topology({ view, mode, system, pulse, layer, setLayer, active, replay }: {
  view: View; mode: RunMode; system?: System; pulse?: Pulse; layer: number
  setLayer: (layer: number) => void; active: boolean; replay: boolean
}) {
  const local = mode === 'local'
  const nodeA = view.start?.node_a ?? system?.node
  const nodeB = view.start?.node_b ?? pulse?.node
  const hot = active && view.sending?.step === view.step?.step
  const shape = view.sending?.shape.join(' × ') ?? '1 × T × 576'
  const caption = local ? '30 capas · 1 proceso' : mode === 'lan' ?
    (nodeA && nodeB && nodeA.host === nodeB.host ? 'LAN · mismo nombre de host' : '30 capas · TCP LAN') : '30 capas · 2 procesos'
  return <section className="panel topology">
    <div className="topology-head">
      <div className="panel-heading"><div className="heading-icon"><Network size={18} /></div><div><h2>Topología del modelo</h2><p>{caption}</p></div></div>
      <div className={`topology-badge mono ${replay ? 'replay-badge' : ''}`}>
        {replay ? <HistoryIcon /> : <span className="phase-dot" />}
        {replay ? 'REPLAY' : MODES[mode].toUpperCase()}
      </div>
    </div>
    <div className="schematic">
      <div className="flow-stages mono">
        <span className={view.tokens.length ? 'stage-lit' : ''}><Binary size={14} /> Tokenización</span>
        <ArrowRight size={13} />
        <span className={view.step?.phase === 'prefill' ? 'stage-lit' : ''}><Layers3 size={14} /> Prefill</span>
        <ArrowRight size={13} />
        <span className={view.step?.phase === 'decode' ? 'stage-lit' : ''}><Zap size={14} /> Decoding</span>
        {view.step && <span className="step-count">Paso {view.step.step + 1}</span>}
      </div>
      <div className={`nodes ${local ? 'single' : ''}`}>
        <NodeCard role="A" node={nodeA} stats={view.nodes.A} history={view.cacheHistory.A} view={view}
          layer={layer} setLayer={setLayer} active={active} isLocal={local} />
        {!local && <>
          <div className={`link ${hot ? 'link-hot' : ''}`}>
            <div className="link-caption mono">TCP</div>
            <div className="link-track"><i /><span key={view.sending?.seq} className={hot ? 'packet packet-moving' : 'packet'}><ArrowRight size={16} /></span><i /></div>
            <div className="link-shape mono">{shape}</div>
            <div className="link-data mono">{view.sending ? bytes(view.sending.tensor_bytes) : 'FP32'}</div>
          </div>
          <NodeCard role="B" node={nodeB} stats={view.nodes.B} history={view.cacheHistory.B} view={view}
            layer={layer} setLayer={setLayer} active={active} offline={!replay && (!pulse && system?.local_worker === 'stopped' && mode === 'localhost')} />
        </>}
      </div>
      <div className="diagram-legend">
        <span><i className="legend-mint" />{local ? 'Capas 0–29' : 'Capas 0–14'}</span>
        {!local && <span><i className="legend-violet" />Capas 15–29</span>}
        <span><i className="legend-select" />En inspección</span>
        <span className="diagram-shape mono">B × T × D</span>
      </div>
    </div>
  </section>
}

function HistoryIcon() { return <Clock3 size={13} /> }

function PanelHeading({ icon, children, extra }: { icon: ReactNode; children: ReactNode; extra?: ReactNode }) {
  return <div className="detail-heading"><div className="panel-heading"><div className="heading-icon">{icon}</div><h2>{children}</h2></div>{extra}</div>
}

export function Output({ view, active }: { view: View; active: boolean }) {
  const token = view.token
  return <section className="panel output">
    <PanelHeading icon={<Activity size={17} />} extra={<span className="quiet-label mono">{token ? `${token.step + 1} TOKENS` : 'GREEDY'}</span>}>Salida del modelo</PanelHeading>
    <div className="output-body">
      <div className={`generated ${token?.text ? 'has-text' : ''}`}>{token?.text || 'La salida aparecerá aquí durante la inferencia.'}{active && token && <span className="text-cursor" />}</div>
      <div className="output-section-label"><span>Top 5 del último paso</span>{token && <span className="mono accent">ID {token.id} seleccionado</span>}</div>
      {token ? <div className="candidate-list">
        <div className="candidate candidate-header"><span>Token</span><span>ID</span><span>Logit</span><span>Probabilidad</span></div>
        {token.candidates.map((candidate) => <div className={`candidate mono ${candidate.id === token.id ? 'chosen' : ''}`} key={candidate.id}>
          <strong title={candidate.text}>{tokenText(candidate.text)}</strong><span>{candidate.id}</span><span>{fmt(candidate.logit, 2)}</span>
          <span className="probability"><i style={{ transform: `scaleX(${candidate.probability})` }} />{fmt(candidate.probability * 100, 2)} %</span>
        </div>)}
      </div> : <div className="empty small-empty"><Waves size={18} /><span>Esperando el primer token</span></div>}
    </div>
  </section>
}

export function Inspector({ view, layer, busy, replay }: { view: View; layer: number; busy: boolean; replay: boolean }) {
  const [tab, setTab] = useState<'layer' | 'tokens' | 'embeddings'>('layer')
  const [attentionPhase, setAttentionPhase] = useState('prefill')
  useEffect(() => setTab('layer'), [layer])
  const entry = view.layers[layer]
  const prefill = view.prefillMaps[layer]
  const latest = view.maps[layer]
  const map = attentionPhase === 'prefill' && prefill ? prefill : latest
  const embedding = view.embedding
  return <section className="panel inspector">
    <PanelHeading icon={<ScanLine size={17} />} extra={<span className="quiet-label mono">CAPA {String(layer).padStart(2, '0')}</span>}>Inspector</PanelHeading>
    <div className="tabs" role="group" aria-label="Datos del inspector">
      <button className={tab === 'layer' ? 'chosen-tab' : ''} aria-pressed={tab === 'layer'} onClick={() => setTab('layer')}>Capa</button>
      <button className={tab === 'tokens' ? 'chosen-tab' : ''} aria-pressed={tab === 'tokens'} onClick={() => setTab('tokens')}>Tokenización {view.tokens.length > 0 && <span>{view.tokens.length}</span>}</button>
      <button className={tab === 'embeddings' ? 'chosen-tab' : ''} aria-pressed={tab === 'embeddings'} onClick={() => setTab('embeddings')}>Embeddings</button>
    </div>
    <div className="inspector-body">
      {tab === 'layer' && <>
        <dl className="inspect-values mono"><div><dt>Forma de salida</dt><dd>{entry?.shape.join(' × ') ?? '—'}</dd></div>
          <div><dt>Duración</dt><dd>{fmt(entry?.duration_ms, 3)} ms</dd></div>
          <div><dt>RMS</dt><dd>{fmt(entry?.rms, 4)}</dd></div>
          <div><dt>Nodo</dt><dd>{entry?.node ?? '—'}</dd></div></dl>
        <div className="output-section-label"><span>Mapa de atención</span>
          {prefill && latest?.step !== 0 && <select className="map-select" aria-label="Paso del mapa de atención"
            value={attentionPhase} onChange={(event) => setAttentionPhase(event.target.value)}>
            <option value="prefill">Prefill</option><option value="latest">Última captura</option>
          </select>}
        </div>
        {map ? <div className="heatmap-wrap">
          <div className="heatmap" style={{ '--columns': map.values[0].length } as CSSProperties} role="img"
            aria-label={`Atención de la capa ${layer}, cabeza 0, consultas desde ${map.query_offset}, claves desde ${map.key_offset}`}>
            {map.values.flatMap((row, y) => row.map((weight, x) => <i key={`${y}-${x}`}
              title={`Consulta ${map.query_offset + y} → clave ${map.key_offset + x}: ${fmt(weight, 5)}`}
              style={{ opacity: .09 + .91 * Math.sqrt(weight) }} />))}
          </div>
          <div className="heatmap-caption mono"><span>Cabeza {map.head} · paso {map.step + 1} · Q {map.query_offset}–{map.query_offset + map.values.length - 1} · K {map.key_offset}–{map.key_offset + map.values[0].length - 1}</span>
            <span className="heatmap-scale">0 <i /> 1</span></div>
        </div> : <div className="empty small-empty"><Layers3 size={18} /><span>{replay ? 'Esta traza no contiene el mapa de esta capa.' : busy ? 'Esperando una captura para esta capa.' : 'Selecciona la capa antes de ejecutar.'}</span></div>}
      </>}
      {tab === 'tokens' && (view.tokens.length ? <div className="token-grid">
        {view.tokens.map((piece, index) => <span className="token-piece mono" key={index} title={`Posición ${index} · ID ${piece.id}`}><strong>{tokenText(piece.text)}</strong><small>{piece.id}</small></span>)}
      </div> : <div className="empty"><Binary size={18} /><span>Los tokens del prompt se muestran aquí.</span></div>)}
      {tab === 'embeddings' && (embedding ? <div className="embeddings">
        <dl className="inspect-values mono"><div><dt>Tensor</dt><dd>{embedding.shape.join(' × ')}</dd></div>
          <div><dt>Tipo</dt><dd>{embedding.dtype}</dd></div></dl>
        <div className="output-section-label"><span>16 componentes del último vector de entrada al paso</span></div>
        <div className="embedding-values mono">{embedding.sample.map((value, i) => <span key={i}>{fmt(value, 4)}</span>)}</div>
      </div> : <div className="empty"><Braces size={18} /><span>Esperando el tensor de embeddings.</span></div>)}
    </div>
  </section>
}

function eventText(event: Telemetry) {
  switch (event.type) {
    case 'preparing': return 'Preparación del modelo'
    case 'start': return MODES[event.mode ?? 'local']
    case 'tokenization': return `Tokenización · ${event.tokens.length} tokens`
    case 'embedding': return `Embeddings · ${event.shape.join(' × ')}`
    case 'step': return `${event.phase === 'prefill' ? 'Prefill' : 'Decoding'} · paso ${event.step + 1}`
    case 'layer': return `Nodo ${event.node} · capa ${event.layer} · ${fmt(event.duration_ms, 3)} ms`
    case 'attention': return `Mapa de atención · capa ${event.layer}`
    case 'node': return `Nodo ${event.node} · KV ${event.cache.tokens} posiciones · ${fmt(event.compute_ms)} ms`
    case 'transfer_start': return `A → B · ${bytes(event.tensor_bytes)} de activaciones`
    case 'transfer': return `B → A · respuesta · ${fmt(event.wire_ms, 2)} ms de intercambio`
    case 'delay': return `Retardo aplicado · ${event.delay_ms} ms`
    case 'delay_done': return `Retardo observado · ${fmt(event.actual_ms)} ms`
    case 'token': return `Token ${event.step + 1} · ID ${event.id}`
    case 'summary': return `${event.ids.length} tokens · ${fmt(event.elapsed_ms)} ms`
    case 'comparison': return event.same_ids ? 'Comparación · mismos tokens' : 'Comparación · tokens distintos'
    case 'error':
    case 'warning': return event.message
    case 'terminal': return event.status === 'failed' ? 'Ejecución interrumpida' : 'Ejecución completada'
  }
}

export function Timeline({ events, replay }: { events: Telemetry[]; replay: boolean }) {
  const [all, setAll] = useState(false)
  const visible = all ? events : events.filter((event) => !['layer', 'attention', 'embedding', 'node'].includes(event.type))
  const marks = events.filter((event) => ['step', 'transfer', 'token', 'error'].includes(event.type))
  const total = Math.max(events.at(-1)?.t_ms || 0, 1)
  return <section className="panel timeline">
    <PanelHeading icon={<Clock3 size={17} />} extra={<span className="quiet-label mono">{events.length} EVENTOS{replay ? ' · TRAZA' : ''}</span>}>Línea temporal</PanelHeading>
    <div className="timeline-body">
      <div className="timeline-scale mono"><span>0 ms</span><span>{events.length ? `${fmt(total)} ms` : '—'}</span></div>
      <div className="timeline-track" aria-hidden="true">{marks.map((event) => <i key={event.seq} className={`mark-${event.type}`}
        style={{ left: `${event.t_ms / total * 100}%` }} title={eventText(event)} />)}</div>
      <div className="timeline-tools"><label><input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} /> Incluir datos por capa</label><span>Más recientes arriba <ChevronDown size={13} /></span></div>
      {visible.length ? <div className="timeline-events" tabIndex={0} aria-label="Eventos de inferencia">
        {[...visible].reverse().map((event) => <div className={`timeline-event event-${event.type}`} key={event.seq}>
          <span className="mono">+{fmt(event.t_ms, 2)} ms</span><i /><span>{eventText(event)}</span>
        </div>)}
      </div> : <div className="empty small-empty"><Activity size={18} /><span>Los eventos aparecerán cuando comience la ejecución.</span></div>}
    </div>
  </section>
}

export function ComparisonPanel({ comparison }: { comparison: Comparison }) {
  const { local, distributed, same_ids } = comparison
  return <section className="panel comparison-panel">
    <PanelHeading icon={<ArrowLeftRight size={17} />} extra={<span className="quiet-label">{same_ids && <Check size={14} />}{same_ids ? 'Mismos IDs greedy' : 'IDs greedy distintos'}</span>}>Comparación de ejecuciones</PanelHeading>
    <div className="comparison-body">
      {[local, distributed].map((run) => <div className="compare-run" key={run.mode}>
        <strong>{MODES[run.mode]}</strong>
        <div className="compare-stats mono"><span>TTFT <b>{fmt(run.ttft_ms)} ms</b></span>
          <span>TPOT <b>{fmt(run.tpot_ms)} ms</b></span><span>Velocidad <b>{fmt(run.tokens_per_second)} tok/s</b></span>
          <span>Datos <b>{bytes(run.bytes)}</b></span></div>
        <p>{run.text}</p>
      </div>)}
    </div>
  </section>
}
