import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity, ArrowDownToLine, ArrowLeftRight, ChevronDown, CircleAlert, FlaskConical,
  Globe2, History, Laptop, Maximize, Minimize, Play, Radio, Server, Square, Waypoints,
} from 'lucide-react'
import { api, bytes, collect, fmt, MODES } from './telemetry'
import type { Header, Mode, Pulse, RunMode, System, Target, Telemetry, Trace } from './telemetry'
import { ComparisonPanel, Inspector, MetricsRow, Output, Timeline, Topology } from './Panels'

const MODES_LIST = [
  { id: 'local', name: 'Local', icon: Laptop },
  { id: 'localhost', name: 'Dist. localhost', icon: Server },
  { id: 'lan', name: 'Dist. LAN', icon: Globe2 },
  { id: 'replay', name: 'Replay', icon: History },
] satisfies { id: Mode; name: string; icon: typeof Laptop }[]

const DEFAULT_PROMPT = 'Name the capital of France in one sentence.'
const EMPTY_EVENTS: Telemetry[] = []

export default function App() {
  const [mode, setMode] = useState<Mode>('localhost')
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT)
  const [tokens, setTokens] = useState(24)
  const [delay, setDelay] = useState(0)
  const [layer, setLayer] = useState(0)
  const [host, setHost] = useState('')
  const [port, setPort] = useState(8765)
  const [key, setKey] = useState('')
  const [system, setSystem] = useState<System>()
  const [pulse, setPulse] = useState<Pulse>()
  const [probeState, setProbeState] = useState('')
  const [lanHeartbeat, setLanHeartbeat] = useState(false)
  const [busy, setBusy] = useState(false)
  const [probing, setProbing] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [notice, setNotice] = useState('')
  const [actionError, setActionError] = useState('')
  const [header, setHeader] = useState<Header>()
  const [live, setLive] = useState<Telemetry[]>(EMPTY_EVENTS)
  const [trace, setTrace] = useState<Trace>()
  const [records, setRecords] = useState<Header[]>([])
  const [traceId, setTraceId] = useState('')
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [playhead, setPlayhead] = useState(0)
  const cursor = useRef(0)
  const ws = useRef<WebSocket | null>(null)
  const [presenting, setPresenting] = useState(false)
  const [exportsOpen, setExportsOpen] = useState(false)
  const target = useMemo<Target>(() => mode === 'lan' ? { kind: 'lan', host, port, key } : { kind: 'localhost' },
    [mode, host, port, key])
  const replay = mode === 'replay'
  const duration = trace?.events.at(-1)?.t_ms ?? 0
  const events = useMemo(() => replay
    ? trace?.events.filter((event) => event.t_ms <= playhead) ?? EMPTY_EVENTS
    : live, [replay, live, trace, playhead])
  const view = useMemo(() => collect(events), [events])
  const last = replay ? trace : header
  const canExport = !!last && (replay || view.status !== 'running')
  const visualMode = view.start?.mode ?? (replay ? (trace?.mode ?? 'localhost') : mode)
  const label = replay ? (playing ? 'Reproduciendo' : trace ? 'Traza cargada' : 'Replay') :
    busy ? 'En ejecución' : view.status === 'failed' ? 'Interrumpida' :
      view.status === 'complete' ? 'Completada' : system ? 'En espera' : 'Conectando'
  const statusClass = view.status === 'failed' ? 'failed' : busy ? 'running' : replay ? 'replay' : 'ready'

  useEffect(() => {
    let active = true
    const timer = window.setInterval(update, 3500)
    function update() {
      void api<System>('/api/system').then((value) => { if (active) setSystem(value) }).catch(() => {
        if (active) setSystem(undefined)
      })
    }
    update()
    return () => { active = false; clearInterval(timer) }
  }, [])

  useEffect(() => {
    if (busy || (mode !== 'localhost' && (mode !== 'lan' || !lanHeartbeat))) return
    let active = true
    let pending = false
    async function heartbeat() {
      if (pending) return
      pending = true
      try {
        const result = await api<Pulse>('/api/probe', 'POST', target)
        if (active) { setPulse(result); setProbeState('') }
      } catch (error) {
        if (active) { setPulse(undefined); setProbeState(String((error as Error).message)) }
      } finally {
        pending = false
      }
    }
    void heartbeat()
    const timer = window.setInterval(heartbeat, 3000)
    return () => { active = false; clearInterval(timer) }
  }, [busy, mode, target, lanHeartbeat])

  useEffect(() => {
    if (!busy || !header) return
    const timer = window.setTimeout(() => {
      void api(`/api/runs/${header.id}/controls`, 'PATCH', { delay, inspect: layer })
        .catch((error: Error) => setActionError(error.message))
    }, 75)
    return () => clearTimeout(timer)
  }, [busy, header, delay, layer])

  useEffect(() => {
    if (mode !== 'replay') return
    void api<Header[]>('/api/traces').then((data) => {
      setRecords(data)
      setTraceId((current) => current || data[0]?.id || '')
    }).catch((error: Error) => setActionError(error.message))
  }, [mode])

  useEffect(() => {
    if (mode !== 'replay' || !traceId) return
    let active = true
    setTrace(undefined)
    setPlaying(false)
    cursor.current = 0
    setPlayhead(0)
    void api<Trace>(`/api/traces/${traceId}`).then((data) => {
      if (active) setTrace(data)
    }).catch((error: Error) => { if (active) setActionError(error.message) })
    return () => { active = false }
  }, [mode, traceId])

  useEffect(() => {
    if (!playing || !trace) return
    let frame = 0
    let previous = performance.now()
    function advance(now: number) {
      cursor.current = Math.min(duration, cursor.current + (now - previous) * speed)
      previous = now
      setPlayhead(cursor.current)
      if (cursor.current < duration) frame = requestAnimationFrame(advance)
      else setPlaying(false)
    }
    frame = requestAnimationFrame(advance)
    return () => cancelAnimationFrame(frame)
  }, [playing, trace, duration, speed])

  useEffect(() => {
    const changed = () => setPresenting(!!document.fullscreenElement)
    document.addEventListener('fullscreenchange', changed)
    return () => {
      document.removeEventListener('fullscreenchange', changed)
      ws.current?.close()
    }
  }, [])

  function chooseMode(next: Mode) {
    setMode(next)
    setPulse(undefined)
    setProbeState('')
    setActionError('')
    setNotice('')
    setPlaying(false)
    setExportsOpen(false)
    setLanHeartbeat(false)
    setLive(EMPTY_EVENTS)
    setHeader(undefined)
  }

  function changeLan() {
    setLanHeartbeat(false)
    setPulse(undefined)
    setProbeState('')
  }

  async function diagnose() {
    setProbing(true)
    setProbeState('')
    try {
      setPulse(await api<Pulse>('/api/probe', 'POST', target))
      if (mode === 'lan') setLanHeartbeat(true)
    } catch (error) {
      setPulse(undefined)
      setProbeState((error as Error).message)
    } finally { setProbing(false) }
  }

  async function start(requested: RunMode) {
    if (busy || !prompt.trim()) return
    setBusy(true)
    setNotice('')
    setActionError('')
    setLive(EMPTY_EVENTS)
    setHeader(undefined)
    try {
      const run = await api<Header>('/api/runs', 'POST', { mode: requested, prompt, tokens, delay, inspect: layer, target })
      setHeader(run)
      const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
      let offset = 0
      let finished = false
      let retries = 0
      const open = () => {
        const socket = new WebSocket(`${protocol}//${location.host}/api/ws/${run.id}?offset=${offset}`)
        ws.current = socket
        socket.onmessage = ({ data }) => {
          const batch: Telemetry[] = JSON.parse(data)
          offset += batch.length
          setLive((prev) => [...prev, ...batch])
          if (batch.some((event) => event.type === 'terminal')) {
            finished = true
            setBusy(false)
          }
        }
        socket.onclose = () => {
          if (finished || ws.current !== socket) return
          retries += 1
          if (retries <= 2) open()
          else {
            setActionError('Se perdió el WebSocket de observación. La traza quedará disponible si el proceso termina.')
            setBusy(false)
          }
        }
      }
      open()
    } catch (error) {
      setActionError((error as Error).message)
      setBusy(false)
    }
  }

  async function stop() {
    setStopping(true)
    setNotice('')
    setActionError('')
    try {
      const result = await api<{ message: string }>('/api/worker/stop', 'POST', target)
      setNotice(result.message)
      setPulse(undefined)
    } catch (error) { setActionError((error as Error).message) }
    finally { setStopping(false) }
  }

  async function fullscreen() {
    if (document.fullscreenElement) await document.exitFullscreen()
    else if (presenting) setPresenting(false)
    else if (document.fullscreenEnabled) await document.documentElement.requestFullscreen().catch(() => setPresenting(true))
    else setPresenting(true)
  }

  function seek(value: number) {
    cursor.current = value
    setPlayhead(value)
  }

  function play() {
    if (!trace) return
    if (!playing && playhead >= duration) seek(0)
    setPlaying(!playing)
  }

  return (
    <div className={presenting ? 'app presentation' : 'app'}>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand"><div className="brand-mark"><Activity size={20} strokeWidth={2.25} /></div><strong>LLM <span>X-Ray</span></strong></div>
          <div className="header-course"><span />SODX <b>·</b> UPC</div>
          <div className="topbar-actions">
            <span className={`status-pill ${statusClass}`} role="status"><i />{label}</span>
            <button type="button" className="button header-button" aria-label={presenting ? 'Salir de presentación' : 'Presentación'} onClick={() => void fullscreen()}>
              {presenting ? <Minimize size={16} /> : <Maximize size={16} />}
              <span>{presenting ? 'Salir de presentación' : 'Presentación'}</span>
            </button>
          </div>
        </div>
      </header>

      <main className="workspace">
        <section className="workspace-title">
          <div><h1>Laboratorio de inferencia</h1><p>Observabilidad de un Transformer, capa a capa.</p></div>
          <div className="workspace-actions">
            <div className="model-badge"><span className="model-diamond" /> SmolLM2–135M <b>CPU</b></div>
            <div className="export-wrap">
              <button className="button" type="button" disabled={!canExport} onClick={() => setExportsOpen(!exportsOpen)} aria-expanded={exportsOpen}>
                <ArrowDownToLine size={16} /><span>Exportar</span><ChevronDown size={13} />
              </button>
              {exportsOpen && canExport && last && <div className="export-menu">
                <a href={`/api/traces/${last.id}?download=true`} onClick={() => setExportsOpen(false)}>Traza completa · JSON</a>
                <a href={`/api/traces/${last.id}?format=csv&download=true`} onClick={() => setExportsOpen(false)}>Línea temporal · CSV</a>
              </div>}
            </div>
          </div>
        </section>

        {(actionError || view.error || view.warning || notice) && <div className={`banner ${actionError || view.error ? 'banner-error' : ''}`} role="status">
          <CircleAlert size={18} /><div>{[actionError, view.error, view.warning, notice].filter(Boolean).join(' ')}</div>
          {(actionError || notice) && <button className="icon-button" onClick={() => { setActionError(''); setNotice('') }} aria-label="Cerrar aviso">×</button>}
        </div>}

        <MetricsRow metrics={view.token?.metrics} rtt={view.start?.heartbeat?.rtt_ms ?? pulse?.rtt_ms} />

        <div className="main-grid">
          <aside className="panel control">
            <div className="panel-heading"><div className="heading-icon"><FlaskConical size={17} /></div><h2>Experimento</h2></div>
            <div className="control-body">
              <span className="field-label">Modo de ejecución</span>
              <div className="mode-grid" role="group" aria-label="Modo de ejecución">
                {MODES_LIST.map(({ id, name, icon: Icon }) =>
                  <button className={`mode-button ${mode === id ? 'selected' : ''}`} key={id} type="button"
                    disabled={busy} aria-pressed={mode === id} onClick={() => chooseMode(id)} title={MODES[id]}>
                    <Icon size={15} />{name}
                  </button>
                )}
              </div>

              {replay ? <div className="replay-controls">
                <label className="field-label" htmlFor="trace">Traza registrada</label>
                <select id="trace" value={traceId} onChange={(e) => setTraceId(e.target.value)}>
                  {!records.length && <option value="">Sin trazas guardadas</option>}
                  {records.map((record) => <option value={record.id} key={record.id}>{MODES[record.mode]} · {record.prompt.slice(0, 60)}</option>)}
                </select>
                {trace && <p className="replay-prompt">{trace.prompt}</p>}
                <button className="button primary run-button" disabled={!trace} onClick={play}><Play size={16} />{playing ? 'Pausar' : 'Reproducir traza'}</button>
                <div className="field-row"><label htmlFor="position" className="field-label">Posición</label><span className="mono tiny">{fmt(playhead / 1000, 2)} / {fmt(duration / 1000, 2)} s</span></div>
                <input id="position" type="range" min={0} max={Math.max(1, duration)} step="any" value={playhead} onChange={(e) => seek(+e.target.value)} disabled={!trace} />
                <div className="field-row"><label className="field-label" htmlFor="speed">Velocidad</label>
                  <select id="speed" value={speed} onChange={(e) => setSpeed(+e.target.value)}><option value={0.25}>0,25×</option><option value={1}>1×</option><option value={4}>4×</option></select>
                </div>
                {!records.length && <p className="help">Ejecuta una inferencia para guardar su traza automáticamente.</p>}
              </div> : <>
                <label className="field-label prompt-label" htmlFor="prompt">Prompt</label>
                <textarea id="prompt" rows={3} value={prompt} maxLength={2500} disabled={busy}
                  onChange={(e) => setPrompt(e.target.value)} placeholder="Introduce un prompt corto…" />
                <div className="field-row budget">
                  <label className="field-label" htmlFor="tokens">Máximo de tokens</label>
                  <input id="tokens" type="number" min={1} max={128} value={Number.isNaN(tokens) ? '' : tokens}
                    disabled={busy} onChange={(e) => setTokens(e.target.valueAsNumber)} />
                </div>
                {mode === 'lan' && <div className="lan-form">
                  <div className="lan-address"><label>IPv4 de B<input placeholder="192.168.42.2" value={host} disabled={busy} onChange={(e) => { changeLan(); setHost(e.target.value) }} /></label>
                    <label>Puerto<input type="number" min="1" max="65535" value={Number.isNaN(port) ? '' : port} disabled={busy} onChange={(e) => { changeLan(); setPort(e.target.valueAsNumber) }} /></label></div>
                  <label>Clave compartida<input type="password" autoComplete="off" value={key} disabled={busy}
                    onChange={(e) => { changeLan(); setKey(e.target.value) }} /></label>
                  <button className="button" disabled={busy || probing || !host.trim() || key.length < 16 || !port} onClick={() => void diagnose()}><Radio size={15} />{probing ? 'Comprobando…' : 'Diagnosticar conexión'}</button>
                  {probeState && <p className="help danger-text" role="status">{probeState}</p>}
                  {pulse && <p className="help accent" role="status">{pulse.node.host} · RTT {fmt(pulse.rtt_ms, 2)} ms</p>}
                </div>}
                <button type="button" className="button primary run-button" onClick={() => void start(mode)}
                  disabled={busy || !prompt.trim() || !Number.isInteger(tokens) || tokens < 1 || tokens > 128 ||
                    (mode === 'localhost' && system?.local_worker !== 'ready') ||
                    (mode === 'lan' && (!host.trim() || key.length < 16 || !port))}>
                  {busy ? <Activity size={16} /> : <Play size={16} fill="currentColor" />} {busy ? 'Ejecutando…' : 'Ejecutar inferencia'}
                </button>
                {mode !== 'local' && <>
                  <div className="control-divider" />
                  <div className="field-row"><label className="field-label" htmlFor="delay">Retardo de red</label><span className="delay-value mono">{delay} ms</span></div>
                  <input id="delay" type="range" min={0} max={500} step={5} value={delay} onChange={(e) => setDelay(+e.target.value)} />
                  <div className="range-labels mono"><span>0 ms</span><span>500 ms</span></div>
                  <div className="control-actions">
                    <button className="button danger" disabled={stopping || (busy ? !header : !pulse)} onClick={() => void stop()}>
                      <Square size={13} />{stopping ? 'Deteniendo…' : 'Detener B'}
                    </button>
                    <button className="button" disabled={busy || !prompt.trim() || !(tokens >= 1 && tokens <= 128) || !pulse}
                      onClick={() => void start('compare')}><ArrowLeftRight size={14} />Comparar</button>
                  </div>
                </>}
              </>}
            </div>
          </aside>

          <Topology view={view} mode={visualMode} system={replay ? undefined : system}
            pulse={replay ? undefined : pulse} layer={layer} setLayer={setLayer}
            active={replay ? playing : busy} replay={replay} />
        </div>

        {view.comparison && <ComparisonPanel comparison={view.comparison} />}
        <div className="details-grid">
          <Output view={view} active={replay ? playing : busy} />
          <Inspector view={view} layer={layer} busy={busy} replay={replay} />
        </div>
        <Timeline events={events} replay={replay} />
        <footer className="footer"><Waypoints size={14} /><span>LLM X-Ray · Sistemas Operativos Distribuidos y en Red</span><span className="mono">{system?.revision.slice(0, 12) ?? 'SmolLM2'} / FP32</span></footer>
      </main>
      {presenting && <aside className="presentation-dock" aria-label="Salida del modelo en presentación">
        <div className="presentation-dock-head"><Activity size={18} /><strong>Salida del modelo</strong>
          {view.token && <span className="mono">{view.token.step + 1} tokens · último ID {view.token.id}</span>}
        </div>
        <p>{view.token?.text || 'Esperando el primer token.'}{(busy || playing) && view.token && <span className="text-cursor" />}</p>
      </aside>}
    </div>
  )
}
