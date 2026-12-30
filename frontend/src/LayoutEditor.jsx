import { useEffect, useState } from 'react'
import { api } from './api'

const TOOLS = { line: 'Counting line', zone_a: 'Zone A (truck)', zone_b: 'Zone B (warehouse)' }

// Draw a line or two zones with the mouse. Points are stored as fractions.
export default function LayoutEditor({ camera, imageUrl, onSaved }) {
  const [type, setType] = useState('line')
  const [tool, setTool] = useState('line')
  const [shape, setShape] = useState({ line: [], zone_a: [], zone_b: [], flip: false })
  const [msg, setMsg] = useState('')
  const [bad, setBad] = useState('')

  useEffect(() => {
    const l = camera.layout
    setShape({ line: l?.line || [], zone_a: l?.zone_a || [], zone_b: l?.zone_b || [], flip: !!l?.flip })
    setType(l?.type || 'line'); setTool(l?.type === 'zones' ? 'zone_a' : 'line'); setMsg(''); setBad('')
  }, [camera.id])

  const add = (e) => {
    const r = e.currentTarget.getBoundingClientRect()
    const p = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height].map((v) => +v.toFixed(4))
    if (tool === 'line' && shape.line.length === 1 && Math.hypot(p[0] - shape.line[0][0], p[1] - shape.line[0][1]) < 0.03) return // double click
    const next = { ...shape, [tool]: tool === 'line' && shape.line.length >= 2 ? [p] : [...shape[tool], p] }
    setShape(next)
    if (tool === 'line' && next.line.length === 2) save(next) // a finished line saves itself
    else setMsg(tool === 'line' ? 'Now click the second point' : '')
  }
  const ready = type === 'line' ? shape.line.length === 2 : shape.zone_a.length > 2 && shape.zone_b.length > 2
  const save = async (shape) => {
    try {
      const layout = type === 'line' ? { type, line: shape.line, flip: shape.flip } : { type, zone_a: shape.zone_a, zone_b: shape.zone_b }
      onSaved(await api(`/cameras/${camera.id}/layout`, { method: 'PUT', body: layout })); setMsg(type === 'line' ? 'Line saved' : 'Zones saved')
    } catch (e) { setMsg(e.message) }
  }
  const str = (pts) => pts.map((p) => `${p[0] * 100},${p[1] * 100}`).join(' ')
  let sides = null
  if (type === 'line' && shape.line.length === 2) {
    const [[x1, y1], [x2, y2]] = shape.line, m = [(x1 + x2) / 2, (y1 + y2) / 2]
    const n = Math.hypot(x2 - x1, y2 - y1) || 1, k = (shape.flip ? -1 : 1) * 0.07
    const d = [((y2 - y1) / n) * k, (-(x2 - x1) / n) * k]
    sides = { A: [m[0] + d[0], m[1] + d[1]], B: [m[0] - d[0], m[1] - d[1]] }
  }
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-2 items-center">
        <select className="field !w-auto" aria-label="Counting method" value={type}
          onChange={(e) => { setType(e.target.value); setTool(e.target.value === 'line' ? 'line' : 'zone_a') }}>
          <option value="line">Line crossing</option><option value="zones">Two zones</option>
        </select>
        {type === 'zones' && ['zone_a', 'zone_b'].map((t) => (
          <button key={t} className={`btn ${tool === t ? '!border-warn' : ''}`} aria-pressed={tool === t} onClick={() => setTool(t)}>{TOOLS[t]}</button>))}
        {type === 'line' && <button className="btn" onClick={() => { const next = { ...shape, flip: !shape.flip }; setShape(next); if (next.line.length === 2) save(next) }}>Swap sides</button>}
        <button className="btn" onClick={() => setShape((s) => ({ ...s, [tool]: s[tool].slice(0, -1) }))}>Undo point</button>
        <button className="btn" onClick={() => setShape((s) => ({ ...s, [tool]: [] }))}>Clear</button>
        <button className="btn btn-main" disabled={!ready} onClick={() => save(shape)}>Save layout</button>
        <span className="text-sm text-zinc-300" role="status">{msg}</span>
      </div>
      <p className="cap">{type === 'line' ? 'Click two points on the picture. The line saves itself. If TRUCK is on the wrong side, press Swap sides.' : `Click at least three corners for each zone. Now drawing: ${TOOLS[tool]}.`} Truck to warehouse counts as unloading, warehouse to truck as loading.</p>
      <div className="relative w-fit mx-auto cursor-crosshair select-none" onClick={add}>
        {bad ? <div className="aspect-video p-6 grid place-items-center border border-edge text-bad text-sm">{bad}</div>
          : <img src={imageUrl} alt="Camera view" className="block max-w-full max-h-[75vh]" draggable={false} onError={() => fetch(imageUrl).then(async (r) => setBad(r.ok ? 'The picture could not be shown.' : (await r.json()).detail)).catch(() => setBad('The server did not answer.'))} />}
        <svg className="absolute inset-0 w-full h-full" viewBox="0 0 100 100" preserveAspectRatio="none">
          {type === 'zones' && <>
            <polygon points={str(shape.zone_a)} fill="#3c9be644" stroke="#3c9be6" strokeWidth="2" vectorEffect="non-scaling-stroke" />
            <polygon points={str(shape.zone_b)} fill="#3ecf6e44" stroke="#3ecf6e" strokeWidth="2" vectorEffect="non-scaling-stroke" /></>}
          {type === 'line' && <polyline points={str(shape.line)} stroke="#f5c518" strokeWidth="3" vectorEffect="non-scaling-stroke" />}
        </svg>
        {(type === 'line' ? shape.line : [...shape.zone_a, ...shape.zone_b]).map((p, i) => (
          <i key={i} className="absolute size-2.5 -m-1.25 rounded-full bg-white border border-black pointer-events-none" style={{ left: `${p[0] * 100}%`, top: `${p[1] * 100}%` }} />))}
        {sides && Object.entries(sides).map(([k, p]) => (
          <b key={k} className="absolute -translate-1/2 bg-base px-1.5 rounded text-xs text-warn pointer-events-none" style={{ left: `${p[0] * 100}%`, top: `${p[1] * 100}%` }}>{k === 'A' ? 'TRUCK' : 'WAREHOUSE'}</b>))}
      </div>
    </div>
  )
}
