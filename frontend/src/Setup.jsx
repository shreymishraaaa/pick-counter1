import { useEffect, useState } from 'react'
import { api, post } from './api'
import LayoutEditor from './LayoutEditor'

const KINDS = { file: 'Video file', camera: 'Camera', rtsp: 'CCTV / IP camera', stream: 'Stream address' }

export default function Setup({ onStarted, active }) {
  const [cams, setCams] = useState([])
  const [cam, setCam] = useState(null)
  const [kind, setKind] = useState('file')
  const [uri, setUri] = useState('')
  const [devices, setDevices] = useState(null)
  const [open, setOpen] = useState([])
  const [did, setDid] = useState('')
  const [broken, setBroken] = useState([])
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState('')
  const [stamp, setStamp] = useState(Date.now())

  const load = async () => {
    const [c, d, i] = await Promise.all([api('/cameras'), api('/deliveries'), api('/sessions/interrupted')])
    setCams(c); setOpen(d.filter((x) => x.status === 'open')); setBroken(i)
  }
  useEffect(() => { load().catch((e) => setErr(e.message)) }, [])
  const run = (label, fn) => async (e) => {
    e?.preventDefault?.(); setErr(''); setBusy(label)
    try { await fn(e) } catch (x) { setErr(x.message) } finally { setBusy('') }
  }
  const pick = (c) => { setCam(c); setStamp(Date.now()) }
  const findCameras = () => { setDevices(null); api('/devices').then(setDevices).catch((e) => { setDevices([]); setErr(e.message) }) }
  const choose = (k) => { setKind(k); setUri(''); setErr(''); if (k === 'camera') findCameras() }
  const useCamera = (d) => run('source', async () => {
    const c = await post('/cameras', { kind: 'webcam', uri: String(d.index), name: d.name })
    await load(); pick(c)
  })()
  const remove = run('remove', async () => { if (!window.confirm(`Remove ${cam.name} from this app?`)) return; await api(`/cameras/${cam.id}`, { method: 'DELETE' }); setCam(null); await load() })
  const addSource = run('source', async (e) => {
    let c
    if (kind === 'file') {
      const f = new FormData(); f.append('file', e.target.elements.file.files[0]); c = await post('/upload', f)
    } else {
      c = await post('/cameras', { kind, uri: uri.trim(), name: `${KINDS[kind]} ${uri.trim().replace(/^\w+:\/\//, '').replace(/^.*@/, '').split('/')[0]}` })
    }
    await load(); pick(c)
  })
  // One button: saves the new delivery (if any) and starts counting.
  const start = run('start', async (e) => {
    let id = did
    if (!id) {
      const v = Object.fromEntries(new FormData(e.target))
      const d = await post('/deliveries', { ...v, expected: +v.expected, scheduled_at: v.scheduled_at ? new Date(v.scheduled_at).toISOString() : null })
      id = String(d.id)
      await load(); setDid(id) // if starting fails, the saved delivery stays selected
    }
    await post('/sessions', { delivery_id: +id, camera_id: cam.id }); onStarted()
  })
  const chosen = open.find((d) => String(d.id) === did)
  const todo = active ? 'A session is already running. Stop it on the Live page first.' : !cam ? 'First add or choose a video source.' : !cam.layout ? 'First draw the counting line: click two points on the picture.' : ''

  return (
    <div className="space-y-4">
      {err && <p role="alert" className="panel !border-bad text-bad">{err}</p>}
      {broken.length > 0 && (
        <section className="panel !border-warn">
          <h2 className="font-semibold mb-2">Interrupted sessions</h2>
          {broken.map((s) => (
            <div key={s.id} className="flex flex-wrap items-center gap-3 py-1 text-sm">
              <span className="grow">{s.delivery_code} on {s.camera}, stopped at frame {s.last_frame}. Saved counts are kept.</span>
              <button className="btn" disabled={active || !!busy} onClick={run('recover', async () => { await post(`/sessions/${s.id}/recover`); onStarted() })}>Continue session</button>
            </div>))}
        </section>)}
      <div className="grid lg:grid-cols-[1fr_340px] gap-4 items-start">
        <section className="panel space-y-3">
          <h2 className="font-semibold">1. Video source and counting layout</h2>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Source type">
            {Object.entries(KINDS).map(([k, v]) => <button key={k} type="button" className={`btn ${kind === k ? '!border-warn' : ''}`} aria-pressed={kind === k} onClick={() => choose(k)}>{v}</button>)}
          </div>
          {kind === 'camera' ? (
            <div className="space-y-2">
              {devices === null && <p className="text-sm text-zinc-400">Looking for cameras…</p>}
              {devices?.length === 0 && <p className="text-sm text-warn">No camera found. Connect one, then press Search again.</p>}
              {devices?.map((d) => (
                <div key={d.index} className="flex items-center gap-3 border border-edge rounded p-3"><span className="grow">{d.name}</span>
                  <button type="button" className="btn btn-main" disabled={!!busy || active} onClick={() => useCamera(d)}>{busy === 'source' ? 'Opening…' : 'Use this camera'}</button></div>))}
              <div className="flex items-center gap-3"><button type="button" className="btn" onClick={findCameras}>Search again</button>
                <span className="cap">{active ? 'Stop the running session on the Live page to use a camera.' : 'Built-in, USB and nearby iPhone cameras appear here.'}</span></div>
            </div>
          ) : (
            <form className="flex flex-wrap gap-2" onSubmit={addSource}>
              {kind === 'file' && <input className="field !w-auto grow" name="file" type="file" accept=".mp4,.mov,.avi" aria-label="Video file" required />}
              {kind !== 'file' && <input key={kind} className="field !w-auto grow" value={uri} onChange={(e) => setUri(e.target.value)} required aria-label="Address"
                placeholder={kind === 'rtsp' ? 'rtsp://user:password@192.168.1.10/stream' : 'http://192.168.1.20:8080/video'} />}
              <button className="btn" disabled={!!busy}>{busy === 'source' ? 'Connecting…' : kind === 'file' ? 'Add source' : 'Connect'}</button>
              {kind === 'stream' && <p className="cap w-full">For direct video streams, such as a phone camera app. YouTube and other web pages do not work.</p>}
            </form>)}
          {cams.length > 0 && (
            <select className="field" aria-label="Choose a source" value={cam?.id || ''} onChange={(e) => pick(cams.find((c) => c.id === +e.target.value))}>
              <option value="" disabled>Choose a source</option>
              {cams.map((c) => <option key={c.id} value={c.id}>{c.name}{c.layout ? '' : ' (no line yet)'}</option>)}
            </select>)}
          {cam && <div className="flex flex-wrap gap-2">
            {cam.kind !== 'file' && <button type="button" className="btn" onClick={() => setStamp(Date.now())}>Take new picture</button>}
            <button type="button" className="btn" disabled={!!busy || active} onClick={remove}>Remove this source</button></div>}
          {cam ? <LayoutEditor key={`${cam.id}-${stamp}`} camera={cam} imageUrl={`/api/cameras/${cam.id}/frame?t=${stamp}`}
            onSaved={(c) => { setCam(c); setCams((l) => l.map((x) => (x.id === c.id ? c : x))) }} />
            : <p className="text-sm text-zinc-400">Add or choose a source to draw the counting line.</p>}
        </section>
        <section className="panel space-y-3">
          <h2 className="font-semibold">2. Delivery</h2>
          <form className="space-y-2" onSubmit={start}>
            {open.length > 0 && (
              <label className="block"><span className="cap">Delivery</span><select className="field" value={did} onChange={(e) => { setDid(e.target.value); setErr('') }}>
                <option value="">New delivery</option>
                {open.map((d) => <option key={d.id} value={d.id}>Continue {d.delivery_code}</option>)}
              </select></label>)}
            {chosen && <p className="text-sm py-1">{chosen.delivery_code}: {chosen.expected} bags expected, {chosen.operation}. So far {chosen.totals.loaded} loaded, {chosen.totals.unloaded} unloaded. New counts are added to these.</p>}
            {!did && <>
            {[['delivery_code', 'Delivery ID', true], ['truck_number', 'Truck number'], ['supplier', 'Supplier name'], ['bag_type', 'Bag type']].map(([n, l, r]) => (
              <label key={n} className="block"><span className="cap">{l}</span><input className="field" name={n} required={!!r} list={n === 'bag_type' ? 'types' : undefined} /></label>))}
            <datalist id="types">{['Cement', 'Rice', 'Fertilizer', 'Wheat', 'Industrial packaging'].map((t) => <option key={t}>{t}</option>)}</datalist>
            <label className="block"><span className="cap">Expected quantity (for both directions: loaded + unloaded)</span><input className="field" name="expected" type="number" min="1" required /></label>
            <label className="block"><span className="cap">Operation</span><select className="field" name="operation"><option value="bidirectional">Both directions</option><option value="unloading">Unloading (truck to warehouse)</option><option value="loading">Loading (warehouse to truck)</option></select></label>
            <label className="block"><span className="cap">Date and time</span><input className="field" name="scheduled_at" type="datetime-local" /></label>
            </>}
            <button className="btn btn-main w-full" disabled={!!todo || !!busy}>{busy === 'start' ? 'Starting…' : 'Start counting'}</button>
            {err && <p role="alert" className="text-bad text-sm">{err}</p>}
            {todo && <p className="text-warn text-sm">{todo}</p>}
          </form>
        </section>
      </div>
    </div>
  )
}
