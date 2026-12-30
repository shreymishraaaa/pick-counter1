import { useCallback, useEffect, useState } from 'react'
import { api, post } from './api'

const REASONS = {
  lost_at_line: 'disappeared from view at the line',
  low_confidence: 'low AI confidence', no_carrier_seen: 'no worker seen carrying it', lost_track_rejoined: 'lost from view and rejoined',
  ambiguous_identity: 'could be another bag', possible_duplicate: 'possible duplicate', origin_not_seen: 'start point not seen',
}
const TONE = { confirmed: 'text-ok', pending: 'text-warn', rejected: 'text-zinc-500' }
const Stat = ({ label, value, tone = '' }) => (
  <div className="panel !p-3"><div className="cap">{label}</div><div className={`text-3xl font-semibold tabular-nums ${tone}`}>{value ?? '–'}</div></div>)

// Shows the running delivery, or any saved one when `deliveryId` is given.
export default function Live({ live, deliveryId, onBack }) {
  const did = deliveryId || live?.delivery_id
  const isLive = !!live?.session_id && live?.delivery_id === did
  const [d, setD] = useState(null)
  const [dialog, setDialog] = useState(null)
  const [err, setErr] = useState('')
  const [me, setMe] = useState(localStorage.getItem('operator') || '')
  const load = useCallback(() => { if (did) api(`/deliveries/${did}`).then(setD).catch((e) => setErr(e.message)) }, [did])
  // While counting, the live numbers are newest; afterwards the saved ones are.
  const t = (isLive && live.active && live.totals) || d?.totals
  useEffect(load, [load, t?.loaded, t?.unloaded, t?.pending, live?.state, live?.camera, live?.active])
  if (!did) return <p className="panel text-zinc-400">No session yet. Open Setup to choose a video source and start counting.</p>
  if (!d || !t) return <p className="panel">{err || 'Loading…'}</p>

  const act = async (fn) => { setErr(''); try { await fn(); setDialog(null); load() } catch (e) { setErr(e.message) } }
  const needName = (fn) => (me.trim() ? act(fn) : setErr('Enter the operator name first'))
  const running = isLive && live.active, done = d.status === 'completed'
  // Look at real events only, so manual corrections cannot trigger the hint.
  const went = (dir) => d.events.filter((e) => e.session_id === d.sessions[0]?.id && e.direction === dir && e.status !== 'rejected').length
  const wrongWay = !done && ((d.operation === 'loading' && went('unloading') > went('loading')) || (d.operation === 'unloading' && went('loading') > went('unloading')))
  const lastPic = [...d.events].sort((a, b) => b.id - a.id).flatMap((e) => e.evidence).find((v) => v.kind === 'image')
  const tone = t.status === 'shortage' ? 'bg-bad' : t.status === 'excess' ? 'bg-warn' : 'bg-ok'
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        {onBack && <button className="btn" onClick={onBack}>Back to history</button>}
        <h2 className="text-xl font-semibold">{d.delivery_code}</h2>
        <span className="text-sm text-zinc-400">{[d.truck_number, d.supplier, d.bag_type, d.operation].filter(Boolean).join(' / ')}</span>
        <label className="ml-auto flex items-center gap-2 text-sm">Operator
          <input className="field !w-36" value={me} onChange={(e) => { setMe(e.target.value); localStorage.setItem('operator', e.target.value) }} /></label>
      </div>
      {(err || (isLive && live.error)) && <p role="alert" className="panel !border-bad text-bad">{err || live.error}</p>}
      {done && t.status === 'shortage' && <p role="alert" className="panel !border-bad text-bad font-semibold">Shortage detected: {t.missing} of {t.expected} bags missing.</p>}
      {done && t.status === 'excess' && <p className="panel !border-warn text-warn font-semibold">{t.extra} extra bags received.</p>}
      {done && t.status === 'matched' && <p className="panel !border-ok text-ok font-semibold">Quantity matches.</p>}
      {isLive && live.backend && live.backend !== 'custom' && (
        <p className="panel !border-warn text-warn text-sm">Using an untrained general model ({live.backend}). It misses many industrial sacks, so do not rely on these counts until a custom model is trained.</p>)}

      {!wrongWay && !done && d.operation === 'bidirectional' && went('unloading') + went('loading') > 0 && (
        <div className="panel flex flex-wrap items-center gap-3">
          <p className="text-sm grow">Latest session: {went('loading')} into the truck, {went('unloading')} out of the truck. If that is the wrong way round, swap the sides.</p>
          <button className="btn" onClick={() => act(() => post(`/sessions/${d.sessions[0].id}/swap`))}>Swap truck and warehouse</button>
        </div>)}
      {wrongWay && (
        <div role="alert" className="panel !border-warn flex flex-wrap items-center gap-3">
          <p className="text-warn text-sm grow">Bags are moving the opposite way to "{d.operation}". The truck side is probably set wrong on the picture.</p>
          <button className="btn btn-main" onClick={() => act(() => post(`/sessions/${d.sessions[0].id}/swap`))}>Swap truck and warehouse</button>
        </div>)}
      {isLive && live.backend === 'custom' && live.pilot && (
        <p className="panel !border-warn text-warn text-sm">Early model, trained on a few short clips. Expect missed bags on new scenes, so check the count.</p>)}

      <div className="grid xl:grid-cols-[1fr_380px] gap-4 items-start">
        <div className="space-y-3">
          {isLive && <div className="panel !p-0 overflow-hidden">
            {running || live.frame ? <img key={live.session_id} src={`/api/stream?s=${live.session_id}`} alt="Live camera with detections" className="w-full bg-black min-h-60 max-h-[75vh] object-contain" /> : <div className="aspect-video grid place-items-center">Preparing…</div>}
            <div className="flex flex-wrap gap-x-5 gap-y-1 p-3 text-sm tabular-nums">
              {live.state === 'finished' ? <span className="text-ok">Finished</span> : <><span className={live.camera === 'connected' ? 'text-ok' : 'text-warn'}>{live.total_frames ? 'Video' : 'Camera'} {live.camera}</span>
              <span>{live.state.replace('_', ' ')}</span></>}<span>{live.fps} FPS</span><span>{live.infer_ms} ms</span>
              <span>{live.persons} people</span><span>{live.bags} bags seen, {live.carried} carried</span>
              {live.total_frames > 0 && <span>frame {live.frame} of {live.total_frames}</span>}<span className="text-zinc-400">{live.device}</span>
            </div></div>}
          {!isLive && <div className="panel !p-0 overflow-hidden">
            {lastPic ? <img src={`/api/evidence/${lastPic.id}`} alt="Last counted bag" className="w-full bg-black min-h-60 max-h-[75vh] object-contain" />
              : <div className="aspect-video grid place-items-center text-zinc-400 text-sm">No picture was saved for this delivery.</div>}
            <p className="p-3 text-sm text-zinc-400">{lastPic ? 'Not running. This is the last counted bag.' : 'Not running.'} Open Setup to start counting.</p></div>}
          <div className="flex flex-wrap gap-2">
            {running && live.state !== 'paused' && <button className="btn" onClick={() => act(() => post('/control/pause'))}>Pause</button>}
            {running && live.state === 'paused' && <button className="btn btn-main" onClick={() => act(() => post('/control/resume'))}>Resume</button>}
            {running && <button className="btn btn-bad" onClick={() => act(() => post('/control/stop'))}>Stop</button>}
            {running && <button className="btn" onClick={() => act(() => post(`/display/${live.details ? 'clean' : 'details'}`))}>{live.details ? 'Hide details' : 'Show details'}</button>}
            {!done && <button className="btn" onClick={() => setDialog('fix')}>Manual correction</button>}
            {!done && <button className="btn btn-bad" onClick={() => setDialog('reset')}>Reset counts</button>}
            {!done && !running && <button className="btn btn-main" onClick={() => setDialog('complete')}>Complete delivery</button>}
            <a className="btn" href={`/api/reports/deliveries/${did}.csv`}>Export CSV</a>
          </div>
        </div>
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <Stat label="Unloaded (truck to warehouse)" value={t.unloaded} tone="text-ok" /><Stat label="Loaded (warehouse to truck)" value={t.loaded} tone="text-ok" />
            <Stat label="Expected" value={t.expected} />
            {done ? <Stat label="Missing" value={t.missing} tone={t.missing ? 'text-bad' : ''} /> : <Stat label="Remaining" value={t.remaining} />}
            {d.operation === 'bidirectional' ? <Stat label="Total moved (both ways)" value={t.moved} /> : <Stat label="Net transferred" value={t.net} />}<Stat label="Extra" value={t.extra} tone={t.extra ? 'text-warn' : ''} />
          </div>
          <div className="panel !p-3">
            <div className="flex justify-between text-sm mb-2"><span>Completion</span><b className="tabular-nums">{t.completion}%</b></div>
            <div className="h-3 bg-base rounded overflow-hidden" role="progressbar" aria-valuenow={t.completion} aria-valuemin="0" aria-valuemax="100"><div className={`h-full ${tone}`} style={{ width: `${Math.min(t.completion, 100)}%` }} /></div>
          </div>
        </div>
      </div>

      <div className="grid lg:grid-cols-2 gap-4 items-start">
        <section className="panel">
          <h3 className="font-semibold mb-2">Counting events {t.pending > 0 && <span className="text-warn">({t.pending} need review)</span>}</h3>
          {d.events.length === 0 && <p className="text-sm text-zinc-400">No bag has crossed yet.</p>}
          <ul className="divide-y divide-edge max-h-96 overflow-auto">
            {[...d.events].sort((a, b) => (b.status === 'pending') - (a.status === 'pending')).map((e) => (
              <li key={e.id} className="py-2 flex gap-3 text-sm">
                {e.evidence.filter((v) => v.kind === 'image').map((v) => <a key={v.id} href={`/api/evidence/${v.id}`} target="_blank" rel="noreferrer"><img src={`/api/evidence/${v.id}`} alt={`Evidence for event ${e.id}`} className="w-24 rounded" loading="lazy" /></a>)}
                <div className="grow">
                  <div><b>{e.direction}</b> <span className={TONE[e.status]}>{e.status}</span></div>
                  <div className="cap">bag {e.bag_id}, {new Date(e.created_at).toLocaleTimeString()}, confidence {(e.confidence * 100).toFixed(0)}%</div>
                  {e.reasons.length > 0 && <div className="cap">Why: {e.reasons.map((r) => REASONS[r] || r).join(', ')}</div>}
                  {e.evidence.filter((v) => v.kind === 'clip').map((v) => <a key={v.id} className="underline cap" href={`/api/evidence/${v.id}`} target="_blank" rel="noreferrer">Watch clip</a>)}
                </div>
                {e.status === 'pending' && !done && <div className="flex flex-col gap-1">
                  <button className="btn !py-1" onClick={() => needName(() => post(`/events/${e.id}/review`, { approve: true, operator: me }))}>Count it</button>
                  <button className="btn !py-1" onClick={() => needName(() => post(`/events/${e.id}/review`, { approve: false, operator: me }))}>Reject</button></div>}
              </li>))}
          </ul>
        </section>
        <section className="panel">
          <h3 className="font-semibold mb-2">Corrections and alerts</h3>
          {!d.corrections.length && !d.alerts.length && <p className="text-sm text-zinc-400">Nothing recorded.</p>}
          <ul className="divide-y divide-edge text-sm max-h-96 overflow-auto">
            {d.corrections.map((c) => <li key={`c${c.id}`} className="py-2"><b className="tabular-nums">{c.delta > 0 ? '+' : ''}{c.delta}</b> {c.direction} ({c.kind}) by {c.operator}: {c.reason}<div className="cap">{new Date(c.created_at).toLocaleString()}</div></li>)}
            {d.alerts.map((a) => <li key={`a${a.id}`} className={`py-2 ${a.level === 'critical' ? 'text-bad' : a.level === 'warning' ? 'text-warn' : ''}`}>{a.message}<div className="cap">{new Date(a.created_at).toLocaleString()}</div></li>)}
          </ul>
        </section>
      </div>

      {dialog && (
        <div className="fixed inset-0 bg-black/70 grid place-items-center p-4 z-10" onKeyDown={(e) => e.key === 'Escape' && setDialog(null)}>
          <form role="dialog" aria-modal="true" className="panel w-full max-w-md space-y-3" onSubmit={(e) => {
            e.preventDefault(); const v = Object.fromEntries(new FormData(e.target))
            if (dialog === 'complete') act(() => post(`/deliveries/${did}/complete`))
            else if (dialog === 'reset') needName(() => post(`/deliveries/${did}/reset`, { confirm: true, reason: v.reason, operator: me }))
            else needName(() => post(`/deliveries/${did}/corrections`, { direction: v.direction, delta: +v.delta, reason: v.reason, operator: me }))
          }}>
            <h3 className="text-lg font-semibold">{{ fix: 'Manual correction', reset: 'Reset all counts to zero?', complete: 'Complete this delivery?' }[dialog]}</h3>
            {dialog === 'complete' && <p className="text-sm">Expected {t.expected}, counted {t.moved}{d.operation === 'bidirectional' ? ' (loaded and unloaded together)' : ''}. {t.pending > 0 && <span className="text-warn">{t.pending} events still need review and are not counted. </span>}You cannot reopen it.</p>}
            {dialog === 'reset' && <p className="text-sm">Events and evidence stay in the history. The reset is recorded.</p>}
            {dialog === 'fix' && <><label className="block"><span className="cap">Direction</span><select className="field" name="direction" defaultValue={d.operation === 'loading' ? 'loading' : 'unloading'}><option value="unloading">Unloading</option><option value="loading">Loading</option></select></label>
              <label className="block"><span className="cap">Change (use a minus sign to subtract)</span><input className="field" name="delta" type="number" required autoFocus /></label></>}
            {dialog !== 'complete' && <label className="block"><span className="cap">Reason</span><input className="field" name="reason" minLength={3} required /></label>}
            {err && <p className="text-bad text-sm" role="alert">{err}</p>}
            <div className="flex justify-end gap-2"><button type="button" className="btn" onClick={() => setDialog(null)}>Cancel</button>
              <button className={`btn ${dialog === 'reset' ? 'btn-bad' : 'btn-main'}`}>{{ fix: 'Save correction', reset: 'Reset counts', complete: 'Complete delivery' }[dialog]}</button></div>
          </form>
        </div>)}
    </div>
  )
}
