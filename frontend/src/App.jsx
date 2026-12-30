import { useEffect, useState } from 'react'
import { api, useLive } from './api'
import Live from './Live'
import Setup from './Setup'

function History({ onOpen }) {
  const [list, setList] = useState(null)
  const [err, setErr] = useState('')
  useEffect(() => { api('/deliveries').then(setList).catch((e) => setErr(e.message)) }, [])
  if (!list) return <p className="panel">{err || 'Loading…'}</p>
  return (
    <section className="panel overflow-x-auto">
      <div className="flex justify-between items-center mb-3"><h2 className="font-semibold">Delivery history</h2><a className="btn" href="/api/reports/deliveries.csv">Export all as CSV</a></div>
      {list.length === 0 ? <p className="text-sm text-zinc-400">No deliveries yet.</p> :
        <table className="w-full text-sm text-left tabular-nums"><thead className="cap"><tr>{['Delivery', 'Truck', 'Supplier', 'Expected', 'Loaded', 'Unloaded', 'Completion', 'Status', ''].map((h) => <th key={h} className="py-2 pr-4 font-normal">{h}</th>)}</tr></thead>
          <tbody>{list.map(({ totals: t, ...d }) => (
            <tr key={d.id} className="border-t border-edge"><td className="py-2 pr-4 font-medium">{d.delivery_code}</td><td className="pr-4">{d.truck_number}</td><td className="pr-4">{d.supplier}</td><td className="pr-4">{t.expected}</td><td className="pr-4">{t.loaded}</td><td className="pr-4">{t.unloaded}</td><td className="pr-4">{t.completion}%</td>
              <td className={`pr-4 ${{ shortage: 'text-bad', excess: 'text-warn', matched: 'text-ok' }[t.status] || ''}`}>{t.status === 'shortage' ? `${t.missing} missing` : t.status === 'excess' ? `${t.extra} extra` : t.status.replace('_', ' ')}</td>
              <td><button className="btn !py-1" onClick={() => onOpen(d.id)}>Open</button></td></tr>))}</tbody></table>}
    </section>)
}

export default function App() {
  const { live, online } = useLive()
  const [tab, setTab] = useState('live')
  const [opened, setOpened] = useState(null)
  const [last, setLast] = useState(null)
  // After a restart no session is loaded: show the newest delivery, not an empty page.
  useEffect(() => { if (online && live && !live.session_id) api('/deliveries').then((l) => setLast(l[0]?.id ?? null)).catch(() => {}) }, [online, live?.session_id, tab])
  return (
    <div className="max-w-[1500px] mx-auto p-4 space-y-4">
      <header className="flex flex-wrap items-center gap-3">
        <h1 className="text-lg font-bold mr-4">Bag counter</h1>
        <nav className="flex gap-2">{[['live', 'Live'], ['setup', 'Setup'], ['history', 'History']].map(([k, l]) => (
          <button key={k} className={`btn ${tab === k ? '!border-warn' : ''}`} aria-current={tab === k ? 'page' : undefined} onClick={() => { setTab(k); setOpened(null) }}>{l}</button>))}</nav>
        <span className={`ml-auto text-sm ${online ? 'text-ok' : 'text-bad'}`}>{online ? 'Server connected' : 'Server offline, retrying'}</span>
      </header>
      {tab === 'live' && <Live live={live} deliveryId={live?.session_id ? undefined : last} />}
      {tab === 'setup' && <Setup active={!!live?.active} onStarted={() => setTab('live')} />}
      {tab === 'history' && (opened ? <Live live={live} deliveryId={opened} onBack={() => setOpened(null)} /> : <History onOpen={setOpened} />)}
    </div>
  )
}
