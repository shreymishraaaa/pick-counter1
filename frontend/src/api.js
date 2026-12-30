import { useEffect, useState } from 'react'

// Every server call goes through here, so errors look the same everywhere.
export async function api(path, { method = 'GET', body } = {}) {
  const form = body instanceof FormData
  const r = await fetch('/api' + path, {
    method,
    headers: body && !form ? { 'Content-Type': 'application/json' } : undefined,
    body: form ? body : body && JSON.stringify(body),
  })
  if (!r.ok) {
    const e = await r.json().catch(() => ({}))
    throw new Error(Array.isArray(e.detail) ? e.detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join('; ') : e.detail || `Request failed (${r.status})`)
  }
  return r.json()
}
export const post = (path, body) => api(path, { method: 'POST', body })

// Live numbers; reconnects by itself if the server restarts.
export function useLive() {
  const [live, setLive] = useState(null)
  const [online, setOnline] = useState(false)
  useEffect(() => {
    let ws, timer, closed = false
    const open = () => {
      ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`)
      ws.onopen = () => setOnline(true)
      ws.onmessage = (m) => setLive(JSON.parse(m.data))
      ws.onclose = () => { setOnline(false); if (!closed) timer = setTimeout(open, 1500) }
    }
    open()
    return () => { closed = true; clearTimeout(timer); ws.close() }
  }, [])
  return { live, online }
}
