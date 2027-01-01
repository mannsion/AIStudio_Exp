import { parseAgentAsk, parseAgentCompactRequest, parseAgentModelAsk, parseAgentTurnSubmit, type AgentActivity } from '../../contracts/agents.ts'
import { ToolProviderError } from './provider-rpc.ts'
import { TurnRequestError, type TurnHost } from './turns.ts'

/** The `/agents/turns`, `/agents/sessions`, `/agents/compact` and `/agents/ask` routes (contracts/agents.ts); null when the path is not one of them. */
export async function handleTurnRoute(turns: TurnHost, request: Request, url: URL): Promise<Response | null> {
  const parts = url.pathname.split('/').filter(Boolean)
  if (parts[0] !== 'agents' || !['turns', 'sessions', 'compact', 'ask'].includes(parts[1] ?? '')) return null
  const json = (value: unknown, status = 200) => Response.json(value, { status })
  const failure = (status: number, code: string, message: string) => json({ error: { code, message } }, status)
  const body = async () => { try { return await request.json() as Record<string, unknown> } catch { throw new TurnRequestError(400, 'Expected a JSON body.') } }
  const workspaceOf = (value: unknown) => {
    if (typeof value !== 'string' || !value) throw new TurnRequestError(400, 'A workspace id is required.')
    return value
  }
  try {
    if (parts.length === 2 && parts[1] === 'turns' && request.method === 'POST') return json(turns.submit(parseAgentTurnSubmit(await body())))
    if (parts.length === 2 && parts[1] === 'ask' && request.method === 'POST') return json({ text: await turns.askModel(parseAgentModelAsk(await body()), request.signal) })
    if (parts.length === 2 && parts[1] === 'sessions' && request.method === 'GET') return json(turns.sessions(workspaceOf(url.searchParams.get('workspace'))))
    if (parts.length === 2 && parts[1] === 'compact' && request.method === 'POST') return json({ compacted: await turns.compact(parseAgentCompactRequest(await body())) })
    if (parts.length === 4 && parts[1] === 'sessions' && parts[3] === 'cancel' && request.method === 'POST') {
      return json(await turns.cancelSession(workspaceOf((await body()).workspaceId), decodeURIComponent(parts[2])))
    }
    if (parts.length === 4 && parts[1] === 'turns' && parts[3] === 'cancel' && request.method === 'POST') {
      return json(await turns.cancelTurn(workspaceOf((await body()).workspaceId), decodeURIComponent(parts[2])))
    }
    if (parts.length === 4 && parts[1] === 'turns' && parts[3] === 'activity' && request.method === 'POST') {
      const input = await body()
      return json({ ok: turns.activity(workspaceOf(input.workspaceId), decodeURIComponent(parts[2]), input.activity as AgentActivity[]) })
    }
    if (parts.length === 4 && parts[1] === 'turns' && parts[3] === 'ask' && request.method === 'POST') {
      return json({ text: await turns.ask(decodeURIComponent(parts[2]), parseAgentAsk(await body())) })
    }
    if (parts.length === 4 && parts[1] === 'turns' && parts[3] === 'steer' && request.method === 'POST') {
      const input = await body()
      if (typeof input.text !== 'string') throw new TurnRequestError(400, 'A message is required.')
      return json({ ok: turns.steer(workspaceOf(input.workspaceId), decodeURIComponent(parts[2]), input.text) })
    }
    return failure(404, 'not_found', 'Not found.')
  } catch (error) {
    if (error instanceof TurnRequestError || error instanceof ToolProviderError) return failure(error.status === 409 ? 409 : error.status >= 500 ? 502 : error.status, error.status === 409 ? 'cancelled' : 'bad_request', error.message)
    if (error instanceof Error) return failure(400, 'bad_request', error.message)
    throw error
  }
}
