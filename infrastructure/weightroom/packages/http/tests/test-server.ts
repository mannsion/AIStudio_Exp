/** A tiny local Bun.serve fixture server for http package tests. No real network use. */
export function startServer(handler: (req: Request) => Response | Promise<Response>) {
  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: handler })
  return {
    port: server.port!,
    origin: `http://127.0.0.1:${server.port}`,
    close: () => server.stop(true),
  }
}
