import { test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { chromium } from 'playwright-core'
import { createServer } from '../server/main.ts'
import { createUrlPolicy } from '../server/policy.ts'
import { decodeBingUrl, parseBingResults, parseDuckDuckGoResults, searchEngines, type SearchEngine } from '../server/search.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function assertEquals(actual: unknown, expected: unknown, message?: string) {
  const a = JSON.stringify(actual)
  const e = JSON.stringify(expected)
  assert(a === e, message ?? `expected ${e}, got ${a}`)
}

/** Starts any Bun request handler on a real 127.0.0.1 port. */
function serve(handler: (request: Request) => Response | Promise<Response>) {
  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: handler })
  return { url: `http://127.0.0.1:${server.port}`, close: () => server.stop(true) }
}

// --- a Chromium availability probe: tests that need a real browser are skipped (not failed)
// when none is installed. Prefers BROWSER_CHROMIUM_PATH (the host's own Chromium) and falls
// back to whatever Playwright would normally launch (the container's bundled browser).
const LAUNCH_OPTIONS = {
  headless: true as const,
  args: ['--no-sandbox'],
  ...(process.env.BROWSER_CHROMIUM_PATH ? { executablePath: process.env.BROWSER_CHROMIUM_PATH } : {}),
}

async function probeChromium(): Promise<boolean> {
  try {
    const browser = await chromium.launch(LAUNCH_OPTIONS)
    await browser.close()
    return true
  } catch {
    return false
  }
}

const chromiumAvailable = await probeChromium()

// --- a small docs-like fixture site -----------------------------------------------------------

const HOME_PAGE = `<!doctype html>
<html>
<head><title>Fixture Docs</title></head>
<body>
  <nav><a href="/second">Nav link (should be dropped: main is present)</a></nav>
  <header>Site header (should be dropped: main is present)</header>
  <main>
    <h1>Fixture Docs</h1>
    <h2>Getting started</h2>
    <p>This is the <code>main</code> content of the fixture page.</p>
    <pre><code class="language-ts">const answer = 42;
console.log(answer);</code></pre>
    <table>
      <tr><th>Name</th><th>Kind</th></tr>
      <tr><td>alpha</td><td>first</td></tr>
      <tr><td>beta</td><td>second</td></tr>
    </table>
    <p>See the <a href="/second">second page</a> for more.</p>
    <form action="/search-result" method="get">
      <input type="text" name="q" placeholder="Search fixture" />
      <button type="submit">Go</button>
    </form>
  </main>
  <footer>Site footer (should be dropped: main is present)</footer>
</body>
</html>`

const SECOND_PAGE = `<!doctype html>
<html>
<head><title>Second Page</title></head>
<body>
  <main>
    <h1>Second page</h1>
    <p>You arrived here by following a link. <a href="/">Back home</a>.</p>
  </main>
</body>
</html>`

function searchResultPage(q: string): string {
  return `<!doctype html>
<html>
<head><title>Search result</title></head>
<body><main><h1>Search result</h1><p>You searched for: ${q}</p></main></body>
</html>`
}

const BLOCKED_SUBRESOURCE_PAGE = `<!doctype html>
<html>
<head><title>Has a blocked subresource</title></head>
<body>
  <main>
    <h1>Has a blocked subresource</h1>
    <p>Loads a script from a private address that the policy must abort.</p>
    <script src="http://10.0.0.1/evil.js"></script>
  </main>
</body>
</html>`

function fixtureSite() {
  return serve((request) => {
    const url = new URL(request.url)
    if (url.pathname === '/') return new Response(HOME_PAGE, { headers: { 'content-type': 'text/html' } })
    if (url.pathname === '/second') return new Response(SECOND_PAGE, { headers: { 'content-type': 'text/html' } })
    if (url.pathname === '/search-result') {
      return new Response(searchResultPage(url.searchParams.get('q') ?? ''), { headers: { 'content-type': 'text/html' } })
    }
    if (url.pathname === '/challenge') return new Response('<html><head><title>Just a moment...</title></head><body><div id="challenge-form">Checking your browser</div></body></html>', { status: 403, headers: { 'content-type': 'text/html' } })
    if (url.pathname === '/form-with-captcha') {
      return new Response(`<html><head><title>Contact</title></head><body><main><h1>Docs with a contact form</h1>${'<p>Real documentation text that goes on for a while. </p>'.repeat(80)}<div class="g-recaptcha"></div></main></body></html>`, { headers: { 'content-type': 'text/html' } })
    }
    if (url.pathname === '/user-agent') return new Response(`<html><head><title>UA</title></head><body><main><p>${request.headers.get('user-agent')}</p></main></body></html>`, { headers: { 'content-type': 'text/html' } })
    if (url.pathname === '/engine-refuses') return new Response('<html><body>Please verify you are human.</body></html>', { status: 403, headers: { 'content-type': 'text/html' } })
    if (url.pathname === '/engine-results') return new Response(bingPage(url.searchParams.get('q') ?? '', 'https://docs.example/serve'), { headers: { 'content-type': 'text/html' } })
    if (url.pathname === '/blocked-subresource') {
      return new Response(BLOCKED_SUBRESOURCE_PAGE, { headers: { 'content-type': 'text/html' } })
    }
    return new Response('not found', { status: 404 })
  })
}

/** A Bing-style results page: one ad, then organic results whose links are wrapped in bing.com/ck/a redirects. */
function bingLink(target: string): string {
  const encoded = btoa(target).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
  return `https://www.bing.com/ck/a?!&amp;&amp;p=abc&amp;ptn=3&amp;u=a1${encoded}&amp;ntb=1`
}
function bingPage(query: string, ...targets: string[]): string {
  return `<html><body><ol id="b_results">
<li class="b_ad"><h2><a href="https://ads.example/">Sponsored thing</a></h2><p>An ad.</p></li>
${targets.map((target, i) => `<li class="b_algo" data-id=""><div class="b_tpcn">site</div><h2 class=""><a href="${bingLink(target)}" h="ID=SERP">Result ${i + 1} for <strong>${query}</strong></a></h2><div class="b_caption"><p class="b_lineclamp2">Snippet &amp; text ${i + 1}.</p></div></li>`).join('\n')}
</ol></body></html>`
}

async function withTestServer(
  options: { maxSessions?: number; searchEngines?: (fixtureUrl: string) => SearchEngine[] },
  run: (ctx: { fetchApi: (path: string, init?: RequestInit) => Promise<Response>; baseUrl: string; fixtureUrl: string }) => Promise<void>,
) {
  const fixture = fixtureSite()
  const dataDir = await mkdtemp(join(tmpdir(), 'aistudio-browser-test-'))
  const fixtureHost = new URL(fixture.url).hostname
  try {
    const { token, pool, handler } = await createServer(dataDir, {
      maxSessions: options.maxSessions ?? 8,
      policy: createUrlPolicy({ allowHost: (hostname) => hostname === fixtureHost }),
      launchOptions: LAUNCH_OPTIONS,
      sessionWaitMs: 3000, // keep the busy-wait tests fast
      hostGapMs: 0,
      ...(options.searchEngines ? { searchEngines: options.searchEngines(fixture.url) } : {}),
    })
    const http = serve(handler)
    try {
      const fetchApi = (path: string, init: RequestInit = {}) =>
        fetch(`${http.url}${path}`, { ...init, headers: { authorization: `Bearer ${token}`, ...(init.headers ?? {}) } })
      await run({ fetchApi, baseUrl: http.url, fixtureUrl: fixture.url })
    } finally {
      await http.close()
      await pool.shutdown()
    }
  } finally {
    await fixture.close()
    await rm(dataDir, { recursive: true, force: true })
  }
}

// --- DuckDuckGo results parsing: pure, no browser or network needed ----------------------------

test('parseDuckDuckGoResults extracts title, decoded url and snippet, skipping ads', () => {
  const html = `
    <div class="results">
      <div class="result results_links results_links_deep web-result">
        <div class="links_main links_deep result__body">
          <h2 class="result__title">
            <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&amp;rut=abc">Example <b>Title</b></a>
          </h2>
          <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage">An example <b>snippet</b> of text.</a>
        </div>
      </div>
      <div class="result result--ad results_links">
        <div class="result__body">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fads.example.com%2F">Sponsored result</a>
        </div>
      </div>
      <div class="result results_links web-result">
        <div class="result__body">
          <h2 class="result__title"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fsecond.example.com%2F">Second result</a></h2>
          <a class="result__snippet" href="#">Second snippet.</a>
        </div>
      </div>
    </div>`
  const results = parseDuckDuckGoResults(html, 8)
  assertEquals(results.length, 2)
  assertEquals(results[0], { title: 'Example Title', url: 'https://example.com/page', snippet: 'An example snippet of text.' })
  assertEquals(results[1].url, 'https://second.example.com/')
  assertEquals(results[1].title, 'Second result')
})

test('parseDuckDuckGoResults respects the limit', () => {
  const block = (n: number) =>
    `<div class="result web-result"><div class="result__body"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2F${n}">Result ${n}</a></div></div>`
  const html = `<div class="results">${Array.from({ length: 5 }, (_, i) => block(i)).join('\n')}</div>`
  assertEquals(parseDuckDuckGoResults(html, 3).length, 3)
  assertEquals(parseDuckDuckGoResults(html, 20).length, 5)
})

// --- HTTP-level tests against a real Chromium instance -----------------------------------------

test('parseBingResults unwraps redirect links, keeps title and snippet, skips ads', () => {
  const results = parseBingResults(bingPage('bun serve', 'https://bun.sh/docs/api/http', 'https://github.com/oven-sh/bun'), 8)
  assertEquals(results.map((item) => item.url), ['https://bun.sh/docs/api/http', 'https://github.com/oven-sh/bun'])
  assertEquals(results[0].title, 'Result 1 for bun serve')
  assertEquals(results[0].snippet, 'Snippet & text 1.')
  assertEquals(parseBingResults(bingPage('q', 'https://a.example/', 'https://b.example/', 'https://c.example/'), 2).length, 2)
  assertEquals(decodeBingUrl('https://example.com/direct'), 'https://example.com/direct')
  assertEquals(decodeBingUrl('https://www.bing.com/ck/a?u=a1amF2YXNjcmlwdDphbGVydCgxKQ'), null, 'a wrapped non-http target is dropped')
})

test('search engines come from an ordered list; unknown names are refused', () => {
  assertEquals(searchEngines().map((engine) => engine.id), ['duckduckgo', 'bing'])
  assertEquals(searchEngines('bing').map((engine) => engine.id), ['bing'])
  let message = ''
  try { searchEngines('duckduckgo,altavista') } catch (error) { message = (error as Error).message }
  assert(message.includes('altavista'), message)
})

test('auth: every route but /health needs the bearer token', async () => {
  // No Chromium involved (no session is ever opened), so this runs even without a browser.
  await withTestServer({}, async ({ baseUrl }) => {
    const health = await fetch(`${baseUrl}/health`)
    assertEquals(health.status, 200)
    const unauthenticated = await fetch(`${baseUrl}/sessions`)
    assertEquals(unauthenticated.status, 401)
    assertEquals((await unauthenticated.json()).error.code, 'unauthorized')
  })
})

test.skipIf(!chromiumAvailable)('open returns a PageView with headings, lists, tables, code and refs; nav/header/footer dropped', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      const res = await fetchApi('/sessions/s1/open', { method: 'POST', body: JSON.stringify({ url: fixtureUrl }) })
      assertEquals(res.status, 200)
      const view = await res.json()
      assertEquals(view.title, 'Fixture Docs')
      assertEquals(view.status, 200)
      assert(view.content.includes('# Fixture Docs'))
      assert(view.content.includes('## Getting started'))
      assert(view.content.includes('```ts'))
      assert(view.content.includes('const answer = 42;'))
      assert(view.content.includes('| Name | Kind |'))
      assert(view.content.includes('| alpha | first |'))
      assert(/\[second page\]\[\d+\]/.test(view.content))
      assert(/\[input \d+: Search fixture\]/.test(view.content))
      assert(/\[button \d+: Go\]/.test(view.content))
      assert(!view.content.includes('Nav link'), 'nav should be dropped once a <main> is found')
      assert(!view.content.includes('Site header'), 'header should be dropped once a <main> is found')
      assert(!view.content.includes('Site footer'), 'footer should be dropped once a <main> is found')
      assertEquals(view.offset, 0)
      assert(view.total > 0)
    })
  })

test.skipIf(!chromiumAvailable)('read pages through the cached text with offset/length/nextOffset/total', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      await fetchApi('/sessions/s2/open', { method: 'POST', body: JSON.stringify({ url: fixtureUrl }) })
      const first = await (await fetchApi('/sessions/s2/read', { method: 'POST', body: JSON.stringify({ length: 10 }) })).json()
      assertEquals(first.content.length, 10)
      assertEquals(first.offset, 0)
      assertEquals(first.nextOffset, 10)
      const second = await (
        await fetchApi('/sessions/s2/read', { method: 'POST', body: JSON.stringify({ offset: first.nextOffset, length: 10 }) })
      ).json()
      assertEquals(second.offset, 10)
      assert(second.content.length > 0)
      const toEnd = await (await fetchApi('/sessions/s2/read', { method: 'POST', body: JSON.stringify({ length: 1_000_000 }) })).json()
      assertEquals(toEnd.nextOffset, null)
      assertEquals(toEnd.total, toEnd.content.length)
    })
  })

test.skipIf(!chromiumAvailable)('find searches the cached text case-insensitively and reports total vs limited matches', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      await fetchApi('/sessions/s3/open', { method: 'POST', body: JSON.stringify({ url: fixtureUrl }) })
      const res = await fetchApi('/sessions/s3/find', { method: 'POST', body: JSON.stringify({ text: 'FIXTURE', limit: 1 }) })
      const found = await res.json()
      assertEquals(found.matches.length, 1)
      assert(found.total >= 1)
      assert(found.matches[0].excerpt.length > 0)
    })
  })

test.skipIf(!chromiumAvailable)('click follows a ref link to another page and re-extracts', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      const opened = await (await fetchApi('/sessions/s4/open', { method: 'POST', body: JSON.stringify({ url: fixtureUrl }) })).json()
      const match = /\[second page\]\[(\d+)\]/.exec(opened.content)
      assert(match, 'expected a ref for the "second page" link')
      const ref = Number(match![1])
      const clicked = await (await fetchApi('/sessions/s4/click', { method: 'POST', body: JSON.stringify({ ref }) })).json()
      assertEquals(clicked.title, 'Second Page')
      assert(clicked.content.includes('# Second page'))
    })
  })

test.skipIf(!chromiumAvailable)('type fills a field and, with submit, presses Enter to submit the form', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      const opened = await (await fetchApi('/sessions/s5/open', { method: 'POST', body: JSON.stringify({ url: fixtureUrl }) })).json()
      const match = /\[input (\d+): Search fixture\]/.exec(opened.content)
      assert(match, 'expected a ref for the search input')
      const ref = Number(match![1])
      const typed = await (
        await fetchApi('/sessions/s5/type', { method: 'POST', body: JSON.stringify({ ref, text: 'hello world', submit: true }) })
      ).json()
      assertEquals(typed.title, 'Search result')
      assert(typed.content.includes('You searched for: hello world'))
    })
  })

test.skipIf(!chromiumAvailable)('back returns to the previous page; back with no history is 409 no_page', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      const opened = await (await fetchApi('/sessions/s6/open', { method: 'POST', body: JSON.stringify({ url: fixtureUrl }) })).json()
      const match = /\[second page\]\[(\d+)\]/.exec(opened.content)
      const ref = Number(match![1])
      await fetchApi('/sessions/s6/click', { method: 'POST', body: JSON.stringify({ ref }) })
      const back = await (await fetchApi('/sessions/s6/back', { method: 'POST', body: '{}' })).json()
      assertEquals(back.title, 'Fixture Docs')

      const noHistory = await fetchApi('/sessions/s6-fresh/back', { method: 'POST', body: '{}' })
      // A brand-new session has no page open at all yet: no_page (not a navigation failure).
      assertEquals(noHistory.status, 409)
      assertEquals((await noHistory.json()).error.code, 'no_page')
    })
  })

test.skipIf(!chromiumAvailable)('unknown ref is 404; actions before open/search are 409 no_page', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      await fetchApi('/sessions/s7/open', { method: 'POST', body: JSON.stringify({ url: fixtureUrl }) })
      const unknownRef = await fetchApi('/sessions/s7/click', { method: 'POST', body: JSON.stringify({ ref: 99999 }) })
      assertEquals(unknownRef.status, 404)
      assertEquals((await unknownRef.json()).error.code, 'unknown_ref')

      const freshRead = await fetchApi('/sessions/s8/read', { method: 'POST', body: '{}' })
      assertEquals(freshRead.status, 409)
      assertEquals((await freshRead.json()).error.code, 'no_page')

      const freshFind = await fetchApi('/sessions/s9/find', { method: 'POST', body: JSON.stringify({ text: 'x' }) })
      assertEquals(freshFind.status, 409)

      const freshClick = await fetchApi('/sessions/s10/click', { method: 'POST', body: JSON.stringify({ ref: 1 }) })
      assertEquals(freshClick.status, 409)

      const freshType = await fetchApi('/sessions/s11/type', { method: 'POST', body: JSON.stringify({ ref: 1, text: 'x' }) })
      assertEquals(freshType.status, 409)
    })
  })

test.skipIf(!chromiumAvailable)('blocked_url 403 for a private IP and for file:// under the strict policy', async () => {
    await withTestServer({}, async ({ fetchApi }) => {
      const privateIp = await fetchApi('/sessions/s12/open', { method: 'POST', body: JSON.stringify({ url: 'http://10.0.0.1/' }) })
      assertEquals(privateIp.status, 403)
      assertEquals((await privateIp.json()).error.code, 'blocked_url')

      const fileUrl = await fetchApi('/sessions/s13/open', { method: 'POST', body: JSON.stringify({ url: 'file:///etc/passwd' }) })
      assertEquals(fileUrl.status, 403)
      assertEquals((await fileUrl.json()).error.code, 'blocked_url')
    })
  })

test.skipIf(!chromiumAvailable)('a blocked subresource request is aborted instead of hanging the page', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      const blockedSubresourceUrl = new URL('/blocked-subresource', fixtureUrl).toString()
      const res = await fetchApi('/sessions/s14/open', { method: 'POST', body: JSON.stringify({ url: blockedSubresourceUrl }) })
      assertEquals(res.status, 200)
      const view = await res.json()
      assert(view.content.includes('Has a blocked subresource'))
    })
  })

test.skipIf(!chromiumAvailable)('three sessions in parallel are isolated: separate pages and separate cookies', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      const secondUrl = new URL('/second', fixtureUrl).toString()
      const targets = [fixtureUrl, secondUrl, fixtureUrl]
      const opens = await Promise.all(
        targets.map((target, i) => fetchApi(`/sessions/parallel-${i}/open`, { method: 'POST', body: JSON.stringify({ url: target }) })),
      )
      const views = await Promise.all(opens.map((r) => r.json()))
      assertEquals(views[0].title, 'Fixture Docs')
      assertEquals(views[1].title, 'Second Page')
      assertEquals(views[2].title, 'Fixture Docs')

      const list = await (await fetchApi('/sessions')).json()
      const ids = list.map((s: { id: string }) => s.id).sort()
      assertEquals(ids, ['parallel-0', 'parallel-1', 'parallel-2'])
    })
  })

test.skipIf(!chromiumAvailable)('with max sessions 1, a second session waits and gets its slot once the first is deleted', async () => {
    await withTestServer({ maxSessions: 1 }, async ({ fetchApi, fixtureUrl }) => {
      const first = await fetchApi('/sessions/only-1/open', { method: 'POST', body: JSON.stringify({ url: fixtureUrl }) })
      assertEquals(first.status, 200)

      const secondPromise = fetchApi('/sessions/only-2/open', { method: 'POST', body: JSON.stringify({ url: fixtureUrl }) })
      // Give the second request time to start waiting, then confirm it has not resolved yet.
      let secondSettled = false
      secondPromise.then(() => {
        secondSettled = true
      })
      await new Promise((resolve) => setTimeout(resolve, 200))
      assert(!secondSettled, 'the second session should still be waiting for a free slot')

      const health = await (await fetchApi('/health')).json()
      assertEquals(health.sessions.waiting, 1)

      const deleted = await fetchApi('/sessions/only-1', { method: 'DELETE' })
      assertEquals((await deleted.json()).closed, true)

      const second = await secondPromise
      assertEquals(second.status, 200)
    })
  })

test.skipIf(!chromiumAvailable)('DELETE closes a session and GET /sessions no longer lists it', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      await fetchApi('/sessions/to-delete/open', { method: 'POST', body: JSON.stringify({ url: fixtureUrl }) })
      const before = await (await fetchApi('/sessions')).json()
      assert(before.some((s: { id: string }) => s.id === 'to-delete'))
      const res = await fetchApi('/sessions/to-delete', { method: 'DELETE' })
      assertEquals((await res.json()).closed, true)
      const after = await (await fetchApi('/sessions')).json()
      assert(!after.some((s: { id: string }) => s.id === 'to-delete'))
      const again = await fetchApi('/sessions/to-delete', { method: 'DELETE' })
      assertEquals((await again.json()).closed, false)
    })
  })

test.skipIf(!chromiumAvailable)('search falls back to the next engine when one refuses, and the results page becomes the current page', async () => {
    const engines = (fixtureUrl: string): SearchEngine[] => [
      { id: 'refuses', url: (query) => `${fixtureUrl}/engine-refuses?q=${encodeURIComponent(query)}`, parse: parseBingResults },
      { id: 'answers', url: (query) => `${fixtureUrl}/engine-results?q=${encodeURIComponent(query)}`, parse: parseBingResults },
    ]
    await withTestServer({ searchEngines: engines }, async ({ fetchApi }) => {
      const res = await fetchApi('/sessions/s1/search', { method: 'POST', body: JSON.stringify({ query: 'bun serve' }) })
      assertEquals(res.status, 200)
      const found = await res.json()
      assertEquals(found.results.map((item: { url: string }) => item.url), ['https://docs.example/serve'])
      const page = await (await fetchApi('/sessions/s1/read', { method: 'POST', body: '{}' })).json()
      assert(page.url.includes('/engine-results'), page.url)
    })
    await withTestServer({ searchEngines: (fixtureUrl) => [engines(fixtureUrl)[0]] }, async ({ fetchApi }) => {
      const res = await fetchApi('/sessions/s1/search', { method: 'POST', body: JSON.stringify({ query: 'x' }) })
      const body = await res.json()
      assert(res.status === 502 && body.error.code === 'navigation_failed' && body.error.message.includes('refuses: HTTP 403'), JSON.stringify(body))
    })
  })

test.skipIf(!chromiumAvailable)('a bot-check page answers bot_check (never bypassed); a long page that merely embeds a CAPTCHA is content', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      const challenged = await fetchApi('/sessions/s1/open', { method: 'POST', body: JSON.stringify({ url: `${fixtureUrl}/challenge` }) })
      const body = await challenged.json()
      assert(challenged.status === 403 && body.error.code === 'bot_check' && body.error.message.includes('Try another source'), JSON.stringify(body))
      const form = await fetchApi('/sessions/s1/open', { method: 'POST', body: JSON.stringify({ url: `${fixtureUrl}/form-with-captcha` }) })
      assertEquals(form.status, 200)
    })
  })

test.skipIf(!chromiumAvailable)('search treats a bot-check results page as a refusal and moves on', async () => {
    const engines = (fixtureUrl: string): SearchEngine[] => [
      { id: 'challenged', url: () => `${fixtureUrl}/challenge`, parse: parseBingResults },
      { id: 'answers', url: (query) => `${fixtureUrl}/engine-results?q=${encodeURIComponent(query)}`, parse: parseBingResults },
    ]
    await withTestServer({ searchEngines: engines }, async ({ fetchApi }) => {
      const found = await (await fetchApi('/sessions/s1/search', { method: 'POST', body: JSON.stringify({ query: 'x' }) })).json()
      assertEquals(found.results.length, 1)
    })
  })

test.skipIf(!chromiumAvailable)('pages see the browser\'s real user agent, without "Headless"', async () => {
    await withTestServer({}, async ({ fetchApi, fixtureUrl }) => {
      const view = await (await fetchApi('/sessions/s1/open', { method: 'POST', body: JSON.stringify({ url: `${fixtureUrl}/user-agent` }) })).json()
      assert(/Chrome\/\d+/.test(view.content) && !view.content.includes('Headless'), view.content)
    })
  })

test('page loads on one site are spaced out across sessions; other sites do not wait', async () => {
  const { BrowserPool } = await import('../server/pool.ts')
  const pool = new BrowserPool({ maxSessions: 2, policy: async () => ({ allowed: true }), searchEngines: [], hostGapMs: 150 })
  const started = Date.now()
  await pool.pace('https://docs.example/a')
  await pool.pace('https://other.example/')
  assert(Date.now() - started < 100, 'the first visits do not wait')
  await pool.pace('https://docs.example/b')
  assert(Date.now() - started >= 140, `the second visit to the same site waited (${Date.now() - started}ms)`)
})
