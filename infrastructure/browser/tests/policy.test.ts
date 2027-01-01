import { test } from 'bun:test'
import { checkUrlSyntax, createUrlPolicy, isBlockedAddress, isBlockedHostname, strictUrlPolicy } from '../server/policy.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('checkUrlSyntax only allows http and https', () => {
  assert(checkUrlSyntax('http://example.com/').ok)
  assert(checkUrlSyntax('https://example.com/').ok)
  assert(!checkUrlSyntax('ftp://example.com/').ok)
  assert(!checkUrlSyntax('file:///etc/passwd').ok)
  assert(!checkUrlSyntax('javascript:alert(1)').ok)
  assert(!checkUrlSyntax('not a url').ok)
})

test('isBlockedHostname blocks localhost and the reserved suffixes', () => {
  assert(isBlockedHostname('localhost'))
  assert(isBlockedHostname('LOCALHOST'))
  assert(isBlockedHostname('box.localhost'))
  assert(isBlockedHostname('printer.local'))
  assert(isBlockedHostname('service.internal'))
  assert(isBlockedHostname('nas.lan'))
  assert(isBlockedHostname('router.home.arpa'))
  assert(!isBlockedHostname('example.com'))
  assert(!isBlockedHostname('notlocalhost.com'))
  assert(!isBlockedHostname('locale.com'))
})

test('isBlockedAddress blocks loopback, private, link-local, CGNAT and reserved IPv4', () => {
  const blocked = [
    '127.0.0.1',
    '127.255.255.255',
    '10.0.0.1',
    '10.255.255.255',
    '172.16.0.1',
    '172.31.255.255',
    '192.168.0.1',
    '192.168.255.255',
    '169.254.1.1',
    '100.64.0.1',
    '100.127.255.255',
    '0.0.0.0',
    '0.1.2.3',
    '224.0.0.1',
    '239.255.255.255',
    '240.0.0.1',
    '255.255.255.255',
  ]
  for (const address of blocked) assert(isBlockedAddress(address), `expected ${address} to be blocked`)

  const allowed = ['8.8.8.8', '1.1.1.1', '93.184.216.34', '172.15.255.255', '172.32.0.1', '100.63.255.255', '100.128.0.1']
  for (const address of allowed) assert(!isBlockedAddress(address), `expected ${address} to be allowed`)
})

test('isBlockedAddress blocks loopback, unspecified, unique-local and link-local IPv6', () => {
  const blocked = ['::1', '::', 'fc00::1', 'fdff:ffff::1', 'fe80::1', 'febf::ffff', 'ff02::1']
  for (const address of blocked) assert(isBlockedAddress(address), `expected ${address} to be blocked`)

  const allowed = ['2001:4860:4860::8888', 'fec0::1']
  for (const address of allowed) assert(!isBlockedAddress(address), `expected ${address} to be allowed`)
})

test('isBlockedAddress unwraps IPv4-mapped IPv6 addresses', () => {
  assert(isBlockedAddress('::ffff:127.0.0.1'))
  assert(isBlockedAddress('::ffff:7f00:1')) // same address, hex-group form
  assert(isBlockedAddress('::ffff:10.0.0.1'))
  assert(!isBlockedAddress('::ffff:8.8.8.8'))
})

test('isBlockedAddress strips brackets', () => {
  assert(isBlockedAddress('[::1]'))
  assert(isBlockedAddress('[127.0.0.1]'))
})

test('createUrlPolicy blocks IP-literal URLs without needing DNS', async () => {
  const policy = createUrlPolicy({
    resolveDns: () => {
      throw new Error('should not be called for an IP literal')
    },
  })
  const blocked = await policy('http://10.0.0.1/')
  assert(blocked.allowed === false)
  const allowed = await policy('http://8.8.8.8/')
  assert(allowed.allowed === true)
})

test('createUrlPolicy blocks a hostname that resolves to a blocked address', async () => {
  const policy = createUrlPolicy({ resolveDns: () => Promise.resolve(['10.0.0.5']) })
  const result = await policy('http://internal-service.example.com/')
  assert(result.allowed === false)
})

test('createUrlPolicy allows a hostname that resolves to a public address', async () => {
  const policy = createUrlPolicy({ resolveDns: () => Promise.resolve(['93.184.216.34']) })
  const result = await policy('http://example.com/')
  assert(result.allowed === true)
})

test('createUrlPolicy caches DNS results instead of re-resolving every call', async () => {
  let calls = 0
  const policy = createUrlPolicy({
    cacheMs: 60_000,
    resolveDns: () => {
      calls += 1
      return Promise.resolve(['93.184.216.34'])
    },
  })
  await policy('http://cached.example.com/')
  await policy('http://cached.example.com/')
  await policy('http://cached.example.com/')
  assert(calls === 1, `expected exactly one DNS resolution, got ${calls}`)
})

test('createUrlPolicy lets navigation fail naturally when DNS resolution fails', async () => {
  const policy = createUrlPolicy({
    resolveDns: () => {
      throw new Error('DNS server unreachable')
    },
  })
  const result = await policy('http://does-not-resolve.example.com/')
  assert(result.allowed === true)
})

test('createUrlPolicy allowHost bypasses every other rule for that hostname only', async () => {
  const policy = createUrlPolicy({ allowHost: (hostname) => hostname === '127.0.0.1' })
  const fixture = await policy('http://127.0.0.1:4000/docs')
  assert(fixture.allowed === true)
  const stillBlocked = await policy('http://10.0.0.1/')
  assert(stillBlocked.allowed === false)
  const stillBlockedLoopback = await policy('http://[::1]/')
  assert(stillBlockedLoopback.allowed === false)
})

test('strictUrlPolicy is the production default with no allowlist', async () => {
  const result = await strictUrlPolicy('http://127.0.0.1:1/')
  assert(result.allowed === false)
})
