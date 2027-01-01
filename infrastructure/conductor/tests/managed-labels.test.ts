import { test } from 'bun:test'
import { deepStrictEqual, ok } from 'node:assert/strict'
import { managedLabels } from '../server/control/docker.ts'

test('only containers Compose created as services count as a service\'s own', () => {
  // an image Compose built carries the project and service labels, so a container run by hand from it inherits both;
  // the one-off label is written only on containers Compose itself creates
  deepStrictEqual(managedLabels('aistudio'), ['com.docker.compose.project=aistudio', 'com.docker.compose.oneoff=False'])
  deepStrictEqual(managedLabels('aistudio', 'anatomy'), ['com.docker.compose.project=aistudio', 'com.docker.compose.oneoff=False', 'com.docker.compose.service=anatomy'])
  const inherited = { 'com.docker.compose.project': 'aistudio', 'com.docker.compose.service': 'anatomy', 'com.docker.compose.version': '5.6.1' }
  const created = { ...inherited, 'com.docker.compose.oneoff': 'False', 'com.docker.compose.container-number': '1' }
  const matches = (labels: Record<string, string>) => managedLabels('aistudio', 'anatomy').every((filter) => { const [key, value] = filter.split('='); return labels[key!] === value })
  ok(matches(created), 'the service container')
  ok(!matches(inherited), 'a container run by hand from the service image')
})
