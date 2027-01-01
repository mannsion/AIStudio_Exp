import { test } from 'bun:test'
import { translateComposeBinds } from '../server/control/docker.ts'
import { assertEquals } from './test-helpers.ts'

test('Compose model-library binds use explicit daemon mounts on Linux, macOS and Docker Desktop', () => {
  for (const source of ['/data/weights', '/Volumes/Model Library', 'D:/AI/Models', '/run/desktop/mnt/host/d/AI/Models', '//storage/Models']) {
    const rendered = { services: {
      weightroom: { volumes: [{ type: 'bind', source: '/model-store', target: '/store' }] },
      llm: { volumes: [{ type: 'bind', source: '/model-store/views/llm', target: '/models' }] },
      comfyui: { volumes: [{ type: 'bind', source: '/model-store/views/comfyui', target: '/models' }] },
    } }
    const mapped = translateComposeBinds(rendered, [{ source: '/data/aistudio', destination: '/stack' }, { source, destination: '/model-store' }]) as typeof rendered
    assertEquals(mapped.services.weightroom.volumes[0].source, source)
    assertEquals(mapped.services.llm.volumes[0].source, `${source}/views/llm`)
    assertEquals(mapped.services.comfyui.volumes[0].source, `${source}/views/comfyui`)
    assertEquals(rendered.services.weightroom.volumes[0].source, '/model-store')
  }
})

test('Compose bind mappings prefer nested mounts and preserve exact roots, host paths, targets and named volumes', () => {
  const rendered = { services: { worker: {
    build: { context: '/stack', dockerfile: '/stack/infrastructure/worker/Dockerfile' },
    volumes: [
      { type: 'bind', source: '/stack', target: '/bundle' },
      { type: 'bind', source: '/stack/infrastructure/configuration/services/conductor/policy.json', target: '/config/policy.json' },
      { type: 'bind', source: '/stack/infrastructure/worker/data', target: '/data' },
      { type: 'bind', source: '/model-store', target: '/models' },
      { type: 'bind', source: 'D:/Models/already-on-host', target: '/external' },
      { type: 'bind', source: '/data/weights/already-on-host', target: '/other' },
      { type: 'bind', source: '/model-store-other', target: '/untouched' },
      { type: 'volume', source: 'model-store', target: '/cache' },
    ],
  } } }
  const mapped = translateComposeBinds(rendered, [
    { source: 'C:/AIStudio', destination: '/stack' },
    { source: 'D:/Models', destination: '/model-store' },
    { source: '/configuration-override', destination: '/stack/infrastructure/configuration' },
  ]) as typeof rendered
  assertEquals(mapped.services.worker.volumes.map((volume) => volume.source), [
    'C:/AIStudio', '/configuration-override/services/conductor/policy.json', 'C:/AIStudio/infrastructure/worker/data', 'D:/Models',
    'D:/Models/already-on-host', '/data/weights/already-on-host', '/model-store-other', 'model-store',
  ])
  assertEquals(mapped.services.worker.build, rendered.services.worker.build)
  assertEquals(mapped.services.worker.volumes.map((volume) => volume.target), rendered.services.worker.volumes.map((volume) => volume.target))
  const root = translateComposeBinds({ services: { worker: { volumes: [{ type: 'bind', source: '/model-store/views', target: '/models' }] } } }, [{ source: '/', destination: '/model-store' }]) as { services: { worker: { volumes: { source: string }[] } } }
  assertEquals(root.services.worker.volumes[0].source, '/views')
})
