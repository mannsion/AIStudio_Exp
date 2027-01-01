import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader, type GLTF } from 'three/addons/loaders/GLTFLoader.js'
import { clone as cloneScene } from 'three/addons/utils/SkeletonUtils.js'
import { depthTwin, freeMaterial, growUniforms, overlayOf, withGrow, type GrowUniforms } from './grow-material'
import { StudioLook } from './look'
import type { Viewer3DProps, ViewerLayer, ViewerLighting, ViewerPreset, ViewerStatus } from './types'
import { downloadFraction, fitDistance, floorTravel, FOLLOW_TRAVEL_M, followStep, groundShift, groundSpeedOf, growHeight, growSchedule, layerSource, presetDirection, surfaceCurvature, type Vec3 } from './viewer-math'

/**
 * The viewer's three.js side, outside React: one WebGL renderer, the files (one load per URL, shared by every layer that names it,
 * freed when no layer does), one copy of a file's scene per layer (cloned, so geometry and the file's materials are shared and a
 * `#node=` layer shows only its node), each layer's look, the grow cut, the compare split, a clip, face shapes and the camera.
 * The light is the studio's (`look.ts`: a key with a soft shadow, fill and rims turning with the camera, the floor that catches the
 * shadow, ambient occlusion, the neutral tone curve). It draws only when asked (`invalidate`): a change, the camera moving (with its
 * damping), a clip playing.
 */

type FileEntry = {
  url: string
  controller: AbortController
  /** Share loaded (download then preparation), null while the size is unknown. */
  fraction: number | null
  gltf: GLTF | null
  error: string | null
}

type Instance = {
  layer: ViewerLayer
  order: number
  url: string
  node: string | null
  entry: FileEntry
  root: THREE.Object3D | null
  meshes: THREE.Mesh[]
  /** Lines and points the layer owns (a skeleton drawn as sticks). */
  strokes: (THREE.Line | THREE.Points)[]
  /** The copy's own materials before any look (the file's, shared by every copy). */
  originals: Map<THREE.Object3D, THREE.Material | THREE.Material[]>
  box: THREE.Box3
  triangles: number
  error: string | null
  uniforms: GrowUniforms
  lookKey: string
  /** Materials this look made: the coloured ones take the layer's opacity; the pre-pass ones and the depth twins only write depth. */
  colored: THREE.Material[]
  depth: THREE.Material[]
  sides: Map<THREE.Material, THREE.Side>
  /** Each coloured material's own opacity, which the layer's multiplies. */
  base: Map<THREE.Material, number>
  extras: THREE.Object3D[]
  growing: boolean
  shown: boolean
  mixer: THREE.AnimationMixer | null
}

const CLAY = '#a8a196'
/** The material the rig and the paint give the body's skin (`character.glb`, `painted.glb`): drawn as skin in colour shading. */
const SKIN_MATERIAL = 'skin'
const WIRE = '#1d2126'
/** A mesh with at least this many vertices is prepared after a pause, so the page can draw in between. */
const YIELD_VERTICES = 100_000

const pause = () => new Promise<void>((resolve) => setTimeout(resolve, 0))
const isAbort = (error: unknown) => error instanceof DOMException && error.name === 'AbortError'

function trianglesOf(geometry: THREE.BufferGeometry): number {
  return Math.round((geometry.index ? geometry.index.count : geometry.attributes.position?.count ?? 0) / 3)
}

/** An attribute's xyz as one plain array (interleaved or normalized attributes copied out). */
function flat(attribute: THREE.BufferAttribute | THREE.InterleavedBufferAttribute): ArrayLike<number> {
  if (!(attribute as THREE.InterleavedBufferAttribute).isInterleavedBufferAttribute && !attribute.normalized) return (attribute as THREE.BufferAttribute).array
  const out = new Float32Array(attribute.count * 3)
  for (let i = 0; i < attribute.count; i++) { out[3 * i] = attribute.getX(i); out[3 * i + 1] = attribute.getY(i); out[3 * i + 2] = attribute.getZ(i) }
  return out
}

function joined(chunks: Uint8Array[], size: number): ArrayBuffer {
  const out = new Uint8Array(size)
  let at = 0
  for (const chunk of chunks) { out.set(chunk, at); at += chunk.length }
  return out.buffer
}

export class ViewerEngine {
  readonly canvas: HTMLCanvasElement
  private readonly renderer: THREE.WebGLRenderer
  private readonly scene = new THREE.Scene()
  private readonly camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100)
  private readonly controls: OrbitControls
  private readonly models = new THREE.Group()
  private readonly grid: THREE.GridHelper
  private readonly light: StudioLook
  private readonly observer: ResizeObserver
  private readonly files = new Map<string, FileEntry>()
  private readonly instances = new Map<string, Instance>()
  private frame = 0
  private last = 0
  private lost = false
  private disposed = false
  private fitted = false
  private layers: ViewerLayer[] = []
  private grow: Viewer3DProps['grow'] = null
  private compare: Viewer3DProps['compare'] = null
  private split = 0.5
  private clip: Viewer3DProps['clip'] = null
  private clipTime: number | undefined
  private action: { instance: Instance; action: THREE.AnimationAction } | null = null
  /** How far a walk in place has gone (its clip's ground speed times its time), which slides the grid under the feet. */
  private walked = 0
  private readonly gridCenter = new THREE.Vector3()
  /** A clip that travels: the bone the camera follows, the smoothed place it follows (on the floor plane) and how far the camera has been carried. */
  private followBone: THREE.Bone | null = null
  private followState: { at: [number, number]; raw: [number, number] } | null = null
  private readonly followNow = new THREE.Vector3()
  private readonly followShift = new THREE.Vector3()
  private gridCell = 1
  private morphs: Record<string, number> = {}
  private morphsSet = new Set<string>()
  private preset: ViewerPreset | undefined
  private statusKey = ''

  constructor(private readonly host: HTMLElement, private readonly onStatus: (status: ViewerStatus) => void) {
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' })
    renderer.setPixelRatio(Math.min(globalThis.devicePixelRatio || 1, 2))
    renderer.outputColorSpace = THREE.SRGBColorSpace
    this.renderer = renderer
    const canvas = this.canvas = renderer.domElement
    canvas.style.display = 'block'
    canvas.style.width = '100%'
    canvas.style.height = '100%'
    canvas.style.touchAction = 'none'
    canvas.addEventListener('contextmenu', this.noMenu)
    canvas.addEventListener('dblclick', this.onDoubleClick)
    canvas.addEventListener('webglcontextlost', this.onLost)
    canvas.addEventListener('webglcontextrestored', this.onRestored)
    host.appendChild(canvas)

    // the light, the shadow-catching floor, the occlusion and the tone curve
    this.light = new StudioLook(renderer, this.scene, this.camera)
    this.scene.add(this.models)

    // the floor's faint grid (the look's floor under it catches the shadow)
    this.grid = new THREE.GridHelper(1, 20, '#77736d', '#57544f')
    const gridMaterial = this.grid.material as THREE.LineBasicMaterial
    gridMaterial.transparent = true
    gridMaterial.opacity = 0.35
    gridMaterial.depthWrite = false
    this.grid.visible = false
    this.scene.add(this.grid)

    this.camera.position.set(0, 1, 4)
    const controls = this.controls = new OrbitControls(this.camera, canvas)
    controls.enableDamping = true
    controls.dampingFactor = 0.12
    controls.addEventListener('change', this.invalidate)

    this.observer = new ResizeObserver(this.resize)
    this.observer.observe(host)
    this.resize()
  }

  // ---- what the props say

  setLayers(layers: ViewerLayer[]): void {
    this.layers = layers
    const ids = new Set<string>()
    layers.forEach((layer, order) => {
      ids.add(layer.id)
      let instance = this.instances.get(layer.id)
      if (instance && instance.url !== layer.url) { this.drop(instance); instance = undefined }
      if (!instance) instance = this.create(layer)
      instance.layer = layer
      instance.order = order
    })
    for (const instance of [...this.instances.values()]) if (!ids.has(instance.layer.id)) this.drop(instance)
    const wanted = new Set([...this.instances.values()].map((instance) => instance.entry.url))
    for (const entry of [...this.files.values()]) if (!wanted.has(entry.url)) this.free(entry)
    this.refresh()
  }

  setGrow(grow: Viewer3DProps['grow']): void {
    this.grow = grow ?? null
    this.refresh()
  }

  setCompare(compare: Viewer3DProps['compare']): void {
    this.compare = compare ?? null
    if (compare) this.split = compare.split
    this.refresh()
  }

  /** The split while the handle is dragged (no props round trip). */
  setSplit(split: number): void {
    this.split = split
    this.invalidate()
  }

  setClip(clip: Viewer3DProps['clip']): void {
    this.clip = clip ?? null
    this.applyClip()
    this.invalidate()
  }

  setMorphs(morphs: Record<string, number> | undefined): void {
    this.morphs = morphs ?? {}
    this.applyMorphs()
    this.invalidate()
  }

  setPreset(preset: ViewerPreset | undefined): void {
    const changed = preset !== this.preset
    this.preset = preset
    if (changed && preset && this.fitted) this.fit(presetDirection(preset))
  }

  setLighting(lighting: ViewerLighting | undefined): void {
    this.light.setLighting(lighting ?? 'studio')
    this.invalidate()
  }

  /** Frames the visible layers, from `direction` or from where the camera looks now. */
  fit(direction?: Vec3): void {
    const box = new THREE.Box3()
    for (const instance of this.instances.values()) if (instance.root && instance.layer.visible) box.union(instance.box)
    if (box.isEmpty()) for (const instance of this.instances.values()) if (instance.root) box.union(instance.box)
    if (box.isEmpty()) return
    const center = box.getCenter(new THREE.Vector3())
    const size = box.getSize(new THREE.Vector3())
    const along = direction ? new THREE.Vector3(...direction) : this.camera.position.clone().sub(this.controls.target)
    if (along.lengthSq() < 1e-12) along.set(0, 0, 1)
    along.normalize()
    const distance = fitDistance(size.toArray() as Vec3, this.camera.fov, this.camera.aspect)
    this.controls.target.copy(center)
    this.camera.position.copy(center).addScaledVector(along, distance)
    this.camera.near = Math.max(1e-4, distance / 200)
    this.camera.far = distance * 20 + size.length() * 4
    this.camera.updateProjectionMatrix()
    this.controls.update()
    this.fitted = true
    this.invalidate()
  }

  /** A PNG of the view as it is now. */
  capture(): Promise<Blob> {
    if (this.lost || this.disposed) return Promise.reject(new Error('The 3D view is not available right now.'))
    this.draw()
    return new Promise((resolve, reject) => this.canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error('The view could not be captured.')), 'image/png'))
  }

  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    if (this.frame) cancelAnimationFrame(this.frame)
    this.frame = 0
    this.observer.disconnect()
    this.controls.removeEventListener('change', this.invalidate)
    this.controls.dispose()
    for (const instance of [...this.instances.values()]) this.drop(instance)
    for (const entry of [...this.files.values()]) this.free(entry)
    this.grid.geometry.dispose()
    ;(this.grid.material as THREE.Material).dispose()
    this.light.dispose()
    this.canvas.removeEventListener('contextmenu', this.noMenu)
    this.canvas.removeEventListener('dblclick', this.onDoubleClick)
    this.canvas.removeEventListener('webglcontextlost', this.onLost)
    this.canvas.removeEventListener('webglcontextrestored', this.onRestored)
    this.renderer.dispose()
    this.renderer.forceContextLoss()
    this.canvas.remove()
  }

  // ---- drawing

  readonly invalidate = (): void => {
    if (!this.frame && !this.disposed) this.frame = requestAnimationFrame(this.tick)
  }

  private readonly tick = (now: number): void => {
    this.frame = 0
    if (this.disposed || this.lost) return
    const dt = this.last ? Math.min(0.1, Math.max(0, (now - this.last) / 1000)) : 0
    let again = this.controls.update()
    const running = this.action
    if (running && !running.action.paused && this.clip?.playing) {
      running.instance.mixer?.update(dt)
      this.walked += groundSpeedOf(running.action.getClip().userData) * dt
      this.follow(dt)
      again = true
    }
    this.draw()
    this.last = again ? now : 0
    if (again) this.invalidate()
  }

  private draw(): void {
    // a walk in place: the grid passes under the feet at the clip's ground speed, backwards along the character's forward axis (+Z)
    // a clip that travels walks over a floor that stays: the grid keeps up with the camera by whole cells, so it never runs out under the feet
    const cell = this.gridCell
    this.grid.position.set(this.gridCenter.x + Math.round(this.followShift.x / cell) * cell, this.gridCenter.y,
      this.gridCenter.z + Math.round(this.followShift.z / cell) * cell - groundShift(this.walked, cell))
    const compare = this.compare
    const left = compare ? this.instances.get(compare.left) : undefined
    const right = compare ? this.instances.get(compare.right) : undefined
    if (!compare || !left?.root || !right?.root || left === right) {
      this.light.render(this.camera, this.controls.target, null)
      return
    }
    // each side draws only its own layer of the two (its own shadow too), then both go back to what the layers say
    this.light.render(this.camera, this.controls.target, { left: left.root, right: right.root, split: this.split })
    left.root.visible = left.shown
    right.root.visible = right.shown
  }

  private readonly resize = (): void => {
    const width = this.host.clientWidth, height = this.host.clientHeight
    if (!width || !height) return
    this.renderer.setPixelRatio(Math.min(globalThis.devicePixelRatio || 1, 2))
    this.renderer.setSize(width, height, false)
    this.camera.aspect = width / height
    this.camera.updateProjectionMatrix()
    this.invalidate()
  }

  private readonly noMenu = (event: Event) => event.preventDefault()
  private readonly onDoubleClick = () => this.fit()
  private readonly onLost = (event: Event) => {
    event.preventDefault()
    this.lost = true
    if (this.frame) cancelAnimationFrame(this.frame)
    this.frame = 0
  }
  private readonly onRestored = () => {
    this.lost = false
    // three.js uploads geometry and textures and remakes its render targets on its own; the studio light was drawn once and is made again
    this.light.makeEnvironment()
    this.invalidate()
  }

  // ---- files and layers

  private create(layer: ViewerLayer): Instance {
    const source = layerSource(layer.url)
    const entry = this.files.get(source.file) ?? this.load(source.file)
    const instance: Instance = {
      layer, order: 0, url: layer.url, node: source.node, entry, root: null, meshes: [], strokes: [], originals: new Map(), box: new THREE.Box3(),
      triangles: 0, error: null, uniforms: growUniforms(), lookKey: '', colored: [], depth: [], sides: new Map(), base: new Map(), extras: [], growing: false, shown: false,
      mixer: null,
    }
    this.instances.set(layer.id, instance)
    if (entry.gltf) this.attach(instance)
    return instance
  }

  private load(url: string): FileEntry {
    const entry: FileEntry = { url, controller: new AbortController(), fraction: null, gltf: null, error: null }
    this.files.set(url, entry)
    const signal = entry.controller.signal
    const progress = (fraction: number | null) => {
      const before = entry.fraction
      entry.fraction = fraction
      if (fraction === null || before === null || Math.abs(fraction - before) >= 0.01) this.emit()
    }
    void (async () => {
      const response = await fetch(url, { signal })
      if (!response.ok) throw new Error(`The file could not be read (${response.status}).`)
      const total = Number(response.headers.get('content-length')) || 0
      let buffer: ArrayBuffer
      if (!response.body) buffer = await response.arrayBuffer()
      else {
        // read into one buffer of the announced size (a compressed transfer that outgrows it falls back to chunks)
        const reader = response.body.getReader()
        let whole: Uint8Array | null = total ? new Uint8Array(total) : null
        const chunks: Uint8Array[] = []
        let loaded = 0
        for (;;) {
          const { done, value } = await reader.read()
          if (done) break
          if (whole && loaded + value.length <= whole.length) whole.set(value, loaded)
          else {
            if (whole) { chunks.push(whole.subarray(0, loaded)); whole = null }
            chunks.push(value)
          }
          loaded += value.length
          progress(downloadFraction(loaded, total))
        }
        buffer = whole && loaded === whole.length ? whole.buffer as ArrayBuffer : whole ? joined([whole.subarray(0, loaded)], loaded) : joined(chunks, loaded)
      }
      if (signal.aborted) throw new DOMException('Stopped', 'AbortError')
      progress(0.92)
      await pause()
      const gltf = await new GLTFLoader().parseAsync(buffer, THREE.LoaderUtils.extractUrlBase(url))
      if (signal.aborted) { this.freeScene(gltf.scene); throw new DOMException('Stopped', 'AbortError') }
      // prepared one large mesh at a time with a pause between: normals only where the file has none, bounds once
      const meshes: THREE.Mesh[] = []
      gltf.scene.traverse((object) => { if ((object as THREE.Mesh).isMesh) meshes.push(object as THREE.Mesh) })
      for (const [index, mesh] of meshes.entries()) {
        const geometry = mesh.geometry
        const count = geometry.attributes.position?.count ?? 0
        if (count >= YIELD_VERTICES) await pause()
        if (signal.aborted) { this.freeScene(gltf.scene); throw new DOMException('Stopped', 'AbortError') }
        if (!geometry.attributes.normal) geometry.computeVertexNormals()
        // skin scatters light where it curves tightly: its curvature once, at rest (skin's light, look.ts)
        if ([mesh.material].flat().some((material) => material.name === SKIN_MATERIAL) && !geometry.attributes.skinCurvature) {
          geometry.setAttribute('skinCurvature', new THREE.BufferAttribute(surfaceCurvature(flat(geometry.attributes.position!), flat(geometry.attributes.normal!), geometry.index?.array ?? null), 1))
        }
        if (!geometry.boundingBox) geometry.computeBoundingBox()
        if (!geometry.boundingSphere) geometry.computeBoundingSphere()
        // a skinned or morphing mesh leaves its rest bounds
        if ((mesh as THREE.SkinnedMesh).isSkinnedMesh || mesh.morphTargetInfluences?.length) mesh.frustumCulled = false
        progress(0.92 + 0.08 * (index + 1) / meshes.length)
      }
      return gltf
    })().then((gltf) => {
      if (this.disposed || this.files.get(url) !== entry) { this.freeScene(gltf.scene); return }
      entry.gltf = gltf
      entry.fraction = 1
      for (const instance of this.instances.values()) if (instance.entry === entry && !instance.root) this.attach(instance)
      this.refresh()
    }, (failure: unknown) => {
      if (isAbort(failure) || this.disposed || this.files.get(url) !== entry) return
      entry.error = failure instanceof Error ? failure.message : 'The file could not be shown.'
      this.refresh()
    })
    return entry
  }

  /** The layer's own copy of its file's scene, holding only its node when it names one. */
  private attach(instance: Instance): void {
    const gltf = instance.entry.gltf!
    const root = cloneScene(gltf.scene)
    let content: THREE.Object3D | undefined = root
    if (instance.node) content = root.getObjectByName(instance.node) ?? root.getObjectByName(THREE.PropertyBinding.sanitizeNodeName(instance.node))
    if (!content) {
      instance.error = `The file has no part named "${instance.node}".`
      return
    }
    root.updateMatrixWorld(true)
    const owned = new Set<THREE.Object3D>()
    content.traverse((object) => { owned.add(object) })
    const above = new Set<THREE.Object3D>()
    for (let node = content.parent; node; node = node.parent) above.add(node)
    let triangles = 0
    root.traverse((object) => {
      const mesh = object as THREE.Mesh
      const stroke = object as THREE.Line | THREE.Points
      const drawn = mesh.isMesh || (stroke as THREE.Line).isLine || (stroke as THREE.Points).isPoints
      if (!drawn) return
      if (!owned.has(object)) { if (!above.has(object)) object.visible = false; return }
      instance.originals.set(object, mesh.material)
      if (mesh.isMesh) { instance.meshes.push(mesh); triangles += trianglesOf(mesh.geometry) }
      else instance.strokes.push(stroke)
    })
    instance.triangles = triangles
    instance.box = new THREE.Box3().setFromObject(content)
    instance.root = root
    this.models.add(root)
    this.placeFloor()
    this.applyMorphs()
    this.applyClip()
    if (!this.fitted) this.fit(presetDirection(this.preset ?? 'front'))
  }

  private drop(instance: Instance): void {
    this.instances.delete(instance.layer.id)
    if (this.action?.instance === instance) this.action = null
    if (instance.mixer && instance.root) {
      instance.mixer.stopAllAction()
      instance.mixer.uncacheRoot(instance.root)
    }
    this.unlook(instance)
    // a copy's skeletons are its own (their bone textures too); its geometry and the file's materials are the file's
    instance.root?.traverse((object) => { if ((object as THREE.SkinnedMesh).isSkinnedMesh) (object as THREE.SkinnedMesh).skeleton.dispose() })
    instance.root?.removeFromParent()
    instance.root = null
    this.placeFloor()
  }

  /** Stops a load, or frees a loaded file's geometry, materials and textures (every copy of it is gone by now). */
  private free(entry: FileEntry): void {
    this.files.delete(entry.url)
    entry.controller.abort()
    if (entry.gltf) this.freeScene(entry.gltf.scene)
    entry.gltf = null
  }

  private freeScene(scene: THREE.Object3D): void {
    const materials = new Set<THREE.Material>()
    scene.traverse((object) => {
      const mesh = object as THREE.Mesh
      if (!mesh.geometry) return
      mesh.geometry.dispose()
      for (const material of [mesh.material].flat()) if (material) materials.add(material)
    })
    for (const material of materials) freeMaterial(material, true)
  }

  // ---- looks

  /** Puts each layer's look, visibility and grow cut in place, then draws once and reports. */
  private refresh(): void {
    const steps = this.grow ? new Map(growSchedule(this.grow.order, this.grow.t).map((step) => [step.id, step])) : null
    const compare = this.compare
    for (const instance of this.instances.values()) {
      if (!instance.root) { instance.shown = false; continue }
      const layer = instance.layer
      const step = steps?.get(layer.id)
      const compared = !!compare && (compare.left === layer.id || compare.right === layer.id)
      this.look(instance)
      const opacity = Math.min(1, Math.max(0, layer.opacity))
      for (const material of instance.colored) material.opacity = (instance.base.get(material) ?? 1) * opacity
      const growing = step?.state === 'growing'
      const uniforms = instance.uniforms
      uniforms.uGrowOn.value = growing ? 1 : 0
      if (growing) {
        uniforms.uGrowHeight.value = growHeight(step.fraction, instance.box.min.y, instance.box.max.y)
        uniforms.uGrowBand.value = Math.max(1e-4, (instance.box.max.y - instance.box.min.y) * 0.015)
      }
      if (growing !== instance.growing) {
        instance.growing = growing
        // looking into the cut shows the inside as a cap: both sides draw while it grows
        for (const [material, side] of instance.sides) { material.side = growing ? THREE.DoubleSide : side; material.needsUpdate = true }
      }
      instance.shown = compared || (layer.visible && layer.opacity > 0 && step?.state !== 'hidden')
      instance.root.visible = instance.shown
    }
    this.placeFloor()
    this.invalidate()
    this.emit()
  }

  /** (Re)makes a layer's materials when its shading, tint, transparency or place in the order changed. */
  private look(instance: Instance): void {
    const layer = instance.layer
    const transparent = layer.opacity < 1
    const key = `${layer.shading}|${layer.tint ?? ''}|${transparent}|${instance.order}`
    if (key === instance.lookKey) return
    this.unlook(instance)
    instance.lookKey = key
    const uniforms = instance.uniforms
    const base = instance.order * 3
    const tint = new THREE.Color(layer.tint ?? CLAY)
    uniforms.uGrowCap.value.copy(tint).multiplyScalar(0.55)
    const made = new Map<THREE.Material, THREE.Material>()
    const keep = (material: THREE.Material, colored = true): THREE.Material => {
      const std = (material as THREE.MeshStandardMaterial).isMeshStandardMaterial ? material as THREE.MeshStandardMaterial : null
      const lit = !!std || (material as THREE.MeshLambertMaterial).isMeshLambertMaterial
        || (material as THREE.MeshPhongMaterial).isMeshPhongMaterial
      const isColor = layer.shading === 'color' && !!std
      const name = material.name
      const isSkin = isColor && name === SKIN_MATERIAL
      const isHair = isColor && (name === 'hair' || name === 'brows' || name === 'scalp')
      const isEye = isColor && (name === 'eye' || name === 'eye_R')
      if (isHair && std) {
        // Keep hair IBL specular subtle so concave locks never look like wet plastic while RE_Direct_Hair draws silky dual-lobe sheen
        const phys = std as THREE.MeshPhysicalMaterial
        if ('specularIntensity' in phys && typeof phys.specularIntensity === 'number') {
          phys.specularIntensity = Math.min(Math.max(phys.specularIntensity, 0.18), 0.28)
        }
        std.roughness = Math.max(0.40, Math.min(std.roughness, 0.50))
        std.envMapIntensity = 0.25
      } else if (isEye && std) {
        std.roughness = 0.03
      } else if (isColor && name === 'eyeTearline' && std) {
        // Pure transparent liquid specular meniscus (never opaque white diffuse tape along the lower eyelid)
        std.color.set('#030303')
        std.vertexColors = false
        std.roughness = 0.015
        std.metalness = 0.0
        std.opacity = 0.14
        std.transparent = true
        std.depthWrite = false
      } else if (isColor && name === 'teeth' && std) {
        std.roughness = Math.min(std.roughness, 0.10)
      } else if (isColor && name === 'tongue' && std) {
        std.roughness = Math.min(std.roughness, 0.18)
      }
      const step = !colored || !lit ? undefined : isSkin ? this.light.skin : isHair ? this.light.hair : isEye ? this.light.eye : this.light.lit
      withGrow(material, uniforms, step)
      if (colored) {
        if (transparent) { material.transparent = true; material.depthWrite = false }
        instance.colored.push(material)
        instance.base.set(material, material.opacity)
      } else instance.depth.push(material)
      instance.sides.set(material, material.side)
      return material
    }
    let clay: THREE.Material | null = null
    const clayOf = () => clay ??= keep(new THREE.MeshStandardMaterial({
      color: tint, roughness: 0.82, metalness: 0,
      // the wire sits on the surface without fighting it
      ...layer.shading === 'wire' ? { polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 } : {},
    }))
    let vertex: THREE.Material | null = null
    // vertex colours exactly as written: unlit, no tone curve
    const vertexOf = () => vertex ??= keep(new THREE.MeshBasicMaterial({ vertexColors: true, toneMapped: false }))
    const ownOf = (original: THREE.Material) => {
      let copy = made.get(original)
      if (!copy) {
        copy = keep(original.clone())
        // a masked material (hair cards, lashes) fades its cut-out edge over the antialiasing samples instead of stepping
        if (copy.alphaTest > 0) copy.alphaToCoverage = true
        made.set(original, copy)
      }
      return copy
    }
    // the depth the layer casts its shadow and its occlusion with, cut while it grows (a masked material's own, with its holes)
    const twins = new Map<THREE.Material | null, THREE.Material>()
    const twinOf = (material: THREE.Material | null) => {
      const masked = material && material.alphaTest > 0 ? material : null
      let twin = twins.get(masked)
      if (!twin) {
        twin = depthTwin(uniforms, masked ?? undefined)
        instance.depth.push(twin)
        instance.sides.set(twin, twin.side)
        twins.set(masked, twin)
      }
      return twin
    }
    let wire: THREE.Material | null = null
    let depth: THREE.Material | null = null
    for (const mesh of instance.meshes) {
      const original = instance.originals.get(mesh)!
      if (layer.shading === 'color') mesh.material = Array.isArray(original) ? original.map(ownOf) : ownOf(original)
      else if (layer.shading === 'vertex' && mesh.geometry.attributes.color) mesh.material = vertexOf()
      else mesh.material = clayOf()
      mesh.renderOrder = base + 1
      // a see-through layer neither casts the key's shadow nor takes one (the soft shadow map draws every receiver too);
      // delicate translucent/masked eye parts (lashes, wet tearline, socket, lid shade) never cast blocky shadow-map dots
      const eyeOverlay = [mesh.material].flat().some((material) =>
        material.name === 'lashes' || material.name === 'brows' || material.name === 'eyeTearline' || material.name === 'eyeShade' || material.name === 'eyeSocket')
      mesh.castShadow = !transparent && !eyeOverlay
      mesh.receiveShadow = !transparent && !eyeOverlay
      mesh.userData.skipOcclusion = eyeOverlay
      mesh.customDepthMaterial = twinOf([mesh.material].flat().find((material) => material.alphaTest > 0) ?? null)
      if (layer.shading === 'wire') {
        wire ??= keep(new THREE.MeshBasicMaterial({ color: WIRE, wireframe: true, transparent: true, opacity: 0.35, depthWrite: false }), false)
        instance.extras.push(overlayOf(mesh, wire, base + 2))
      }
      if (transparent) {
        // the layer's nearest surface first, depth only, so its inner faces do not show through it
        depth ??= keep(new THREE.MeshBasicMaterial({ colorWrite: false, transparent: true, depthWrite: true }), false)
        instance.extras.push(overlayOf(mesh, depth, base))
      }
    }
    for (const stroke of instance.strokes) {
      const original = instance.originals.get(stroke)!
      const materials = [original].flat().map((material) => {
        const copy = ownOf(material) as THREE.LineBasicMaterial
        if (layer.tint && layer.shading !== 'color' && copy.color) copy.color.set(layer.tint)
        return copy
      })
      stroke.material = materials.length === 1 ? materials[0]! : materials
      stroke.renderOrder = base + 1
    }
  }

  /** Takes a layer's look off: its own materials back, the overlays out, the made materials freed (never the file's textures). */
  private unlook(instance: Instance): void {
    for (const extra of instance.extras) extra.removeFromParent()
    for (const [object, material] of instance.originals) {
      const mesh = object as THREE.Mesh
      mesh.material = material
      mesh.castShadow = mesh.receiveShadow = false
      mesh.customDepthMaterial = undefined
    }
    for (const material of [...instance.colored, ...instance.depth]) freeMaterial(material, false)
    instance.extras = []
    instance.colored = []
    instance.depth = []
    instance.sides.clear()
    instance.base.clear()
    instance.lookKey = ''
    instance.growing = false
  }

  /** The grid under every loaded layer; the light's floor, shadow and occlusion fitted to the layers shown (all of them when none is). */
  private placeFloor(): void {
    const box = new THREE.Box3()
    for (const instance of this.instances.values()) if (instance.root) box.union(instance.box)
    const empty = box.isEmpty()
    this.grid.visible = !empty
    const shown = new THREE.Box3()
    for (const instance of this.instances.values()) if (instance.root && instance.shown) shown.union(instance.box)
    this.light.fit(shown.isEmpty() ? box : shown)
    if (empty) return
    const size = box.getSize(new THREE.Vector3())
    const center = box.getCenter(new THREE.Vector3())
    const reach = Math.max(size.x, size.y, size.z)
    this.grid.scale.setScalar(reach * 3)
    this.gridCell = reach * 3 / 20
    this.gridCenter.set(center.x, box.min.y + reach * 1e-4, center.z)
    this.grid.position.copy(this.gridCenter)
  }

  // ---- motion

  private applyClip(): void {
    const clip = this.clip
    let target: { instance: Instance; clip: THREE.AnimationClip } | null = null
    if (clip) {
      const candidates = [...this.instances.values()].sort((a, b) => Number(b.layer.visible) - Number(a.layer.visible))
      for (const instance of candidates) {
        const found = instance.root ? instance.entry.gltf?.animations.find((item) => item.name === clip.name) : undefined
        if (found) { target = { instance, clip: found }; break }
      }
    }
    const running = this.action
    if (running && (!target || running.instance !== target.instance || running.action.getClip() !== target.clip)) {
      // stopping hands the bones and face shapes back to their rest
      running.action.stop()
      running.instance.mixer?.update(0)
      this.action = null
      this.walked = 0
      this.endFollow()
      this.applyMorphs()
    }
    if (!target || !clip) { this.clipTime = undefined; return }
    const instance = target.instance
    instance.mixer ??= new THREE.AnimationMixer(instance.root!)
    if (!this.action) {
      const action = instance.mixer.clipAction(target.clip)
      action.setLoop(THREE.LoopRepeat, Infinity)
      action.play()
      this.action = { instance, action }
      this.clipTime = undefined
      this.beginFollow(instance, target.clip)
    }
    const action = this.action.action
    action.paused = !clip.playing
    if (clip.time !== undefined && clip.time !== this.clipTime) {
      action.time = Math.min(Math.max(0, clip.time), target.clip.duration)
      this.walked = groundSpeedOf(target.clip.userData) * action.time
      this.followState = null
    }
    this.clipTime = clip.time
    instance.mixer.update(0)
    this.last = 0
  }

  /** The camera follows a clip that travels (its root moves more than FOLLOW_TRAVEL_M over the floor): the clip's root bone, found and measured once. */
  private beginFollow(instance: Instance, clip: THREE.AnimationClip): void {
    this.endFollow()
    const skinned = instance.meshes.find((mesh): mesh is THREE.SkinnedMesh => (mesh as THREE.SkinnedMesh).isSkinnedMesh)
    const root = skinned?.skeleton.bones.find((bone) => !(bone.parent as THREE.Bone | null)?.isBone)
    const track = root ? clip.tracks.find((item) => item.name.startsWith(`${root.name}.`) && item.name.endsWith('.position')) : undefined
    if (!root || !track) return
    if (floorTravel(track.values) > FOLLOW_TRAVEL_M) this.followBone = root
  }

  /** Moves the camera and its target by the same step, so the user's orbit and zoom are kept. */
  private carry(step: THREE.Vector3): void {
    this.camera.position.add(step)
    this.controls.target.add(step)
    this.followShift.add(step)
  }

  private follow(dt: number): void {
    const bone = this.followBone
    if (!bone) return
    bone.updateWorldMatrix(true, false)
    bone.getWorldPosition(this.followNow)
    const next = followStep(this.followState, [this.followNow.x, this.followNow.z], dt)
    this.followState = next.state
    if (next.step[0] !== 0 || next.step[1] !== 0) this.carry(new THREE.Vector3(next.step[0], 0, next.step[1]))
  }

  /** The clip stopped: the character is back at its rest place, so the camera goes back by what it travelled. */
  private endFollow(): void {
    if (this.followShift.lengthSq() > 0) {
      this.camera.position.sub(this.followShift)
      this.controls.target.sub(this.followShift)
    }
    this.followShift.set(0, 0, 0)
    this.followBone = null
    this.followState = null
  }

  private applyMorphs(): void {
    const morphs = this.morphs
    for (const instance of this.instances.values()) {
      for (const mesh of instance.meshes) {
        const dictionary = mesh.morphTargetDictionary
        const influences = mesh.morphTargetInfluences
        if (!dictionary || !influences) continue
        for (const [name, index] of Object.entries(dictionary)) {
          if (name in morphs) influences[index] = morphs[name]!
          else if (this.morphsSet.has(name)) influences[index] = 0
        }
      }
    }
    this.morphsSet = new Set(Object.keys(morphs))
  }

  // ---- status

  private emit(): void {
    const loading: ViewerStatus['loading'] = []
    const errors: ViewerStatus['errors'] = []
    const clips = new Set<string>()
    const morphs = new Set<string>()
    let triangles = 0
    for (const layer of this.layers) {
      const instance = this.instances.get(layer.id)
      if (!instance) continue
      const entry = instance.entry
      const error = instance.error ?? entry.error
      if (error) errors.push({ id: layer.id, message: error })
      else if (!entry.gltf) loading.push({ id: layer.id, fraction: entry.fraction === null ? null : Math.round(entry.fraction * 100) / 100 })
      if (!instance.root) continue
      for (const clip of entry.gltf?.animations ?? []) clips.add(clip.name)
      for (const mesh of instance.meshes) for (const name of Object.keys(mesh.morphTargetDictionary ?? {})) morphs.add(name)
      if (instance.shown) triangles += instance.triangles
    }
    const status: ViewerStatus = { loading, errors, clips: [...clips], morphs: [...morphs], triangles }
    const key = JSON.stringify(status)
    if (key === this.statusKey) return
    this.statusKey = key
    this.onStatus(status)
  }
}
