import * as THREE from 'three'

/**
 * The grow cut, added to every material the viewer draws with: above the cut nothing is drawn; looking into the cut, the inside
 * (the back faces) is one flat cap colour, so a closed layer reads as solid rather than a hollow shell; a soft warm band glows just
 * under the cut so it reads as growing. Off (`uGrowOn` 0) the material draws as it always does. The uniforms are one object per
 * layer, shared by all its materials and its depth twins (the shadow and the occlusion stop at the cut too), so moving the cut never
 * recompiles anything.
 */

export type GrowUniforms = {
  uGrowOn: { value: number }
  uGrowHeight: { value: number }
  uGrowBand: { value: number }
  uGrowCap: { value: THREE.Color }
  uGrowGlow: { value: THREE.Color }
}

export function growUniforms(): GrowUniforms {
  return {
    uGrowOn: { value: 0 },
    uGrowHeight: { value: 0 },
    uGrowBand: { value: 0.01 },
    uGrowCap: { value: new THREE.Color('#7a4a40') },
    uGrowGlow: { value: new THREE.Color('#ffcf7a') },
  }
}

const VERTEX_HEAD = '#include <common>\nvarying vec3 vGrowWorld;'
const VERTEX_BODY = '#include <project_vertex>\nvGrowWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;'
const FRAGMENT_HEAD = '#include <common>\nvarying vec3 vGrowWorld;\nuniform float uGrowOn;\nuniform float uGrowHeight;\nuniform float uGrowBand;\nuniform vec3 uGrowCap;\nuniform vec3 uGrowGlow;'
const FRAGMENT_CUT = 'void main() {\n\tif (uGrowOn > 0.5 && vGrowWorld.y > uGrowHeight) discard;'
const FRAGMENT_LOOK = `#include <opaque_fragment>
	if (uGrowOn > 0.5) {
		if (!gl_FrontFacing) gl_FragColor.rgb = uGrowCap;
		float growEdge = 1.0 - smoothstep(0.0, uGrowBand, uGrowHeight - vGrowWorld.y);
		gl_FragColor.rgb = mix(gl_FragColor.rgb, uGrowGlow, growEdge * 0.8);
	}`

/**
 * Gives `material` the grow cut driven by `uniforms` (replacing any compile hook it had); `also`, when given, patches the shader
 * further in the same hook and names the programs it makes (the studio light's occlusion read, `StudioLook.lit`, or skin's,
 * `StudioLook.skin`).
 */
export function withGrow<T extends THREE.Material>(material: T, uniforms: GrowUniforms, also?: { key: string; patch: (shader: THREE.WebGLProgramParametersWithUniforms) => void }): T {
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms)
    shader.vertexShader = shader.vertexShader.replace('#include <common>', VERTEX_HEAD).replace('#include <project_vertex>', VERTEX_BODY)
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>', FRAGMENT_HEAD).replace('void main() {', FRAGMENT_CUT)
      .replace('#include <opaque_fragment>', FRAGMENT_LOOK)
    also?.patch(shader)
  }
  material.customProgramCacheKey = () => also ? `viewer3d-grow-${also.key}` : 'viewer3d-grow'
  material.needsUpdate = true
  return material
}

/**
 * The depth a layer casts its shadow and its occlusion with: nothing above the cut while it grows. One per layer, or one per
 * masked material (`source` with an alpha test: its cut-out holes cast nothing either).
 */
export function depthTwin(uniforms: GrowUniforms, source?: THREE.Material): THREE.MeshDepthMaterial {
  const masked = source && source.alphaTest > 0 ? source as THREE.MeshStandardMaterial : null
  const twin = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    ...masked ? { map: masked.map, alphaMap: masked.alphaMap, alphaTest: masked.alphaTest } : {},
  })
  twin.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms)
    shader.vertexShader = shader.vertexShader.replace('#include <common>', VERTEX_HEAD).replace('#include <project_vertex>', VERTEX_BODY)
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>', FRAGMENT_HEAD).replace('void main() {', FRAGMENT_CUT)
  }
  twin.customProgramCacheKey = () => 'viewer3d-grow-depth'
  return twin
}

/** Frees a material and, when `textures`, every texture it holds (a loaded file's own materials). */
export function freeMaterial(material: THREE.Material, textures: boolean): void {
  if (textures) {
    for (const value of Object.values(material)) {
      const texture = value as THREE.Texture | null
      if (!texture?.isTexture) continue
      texture.dispose()
      ;(texture.image as ImageBitmap | undefined)?.close?.()
    }
  }
  material.dispose()
}

/**
 * A second draw of `mesh`'s own geometry with another material (the wire overlay, the depth pre-pass): a child with no transform of
 * its own, bound to the same skeleton and sharing the same morph weights, so it follows every pose and face shape.
 */
export function overlayOf(mesh: THREE.Mesh, material: THREE.Material, renderOrder: number): THREE.Mesh {
  const skinned = mesh as THREE.SkinnedMesh
  let copy: THREE.Mesh
  if (skinned.isSkinnedMesh) {
    const twin = new THREE.SkinnedMesh(mesh.geometry, material)
    twin.bindMode = skinned.bindMode
    twin.bind(skinned.skeleton, skinned.bindMatrix)
    copy = twin
  } else copy = new THREE.Mesh(mesh.geometry, material)
  if (mesh.morphTargetInfluences) copy.morphTargetInfluences = mesh.morphTargetInfluences
  if (mesh.morphTargetDictionary) copy.morphTargetDictionary = mesh.morphTargetDictionary
  copy.frustumCulled = mesh.frustumCulled
  copy.renderOrder = renderOrder
  copy.raycast = () => {}
  copy.userData.viewerOverlay = true
  mesh.add(copy)
  return copy
}
