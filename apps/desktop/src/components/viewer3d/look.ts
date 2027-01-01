import * as THREE from 'three'
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js'
import type { ViewerLighting } from './types'
import { occlusionSize, rigTurn, shadowReach, splitSpans, turnedDirection, type Vec3 } from './viewer-math'

/**
 * The viewer's digital-human studio renderer. Calibrated 3-point portrait lighting rigs with ACES Filmic tone mapping, crisp
 * specular softbox IBL for eye catchlights, VSM shadows, GTAO depth occlusion, and three dedicated digital-human shaders:
 * - `skin`: Pre-integrated Penner/Jimenez terminator subsurface scattering + back-scatter ear/nostril translucency + dual-lobe
 *   GGX specular (sebum oil micro-lobe + dermis velvet lobe) + distance-faded close-up micro-pore detail normal + vellus sheen.
 * - `hair`: Kajiya-Kay / Marschner dual-lobe anisotropic strand specular (root-shifted cuticle highlight + tip-shifted melanin
 *   secondary sheen + backlit rim transmission) aligned along UV bitangent hair flow.
 * - `eye`: Wet curved cornea clearcoat + view-dependent corneal refraction parallax + opposite-side concave iris caustic bounce +
 *   natural upper-lid socket shadow.
 */

type LightSpec = { color: string; intensity: number; direction: Vec3 }
type LightingRig = {
  exposure: number
  key: LightSpec
  fill: LightSpec
  rims: readonly [LightSpec, LightSpec]
  environment: number
  dome: { floor: string; wall: string; ceiling: string; keyPower: number; topPower: number; fillPower: number; rimPower: number }
}

export const LIGHTING_RIGS: Record<ViewerLighting, LightingRig> = {
  studio: {
    exposure: 0.96,
    key: { color: '#fff5ea', intensity: 2.15, direction: [-0.85, 0.72, 0.85] as Vec3 },
    fill: { color: '#c8dcff', intensity: 0.46, direction: [1.15, 0.22, 0.55] as Vec3 },
    rims: [
      { color: '#e6efff', intensity: 1.25, direction: [-0.95, 0.72, -1.15] as Vec3 },
      { color: '#ffeedd', intensity: 0.85, direction: [1.05, 0.62, -1.0] as Vec3 },
    ],
    environment: 0.46,
    dome: { floor: '#121110', wall: '#282624', ceiling: '#403f3d', keyPower: 5.5, topPower: 1.5, fillPower: 0.85, rimPower: 3.6 },
  },
  dramatic: {
    exposure: 0.94,
    key: { color: '#ffefe0', intensity: 2.65, direction: [-1.1, 0.68, 0.55] as Vec3 },
    fill: { color: '#9ebce8', intensity: 0.24, direction: [1.2, 0.18, 0.45] as Vec3 },
    rims: [
      { color: '#d8e8ff', intensity: 1.75, direction: [-0.95, 0.75, -1.15] as Vec3 },
      { color: '#ffe4cc', intensity: 1.15, direction: [1.1, 0.55, -1.0] as Vec3 },
    ],
    environment: 0.30,
    dome: { floor: '#0b0a0a', wall: '#181716', ceiling: '#2a2928', keyPower: 7.2, topPower: 1.0, fillPower: 0.42, rimPower: 4.8 },
  },
  daylight: {
    exposure: 0.98,
    key: { color: '#fff7e8', intensity: 2.30, direction: [-0.72, 1.15, 0.78] as Vec3 },
    fill: { color: '#b8d4ff', intensity: 0.72, direction: [1.05, 0.55, 0.65] as Vec3 },
    rims: [
      { color: '#dcecff', intensity: 0.75, direction: [-0.95, 0.65, -1.1] as Vec3 },
      { color: '#fff2e2', intensity: 0.58, direction: [1.05, 0.55, -1.0] as Vec3 },
    ],
    environment: 0.68,
    dome: { floor: '#26231e', wall: '#606e80', ceiling: '#8eaac9', keyPower: 5.8, topPower: 2.4, fillPower: 1.25, rimPower: 2.8 },
  },
  flat: {
    exposure: 1.0,
    key: { color: '#fff9f4', intensity: 1.75, direction: [-0.45, 0.65, 1.25] as Vec3 },
    fill: { color: '#e6edff', intensity: 0.85, direction: [1.15, 0.25, 0.75] as Vec3 },
    rims: [
      { color: '#eef3ff', intensity: 1.05, direction: [-1.0, 0.65, -1.1] as Vec3 },
      { color: '#fff4ea', intensity: 0.72, direction: [1.1, 0.75, -1.0] as Vec3 },
    ],
    environment: 0.78,
    dome: { floor: '#262422', wall: '#545250', ceiling: '#7a7876', keyPower: 4.8, topPower: 1.8, fillPower: 1.1, rimPower: 3.2 },
  },
} as const

export const STUDIO = {
  ...LIGHTING_RIGS.studio,
  shadow: { size: 2048, radius: 6, blurSamples: 8, bias: -0.00035, normalBias: 0.0022, floor: 0.48 },
  occlusion: { scale: 1, radius: 0.045, strength: 1.25, thickness: 1, distanceExponent: 1, distanceFallOff: 1, samples: 16, direct: 0.08, floor: 0.58 },
} as const

/** Skin shader physical parameters (refined hemoglobin scatter, T-zone dual-lobe specular, fine sub-mm micro-pores, grazing vellus fuzz). */
export const SKIN = {
  base: 0.08,
  wrap: 0.42,
  reach: 0.008,
  blood: [1.0, 0.30, 0.16] as Vec3,
  hue: 0.45,
  shadow: 0.36,
  specular: 0.56,
  sheen: 0.085,
  poreStrength: 0.07,
} as const

export type OcclusionUniforms = {
  uSsao: { value: THREE.Texture | null }
  uSsaoTexel: { value: THREE.Vector2 }
  uSsaoDirect: { value: number }
}

export type SkinUniforms = {
  uSkinBlood: { value: THREE.Vector3 }
  uSkinBase: { value: number }
  uSkinWrap: { value: number }
  uSkinReach: { value: number }
  uSkinHue: { value: number }
  uSkinShadow: { value: number }
  uSkinSpecular: { value: number }
  uSkinSheen: { value: number }
  uSkinPore: { value: number }
}

/** A compile step added to a material (`withGrow`'s `also`): its shader patch and the key its programs are cached under. */
export type ShaderStep = { key: string; patch: (shader: THREE.WebGLProgramParametersWithUniforms) => void }

/** The two layers of a compare and where the view splits between them (0..1). */
export type LookSplit = { left: THREE.Object3D; right: THREE.Object3D; split: number }

const OCCLUSION_HEAD = '#include <common>\nuniform sampler2D uSsao;\nuniform vec2 uSsaoTexel;\nuniform float uSsaoDirect;'
const OCCLUSION_READ = `#include <aomap_fragment>
	{
		float ssao = texture2D( uSsao, gl_FragCoord.xy * uSsaoTexel ).r;
		reflectedLight.indirectDiffuse *= ssao;
		reflectedLight.directDiffuse *= mix( 1.0, ssao, uSsaoDirect );
		#if defined( USE_ENVMAP ) && defined( STANDARD )
			float ssaoNV = saturate( dot( geometryNormal, geometryViewDir ) );
			reflectedLight.indirectSpecular *= computeSpecularOcclusion( ssaoNV, ssao, material.roughness );
		#endif
	}`
const FLOOR_HEAD = `${OCCLUSION_HEAD}\nvarying vec2 vFloorUv;\nuniform float uFloorShade;\nuniform float uFloorOcclusion;`
const FLOOR_LOOK = `
	float fade = 1.0 - smoothstep( 0.18, 0.5, length( vFloorUv - 0.5 ) );
	float occlusion = ( 1.0 - texture2D( uSsao, gl_FragCoord.xy * uSsaoTexel ).r ) * uFloorOcclusion;
	float shade = uFloorShade * ( 1.0 - getShadowMask() );
	gl_FragColor = vec4( color, fade * ( 1.0 - ( 1.0 - shade ) * ( 1.0 - occlusion ) ) );`

// ---- Digital-human SKIN shader (Pre-integrated terminator SSS + back-scatter + dual-lobe GGX + close-up procedural micro-pores)

const SKIN_VERTEX_HEAD = '#include <common>\nattribute float skinCurvature;\nvarying float vSkinCurvature;\nvarying vec2 vSkinUv;'
const SKIN_VERTEX_BODY = `#include <begin_vertex>
vSkinCurvature = skinCurvature;
#if defined( USE_UV ) || defined( USE_MAP ) || defined( USE_NORMALMAP )
	vSkinUv = uv;
#else
	vSkinUv = vec2( 0.5 );
#endif`

const SKIN_HEAD = `#include <lights_physical_pars_fragment>
uniform vec3 uSkinBlood;
uniform float uSkinBase;
uniform float uSkinWrap;
uniform float uSkinReach;
uniform float uSkinHue;
uniform float uSkinShadow;
uniform float uSkinSpecular;
uniform float uSkinSheen;
uniform float uSkinPore;
varying float vSkinCurvature;
varying vec2 vSkinUv;
float skinHash21( vec2 p ) {
	p = fract( p * vec2( 234.34, 435.345 ) );
	p += dot( p, p + 34.23 );
	return fract( p.x * p.y );
}
float skinValueNoise( vec2 p ) {
	vec2 i = floor( p );
	vec2 f = fract( p );
	vec2 u = f * f * ( 3.0 - 2.0 * f );
	float a = skinHash21( i );
	float b = skinHash21( i + vec2( 1.0, 0.0 ) );
	float c = skinHash21( i + vec2( 0.0, 1.0 ) );
	float d = skinHash21( i + vec2( 1.0, 1.0 ) );
	return mix( mix( a, b, u.x ), mix( c, d, u.x ), u.y );
}
float skinPoreHeight( vec2 uv ) {
	// Fine sub-millimetre cellular micro-pores + soft dermis grain (never coarse orange-peel pitting)
	float p1 = skinValueNoise( uv * 1350.0 );
	float p2 = skinValueNoise( uv * 2700.0 + vec2( 13.7, 7.1 ) );
	float pit = pow( clamp( p1, 0.0, 1.0 ), 1.8 ) * 0.55 + p2 * 0.45;
	return pit;
}
vec3 skinScatter( const in vec3 albedo ) {
	return mix( uSkinBlood, albedo / max( max( albedo.r, max( albedo.g, albedo.b ) ), 1e-4 ), uSkinHue );
}
void RE_Direct_Skin( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
	float nl = dot( geometryNormal, directLight.direction );
	float nv = saturate( dot( geometryNormal, geometryViewDir ) );
	vec3 irradiance = saturate( nl ) * directLight.color;
	float curv = saturate( vSkinCurvature * uSkinReach );
	vec3 scatterTint = skinScatter( material.diffuseColor );
	// Attenuate SSS inside dark cavities/crevices (eye sockets, nostrils, lashlines) so shadows stay dark and natural
	float cavityDamp = smoothstep( 0.08, 0.38, dot( material.diffuseColor, vec3( 0.299, 0.587, 0.114 ) ) );
	// Refined Penner-style terminator SSS: subtle warm hemoglobin shift across the shadow terminator (never neon orange)
	vec3 wrap = ( uSkinBase + uSkinWrap * curv * cavityDamp ) * scatterTint;
	vec3 wrappedDiffuse = saturate( ( vec3( nl ) + wrap ) / ( 1.0 + wrap ) );
	float terminatorBand = exp( -pow( ( nl - 0.02 ) / 0.30, 2.0 ) ) * smoothstep( -0.32, 0.16, nl );
	vec3 sssGlow = terminatorBand * ( 0.032 + 0.055 * curv ) * cavityDamp * scatterTint * vec3( 1.0, 0.44, 0.26 );
	// Thin-tissue back-scatter translucency (ears, nostril wings, lips when genuinely backlit by rim light)
	vec3 backDir = normalize( directLight.direction + geometryNormal * 0.36 );
	float backScatter = pow( saturate( dot( geometryViewDir, -backDir ) ), 4.2 ) * ( 0.03 + 0.22 * curv ) * cavityDamp * smoothstep( 0.18, -0.35, nl );
	vec3 scattered = ( wrappedDiffuse + sssGlow + backScatter * scatterTint * vec3( 1.0, 0.34, 0.16 ) ) * directLight.color;
	// Anatomically-gated dual-lobe GGX specular: velvety satin on dry body skin, subtle sebum oil highlight on T-zone/nose/lips
	float tzoneOil = 1.0 - smoothstep( 0.38, 0.54, material.roughness );
	PhysicalMaterial oilMat = material;
	oilMat.roughness = max( 0.12, material.roughness * 0.52 );
	vec3 specBroad = BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, material );
	vec3 specOil = BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, oilMat );
	reflectedLight.directSpecular += irradiance * mix( specBroad, 0.84 * specBroad + 0.16 * specOil, tzoneOil ) * material.multiScatteringCompensation;
	// Soft grazing-angle vellus peach-fuzz sheen along cheek, jaw and shoulder silhouettes
	float fuzz = pow( 1.0 - nv, 4.0 ) * uSkinSheen * smoothstep( 0.28, 0.52, material.roughness );
	reflectedLight.directSpecular += scattered * fuzz * mix( vec3( 1.0 ), material.diffuseColor, 0.50 );
	vec3 halfDir = normalize( directLight.direction + geometryViewDir );
	vec3 F = F_Schlick( material.specularColorBlended, material.specularF90, saturate( dot( geometryViewDir, halfDir ) ) );
	reflectedLight.directDiffuse += scattered * BRDF_Lambert( material.diffuseContribution ) * ( 1.0 - F );
}
#undef RE_Direct
#define RE_Direct RE_Direct_Skin`

const SKIN_NORMAL_DETAIL = `#include <normal_fragment_maps>
	#if defined( USE_NORMALMAP_TANGENTSPACE )
	{
		// Distance-faded close-up micro-pore normal detail (crisp at portrait zoom, alias-free at full body, off on wet lips)
		float uvStep = length( fwidth( vSkinUv ) );
		float detailFade = ( 1.0 - smoothstep( 0.00055, 0.0024, uvStep ) ) * smoothstep( 0.25, 0.40, roughnessFactor );
		if ( detailFade > 0.01 && uSkinPore > 0.001 ) {
			float eps = 0.00038;
			float h0 = skinPoreHeight( vSkinUv );
			float hx = skinPoreHeight( vSkinUv + vec2( eps, 0.0 ) ) - h0;
			float hy = skinPoreHeight( vSkinUv + vec2( 0.0, eps ) ) - h0;
			float amp = uSkinPore * detailFade;
			normal = normalize( normal + ( tbn[ 0 ] * ( -hx * amp ) + tbn[ 1 ] * ( -hy * amp ) ) );
		}
	}
	#endif`

const SKIN_REFLECTION = `#include <lights_physical_fragment>
	#ifndef PHYSICAL
		material.specularColor *= uSkinSpecular;
		material.specularColorBlended *= uSkinSpecular;
	#endif`

const DIRECTIONAL_SHADOW = 'directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( directionalShadowMap[ i ]'
/** The key's shadow on skin: its edge lingers in the scattering channels (full light and full shadow are unchanged). */
function skinLights(): string {
  const chunk = THREE.ShaderChunk.lights_fragment_begin
  const at = chunk.indexOf(DIRECTIONAL_SHADOW)
  const end = chunk.indexOf(': 1.0;', at)
  if (at < 0 || end < 0) throw new Error('three.js changed its directional shadow; the skin shader needs updating.')
  const shadow = chunk.slice(at + 'directLight.color *= '.length, end + ': 1.0'.length)
  return `${chunk.slice(0, at)}directLight.color *= pow( vec3( ${shadow} ), vec3( 1.0 ) - uSkinShadow * skinScatter( material.diffuseColor ) );${chunk.slice(end + ': 1.0;'.length)}`
}

// ---- Digital-human HAIR shader (Smooth-tangent Kajiya-Kay / Marschner dual-lobe specular + backlit rim transmission)

const HAIR_VERTEX_HEAD = '#include <common>\nvarying vec2 vHairUv;\nvarying vec3 vHairBitangent;'
const HAIR_VERTEX_BODY = `#include <begin_vertex>
#if defined( USE_UV ) || defined( USE_MAP ) || defined( USE_NORMALMAP )
	vHairUv = uv;
#else
	vHairUv = vec2( 0.5 );
#endif
#ifdef USE_TANGENT
	// Three.js already skins and transforms smooth per-vertex bitangent (+v along hair strands) in normal_vertex
	vHairBitangent = vBitangent;
#else
	// Smooth gravity flow fallback for legacy meshes without TANGENT (never discontinuous per-triangle dFdx/dFdy)
	vHairBitangent = normalize( ( viewMatrix * vec4( 0.0, -1.0, 0.0, 0.0 ) ).xyz );
#endif`

const HAIR_HEAD = `#include <lights_physical_pars_fragment>
varying vec2 vHairUv;
varying vec3 vHairBitangent;
vec3 gHairTangent = vec3( 0.0, -1.0, 0.0 );
float gHairShift = 0.0;
float hairKajiyaSpecular( const in vec3 T, const in vec3 V, const in vec3 L, const in float exponent ) {
	vec3 H = normalize( L + V );
	float dotTH = dot( T, H );
	float sinTH = sqrt( max( 0.0, 1.0 - dotTH * dotTH ) );
	float dirAtten = smoothstep( -1.0, 0.0, dotTH );
	return dirAtten * pow( sinTH, exponent );
}
void RE_Direct_Hair( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
	vec3 L = directLight.direction;
	vec3 V = geometryViewDir;
	vec3 N = geometryNormal;
	vec3 T = normalize( gHairTangent );
	float nl = dot( N, L );
	float nv = saturate( abs( dot( N, V ) ) );
	// Wrapped fiber diffuse (cylindrical strand light scatter preserving deep natural hair pigment)
	float wrapDiffuse = mix( 0.14, 1.0, saturate( ( nl + 0.42 ) / 1.42 ) );
	reflectedLight.directDiffuse += directLight.color * wrapDiffuse * BRDF_Lambert( material.diffuseContribution );
	// Physically-scaled Marschner / Kajiya-Kay lobes (silky dielectric keratin F0 ~0.025, rich melanin sheen, never wet plastic)
	float gloss = clamp( 1.0 - material.roughness, 0.15, 0.85 );
	float fresnel = 0.022 + 0.11 * pow( 1.0 - nv, 4.0 );
	// Primary lobe (R): delicate crisp cuticle sheen shifted toward root
	vec3 T1 = normalize( T + N * ( -0.06 + gHairShift * 0.18 ) );
	float spec1 = hairKajiyaSpecular( T1, V, L, mix( 48.0, 140.0, gloss ) ) * saturate( nl + 0.25 );
	// Secondary lobe (TRT): warm melanin-tinted internal scatter shifted toward tip
	vec3 T2 = normalize( T + N * ( 0.11 + gHairShift * 0.24 ) );
	float spec2 = hairKajiyaSpecular( T2, V, L, mix( 16.0, 44.0, gloss ) ) * saturate( nl + 0.35 );
	vec3 melaninTint = sqrt( max( material.diffuseColor, vec3( 0.002 ) ) ) * 0.38 + material.diffuseColor * 1.25;
	// Rim backlit transmission (TT): soft sunlit halo on wispy locks
	float rimGlow = pow( saturate( dot( V, -L + N * 0.25 ) ), 4.2 ) * pow( 1.0 - nv, 1.8 );
	vec3 hairSpec = vec3( fresnel ) * spec1 + melaninTint * ( 0.28 * spec2 + 0.18 * rimGlow );
	reflectedLight.directSpecular += directLight.color * hairSpec;
}
#undef RE_Direct
#define RE_Direct RE_Direct_Hair`

const HAIR_TANGENT_CAPTURE = `#include <normal_fragment_maps>
	{
		// Project smooth interpolated vertex strand direction onto the shaded tangent plane (zero triangle faceting)
		vec3 rawT = normalize( vHairBitangent );
		gHairTangent = normalize( rawT - normal * dot( normal, rawT ) + vec3( 0.0, 1e-5, 0.0 ) );
		#if defined( USE_NORMALMAP_TANGENTSPACE )
			gHairShift = clamp( mapN.x * 0.35, -0.35, 0.35 );
		#else
			gHairShift = ( fract( sin( dot( floor( vHairUv * vec2( 220.0, 24.0 ) ), vec2( 12.9898, 78.233 ) ) ) * 43758.5453 ) - 0.5 ) * 0.28;
		#endif
	}`

// ---- Digital-human EYE shader (Refractive curved cornea + concave iris caustic bounce + upper-lid socket shadow)

const EYE_VERTEX_HEAD = '#include <common>\nvarying vec2 vEyeUv;\nvarying vec3 vEyeLocalPos;'
const EYE_VERTEX_BODY = `#include <begin_vertex>
#if defined( USE_UV ) || defined( USE_MAP )
	vEyeUv = uv;
#else
	vEyeUv = vec2( 0.5 );
#endif
vEyeLocalPos = position;`

const EYE_HEAD = `#include <lights_physical_pars_fragment>
varying vec2 vEyeUv;
varying vec3 vEyeLocalPos;
void RE_Direct_Eye( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
	vec3 L = directLight.direction;
	vec3 V = geometryViewDir;
	vec3 N = geometryNormal;
	vec2 irisDelta = vEyeUv - vec2( 0.5 );
	float irisR = length( irisDelta );
	// Polar eye UV has the front gaze at (0.5, 0.5); iris occupies radius ~0..0.14
	float irisMask = 1.0 - smoothstep( 0.095, 0.145, irisR );
	// Soft upper-lid ambient shadow across the top of the eyeball
	float upperLidShadow = mix( 0.64, 1.0, smoothstep( 0.075, -0.025, irisDelta.y ) );
	// Concave iris caustic lighting: light refracting through the curved cornea illuminates the opposite side of the iris bowl
	vec3 scleraDiffuse = saturate( dot( N, L ) ) * directLight.color;
	vec3 tangentU = normalize( cross( vec3( 0.0, 1.0, 0.0 ), N ) + vec3( 1e-5, 0.0, 0.0 ) );
	vec3 tangentV = cross( N, tangentU );
	vec2 radDir = irisDelta / max( irisR, 1e-4 );
	vec3 concaveN = normalize( N - ( tangentU * radDir.x + tangentV * radDir.y ) * ( 0.62 * irisMask ) );
	float irisCaustic = saturate( dot( concaveN, L ) * 0.85 + 0.25 );
	vec3 eyeIrradiance = mix( scleraDiffuse, vec3( irisCaustic ) * directLight.color * 1.18, irisMask ) * upperLidShadow;
	reflectedLight.directDiffuse += eyeIrradiance * BRDF_Lambert( material.diffuseContribution );
	// Wet curved cornea clearcoat (IOR 1.38) + sharp studio softbox catchlight
	PhysicalMaterial corneaMat = material;
	corneaMat.roughness = mix( 0.085, 0.045, irisMask );
	corneaMat.specularColorBlended = vec3( mix( 0.026, 0.036, irisMask ) );
	corneaMat.specularF90 = 1.0;
	vec3 corneaSpec = BRDF_GGX( L, V, N, corneaMat ) * saturate( dot( N, L ) );
	vec3 halfDir = normalize( L + V );
	float catchlight = pow( saturate( dot( N, halfDir ) ), mix( 160.0, 520.0, irisMask ) ) * mix( 0.18, 0.85, irisMask );
	reflectedLight.directSpecular += directLight.color * ( corneaSpec + vec3( catchlight ) ) * mix( 0.75, 1.0, upperLidShadow );
}
#undef RE_Direct
#define RE_Direct RE_Direct_Eye`

const EYE_MAP_REFRACT = `#ifdef USE_MAP
	vec2 eyeSampleUv = vMapUv;
	{
		vec2 irisDelta = vEyeUv - vec2( 0.5 );
		float irisR = length( irisDelta );
		float irisMask = 1.0 - smoothstep( 0.08, 0.135, irisR );
		if ( irisMask > 0.001 ) {
			vec3 viewDir = normalize( vViewPosition );
			vec3 nrm = normalize( vNormal );
			vec3 refr = refract( -viewDir, nrm, 1.0 / 1.34 );
			vec3 tU = normalize( cross( vec3( 0.0, 1.0, 0.0 ), nrm ) + vec3( 1e-5, 0.0, 0.0 ) );
			vec3 tV = cross( nrm, tU );
			vec2 parallax = vec2( dot( refr, tU ), dot( refr, tV ) ) * ( 0.016 * irisMask );
			eyeSampleUv = clamp( vMapUv + parallax, vec2( 0.001 ), vec2( 0.999 ) );
		}
	}
	vec4 sampledDiffuseColor = texture2D( map, eyeSampleUv );
	#ifdef DECODE_VIDEO_TEXTURE
		sampledDiffuseColor = sRGBTransferEOTF( sampledDiffuseColor );
	#endif
	diffuseColor *= sampledDiffuseColor;
#endif`

/** A photo studio as an environment: dark contrasty room, crisp key softbox (for sharp eye catchlights), cool fill and two rim strips. */
function studioScene(rig: LightingRig): THREE.Scene {
  const scene = new THREE.Scene()
  const geometry = new THREE.SphereGeometry(10, 48, 24)
  const position = geometry.attributes.position!
  const floor = new THREE.Color(rig.dome.floor), wall = new THREE.Color(rig.dome.wall), ceiling = new THREE.Color(rig.dome.ceiling)
  const colors: number[] = []
  for (let i = 0; i < position.count; i++) {
    const y = position.getY(i) / 10
    const color = y < 0 ? floor.clone().lerp(wall, Math.max(0, 1 + y * 3)) : wall.clone().lerp(ceiling, y)
    colors.push(color.r, color.g, color.b)
  }
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
  scene.add(new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ side: THREE.BackSide, vertexColors: true })))
  const panel = (direction: Vec3, width: number, height: number, color: string, strength: number) => {
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, height), new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(strength), side: THREE.DoubleSide }))
    mesh.position.set(...direction).normalize().multiplyScalar(6)
    mesh.lookAt(0, 0, 0)
    scene.add(mesh)
  }
  // Crisp main softbox + smaller bright specular window for realistic portrait eye catchlights
  panel(rig.key.direction, 3.0, 3.0, rig.key.color, rig.dome.keyPower)
  panel([0, 1, 0.15], 4.5, 3.0, '#ffffff', rig.dome.topPower)
  panel(rig.fill.direction, 4.5, 3.2, rig.fill.color, rig.dome.fillPower)
  panel(rig.rims[0].direction, 1.0, 5.5, rig.rims[0].color, rig.dome.rimPower)
  panel(rig.rims[1].direction, 1.0, 5.5, rig.rims[1].color, rig.dome.rimPower * 0.72)
  return scene
}

function freeScene(scene: THREE.Object3D): void {
  scene.traverse((object) => {
    const mesh = object as THREE.Mesh
    if (!mesh.isMesh) return
    mesh.geometry.dispose()
    for (const material of [mesh.material].flat()) material.dispose()
  })
}

export class StudioLook {
  /** What every lit material reads (through `lit`): the occlusion buffer, its texel size and its share on direct light. */
  readonly occlusion: OcclusionUniforms
  readonly skinUniforms: SkinUniforms = {
    uSkinBlood: { value: new THREE.Vector3(...SKIN.blood) }, uSkinBase: { value: SKIN.base }, uSkinWrap: { value: SKIN.wrap }, uSkinReach: { value: SKIN.reach },
    uSkinHue: { value: SKIN.hue }, uSkinShadow: { value: SKIN.shadow }, uSkinSpecular: { value: SKIN.specular }, uSkinSheen: { value: SKIN.sheen },
    uSkinPore: { value: SKIN.poreStrength },
  }
  private preset: ViewerLighting = 'studio'
  private readonly lights: { light: THREE.DirectionalLight; direction: Vec3 }[] = []
  private readonly key: THREE.DirectionalLight
  private readonly fill: THREE.DirectionalLight
  private readonly rimLights: [THREE.DirectionalLight, THREE.DirectionalLight]
  private readonly floor: THREE.Mesh<THREE.PlaneGeometry, THREE.ShadowMaterial>
  private readonly depthTarget: THREE.WebGLRenderTarget
  private readonly depthOnly = new THREE.MeshBasicMaterial({ colorWrite: false })
  private readonly gtao: GTAOPass
  private readonly buffer = new THREE.Vector2()
  private readonly center = new THREE.Vector3()
  private readonly turnScratch = new THREE.Vector3()
  private environment: THREE.Texture | null = null
  private reach = 1
  private fitted = false

  constructor(private readonly renderer: THREE.WebGLRenderer, private readonly scene: THREE.Scene, camera: THREE.PerspectiveCamera) {
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = LIGHTING_RIGS.studio.exposure
    renderer.shadowMap.enabled = true
    renderer.shadowMap.type = THREE.VSMShadowMap

    const add = (spec: LightSpec) => {
      const light = new THREE.DirectionalLight(spec.color, spec.intensity)
      scene.add(light, light.target)
      this.lights.push({ light, direction: spec.direction })
      return light
    }
    const rig = LIGHTING_RIGS.studio
    const key = this.key = add(rig.key)
    key.castShadow = true
    key.shadow.mapSize.set(STUDIO.shadow.size, STUDIO.shadow.size)
    key.shadow.radius = STUDIO.shadow.radius
    key.shadow.blurSamples = STUDIO.shadow.blurSamples
    key.shadow.bias = STUDIO.shadow.bias
    this.fill = add(rig.fill)
    this.rimLights = [add(rig.rims[0]), add(rig.rims[1])]
    this.makeEnvironment()

    const depthTexture = new THREE.DepthTexture(1, 1)
    this.depthTarget = new THREE.WebGLRenderTarget(1, 1, { depthTexture, depthBuffer: true })
    this.gtao = new GTAOPass(scene, camera, 1, 1, { depthTexture })
    this.gtao.output = GTAOPass.OUTPUT.Off
    const occlusion = STUDIO.occlusion
    this.gtao.updateGtaoMaterial({
      scale: occlusion.strength, thickness: occlusion.thickness, distanceExponent: occlusion.distanceExponent, distanceFallOff: occlusion.distanceFallOff,
      samples: occlusion.samples,
    })
    this.occlusion = { uSsao: { value: this.gtao.gtaoMap }, uSsaoTexel: { value: new THREE.Vector2(1, 1) }, uSsaoDirect: { value: STUDIO.occlusion.direct } }

    // the floor catches the key's shadow and the occlusion at the feet, fading out towards its edge
    const shade = { uFloorShade: { value: STUDIO.shadow.floor }, uFloorOcclusion: { value: STUDIO.occlusion.floor } }
    const floorMaterial = new THREE.ShadowMaterial({ transparent: true, depthWrite: true })
    floorMaterial.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, this.occlusion, shade)
      shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nvarying vec2 vFloorUv;')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nvFloorUv = uv;')
      shader.fragmentShader = shader.fragmentShader.replace('#include <common>', FLOOR_HEAD)
        .replace('gl_FragColor = vec4( color, opacity * ( 1.0 - getShadowMask() ) );', FLOOR_LOOK)
    }
    floorMaterial.customProgramCacheKey = () => 'viewer3d-floor'
    this.floor = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), floorMaterial)
    this.floor.rotation.x = -Math.PI / 2
    this.floor.receiveShadow = true
    this.floor.visible = false
    this.floor.renderOrder = -1
    scene.add(this.floor)
  }

  /** Switches between calibrated lighting presets (`studio`, `dramatic`, `daylight`, `flat`) and rebuilds the IBL. */
  setLighting(preset: ViewerLighting): void {
    if (preset === this.preset) return
    this.preset = preset
    const rig = LIGHTING_RIGS[preset]
    this.renderer.toneMappingExposure = rig.exposure
    const specs: [THREE.DirectionalLight, LightSpec][] = [
      [this.key, rig.key],
      [this.fill, rig.fill],
      [this.rimLights[0], rig.rims[0]],
      [this.rimLights[1], rig.rims[1]],
    ]
    specs.forEach(([light, spec], index) => {
      light.color.set(spec.color)
      light.intensity = spec.intensity
      if (this.lights[index]) this.lights[index]!.direction = spec.direction
    })
    this.makeEnvironment()
  }

  /** A lit material's step: the occlusion read (the grow cut's compile hook runs it, `withGrow`'s `also`). */
  readonly lit: ShaderStep = { key: 'lit', patch: (shader) => this.readOcclusion(shader) }

  /** Skin's step: occlusion + terminator SSS + back-scatter + dual-lobe GGX specular + close-up micro-pore normal detail. */
  readonly skin: ShaderStep = {
    key: 'skin-v2',
    patch: (shader) => {
      this.readOcclusion(shader)
      Object.assign(shader.uniforms, this.skinUniforms)
      shader.vertexShader = shader.vertexShader.replace('#include <common>', SKIN_VERTEX_HEAD).replace('#include <begin_vertex>', SKIN_VERTEX_BODY)
      shader.fragmentShader = shader.fragmentShader.replace('#include <lights_physical_pars_fragment>', SKIN_HEAD)
        .replace('#include <normal_fragment_maps>', SKIN_NORMAL_DETAIL)
        .replace('#include <lights_physical_fragment>', SKIN_REFLECTION)
        .replace('#include <lights_fragment_begin>', skinLights())
    },
  }

  /** Hair, brows, and scalp step: occlusion + smooth-tangent Kajiya-Kay / Marschner dual-lobe specular + backlit rim glow. */
  readonly hair: ShaderStep = {
    key: 'hair-v3',
    patch: (shader) => {
      this.readOcclusion(shader)
      shader.vertexShader = shader.vertexShader.replace('#include <common>', HAIR_VERTEX_HEAD).replace('#include <begin_vertex>', HAIR_VERTEX_BODY)
      shader.fragmentShader = shader.fragmentShader.replace('#include <lights_physical_pars_fragment>', HAIR_HEAD)
        .replace('#include <normal_fragment_maps>', HAIR_TANGENT_CAPTURE)
    },
  }

  /** Eyeball step: refractive corneal parallax + opposite-side concave iris caustic bounce + wet cornea clearcoat + upper-lid shadow. */
  readonly eye: ShaderStep = {
    key: 'eye-v2',
    patch: (shader) => {
      this.readOcclusion(shader)
      shader.vertexShader = shader.vertexShader.replace('#include <common>', EYE_VERTEX_HEAD).replace('#include <begin_vertex>', EYE_VERTEX_BODY)
      shader.fragmentShader = shader.fragmentShader.replace('#include <lights_physical_pars_fragment>', EYE_HEAD)
        .replace('#include <map_fragment>', EYE_MAP_REFRACT)
    },
  }

  /** (Re)makes the studio's image-based light: at start, on lighting change, and after a lost context. */
  makeEnvironment(): void {
    this.environment?.dispose()
    const rig = LIGHTING_RIGS[this.preset]
    const pmrem = new THREE.PMREMGenerator(this.renderer)
    const studio = studioScene(rig)
    this.environment = pmrem.fromScene(studio, 0).texture
    freeScene(studio)
    pmrem.dispose()
    this.scene.environment = this.environment
    this.scene.environmentIntensity = rig.environment
  }

  /** Fits the shadow, the floor and the occlusion's reach to `box` (what is shown); an empty box puts the floor away. */
  fit(box: THREE.Box3): void {
    this.fitted = !box.isEmpty()
    this.floor.visible = this.fitted
    if (!this.fitted) return
    const size = box.getSize(new THREE.Vector3())
    box.getCenter(this.center)
    const height = Math.max(size.y, 1e-3)
    this.reach = shadowReach(size.toArray() as Vec3)
    const camera = this.key.shadow.camera
    camera.left = camera.bottom = -this.reach
    camera.right = camera.top = this.reach
    camera.near = this.reach * 0.05
    camera.far = this.reach * 4
    camera.updateProjectionMatrix()
    this.key.shadow.normalBias = STUDIO.shadow.normalBias * height
    const spread = Math.max(size.x, size.y, size.z) * 3
    this.floor.scale.set(spread, spread, 1)
    this.floor.position.set(this.center.x, box.min.y, this.center.z)
    this.gtao.updateGtaoMaterial({ radius: STUDIO.occlusion.radius * height })
  }

  /** One frame to the canvas; with `split`, each side shows only its own layer of the two inside its part of the view. */
  render(camera: THREE.PerspectiveCamera, target: THREE.Vector3, split: LookSplit | null): void {
    const renderer = this.renderer
    if (!this.fitted) {
      renderer.setRenderTarget(null)
      renderer.render(this.scene, camera)
      return
    }
    this.aim(camera, target)
    renderer.getDrawingBufferSize(this.buffer)
    this.occlusion.uSsaoTexel.value.set(1 / this.buffer.x, 1 / this.buffer.y)
    const [width, height] = occlusionSize(this.buffer.x, this.buffer.y, renderer.getPixelRatio(), STUDIO.occlusion.scale)
    if (this.depthTarget.width !== width || this.depthTarget.height !== height) this.depthTarget.setSize(width, height)
    this.gtao.setSize(width, height)

    const hidden: THREE.Object3D[] = []
    const swapped: [THREE.Mesh, THREE.Material | THREE.Material[]][] = []
    this.scene.traverse((object) => {
      if (!object.visible || object === this.floor) return
      const mesh = object as THREE.Mesh
      if ((object as THREE.Line).isLine || (object as THREE.Points).isPoints || object.userData.viewerOverlay || object.userData.skipOcclusion) {
        object.visible = false
        hidden.push(object)
      } else if (mesh.isMesh) {
        swapped.push([mesh, mesh.material])
        mesh.material = mesh.customDepthMaterial ?? this.depthOnly
      }
    })
    renderer.shadowMap.autoUpdate = false
    renderer.setRenderTarget(this.depthTarget)
    renderer.clear()
    this.sided(split, this.depthTarget, () => renderer.render(this.scene, camera))
    renderer.shadowMap.autoUpdate = true
    for (const [mesh, material] of swapped) mesh.material = material
    for (const object of hidden) object.visible = true
    this.gtao.render(renderer, this.depthTarget, this.depthTarget, 0, false)

    renderer.setRenderTarget(null)
    renderer.clear()
    this.sided(split, null, () => renderer.render(this.scene, camera))
  }

  dispose(): void {
    for (const { light } of this.lights) {
      light.dispose()
      light.removeFromParent()
      light.target.removeFromParent()
    }
    this.floor.removeFromParent()
    this.floor.geometry.dispose()
    this.floor.material.dispose()
    this.depthTarget.depthTexture?.dispose()
    this.depthTarget.dispose()
    this.depthOnly.dispose()
    this.gtao.dispose()
    this.environment?.dispose()
    this.environment = null
  }

  private readOcclusion(shader: THREE.WebGLProgramParametersWithUniforms): void {
    Object.assign(shader.uniforms, this.occlusion)
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>', OCCLUSION_HEAD).replace('#include <aomap_fragment>', OCCLUSION_READ)
  }

  /** Turns the lights and the studio with the camera's azimuth, so the key always comes from the upper left of the view. */
  private aim(camera: THREE.PerspectiveCamera, target: THREE.Vector3): void {
    const turn = rigTurn(camera.position.toArray() as Vec3, target.toArray() as Vec3)
    this.scene.environmentRotation.set(0, turn, 0)
    for (const { light, direction } of this.lights) {
      light.target.position.copy(this.center)
      light.position.copy(this.center).addScaledVector(this.turnScratch.set(...turnedDirection(direction, turn)), this.reach * 2)
      light.updateMatrixWorld()
      light.target.updateMatrixWorld()
    }
  }

  /** Draws once, or once per compare side inside its scissor with only that side's layer of the two shown. */
  private sided(split: LookSplit | null, target: THREE.WebGLRenderTarget | null, draw: () => void): void {
    if (!split) return draw()
    const renderer = this.renderer
    const ratio = target ? 1 : renderer.getPixelRatio()
    const width = target ? target.width : this.buffer.x / ratio
    const height = target ? target.height : this.buffer.y / ratio
    const autoClear = renderer.autoClear
    renderer.autoClear = false
    const spans = splitSpans(split.split, width)
    for (const side of [0, 1]) {
      const [x, w] = spans[side]!
      split.left.visible = side === 0
      split.right.visible = side === 1
      if (!w) continue
      if (target) {
        target.scissor.set(x, 0, w, height)
        target.scissorTest = true
      } else {
        renderer.setScissorTest(true)
        renderer.setScissor(x, 0, w, height)
      }
      draw()
    }
    if (target) target.scissorTest = false
    else renderer.setScissorTest(false)
    renderer.autoClear = autoClear
  }
}
