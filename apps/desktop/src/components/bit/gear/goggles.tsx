/** Hand-held goggles; the worn pair sits over the avatar's eyes (see {@link GogglesWorn}). */
export function Goggles() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <rect x="-11" y="-16" width="22" height="10" rx="5" fill="var(--primary)" fillOpacity="0.5" stroke="var(--foreground)" strokeWidth="1.4" />
    <path d="M0 -16 V-6" stroke="var(--foreground)" strokeWidth="1.2" />
  </g>
}

/** Goggles worn over the eyes, in the avatar's head coordinates. */
export function GogglesWorn() {
  return <g strokeLinecap="round">
    <rect x="30" y="21" width="36" height="12" rx="6" fill="var(--primary)" fillOpacity="0.35" stroke="var(--foreground)" strokeWidth="1.8" />
    <path d="M48 21 V33" stroke="var(--foreground)" strokeWidth="1.4" />
    <path d="M28 27 H30 M66 27 H68" stroke="var(--foreground)" strokeWidth="2.4" />
  </g>
}
