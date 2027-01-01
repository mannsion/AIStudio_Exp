/** Camera: a body, a lens and a flash window. */
export function Camera() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <rect x="-11" y="-16" width="22" height="14" rx="3" fill="var(--foreground)" />
    <rect x="-6" y="-19" width="6" height="4" rx="1" fill="var(--foreground)" />
    <circle cx="0" cy="-9" r="4.6" fill="var(--primary)" stroke="var(--background)" strokeWidth="1.2" />
    <circle cx="-1.4" cy="-10.4" r="1.2" fill="var(--background)" />
    <rect x="5" y="-14" width="4" height="2.4" rx="1" className="bit-flash" fill="var(--background)" />
  </g>
}
