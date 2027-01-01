/** Round reading glasses worn over the eyes, in the avatar's head coordinates. They slide down onto the eyes and get pushed up
 * the bridge when they mount (see `bit-glasses` in the avatar's styles). */
export function GlassesWorn() {
  return <g className="bit-glasses" strokeLinecap="round" fill="none">
    <circle cx="40" cy="27" r="6" fill="var(--background)" fillOpacity="0.25" stroke="var(--foreground)" strokeWidth="1.6" />
    <circle cx="56" cy="27" r="6" fill="var(--background)" fillOpacity="0.25" stroke="var(--foreground)" strokeWidth="1.6" />
    <path d="M45.6 25.5 Q48 23.5 50.4 25.5" stroke="var(--foreground)" strokeWidth="1.5" />
    <path d="M34 26 L29 24.5 M62 26 L67 24.5" stroke="var(--foreground)" strokeWidth="1.5" />
    <path d="M37.4 24.4 Q38.6 23.4 40 23.2" stroke="var(--background)" strokeWidth="1.1" opacity="0.8" />
  </g>
}

/** The pair as a small badge (reduced motion), since they are worn, never held. */
export function GlassesBadge() {
  return <g strokeLinecap="round" fill="none" stroke="var(--foreground)" strokeWidth="1.6">
    <circle cx="-5.5" cy="-8" r="4.5" /><circle cx="5.5" cy="-8" r="4.5" /><path d="M-1 -9 Q0 -10.5 1 -9" />
  </g>
}
