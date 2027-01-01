/** A crown for a winner; the antenna stands in its middle like the centre jewel. */
export function Crown() {
  return <g strokeLinecap="round" strokeLinejoin="round">
    <path d="M31 16 L29 4.5 L37 10 L42 3 L48 9 L54 3 L59 10 L67 4.5 L65 16 Z" fill="var(--primary)" stroke="var(--foreground)" strokeWidth="1.3" />
    <path d="M31.6 12.6 H64.4" stroke="var(--foreground)" strokeWidth="1" opacity="0.5" />
    {[29, 42, 54, 67].map((x) => <circle key={x} cx={x} cy={x === 42 || x === 54 ? 2.6 : 4} r="1.5" fill="var(--background)" stroke="var(--foreground)" strokeWidth="0.8" />)}
    {[39, 48, 57].map((x) => <circle key={x} cx={x} cy="14.4" r={x === 48 ? 1.5 : 1.2} fill="var(--background)" stroke="var(--foreground)" strokeWidth="0.7" />)}
  </g>
}
