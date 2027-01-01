import { ChevronRight, ClipboardCopy, Eraser, FileInput, ListChecks, Search } from 'lucide-react'
import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { Button } from '~/components/ui/button'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '~/components/ui/collapsible'
import { Input } from '~/components/ui/input'
import { cn } from '~/lib/utils'
import type { MergeWeights } from '../../contracts/merge'
import { normalizeKey, type ArchitectureView } from '../../domain/merge/architectures'
import { compileRules } from '../../domain/merge/matrix'
import { bandsString, importMBW, matchCounts, parseBandsString, parseRulesText, rulesToText } from '../../domain/merge/rules-text'
import { formatAlpha } from './theme'

const LINE = 18
const PLACEHOLDER = '# pattern = α, one rule per line; the first match wins\n# e.g.  ^double_blocks\\.1[0-9]\\..*attn = 0.3'
const SHOWN_KEYS = 400

type Rule = [string, number]

/** A rule list as the weights hold it: no `rules` key at all when there are none. */
function withRules(weights: MergeWeights, rules: Rule[]): MergeWeights {
  if (rules.length) return { ...weights, rules }
  const { rules: _dropped, ...rest } = weights
  return rest
}

/** What a domain parse or import hands back, whichever shape it takes: weights, or a problem in words. */
function weightsFrom(result: unknown): MergeWeights | string {
  if (!result || typeof result !== 'object') return 'That text holds no weights.'
  const found = result as { matrix?: unknown; weights?: unknown; problem?: unknown }
  if (typeof found.problem === 'string') return found.problem
  if (found.matrix && typeof found.matrix === 'object') return found as MergeWeights
  if (found.weights) return weightsFrom(found.weights)
  return 'That text holds no weights.'
}

/** One entry of `matchCounts`, whether the domain returns plain numbers or objects. */
function countOf(entry: unknown): number {
  if (typeof entry === 'number') return entry
  if (entry && typeof entry === 'object') {
    const found = entry as { matched?: number; count?: number; keys?: number }
    return found.matched ?? found.count ?? found.keys ?? 0
  }
  return 0
}

/** `re.match`, as the merge node reads rules: anchored at the start of the (prefix-stripped) key. */
function matcher(pattern: string): RegExp | null {
  try { return new RegExp(`^(?:${pattern})`) } catch { return null }
}

/**
 * The custom rules of a component's weights as text, one `pattern = α` per line (`#` for comments). They are matched before
 * the matrix, first match wins, so a rule overrides the cells it covers. Each rule line shows how many keys it matches; a
 * rule that matches none is flagged. Below: the rules the matrix itself compiles to (read-only), a box to test what a key
 * gets and which rule decided it, and the bands / SuperMerger block-weight strings to copy out or import.
 */
export function RulesEditor({ weights, view, tensorNames, strip, onChange }: {
  weights: MergeWeights
  view: ArchitectureView
  tensorNames: readonly string[]
  /** The prefixes removed from the keys before they are matched. */
  strip: readonly string[]
  onChange: (weights: MergeWeights) => void
}) {
  const ids = useId()
  const [text, setText] = useState(() => rulesToText(weights.rules ?? []))
  const emitted = useRef(JSON.stringify(weights.rules ?? []))
  const [notice, setNotice] = useState<{ text: string; bad: boolean } | null>(null)
  const [testKey, setTestKey] = useState('')
  const [bandsText, setBandsText] = useState(() => bandsString(view, weights))
  const [mbwText, setMbwText] = useState('')
  const editingBands = useRef(false)

  // rules changed from outside (undo, a preset, the agent) replace the text
  useEffect(() => {
    const now = JSON.stringify(weights.rules ?? [])
    if (now === emitted.current) return
    emitted.current = now
    setText(rulesToText(weights.rules ?? []))
  }, [weights.rules])
  useEffect(() => { if (!editingBands.current) setBandsText(bandsString(view, weights)) }, [view, weights])
  useEffect(() => {
    if (!notice) return
    const id = window.setTimeout(() => setNotice(null), 3500)
    return () => window.clearTimeout(id)
  }, [notice])

  const parsed = useMemo(() => parseRulesText(text), [text])
  const lines = useMemo(() => text.split('\n'), [text])
  const names = useMemo(() => [...tensorNames], [tensorNames])
  const clean = parsed.problems.length === 0

  // the match counts of the rules in the text, and of the rules the matrix compiles to
  const counts = useMemo(() => {
    if (!clean || !parsed.rules.length || !names.length) return null
    try { return matchCounts(parsed.rules, names, strip).counts.map(countOf) } catch { return null }
  }, [clean, parsed.rules, names, strip])
  const compiled = useMemo(() => compileRules(view, weights), [view, weights])
  const compiledCounts = useMemo(() => {
    if (!names.length || !compiled.length) return null
    try { return matchCounts(compiled, names, strip).counts.map(countOf) } catch { return null }
  }, [compiled, names, strip])

  // each line of the text: a rule (its index among the rules), a comment, a blank, or a problem
  const lineInfo = useMemo(() => {
    const problem = new Map(parsed.problems.map((item) => [item.line, item.problem]))
    let rule = -1
    return lines.map((line, at) => {
      const trimmed = line.trim()
      const bad = problem.get(at + 1)
      if (bad) return { kind: 'problem' as const, problem: bad }
      if (!trimmed || trimmed.startsWith('#')) return { kind: 'quiet' as const }
      rule++
      return { kind: 'rule' as const, rule }
    })
  }, [lines, parsed.problems])

  const edit = (value: string) => {
    setText(value)
    const next = parseRulesText(value)
    if (next.problems.length) return
    const json = JSON.stringify(next.rules)
    if (json === emitted.current) return
    emitted.current = json
    onChange(withRules(weights, next.rules))
  }
  const clear = () => { setText(''); edit('') }

  // what a key gets: custom rules, then the matrix, else the default
  const verdict = useMemo(() => {
    const key = testKey.trim()
    if (!key) return null
    const stripped = normalizeKey(key, strip)
    const custom = weights.rules ?? []
    for (let i = 0; i < custom.length; i++) {
      if (matcher(custom[i][0])?.test(stripped)) return { alpha: custom[i][1], by: `custom rule ${i + 1}`, pattern: custom[i][0], stripped }
    }
    for (let i = 0; i < compiled.length; i++) {
      if (matcher(compiled[i][0])?.test(stripped)) return { alpha: compiled[i][1], by: 'the matrix', pattern: compiled[i][0], stripped }
    }
    return { alpha: weights.default, by: 'the default', pattern: null, stripped }
  }, [testKey, strip, weights.rules, weights.default, compiled])

  const copy = async (value: string, what: string) => {
    try { await navigator.clipboard.writeText(value); setNotice({ text: `Copied the ${what}.`, bad: false }) } catch { setNotice({ text: 'The browser did not allow copying.', bad: true }) }
  }
  const adopt = (result: unknown, what: string) => {
    const found = weightsFrom(result)
    if (typeof found === 'string') { setNotice({ text: found, bad: true }); return }
    onChange({ ...found, ...(weights.rules?.length ? { rules: weights.rules } : {}) })
    setNotice({ text: `Applied the ${what}.`, bad: false })
  }
  const applyBands = () => {
    try { adopt(parseBandsString(view, bandsText), 'band weights') } catch (error) { setNotice({ text: error instanceof Error ? error.message : 'Could not read the bands.', bad: true }) }
  }
  const applyMBW = () => {
    try { adopt(importMBW(view, mbwText), 'block weights') } catch (error) { setNotice({ text: error instanceof Error ? error.message : 'Could not read the block weights.', bad: true }) }
  }

  const ruleCount = clean ? parsed.rules.length : (weights.rules ?? []).length
  const height = Math.max(5, lines.length + 1) * LINE + 12

  return <div data-merge="rules" className="flex min-w-0 flex-col gap-3">
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      <h3 className="font-serif text-ui font-semibold">Custom rules</h3>
      <p className="min-w-0 flex-1 text-[11px] text-muted-foreground">Regex rules matched before the matrix, first match wins: <span className="font-mono">pattern = α</span>. Keys are matched without their model prefix.</p>
      <span className="text-[11px] tabular-nums text-muted-foreground">{ruleCount} {ruleCount === 1 ? 'rule' : 'rules'}</span>
      <Button type="button" variant="ghost" size="xs" disabled={!text.trim()} onClick={clear} title="Remove every custom rule"><Eraser className="size-3" />Clear</Button>
    </div>

    <div className={cn('overflow-auto rounded-md border bg-card', clean ? 'border-border' : 'border-destructive/60')} style={{ maxHeight: 300 }}>
      <div className="flex font-mono text-[11px]" style={{ lineHeight: `${LINE}px`, minHeight: height }}>
        <div aria-hidden className="sticky left-0 z-10 w-9 shrink-0 select-none border-r border-border bg-muted/60 py-1.5 pr-1.5 text-right text-muted-foreground tabular-nums">
          {lines.map((_, at) => <div key={at} className={cn(lineInfo[at]?.kind === 'problem' && 'bg-destructive/20 font-semibold text-destructive')} style={{ height: LINE }}>{at + 1}</div>)}
        </div>
        <textarea id={`${ids}-rules`} aria-label="Custom rules" spellCheck={false} wrap="off" value={text} placeholder={PLACEHOLDER}
          onChange={(event) => edit(event.target.value)}
          className="min-w-[24rem] flex-1 resize-none overflow-y-hidden bg-transparent px-2 py-1.5 outline-none placeholder:text-muted-foreground/60"
          style={{ lineHeight: `${LINE}px`, height }} />
        <div aria-hidden className="w-28 shrink-0 select-none border-l border-border bg-muted/30 py-1.5 pl-2 text-[10px] tabular-nums">
          {lines.map((_, at) => {
            const info = lineInfo[at]
            let body: string | null = null
            let tone = 'text-muted-foreground'
            if (info?.kind === 'problem') { body = 'invalid'; tone = 'text-destructive' }
            else if (info?.kind === 'rule' && counts) {
              const n = counts[info.rule] ?? 0
              body = n ? `${n.toLocaleString()} ${n === 1 ? 'key' : 'keys'}` : 'matches nothing'
              if (!n) tone = 'text-amber-600 dark:text-amber-400'
            }
            return <div key={at} className={cn('truncate', tone)} style={{ height: LINE }}>{body}</div>
          })}
        </div>
      </div>
    </div>

    {!clean ? <ul className="flex flex-col gap-0.5 text-[11px] text-destructive" role="alert">
      {parsed.problems.slice(0, 6).map((item) => <li key={`${item.line}-${item.problem}`}><span className="font-medium tabular-nums">Line {item.line}</span>: {item.problem}</li>)}
      {parsed.problems.length > 6 ? <li className="text-muted-foreground">and {parsed.problems.length - 6} more. Fix them to apply the rules.</li> : null}
    </ul> : null}

    <section aria-label="Test a key" className="flex flex-col gap-1.5 rounded-md border border-border bg-muted/20 p-2.5">
      <div className="flex items-center gap-2">
        <Search className="size-3.5 shrink-0 text-muted-foreground" />
        <label htmlFor={`${ids}-test`} className="text-small font-medium">Test a key</label>
        <Input id={`${ids}-test`} value={testKey} onChange={(event) => setTestKey(event.target.value)} list={`${ids}-keys`} placeholder="Paste or pick a tensor key"
          className="h-7 min-w-0 flex-1 font-mono text-[11px]" spellCheck={false} />
        <datalist id={`${ids}-keys`}>{names.slice(0, SHOWN_KEYS).map((name) => <option key={name} value={name} />)}</datalist>
      </div>
      {verdict ? <p className="flex flex-wrap items-baseline gap-x-2 text-small" role="status">
        <span className="text-[16px] font-semibold tabular-nums">{formatAlpha(verdict.alpha)}</span>
        <span className="text-muted-foreground">from {verdict.by}</span>
        {verdict.pattern ? <code className="max-w-full truncate rounded bg-muted px-1 font-mono text-[11px]" title={verdict.pattern}>{verdict.pattern}</code> : null}
        {verdict.stripped !== testKey.trim() ? <span className="font-mono text-[10px] text-muted-foreground">matched as {verdict.stripped}</span> : null}
      </p> : <p className="text-[11px] text-muted-foreground">Shows the α a key gets and which rule decided it.</p>}
    </section>

    <Collapsible className="rounded-md border border-border">
      <CollapsibleTrigger className="group flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left text-small font-medium outline-none focus-visible:ring-2 focus-visible:ring-ring/50">
        <ChevronRight className="size-3.5 text-muted-foreground transition-transform duration-150 group-data-[state=open]:rotate-90" />
        <ListChecks className="size-3.5 text-muted-foreground" />
        What the matrix compiles to
        <span className="ml-auto text-[11px] font-normal tabular-nums text-muted-foreground">{compiled.length} rules, after your custom ones</span>
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="max-h-52 overflow-y-auto border-t border-border px-2.5 py-1.5">
          {compiled.map(([pattern, alpha], at) => <div key={`${pattern}-${at}`} className="flex items-baseline gap-2 font-mono text-[11px] leading-5">
            <span className="w-6 shrink-0 text-right text-muted-foreground tabular-nums">{at + 1}</span>
            <span className="min-w-0 flex-1 truncate" title={pattern}>{pattern}</span>
            <span className="w-10 shrink-0 text-right tabular-nums">{formatAlpha(alpha)}</span>
            <span className="w-16 shrink-0 text-right font-sans text-[10px] text-muted-foreground tabular-nums">{compiledCounts ? `${(compiledCounts[at] ?? 0).toLocaleString()} keys` : ''}</span>
          </div>)}
        </div>
      </CollapsibleContent>
    </Collapsible>

    <section aria-label="Import and export" className="flex flex-col gap-2 rounded-md border border-border p-2.5">
      <div className="flex items-center gap-2">
        <label htmlFor={`${ids}-bands`} className="w-16 shrink-0 text-small font-medium" title="One value per band, as plain text">Bands</label>
        <Input id={`${ids}-bands`} value={bandsText} spellCheck={false} className="h-7 min-w-0 flex-1 font-mono text-[11px]"
          onFocus={() => { editingBands.current = true }} onBlur={() => { editingBands.current = false }}
          onChange={(event) => setBandsText(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter') applyBands() }} />
        <Button type="button" variant="outline" size="xs" onClick={applyBands} title="Set the matrix from this text (Enter)">Apply</Button>
        <Button type="button" variant="ghost" size="xs" onClick={() => copy(bandsText, 'bands')} title="Copy the bands text"><ClipboardCopy className="size-3" />Copy</Button>
      </div>
      <div className="flex items-center gap-2">
        <label htmlFor={`${ids}-mbw`} className="w-16 shrink-0 text-small font-medium" title="SuperMerger block weights: 20 values for SDXL (BASE, IN00-IN08, M00, OUT00-OUT08), 26 for SD1, or one value per block">MBW</label>
        <Input id={`${ids}-mbw`} value={mbwText} spellCheck={false} placeholder="0.5,0.5,0.5,... (SuperMerger block weights)" className="h-7 min-w-0 flex-1 font-mono text-[11px]"
          onChange={(event) => setMbwText(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter') applyMBW() }} />
        <Button type="button" variant="outline" size="xs" disabled={!mbwText.trim()} onClick={applyMBW} title="Import the block weights into the matrix (Enter)"><FileInput className="size-3" />Import</Button>
      </div>
      {notice ? <p role="status" className={cn('text-[11px]', notice.bad ? 'text-destructive' : 'text-emerald-600 dark:text-emerald-400')}>{notice.text}</p> : null}
    </section>
  </div>
}
