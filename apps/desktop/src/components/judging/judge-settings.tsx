import { useQuery } from '@tanstack/react-query'
import { useCallback, useState } from 'react'
import { ModelPicker, ProviderSelect } from '~/components/model-picker'
import { SettingsForm, useSettingsForm } from '~/components/settings/settings-form'
import { SettingsGroup, SettingsRow } from '~/components/settings/settings-layout'
import { Button } from '~/components/ui/button'
import { useCatalog } from '~/lib/catalog/context'
import { judgeModelQuery } from '~/lib/judging/api'
import { effectiveProvider, effectiveProviderSettings } from '~/lib/providers'

/**
 * Settings for the picture judge (app/settings `judge`): the model that describes every imported picture (caption, tags,
 * subjects, style, quality with problems, written text, NSFW). It must see pictures. Works on the enclosing SettingsForm's
 * draft: its Save stores the choice, so render this inside a `<SettingsForm>`. Off (no model) leaves each picture's judge
 * "unavailable" and imports still complete.
 */
export function JudgeSettings() {
  const catalog = useCatalog()
  const { settings, update, save, status: saveStatus } = useSettingsForm()
  const { judge } = settings
  const defaultModel = settings.defaultModel ?? null
  const defaultProviderLabel = defaultModel ? effectiveProvider(defaultModel.provider, catalog, settings)?.label ?? defaultModel.provider : ''
  // a provider picked before its model is: the draft keeps no judge until both are chosen
  const [picked, setPicked] = useState('')
  const provider = judge?.provider ?? picked
  const model = judge?.model ?? ''
  const status = useQuery({ ...judgeModelQuery(provider, model), enabled: Boolean(judge) })
  // stable callbacks: the pickers below do not re-render for a new function each time
  const set = useCallback((next: { provider: string; model: string } | null) => update((prev) => ({ ...prev, judge: next })), [update])
  const providerOn = useCallback((id: string) => Boolean(effectiveProviderSettings(id, settings)?.enabled), [settings])
  const changeProvider = useCallback((next: string) => { setPicked(next); set(null) }, [set])
  const changeModel = useCallback((next: string) => set(next ? { provider, model: next } : null), [set, provider])
  const turnOff = useCallback(() => { setPicked(''); set(null) }, [set])
  return (
    <SettingsGroup title="Picture judge" description="A model that sees pictures describes each imported picture for your image agents: a caption, tags, the subjects and where they are, the style, a quality score with what is wrong (artifacts, extra fingers, warped text, blur, watermarks, cut-off subjects), any written text and adult content. Off: pictures are still imported, without a description. Its words are the agent doc judges/picture.">
      <SettingsRow label="Provider" htmlFor="picture-judge-provider">
        <ProviderSelect id="picture-judge-provider" value={provider} enabled={providerOn} onChange={changeProvider} />
      </SettingsRow>
      <SettingsRow label="Model">
        {provider
          ? <ModelPicker provider={provider} model={model} onChange={changeModel} />
          : <p className="text-small text-muted-foreground">Choose a provider and a model that sees pictures.</p>}
      </SettingsRow>
      <SettingsRow label="Takes pictures">
        {!judge
          ? <p className="text-small text-muted-foreground">{provider ? 'Choose a model.' : 'The judge is off.'}</p>
          : !effectiveProviderSettings(judge.provider, settings)?.enabled
            ? <p className="text-small text-destructive">{`${effectiveProvider(judge.provider, catalog, settings)?.label ?? judge.provider} is turned off. Turn it on in Settings › AI Providers.`}</p>
            : status.isFetching
              ? <p className="text-small text-muted-foreground">Checking…</p>
              : status.data?.ok
                ? status.data.images
                  ? <p className="text-small text-muted-foreground">Yes: this model sees pictures.</p>
                  : <p className="text-small text-destructive">This model does not report that it sees pictures. If it does, set Takes pictures to Yes for its provider in Settings › AI Providers.</p>
                : <p className="text-small text-muted-foreground">{status.data?.error ?? 'Not checked yet (save first if you just changed providers).'}</p>}
      </SettingsRow>
      <SettingsRow label="Off">
        <div className="flex flex-wrap justify-end gap-2">
          {defaultModel && (!judge || judge.provider !== defaultModel.provider || judge.model !== defaultModel.model) ? (
            <Button type="button" variant="outline" size="sm" disabled={saveStatus === 'saving'} onClick={() => void save({ ...settings, judge: { provider: defaultModel.provider, model: defaultModel.model } })}>
              Use default ({defaultProviderLabel} · {defaultModel.model})
            </Button>
          ) : null}
          <Button type="button" variant="outline" size="sm" disabled={!judge && !picked} onClick={turnOff}>Turn the judge off</Button>
        </div>
      </SettingsRow>
    </SettingsGroup>
  )
}

/** The judge's settings as a section of their own (the Image plugin's Settings page): loads the global settings and saves them with its own Save. */
export function JudgeSettingsSection() {
  return <SettingsForm title="Image" description="The picture judge describes every picture brought in through Image › Import.">
    <JudgeSettings />
  </SettingsForm>
}
