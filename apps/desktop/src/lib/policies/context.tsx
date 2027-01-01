import { type ReactNode, useContext } from 'react'
import type { AppPolicies } from './schema'
import { stableContext } from '~/lib/stable-context'

const Policies = stableContext<AppPolicies | null>('policies', null)

export function PoliciesProvider({ policies, children }: { policies: AppPolicies; children: ReactNode }) {
  return <Policies.Provider value={policies}>{children}</Policies.Provider>
}

export function usePolicies(): AppPolicies {
  const policies = useContext(Policies)
  if (!policies) throw new Error('Runtime policy is unavailable until storage is ready.')
  return policies
}
