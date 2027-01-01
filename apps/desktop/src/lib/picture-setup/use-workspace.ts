import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import type { SetupLevel } from './types'
import { type SavePictureInput, saveWorkspacePictureSetup, workspacePictureQuery } from './workspace-api'

const PICTURE_LEVELS_KEY = ['picture-setup', 'workspace'] as const
const NO_LEVELS: SetupLevel[] = []

/** The workspace's picture levels for an engine (all engines only when null), top first; empty while they load. */
export function useWorkspacePictureLevels(engine: string | null): SetupLevel[] {
  const query = useQuery(workspacePictureQuery(engine))
  return query.data ?? NO_LEVELS
}

/**
 * Saves one workspace picture level (`all` or an engine id). The new value shows at once in every chain that holds the level,
 * then the saved document replaces it.
 */
export function useSaveWorkspacePicture() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (input: SavePictureInput) => saveWorkspacePictureSetup({ data: input }),
    onMutate: async (input) => {
      await queryClient.cancelQueries({ queryKey: PICTURE_LEVELS_KEY })
      queryClient.setQueriesData<SetupLevel[]>({ queryKey: PICTURE_LEVELS_KEY }, (levels) => levels?.map((level) => level.ref.id === input.scope ? { ...level, set: input.set } : level))
    },
    onSettled: () => queryClient.invalidateQueries({ queryKey: PICTURE_LEVELS_KEY }),
  })
}
