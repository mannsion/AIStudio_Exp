import type { ScratchService } from './service-types'
import { scratchJobs } from './jobs'
import { createScratchService, defaultScratchServiceDeps } from './service'
import { scratchStore } from './store'

/** The one service on the real store and jobs (the page's server functions and Bit's tools share it); it keeps no state of its own. */
export const scratchService: ScratchService = createScratchService(defaultScratchServiceDeps(scratchStore, scratchJobs))
