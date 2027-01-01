export type ModelScopeTask = {
  Name?: string
  ChineseName?: string
  DomainName?: string
}

export type ModelScopeModel = {
  Id?: number
  Path: string
  Name: string
  ChineseName?: string
  Description?: string
  ReadMeContent?: string
  Downloads?: number
  Stars?: number
  License?: string
  Revision?: string
  BaseModel?: string | string[] | null
  Libraries?: string[] | null
  Tags?: string[] | null
  Tasks?: ModelScopeTask[] | null
  TriggerWords?: string[] | null
  CreatedBy?: string
  Avatar?: string
  CoverImages?: { url?: string }[] | null
  IsAccessible?: number
  ProtectedMode?: number
  CreatedTime?: number
  LastUpdatedTime?: number
}

export type ModelScopeAggEntry = {
  Value: string
  Count?: number
}

export type ModelScopeSearchResponse = {
  Code: number
  Success?: boolean
  Message?: string
  Data?: {
    Model?: {
      Models?: ModelScopeModel[]
      TotalCount?: number
    }
    FiledAgg?: {
      libraries?: ModelScopeAggEntry[]
      license?: ModelScopeAggEntry[]
      tags?: ModelScopeAggEntry[]
    }
  }
}

export type ModelScopeDetailResponse = {
  Code: number
  Success?: boolean
  Message?: string
  Data?: ModelScopeModel
}

export type ModelScopeRepoFile = {
  Path: string
  Name: string
  Size?: number
  Sha256?: string
  Type: 'blob' | 'tree' | string
  Revision?: string
  CommittedDate?: number
  IsLFS?: boolean
}

export type ModelScopeFilesResponse = {
  Code: number
  Success?: boolean
  Message?: string
  Data?: {
    Files?: ModelScopeRepoFile[]
  }
}
