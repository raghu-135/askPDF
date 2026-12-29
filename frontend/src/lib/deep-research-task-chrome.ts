export const shouldRenderDeepResearchLifecycleChrome = (
  taskContractInvalid: boolean,
  hasTask: boolean,
): boolean => !taskContractInvalid && hasTask;

export const shouldRenderDeepResearchComposerInputs = (
  reviewPanelOpen: boolean,
): boolean => !reviewPanelOpen;