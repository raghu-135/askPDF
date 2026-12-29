import { useEffect, useMemo } from 'react';
import {
  workspaceUrlSelectionFromAppState,
  writeWorkspaceUrlSelection,
  type WorkspaceUrlAppState,
} from '../lib/workspace-url-sync.ts';

export function useSyncWorkspaceUrl(
  state: WorkspaceUrlAppState,
  options?: { enabled?: boolean },
): void {
  const enabled = options?.enabled ?? true;
  const selection = useMemo(
    () => workspaceUrlSelectionFromAppState(state),
    [
      state.activeProjectId,
      state.activeThreadId,
      state.threadProjectId,
      state.activeTabId,
      state.activeCanvasId,
      state.deepResearchOpen,
      state.deepResearchTaskId,
    ],
  );

  useEffect(() => {
    if (!enabled) return;
    writeWorkspaceUrlSelection(selection);
  }, [enabled, selection]);
}