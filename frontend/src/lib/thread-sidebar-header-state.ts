import type { ThreadSidebarHeaderState } from '../components/ThreadSidebar';

export const threadSidebarHeaderStateSignature = (
  state: ThreadSidebarHeaderState | null,
): string => {
  if (!state) return 'null';
  return JSON.stringify({
    projectCount: state.projectCount,
    threadCount: state.threadCount,
    activeProjectThreadCount: state.activeProjectThreadCount,
    deletionTarget: state.deletionTarget,
    hasDeletableItems: state.hasDeletableItems,
    isSelectionMode: state.isSelectionMode,
    selectedCount: state.selectedCount,
    allItemsSelected: state.allItemsSelected,
    someItemsSelected: state.someItemsSelected,
    isBulkDeleting: state.isBulkDeleting,
    isLoading: state.isLoading,
  });
};