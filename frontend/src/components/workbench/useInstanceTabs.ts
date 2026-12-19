import { useCallback, useState } from 'react';
import {
  closeInstanceTab,
  type IdentifiedInstanceTab,
} from '../../lib/instance-tabs.ts';

type InstanceTabState<T extends IdentifiedInstanceTab> = {
  tabs: T[];
  activeId: string | null;
};

export default function useInstanceTabs<T extends IdentifiedInstanceTab>() {
  const [state, setState] = useState<InstanceTabState<T>>({ tabs: [], activeId: null });

  const setTabs = useCallback((
    updater: T[] | ((current: T[]) => T[]),
  ) => {
    setState((current) => ({
      ...current,
      tabs: typeof updater === 'function' ? updater(current.tabs) : updater,
    }));
  }, []);

  const setActiveId = useCallback((activeId: string | null) => {
    setState((current) => ({ ...current, activeId }));
  }, []);

  const close = useCallback((id: string) => {
    setState((current) => {
      const result = closeInstanceTab(current.tabs, current.activeId, id);
      return { tabs: result.tabs, activeId: result.activeId };
    });
  }, []);

  const clear = useCallback(() => {
    setState({ tabs: [], activeId: null });
  }, []);

  return {
    tabs: state.tabs,
    setTabs,
    activeId: state.activeId,
    setActiveId,
    close,
    clear,
  };
}