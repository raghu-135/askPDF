import React, { useCallback, useState } from 'react';
import {
  Box,
  Checkbox,
  Chip,
  CircularProgress,
  IconButton,
  Tooltip,
  Typography,
} from '@mui/material';
import ClearIcon from '@mui/icons-material/Clear';
import CreateNewFolderIcon from '@mui/icons-material/CreateNewFolder';
import DeleteIcon from '@mui/icons-material/Delete';
import DriveFileMoveRtlIcon from '@mui/icons-material/DriveFileMoveRtl';
import ArrowBackIcon from '@mui/icons-material/ArrowBack';
import FolderCopyIcon from '@mui/icons-material/FolderCopy';
import FolderOutlinedIcon from '@mui/icons-material/FolderOutlined';
import ThreadSidebar, { type ThreadSidebarHeaderState } from './ThreadSidebar';
import DeepResearchInvalidLinkSurface from './DeepResearchInvalidLinkSurface';
import { threadSidebarHeaderStateSignature } from '../lib/thread-sidebar-header-state.ts';
import type { Project, Thread } from '../lib/api';
import { flexTruncateSx, singleLineTruncateSx } from '../lib/truncation';

const countLabel = (count: number, noun: string) => (
  `${count} ${noun}${count === 1 ? '' : 's'}`
);

export default function ThreadSecondaryPanel({
  activeThread,
  activeProject,
  threadProject,
  activeThreadId,
  activeProjectId,
  sidebarKey,
  selectionOnly = false,
  darkMode = false,
  onThreadSelect,
  onProjectSelect,
  onProjectReadinessChange,
  onProjectUpdated,
  onProjectCloned,
  onProjectDeleted,
  onThreadForked,
  onThreadRenamed,
  onBackToProject,
  onBackToProjects,
  onHeaderStateChange,
  renderConversation,
  renderSelectedTitle,
  selectedActions,
  invalidDeepResearchLink,
  onDismissInvalidDeepResearchLink,
}: {
  activeThread: Thread | null;
  activeProject?: Project | null;
  threadProject?: Project | null;
  activeThreadId?: string | null;
  activeProjectId?: string | null;
  sidebarKey?: React.Key;
  selectionOnly?: boolean;
  darkMode?: boolean;
  onThreadSelect: (thread: Thread | null) => void;
  onProjectSelect?: (project: Project) => void;
  onProjectReadinessChange?: (projectId: string, ready: boolean | null) => void;
  onProjectUpdated?: (project: Project) => void;
  onProjectCloned?: (project: Project) => void;
  onProjectDeleted?: (projectId: string) => void;
  onThreadForked?: (thread: Thread) => void;
  onThreadRenamed?: (thread: Thread) => void;
  onBackToProject: () => void;
  onBackToProjects?: () => void;
  onHeaderStateChange?: (state: ThreadSidebarHeaderState | null) => void;
  renderConversation?: (thread: Thread) => React.ReactNode;
  renderSelectedTitle?: (thread: Thread) => React.ReactNode;
  selectedActions?: React.ReactNode;
  invalidDeepResearchLink?: boolean;
  onDismissInvalidDeepResearchLink?: () => void;
}) {
  const [headerState, setHeaderState] = useState<ThreadSidebarHeaderState | null>(null);
  const handleHeaderStateChange = useCallback((state: ThreadSidebarHeaderState | null) => {
    setHeaderState((current) => (
      threadSidebarHeaderStateSignature(current) === threadSidebarHeaderStateSignature(state)
        ? current
        : state
    ));
    onHeaderStateChange?.(state);
  }, [onHeaderStateChange]);
  const parentLabel = threadProject?.name || (activeThread?.project_id ? 'Project' : 'Threads');

  const renderListActions = () => {
    if (!headerState || selectionOnly) return null;

    if (headerState.isSelectionMode) {
      const itemLabel = headerState.deletionTarget === 'projects' ? 'projects' : 'threads';
      return (
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
          <Tooltip title={headerState.allItemsSelected ? 'Clear selection' : `Select all ${itemLabel}`}>
            <Checkbox
              size="small"
              checked={headerState.allItemsSelected}
              indeterminate={headerState.someItemsSelected}
              onChange={(event) => headerState.toggleAllItems(event.target.checked)}
              disabled={headerState.isBulkDeleting}
              sx={{ p: 0.5 }}
            />
          </Tooltip>
          <Tooltip title={`${headerState.selectedCount} ${itemLabel} selected`}>
            <Chip label={`${headerState.selectedCount} selected`} size="small" color="primary" />
          </Tooltip>
          <Tooltip title="Clear selection">
            <IconButton size="small" onClick={headerState.clearSelection} disabled={headerState.isBulkDeleting}>
              <ClearIcon fontSize="small" />
            </IconButton>
          </Tooltip>
          <Tooltip title={`Delete selected ${itemLabel}`}>
            <span>
              <IconButton
                size="small"
                color="error"
                onClick={headerState.deleteSelected}
                disabled={headerState.isBulkDeleting || headerState.selectedCount === 0}
              >
                {headerState.isBulkDeleting ? <CircularProgress size={16} /> : <DeleteIcon fontSize="small" />}
              </IconButton>
            </span>
          </Tooltip>
        </Box>
      );
    }

    return (
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
        <Tooltip title="Create new project">
          <span>
            <IconButton
              size="small"
              color="primary"
              aria-label="Create new project"
              onClick={headerState.openCreateProjectDialog}
            >
              <CreateNewFolderIcon fontSize="small" />
            </IconButton>
          </span>
        </Tooltip>
        <Tooltip title={
          headerState.deletionTarget === 'projects'
            ? 'Select projects to delete'
            : 'Select threads in this project to delete'
        }>
          <span>
            <IconButton
              size="small"
              color="error"
              onClick={headerState.enterSelectionMode}
              disabled={!headerState.hasDeletableItems}
            >
              <DeleteIcon fontSize="small" />
            </IconButton>
          </span>
        </Tooltip>
      </Box>
    );
  };

  const header = (
    <Box
      sx={{
        minHeight: 49,
        minWidth: 0,
        borderBottom: 1,
        borderColor: 'divider',
        bgcolor: 'background.paper',
        display: 'flex',
        alignItems: 'stretch',
        flexShrink: 0,
      }}
    >
      {activeThread && renderConversation ? (
        <>
          <Box
            sx={{
              flex: '0 1 min(42%, 220px)',
              maxWidth: '42%',
              px: 1,
              display: 'flex',
              alignItems: 'center',
              ...flexTruncateSx,
            }}
          >
            <Tooltip title={`Back to ${parentLabel}`}>
              <Box
                component="button"
                type="button"
                onClick={onBackToProject}
                aria-label={`Back to ${parentLabel}`}
                sx={{
                  border: 0,
                  bgcolor: 'transparent',
                  color: 'primary.main',
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 0.75,
                  px: 0,
                  py: 0.5,
                  font: 'inherit',
                  textAlign: 'left',
                  ...flexTruncateSx,
                  '&:hover .back-project-label': {
                    textDecoration: 'underline',
                  },
                }}
              >
                <DriveFileMoveRtlIcon fontSize="small" sx={{ flex: '0 0 auto' }} />
                <Typography
                  className="back-project-label"
                  variant="subtitle2"
                  fontWeight={700}
                  noWrap
                  sx={singleLineTruncateSx}
                >
                  {parentLabel}
                </Typography>
              </Box>
            </Tooltip>
          </Box>
          <Box
            sx={{
              flex: 1,
              ...flexTruncateSx,
              px: 1.5,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 1,
            }}
          >
            {renderSelectedTitle ? renderSelectedTitle(activeThread) : (
              <Typography variant="subtitle2" fontWeight={700} noWrap sx={singleLineTruncateSx}>
                {activeThread.name}
              </Typography>
            )}
            {selectedActions}
          </Box>
        </>
      ) : (
        <>
          <Box
            sx={{
              flex: 1,
              ...flexTruncateSx,
              px: 1.5,
              display: 'flex',
              alignItems: 'center',
              gap: 1,
            }}
          >
            {activeProject && onBackToProjects && (
              <Tooltip title="All projects">
                <IconButton
                  size="small"
                  aria-label="All projects"
                  onClick={onBackToProjects}
                  sx={{ p: 0.25 }}
                >
                  <ArrowBackIcon fontSize="small" />
                </IconButton>
              </Tooltip>
            )}
            {activeProject
              ? <FolderOutlinedIcon fontSize="small" color="primary" />
              : <FolderCopyIcon fontSize="small" color="primary" />}
            <Tooltip title={activeProject?.name || 'Projects'}>
              <Typography variant="subtitle1" fontWeight={700} noWrap sx={{ ...singleLineTruncateSx, flex: '1 1 auto' }}>
                {activeProject?.name || 'Projects'}
              </Typography>
            </Tooltip>
            {activeProject ? (
              <Chip
                size="small"
                label={countLabel(headerState?.activeProjectThreadCount ?? 0, 'thread')}
              />
            ) : (
              <>
                <Chip label={countLabel(headerState?.projectCount ?? 0, 'project')} size="small" />
                <Chip label={countLabel(headerState?.threadCount ?? 0, 'thread')} size="small" />
              </>
            )}
          </Box>
          <Box
            sx={{
              flex: '0 0 auto',
              px: 1,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'flex-end',
            }}
          >
            {renderListActions()}
          </Box>
        </>
      )}
    </Box>
  );

  return (
    <Box sx={{ height: '100%', minHeight: 0, display: 'grid', gridTemplateRows: 'auto minmax(0, 1fr)' }}>
      {header}
      <Box sx={{ minHeight: 0, overflow: 'hidden' }}>
        {activeThread && renderConversation ? (
          <Box sx={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
            {renderConversation(activeThread)}
          </Box>
        ) : invalidDeepResearchLink && onDismissInvalidDeepResearchLink ? (
          <DeepResearchInvalidLinkSurface onDismiss={onDismissInvalidDeepResearchLink} />
        ) : (
          <Box sx={{ height: '100%', overflow: 'auto' }}>
            <ThreadSidebar
              key={sidebarKey}
              activeThreadId={activeThreadId ?? activeThread?.id ?? null}
              activeProjectId={activeProjectId}
              onThreadSelect={onThreadSelect}
              onProjectSelect={onProjectSelect}
              onProjectReadinessChange={onProjectReadinessChange}
              onProjectUpdated={onProjectUpdated}
              onProjectCloned={onProjectCloned}
              onProjectDeleted={onProjectDeleted}
              onThreadForked={onThreadForked}
              onThreadRenamed={onThreadRenamed}
              hideHeader
              onHeaderStateChange={handleHeaderStateChange}
              darkMode={darkMode}
              selectionOnly={selectionOnly}
            />
          </Box>
        )}
      </Box>
    </Box>
  );
}
