import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Alert,
  Box,
  Button,
  Checkbox,
  FormControlLabel,
  IconButton,
  MenuItem,
  TextField,
  Typography,
} from '@mui/material';
import ArrowDownwardIcon from '@mui/icons-material/ArrowDownward';
import ArrowUpwardIcon from '@mui/icons-material/ArrowUpward';
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutline';
import type { AgentTaskSummary, AgentTaskTodo, DeepResearchPlanProposal, DeepResearchPlanTodo } from '../../lib/api';
import { respondToAgentTaskPlanReview } from '../../lib/api';
import type { RuntimeOperationAvailability } from '../../lib/runtime-capabilities';
import { DeepResearchGuidanceField } from './DeepResearchDecisionContent';

const BASE_PROFILE_OPTIONS = [
  'document_researcher',
  'web_researcher',
  'memory_researcher',
] as const;

type Props = {
  task: AgentTaskSummary;
  threadId: string;
  runId: string;
  interruptId: string;
  availability: RuntimeOperationAvailability;
  framework: string;
  busy: boolean;
  onBusyChange: (busy: boolean) => void;
  onError: (message: string) => void;
  onComplete: () => Promise<void>;
  todos: AgentTaskTodo[];
};

function newTodoId(): string {
  return `todo-edit-${crypto.randomUUID?.() ?? `${Date.now()}`}`;
}

export default function DeepResearchPlanReviewPanel({
  task,
  threadId,
  runId,
  interruptId,
  availability,
  framework,
  busy,
  onBusyChange,
  onError,
  onComplete,
  todos,
}: Props) {
  const sourcePlan = task.current_plan;
  const enabledProfiles = useMemo(() => {
    const configured = task.configuration?.enabled_profiles;
    return Array.isArray(configured) ? configured.map(String) : [];
  }, [task.configuration?.enabled_profiles]);
  const browserMode = String(task.configuration?.browser_access_mode || 'off');
  const profileOptions = useMemo((): string[] => {
    const options: string[] = [...BASE_PROFILE_OPTIONS];
    if (browserMode !== 'off' && enabledProfiles.includes('browser_researcher')) {
      options.push('browser_researcher');
    }
    return options;
  }, [browserMode, enabledProfiles]);

  const [editedPlan, setEditedPlan] = useState<DeepResearchPlanProposal | null>(null);
  const [guidance, setGuidance] = useState('');
  const syncedPlanKeyRef = useRef('');

  useEffect(() => {
    if (!sourcePlan) {
      syncedPlanKeyRef.current = '';
      setEditedPlan(null);
      return;
    }
    const planKey = JSON.stringify({
      objective: sourcePlan.objective,
      success_criteria: sourcePlan.success_criteria,
      assumptions: sourcePlan.assumptions || [],
      constraints: sourcePlan.constraints || [],
      todos: sourcePlan.todos || [],
    });
    if (syncedPlanKeyRef.current === planKey) return;
    syncedPlanKeyRef.current = planKey;
    setEditedPlan({
      objective: sourcePlan.objective,
      success_criteria: sourcePlan.success_criteria,
      assumptions: sourcePlan.assumptions || [],
      constraints: sourcePlan.constraints || [],
      todos: sourcePlan.todos || [],
    });
  }, [sourcePlan]);

  const completedIds = useMemo(() => new Set(
    todos.filter((todo) => todo.status === 'completed').map((todo) => todo.id),
  ), [todos]);

  const todoIds = useMemo(
    () => new Set((editedPlan?.todos || []).map((todo) => todo.id)),
    [editedPlan?.todos],
  );

  if (framework !== 'langgraph') {
    return <Alert severity="error">Plan review is not supported for this runtime.</Alert>;
  }

  if (!sourcePlan || !editedPlan) {
    return <Alert severity="warning">No plan is available to review yet.</Alert>;
  }

  const updateTodo = (index: number, patch: Partial<DeepResearchPlanTodo>) => {
    const next = [...editedPlan.todos];
    next[index] = { ...next[index], ...patch };
    setEditedPlan({ ...editedPlan, todos: next });
  };

  const moveTodo = (index: number, direction: -1 | 1) => {
    const target = index + direction;
    if (target < 0 || target >= editedPlan.todos.length) return;
    const next = [...editedPlan.todos];
    const [item] = next.splice(index, 1);
    next.splice(target, 0, item);
    setEditedPlan({ ...editedPlan, todos: next });
  };

  const addTodo = () => {
    const id = newTodoId();
    const profile = profileOptions[0] || BASE_PROFILE_OPTIONS[0];
    const nextTodo: DeepResearchPlanTodo = {
      id,
      title: 'New todo',
      description: 'Describe what this step should do.',
      completion_criteria: 'Describe how to tell this step is complete.',
      dependency_ids: [],
      priority: 0,
      required: true,
      profile_id: profile,
    };
    setEditedPlan({ ...editedPlan, todos: [...editedPlan.todos, nextTodo] });
  };

  const removeTodo = (index: number) => {
    const todo = editedPlan.todos[index];
    if (completedIds.has(todo.id)) return;
    setEditedPlan({
      ...editedPlan,
      todos: editedPlan.todos.filter((_, i) => i !== index),
    });
  };

  const respond = async (decision: 'accept' | 'accept_edited' | 'revise') => {
    if (!availability.enabled) return;
    if (decision === 'revise' && !guidance.trim()) return;
    onBusyChange(true);
    onError('');
    try {
      await respondToAgentTaskPlanReview(task.id, threadId, {
        run_id: runId,
        interrupt_id: interruptId,
        expected_version: task.version,
        decision,
        plan: decision === 'accept_edited' ? editedPlan : undefined,
        guidance: decision === 'revise' ? guidance.trim() : undefined,
      });
      setGuidance('');
      await onComplete();
    } catch (error) {
      onError(error instanceof Error ? error.message : String(error));
    } finally {
      onBusyChange(false);
    }
  };

  return (
    <Box data-testid="deep-research-plan-review-panel" sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
      <Typography variant="body2" color="text.secondary">
        Inspect and edit todos before execution starts. Completed todos are read-only.
      </Typography>
      <TextField
        label="Plan objective"
        size="small"
        fullWidth
        value={editedPlan.objective}
        onChange={(event) => setEditedPlan({ ...editedPlan, objective: event.target.value })}
      />
      {editedPlan.todos.map((todo, index) => {
        const readOnly = completedIds.has(todo.id);
        const dependencyValue = (todo.dependency_ids || []).join(', ');
        return (
          <Box key={todo.id} sx={{ border: '1px solid', borderColor: 'divider', borderRadius: 1, p: 1.25 }}>
            <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 1 }}>
              <Typography variant="caption" color="text.secondary">{todo.id}</Typography>
              <Box sx={{ display: 'flex', gap: 0.25 }}>
                <IconButton size="small" disabled={readOnly || busy || index === 0} onClick={() => moveTodo(index, -1)} aria-label="Move up">
                  <ArrowUpwardIcon fontSize="small" />
                </IconButton>
                <IconButton
                  size="small"
                  disabled={readOnly || busy || index === editedPlan.todos.length - 1}
                  onClick={() => moveTodo(index, 1)}
                  aria-label="Move down"
                >
                  <ArrowDownwardIcon fontSize="small" />
                </IconButton>
                <IconButton size="small" disabled={readOnly || busy} onClick={() => removeTodo(index)} aria-label="Remove todo">
                  <DeleteOutlineIcon fontSize="small" />
                </IconButton>
              </Box>
            </Box>
            <TextField
              label="Title"
              size="small"
              fullWidth
              margin="dense"
              value={todo.title}
              disabled={readOnly}
              onChange={(event) => updateTodo(index, { title: event.target.value })}
            />
            <TextField
              label="Description"
              size="small"
              fullWidth
              margin="dense"
              multiline
              minRows={2}
              value={todo.description}
              disabled={readOnly}
              onChange={(event) => updateTodo(index, { description: event.target.value })}
            />
            <TextField
              label="Completion criteria"
              size="small"
              fullWidth
              margin="dense"
              multiline
              minRows={2}
              value={todo.completion_criteria}
              disabled={readOnly}
              onChange={(event) => updateTodo(index, { completion_criteria: event.target.value })}
            />
            <TextField
              select
              label="Profile"
              size="small"
              fullWidth
              margin="dense"
              value={todo.profile_id}
              disabled={readOnly}
              onChange={(event) => updateTodo(index, { profile_id: event.target.value })}
            >
              {profileOptions.map((profile) => (
                <MenuItem key={profile} value={profile}>{profile}</MenuItem>
              ))}
            </TextField>
            <TextField
              label="Dependency IDs (comma-separated)"
              size="small"
              fullWidth
              margin="dense"
              value={dependencyValue}
              disabled={readOnly}
              helperText="Must reference other todos in this plan"
              onChange={(event) => {
                const ids = event.target.value
                  .split(',')
                  .map((value) => value.trim())
                  .filter(Boolean);
                updateTodo(index, { dependency_ids: ids });
              }}
              error={idsInvalid(idsFromDeps(dependencyValue), todoIds, todo.id)}
            />
            <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1, alignItems: 'center', mt: 0.5 }}>
              <TextField
                label="Priority"
                type="number"
                size="small"
                sx={{ width: 120 }}
                value={todo.priority ?? 0}
                disabled={readOnly}
                onChange={(event) => updateTodo(index, { priority: Number(event.target.value) || 0 })}
              />
              <FormControlLabel
                control={(
                  <Checkbox
                    checked={todo.required !== false}
                    disabled={readOnly}
                    onChange={(event) => updateTodo(index, { required: event.target.checked })}
                  />
                )}
                label="Required"
              />
            </Box>
          </Box>
        );
      })}
      <Button size="small" variant="text" disabled={busy} onClick={addTodo}>
        Add todo
      </Button>
      <DeepResearchGuidanceField
        label="Planner revision guidance"
        helperText="Request a new plan from the planner instead of editing todos directly."
        value={guidance}
        onChange={setGuidance}
        compactUntilFocus
      />
      <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75 }}>
        <Button
          size="small"
          variant="contained"
          disabled={busy || !availability.enabled}
          title={availability.disabledReason}
          onClick={() => void respond('accept')}
        >
          Accept plan
        </Button>
        <Button
          size="small"
          variant="outlined"
          disabled={busy || !availability.enabled}
          title={availability.disabledReason}
          onClick={() => void respond('accept_edited')}
        >
          Accept edited plan
        </Button>
        <Button
          size="small"
          variant="outlined"
          disabled={busy || !availability.enabled || !guidance.trim()}
          title={availability.disabledReason}
          onClick={() => void respond('revise')}
        >
          Revise plan
        </Button>
      </Box>
      {!availability.enabled && availability.disabledReason ? (
        <Alert severity="info">{availability.disabledReason}</Alert>
      ) : null}
    </Box>
  );
}

function idsFromDeps(raw: string): string[] {
  return raw.split(',').map((value) => value.trim()).filter(Boolean);
}

function idsInvalid(ids: string[], known: Set<string>, selfId: string): boolean {
  return ids.some((id) => id === selfId || !known.has(id));
}