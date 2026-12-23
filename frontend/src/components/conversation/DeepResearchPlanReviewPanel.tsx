import React, { useMemo, useState } from 'react';
import { Alert, Box, Button, TextField, Typography } from '@mui/material';
import type { AgentTaskSummary, AgentTaskTodo, DeepResearchPlanProposal } from '../../lib/api';
import { respondToAgentTaskPlanReview } from '../../lib/api';
import type { RuntimeOperationAvailability } from '../../lib/runtime-capabilities';
import { DeepResearchGuidanceField } from './DeepResearchDecisionContent';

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
  const [guidance, setGuidance] = useState('');
  const [editedPlan, setEditedPlan] = useState<DeepResearchPlanProposal | null>(
    sourcePlan ? {
      objective: sourcePlan.objective,
      success_criteria: sourcePlan.success_criteria,
      assumptions: sourcePlan.assumptions || [],
      constraints: sourcePlan.constraints || [],
      todos: sourcePlan.todos || [],
    } : null,
  );

  const completedIds = useMemo(() => new Set(
    todos.filter((todo) => todo.status === 'completed').map((todo) => todo.id),
  ), [todos]);

  if (framework !== 'langgraph') {
    return <Alert severity="error">Plan review is not supported for this runtime.</Alert>;
  }

  if (!sourcePlan || !editedPlan) {
    return <Alert severity="warning">No plan is available to review yet.</Alert>;
  }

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
      {editedPlan.todos.map((todo, index) => {
        const readOnly = completedIds.has(todo.id);
        return (
          <Box key={todo.id} sx={{ border: '1px solid', borderColor: 'divider', borderRadius: 1, p: 1.25 }}>
            <Typography variant="caption" color="text.secondary">{todo.id} · {todo.profile_id}</Typography>
            <TextField
              label="Title"
              size="small"
              fullWidth
              margin="dense"
              value={todo.title}
              disabled={readOnly}
              onChange={(event) => {
                const next = [...editedPlan.todos];
                next[index] = { ...todo, title: event.target.value };
                setEditedPlan({ ...editedPlan, todos: next });
              }}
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
              onChange={(event) => {
                const next = [...editedPlan.todos];
                next[index] = { ...todo, description: event.target.value };
                setEditedPlan({ ...editedPlan, todos: next });
              }}
            />
          </Box>
        );
      })}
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