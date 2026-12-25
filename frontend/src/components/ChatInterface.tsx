import React, { useState, useEffect, useRef, useMemo, useCallback } from 'react';
import { useTheme } from '@mui/material/styles';
import {
    Box,
    Button,
    Typography,
    Paper,
    IconButton,
    Tooltip,
    Chip,
    CircularProgress,
    Alert,
    useMediaQuery,
} from '@mui/material';
import DeleteIcon from '@mui/icons-material/Delete';
import EditIcon from '@mui/icons-material/Edit';
import PsychologyIcon from '@mui/icons-material/Psychology';
import PsychologyAltIcon from '@mui/icons-material/PsychologyAlt';
import SettingsIcon from '@mui/icons-material/Settings';
import CloseIcon from '@mui/icons-material/Close';
import CallSplitIcon from '@mui/icons-material/CallSplit';
import BugReportIcon from '@mui/icons-material/BugReport';
import DashboardOutlinedIcon from '@mui/icons-material/DashboardOutlined';
import { useVirtualizer } from '@tanstack/react-virtual';
import {
    deriveConversationSentences,
    type ConversationSentence,
    type ConversationSentenceCache,
} from '../lib/chat-sentence-cache';
import { CANVAS_COMPOSER_SEED_EVENT, type CanvasComposerSeedDetail } from '../lib/canvas-composer-bridge';
import { shouldAcceptCanvasComposerSeed } from '../lib/canvas-composer-seed-guard';
import {
  deepResearchStateAfterThreadChange,
  routeCanvasComposerSeed,
  shouldSeedChatComposer,
} from '../lib/composer-seed-routing';
import {
  readDeepResearchWorkspaceUrlState,
  stripDeepResearchWorkspaceDeepLink,
  writeDeepResearchWorkspaceUrlState,
} from '../lib/workspace-deep-link';
import { classifyPendingInterrupt } from '../lib/interrupt-contract.ts';
import { publishConversationSentences } from '../lib/conversation-sentence-publish';
import { getChatComposerState } from '../lib/chat-composer-state';
import {
    chatHumanReviewUsesStackedDecisionLayout,
    chatToolApprovalReplacesComposer,
    composerHumanReviewPending,
    shouldDismissToolApprovalOnAction,
} from '../lib/chat-tool-approval-ui';
import { buildRecoveredPendingHumanReviewMessages } from '../lib/pending-human-review-recovery';
import { canRequestChatCancellation, recoverCanceledChat } from '../lib/chat-run-cancellation';
import {
    Thread,
    Message,
    WebSource,
    PromptToolDefinition,
    streamThreadChat,
    getThreadMessages,
    deleteMessage,
    forkThread,
    listProjects,
    listThreads,
    getThreadIndexStatus,
    getThreadSettings,
    getProject,
    updateThreadSettings,
    getPromptTools,
    getPromptPreview,
    listAgentTasks,
    listAgentWorkflows,
    getAgentRun,
    listThreadAgentRuns,
    AgentRunDetails,
    AgentTraceRefs,
    AgentRunPendingInterrupt,
    AgentRunResumeAction,
    AgentWorkflow,
    streamResumeAgentRun,
    cancelChatAgentRun,
    cancelAgentWorkflowBuilderTest,
    getLatestAgentWorkflowBuilderTest,
    resumeAgentWorkflowBuilderTest,
    streamAgentWorkflowBuilderTest,
    type Project,
    type ThreadChatResponse,
    type AutoLimitsSettings,
} from '../lib/api';
import { isRuntimeOperationEnabled, runtimeInterruptResponseOperation, runtimeOperationAvailability } from '../lib/runtime-capabilities';
import type { AgentExecutionStreamEnvelope } from '../lib/agent-execution-stream';
import { withPollingRetry, withRetry } from '../lib/retry-utils';
import { useAgentRunCapabilities } from '../lib/use-agent-run-capabilities';
import type { AgentRuntimeCapabilityResponse } from '../lib/api';
import { isRetryableError } from '../lib/error-utils';
import { fetchAvailableLlmModels, checkLlmModelReady, checkEmbeddingModelReady, peekLlmModelHealth } from '../lib/models-api';
import {
    AgentRunResumeAction as AgentRunResumeActionValue,
    ChatComposerIndexingStatus,
    EmbeddingReadinessStatus,
    InterruptStatus,
    MessageRole,
    ReasoningFormat,
    type ChatComposerIndexingStatus as ChatComposerIndexingStatusValue,
    type ReasoningFormat as ReasoningFormatValue,
} from '../lib/enums';
import ChatSettingsDialog from './ChatSettingsDialog';
import type { ThreadAdvancedSettingsValue } from './ThreadAdvancedSettingsSection';
import type { ContextBudgetDefaults } from '../lib/api';
import { useThreadChatSettingsRegistryOptional } from '../lib/thread-chat-settings-context';
import DeepResearchTaskPanel, { DeepResearchTaskPicker } from './DeepResearchTaskPanel';
import ThreadLineageTooltipContent from './ThreadLineageTooltipContent';
import ThreadForkDialog, { MemoryCopyMode } from './ThreadForkDialog';
import EmbeddingModelReadinessIndicator from './EmbeddingModelReadinessIndicator';
import { buildLiveTraceView, buildRunTraceView, mergeLiveAndRetainedTraceViews } from './agent-debug/agent-trace-projection';
import type { TraceRunView } from './agent-debug/agent-trace-projection';
import useBatchedExecutionEvents from './agent-graph/useBatchedExecutionEvents';
import {
    transientMessagesForRequest,
    workflowSpecFingerprint,
    type BuilderTestSession,
} from '../lib/builder-test-session';
import {
    isLiveTraceTerminalEvent,
    liveTraceStatusFromEvent,
    LiveTraceStreamController,
} from '../lib/live-trace-stream';
import { formatAgentTraceIdentity, formatOpenTraceControlLabel } from '../lib/trace-open-label';
import { delegatedChildRunLinkLabel, delegatedChildRunsFromRunDetails } from '../lib/delegated-child-runs';
import {
    formatContextLengthUserMessage,
    packingBudgetPayload,
} from '../lib/context-budget';
import { useContextBudgetState } from '../hooks/useContextBudgetState';
import { canOpenTraceTab, isValidTraceId, traceTabIdForRun } from '../lib/trace-tabs';
import {
    ConversationComposer,
    ConversationHeader,
    ConversationMessageActions,
    ConversationMessageBubble,
    ConversationPanelTemplate,
    ConversationTranscriptFrame,
    DecisionChoiceList,
    HumanReviewDecisionPanel,
    ResizableDecisionPanel,
    WebSearchModeControl,
    BrowserAccessModeControl,
    SourceList,
} from './conversation';
import { useWebSearchMode, type WebSearchMode } from '../hooks/useWebSearchMode';
import { useBrowserAccessMode, type BrowserAccessMode } from '../hooks/useBrowserAccessMode';
import {
    DEEP_RESEARCH_REVIEW_WORKBENCH_BOOST_EVENT,
    REVIEW_DECISION_COLUMN_MIN_HEIGHT,
    REVIEW_STACKED_DECISION_COLUMN_MIN_HEIGHT,
    REVIEW_STACKED_TRANSCRIPT_MAX_HEIGHT,
    REVIEW_TRANSCRIPT_EXPANDED_MAX_HEIGHT,
    WORKBENCH_AUTO_SIDE_MIN_WIDTH,
} from '../lib/deep-research-review-panel-layout';
import { clearInterruptPlaceholderForLiveRun, shouldHideChatInterruptPlaceholder } from '../lib/chat-interrupt-placeholders';
import {
    isInterruptAlreadyResolvedError,
    shouldDismissRecoveredHumanReview,
} from '../lib/human-review-resume-recovery';
import { startAgentRunResumeIdleGuard } from '../lib/agent-run-resume-idle-guard';
import {
    isAgentRunResumeProductTerminal,
    isResumeProductTerminalRunStatus,
    parseAgentRunResumeStreamEvent,
} from '../lib/agent-run-resume-stream';
import type { ToolDisplayCatalog } from '../lib/tool-approval-presentation';
import {
    type ClarificationChoice,
    clarificationChoicesFromPayload,
} from '../lib/clarification-options';
import type { CanvasRef, DocumentCanvasCitationTarget } from '../lib/canvas-spec';
import type { DocumentSource } from '../lib/api';

interface ChatMessage extends Message {
    isRecollected?: boolean;
    reasoning?: string;
    reasoning_available?: boolean;
    reasoning_format?: ReasoningFormatValue;
    rewritten_query?: string;
    web_sources?: WebSource[];
    document_sources?: DocumentSource[];
    agent_run_id?: string;
    agent_run_turn_kind?: string;
    agent_run_sequence?: number | null;
    agent_trace_refs?: AgentTraceRefs | null;
    agent_workflow_id?: string;
    agent_route?: string;
    agent_route_reason?: string;
    pending_human_review?: boolean;
    canvas_ref?: CanvasRef | null;
    output_truncated?: boolean;
}

// Some agent runtimes currently preserve web citations in the answer as
// [web:https://...] markers but omit the structured web_sources array. Keep
// the UI source section useful until those runtime results are normalized.
const inlineWebSources = (content: unknown): WebSource[] => {
    const matches = String(content ?? '').matchAll(/\[web:(https?:\/\/[^\]\s]+)\]/gi);
    const urls = new Set<string>();
    const sources: WebSource[] = [];
    for (const match of matches) {
        const url = String(match[1] || '').replace(/[.,;:]+$/, '');
        if (!url || urls.has(url)) continue;
        urls.add(url);
        sources.push({ text: '', url, title: url });
    }
    return sources;
};

const webSourcesForMessage = (message: ChatMessage): WebSource[] => (
    message.web_sources?.length ? message.web_sources : inlineWebSources(message.content)
);

type LiveChatExecution = {
    messageId: string;
    runId?: string;
    running: boolean;
    canceling?: boolean;
    error?: string;
};

type PendingHumanReview = {
    runId: string;
    interrupt: AgentRunPendingInterrupt;
    localUserMessageId: string;
    localAssistantMessageId: string;
};

type NormalThreadRuntimeState = {
    kind: 'normal-thread';
    persistent: true;
    historyReadOnly: false;
};

type BuilderTestRuntimeState = {
    kind: 'builder-test';
    persistent: false;
    historyReadOnly: true;
    sessionIdRef: React.MutableRefObject<string>;
    updateMessage: (
        messageId: string,
        patch: Partial<BuilderTestSession['messages'][number]>,
    ) => void;
};

type RuntimeState = NormalThreadRuntimeState | BuilderTestRuntimeState;

const createBuilderTestSessionId = () => (
    globalThis.crypto?.randomUUID?.() || `builder-${Date.now()}`
);

const builderTestMessageToChatMessage = (
    message: BuilderTestSession['messages'][number],
    baseWorkflowId: string,
): ChatMessage => ({
    id: message.id,
    role: message.role === 'user' ? MessageRole.User : MessageRole.Assistant,
    content: message.content,
    created_at: message.createdAt,
    agent_run_id: message.runId,
    agent_workflow_id: baseWorkflowId,
    pending_human_review: message.status === 'review',
});

const useNormalThreadChatRuntime = (): NormalThreadRuntimeState => useMemo(() => ({
    kind: 'normal-thread',
    persistent: true,
    historyReadOnly: false,
}), []);

const useBuilderTestChatRuntime = (
    testRuntime: BuilderTestConversationRuntime | undefined,
    setMessages: React.Dispatch<React.SetStateAction<ChatMessage[]>>,
): BuilderTestRuntimeState | null => {
    const sessionIdRef = useRef(createBuilderTestSessionId());

    useEffect(() => {
        if (!testRuntime) return;
        const temporary = testRuntime.session.messages.map((message) => (
            builderTestMessageToChatMessage(message, testRuntime.baseWorkflowId)
        ));
        setMessages((current) => [
            ...current.filter((message) => !message.id.startsWith('test-')),
            ...temporary,
        ]);
    }, [setMessages, testRuntime?.baseWorkflowId, testRuntime?.session.messages]);

    const updateMessage = useCallback((
        messageId: string,
        patch: Partial<BuilderTestSession['messages'][number]>,
    ) => {
        if (!testRuntime) return;
        testRuntime.onSessionChange((current) => ({
            ...current,
            messages: current.messages.map((message) => (
                message.id === messageId ? { ...message, ...patch } : message
            )),
        }));
    }, [testRuntime]);

    if (!testRuntime) return null;
    return {
        kind: 'builder-test',
        persistent: false,
        historyReadOnly: true,
        sessionIdRef,
        updateMessage,
    };
};

const ChatComposer = React.memo(function ChatComposer({
    inputRef,
    seedText,
    seedVersion,
    loading,
    llmModel,
    isLlmModelValid,
    isLlmToolsSupported,
    isEmbeddingModelValid,
    indexingStatus,
    liveExecution,
    liveRunCapabilities,
    isTestRuntime,
    onSubmit,
    onStop,
    onOpenSettings,
    onOpenMemoryReview,
    humanReviewPending = false,
    clarificationPending = false,
}: {
    inputRef: React.Ref<HTMLInputElement | HTMLTextAreaElement>;
    seedText: string;
    seedVersion: number;
    loading: boolean;
    llmModel: string;
    isLlmModelValid: boolean | null;
    isLlmToolsSupported: boolean | null;
    isEmbeddingModelValid: boolean | null;
    indexingStatus: ChatComposerIndexingStatusValue;
    liveExecution: LiveChatExecution | null;
    liveRunCapabilities: AgentRuntimeCapabilityResponse | null;
    isTestRuntime: boolean;
    onSubmit: (text: string) => void;
    onStop: () => void;
    onOpenSettings: () => void;
    onOpenMemoryReview?: (draftContent?: string) => void;
    humanReviewPending?: boolean;
    clarificationPending?: boolean;
}) {
    const [draftPresent, setDraftPresent] = useState(Boolean(seedText));
    useEffect(() => setDraftPresent(Boolean(seedText.trim())), [seedText, seedVersion]);

    const composerState = useMemo(() => getChatComposerState({
        loading,
        llmModel,
        isLlmModelValid,
        isLlmToolsSupported,
        isEmbeddingModelValid,
        indexingStatus,
        hasInput: draftPresent,
        humanReviewPending,
        clarificationPending,
    }), [
        clarificationPending,
        draftPresent,
        humanReviewPending,
        indexingStatus,
        isEmbeddingModelValid,
        isLlmModelValid,
        isLlmToolsSupported,
        llmModel,
        loading,
    ]);

    return (
        <ConversationComposer
            inputRef={inputRef}
            seedText={seedText}
            seedVersion={seedVersion}
            minRows={4}
            placeholder={composerState.placeholder}
            disabled={composerState.disabled}
            busy={composerState.busy}
            showStop={loading && Boolean(liveExecution) && runtimeOperationAvailability(liveRunCapabilities, 'run.cancel').visible}
            canStop={Boolean(
                liveExecution?.runId
                && liveExecution.running
                && isRuntimeOperationEnabled(liveRunCapabilities, 'run.cancel')
            )}
            stopping={Boolean(liveExecution?.canceling)}
            stopTooltip={
                liveExecution?.canceling
                        ? 'Stopping after the current LLM or tool call finishes'
                        : runtimeOperationAvailability(liveRunCapabilities, 'run.cancel').disabledReason
                            ? `Cancellation unavailable: ${runtimeOperationAvailability(liveRunCapabilities, 'run.cancel').disabledReason}`
                    : liveExecution?.runId
                        ? 'Stop after the current step'
                        : 'Preparing the chat run'
            }
            stopAriaLabel={liveExecution?.canceling ? 'Stopping chat run' : 'Stop chat run'}
            clearOnSubmit={false}
            disableWhenEmpty={false}
            onDraftChange={(text) => setDraftPresent(Boolean(text.trim()))}
            onSubmit={(text) => {
                onSubmit(text);
            }}
            onStop={onStop}
            auxiliaryActions={(
                <>
                {onOpenMemoryReview && !isTestRuntime && (
                    <Tooltip title="Find memories in this conversation">
                        <IconButton
                            size="medium"
                            onClick={() => onOpenMemoryReview()}
                            aria-label="Find memories in this conversation"
                            sx={{ color: 'text.secondary' }}
                        >
                            <PsychologyAltIcon fontSize="medium" />
                        </IconButton>
                    </Tooltip>
                )}
                <Tooltip
                    title={isTestRuntime
                        ? 'AI prompt settings for this test session'
                        : 'AI prompt settings for this thread'}
                    placement="top"
                >
                    <IconButton
                        size="medium"
                        onClick={onOpenSettings}
                        sx={{
                            color: 'text.secondary',
                            '&:hover': {
                                bgcolor: 'action.hover',
                                color: 'text.primary',
                            },
                        }}
                    >
                        <SettingsIcon fontSize="medium" />
                    </IconButton>
                </Tooltip>
                </>
            )}
        />
    );
});

type ChatMessageItemProps = {
    msg: ChatMessage;
    index: number;
    isRecollected: boolean;
    isActive: boolean;
    isEditing: boolean;
    isOlderQuestion: boolean;
    copied: boolean;
    liveForMessage: LiveChatExecution | null;
    showAgentRunDebug: boolean;
    forking: boolean;
    loading: boolean;
    isTestRuntime: boolean;
    onCopy: (text: string, messageId: string) => void;
    onReadAloud: (messageIdx: number) => void;
    onForkFromMessage: (messageId: string, event: React.MouseEvent) => void;
    onEditQuestion: (msg: ChatMessage, event: React.MouseEvent) => void;
    onDeleteMessage: (messageId: string, event: React.MouseEvent) => void;
    onOpenAgentRun: (msg: ChatMessage) => void;
    onOpenDelegatedRun?: (childRunId: string, childWorkflowId?: string) => void;
    delegatedChildRuns: ReturnType<typeof delegatedChildRunsFromRunDetails>;
    onOpenCanvas?: (canvas: CanvasRef) => void;
    onOpenDocumentCitation?: (target: DocumentCanvasCitationTarget) => void;
    activeDocumentSourceKey?: string | null;
    formatAgentWorkflowLabel: (msg: ChatMessage) => string;
};

const ChatMessageItem = React.memo(function ChatMessageItem({
    msg,
    index,
    isRecollected,
    isActive,
    isEditing,
    isOlderQuestion,
    copied,
    liveForMessage,
    showAgentRunDebug,
    forking,
    loading,
    isTestRuntime,
    onCopy,
    onReadAloud,
    onForkFromMessage,
    onEditQuestion,
    onDeleteMessage,
    onOpenAgentRun,
    onOpenDelegatedRun,
    delegatedChildRuns,
    onOpenCanvas,
    onOpenDocumentCitation,
    activeDocumentSourceKey,
    formatAgentWorkflowLabel,
}: ChatMessageItemProps) {
    const theme = useTheme();
    const isUser = msg.role === MessageRole.User;
    const content = typeof msg.content === 'string' ? msg.content : String(msg.content ?? '');
    const editTooltip = isEditing
        ? "Editing this question"
        : isOlderQuestion
            ? "Edit and ask again at the end"
            : "Edit question";

    return (
        <ConversationMessageBubble
            role={isUser ? 'user' : 'assistant'}
            content={content}
            active={isActive}
            recollected={isRecollected}
            editing={isEditing}
            wide={showAgentRunDebug}
            badge={isRecollected ? (
                    <Chip
                        icon={<PsychologyIcon fontSize="small" />}
                        label="Used as context"
                        size="small"
                        color="secondary"
                        sx={{
                            position: 'absolute',
                            top: -10,
                            left: 10,
                            height: 20,
                            fontSize: '0.65rem'
                        }}
                    />
                ) : undefined}
            actions={(
                <>
                    <ConversationMessageActions
                        copied={copied}
                        readActive={isActive}
                        onCopy={() => onCopy(content, msg.id)}
                        onReadAloud={() => onReadAloud(index)}
                    />
                    {!isTestRuntime && !isUser && (
                        <Tooltip title="Fork from here">
                            <span>
                                <IconButton
                                    size="small"
                                    onClick={(e) => onForkFromMessage(msg.id, e)}
                                    disabled={forking || loading}
                                    sx={{
                                        color: 'inherit',
                                        p: 0.5,
                                        '& .MuiSvgIcon-root': { fontSize: '1.1rem' }
                                    }}
                                >
                                    {forking ? <CircularProgress size={14} /> : <CallSplitIcon fontSize="small" />}
                                </IconButton>
                            </span>
                        </Tooltip>
                    )}
                    {!isTestRuntime && isUser && (
                        <Tooltip title={editTooltip}>
                            <span>
                                <IconButton
                                    size="small"
                                    onClick={(e) => onEditQuestion(msg, e)}
                                    disabled={loading}
                                    sx={{
                                        color: isEditing ? 'warning.light' : 'inherit',
                                        p: 0.5,
                                        '& .MuiSvgIcon-root': { fontSize: '1.1rem' }
                                    }}
                                >
                                    <EditIcon fontSize="small" />
                                </IconButton>
                            </span>
                        </Tooltip>
                    )}
                    {!isTestRuntime && (
                        <Tooltip title="Delete message">
                            <span>
                                <IconButton
                                    size="small"
                                    onClick={(e) => onDeleteMessage(msg.id, e)}
                                    disabled={loading || isEditing}
                                    sx={{
                                        color: 'inherit',
                                        p: 0.5,
                                        '&:hover': { color: 'error.main' },
                                        '& .MuiSvgIcon-root': { fontSize: '1.1rem' }
                                    }}
                                >
                                    <DeleteIcon fontSize="small" />
                                </IconButton>
                            </span>
                        </Tooltip>
                    )}
                </>
            )}
            beforeContent={(
                <>
                {showAgentRunDebug && (
                    <Box sx={{ mb: 1, display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 0.75 }}>
                        <Button
                            size="small"
                            variant="text"
                            startIcon={<BugReportIcon fontSize="small" />}
                            onClick={() => void onOpenAgentRun(msg)}
                            sx={{ minHeight: 26, px: 0.5, textTransform: 'none' }}
                        >
                            {formatOpenTraceControlLabel({
                                running: liveForMessage?.running,
                                canceling: liveForMessage?.canceling,
                                workflowId: formatAgentWorkflowLabel(msg),
                                route: msg.agent_route,
                            })}
                        </Button>
                        {onOpenDelegatedRun && delegatedChildRuns.map((child) => (
                            <Button
                                key={child.run_id}
                                size="small"
                                variant="text"
                                data-testid="chat-delegated-child-run-link"
                                onClick={() => onOpenDelegatedRun(child.run_id, child.workflow_id || undefined)}
                                sx={{ minHeight: 26, px: 0.5, textTransform: 'none', fontSize: '0.75rem' }}
                            >
                                {delegatedChildRunLinkLabel(child.workflow_id)}
                            </Button>
                        ))}
                    </Box>
                )}
                {msg.canvas_ref && onOpenCanvas && (
                    <Paper
                        variant="outlined"
                        sx={{
                            mb: 1,
                            px: 1.25,
                            py: 1,
                            display: 'flex',
                            alignItems: 'center',
                            gap: 1.25,
                            borderRadius: 2,
                            cursor: 'pointer',
                        }}
                        onClick={() => onOpenCanvas(msg.canvas_ref!)}
                    >
                        <DashboardOutlinedIcon fontSize="small" color="primary" />
                        <Box sx={{ minWidth: 0, flex: 1 }}>
                            <Typography variant="caption" color="text.secondary">Research canvas</Typography>
                            <Typography variant="body2" noWrap sx={{ fontWeight: 600 }}>
                                {msg.canvas_ref.title}
                            </Typography>
                        </Box>
                        <Button size="small" sx={{ textTransform: 'none', flexShrink: 0 }}>Open</Button>
                    </Paper>
                )}
                {msg.role === MessageRole.Assistant && msg.reasoning_available && msg.reasoning && (
                    <Box sx={{ mb: 1 }}>
                        <details>
                            <summary style={{ cursor: 'pointer', fontSize: '0.75rem', opacity: 0.8 }}>Reasoning</summary>
                            <Typography
                                variant="caption"
                                component="pre"
                                sx={{ mt: 0.75, mb: 0, p: 1, borderRadius: 1, whiteSpace: 'pre-wrap', wordBreak: 'break-word', bgcolor: 'rgba(0,0,0,0.04)' }}
                            >
                                {msg.reasoning}
                            </Typography>
                        </details>
                    </Box>
                )}
                </>
            )}
            afterContent={(
                <>
                {msg.role === MessageRole.User && msg.rewritten_query && (
                    <Box sx={{ mt: 1 }}>
                        <details>
                            <summary style={{ cursor: 'pointer', fontSize: '0.75rem', opacity: 0.8 }}>
                                <Tooltip
                                    title="This question was rewritten with thread context for retrieval."
                                    arrow
                                >
                                    <span>Rewritten for context</span>
                                </Tooltip>
                            </summary>
                            <Typography
                                variant="caption"
                                sx={{
                                    mt: 1,
                                    display: 'block',
                                    fontStyle: 'italic',
                                    opacity: 0.9,
                                    p: 1,
                                    borderRadius: 1,
                                    bgcolor: 'rgba(255,255,255,0.1)',
                                    minWidth: 0,
                                    maxWidth: '100%',
                                    overflowWrap: 'anywhere',
                                    wordBreak: 'break-word'
                                }}
                            >
                                {msg.rewritten_query}
                            </Typography>
                        </details>
                    </Box>
                )}
                {msg.role === MessageRole.Assistant && msg.output_truncated && (
                    <Alert severity="warning" variant="outlined" sx={{ mt: 1 }}>
                        The model stopped because it hit the output limit. The answer may be cut off. Try lowering Ctx size or the document and history sliders.
                    </Alert>
                )}
                {msg.role === MessageRole.Assistant && (
                    <>
                    <SourceList label="Web sources used" sources={webSourcesForMessage(msg)} />
                    <SourceList
                        label="Document sources used"
                        activeDocumentSourceKey={activeDocumentSourceKey}
                        sources={(msg.document_sources || []).map((source, sourceIndex) => ({
                            id: `document-source-${sourceIndex}`,
                            kind: 'document',
                            title: source.file_name || source.title || 'Document evidence',
                            text: source.text,
                            file_hash: source.file_hash,
                            sentence_ids: source.sentence_ids,
                        }))}
                        onDocumentSourceClick={onOpenDocumentCitation ? (source) => {
                            if (!source.file_hash) return;
                            const sentenceIds = (source.sentence_ids || [])
                                .map((value) => Number.parseInt(String(value), 10))
                                .filter((value) => Number.isInteger(value));
                            onOpenDocumentCitation({
                                fileHash: source.file_hash,
                                sentenceId: sentenceIds[0] ?? null,
                                sentenceIds: sentenceIds.length ? sentenceIds : undefined,
                                play: false,
                            });
                        } : undefined}
                    />
                    </>
                )}
                </>
            )}
        />
    );
});

const normalizeAgentWorkflowForUi = (workflowId?: string | null) => (
    workflowId ? String(workflowId) : ''
);

const isBuiltinAgentWorkflow = (workflows: AgentWorkflow[], workflowId?: string | null) => (
    Boolean(workflows.find((workflow) => workflow.id === workflowId)?.is_builtin)
);

const workflowSupportsReplans = (workflows: AgentWorkflow[], workflowId?: string | null) => (
    Boolean(workflows.find((workflow) => workflow.id === workflowId)?.supports_replans)
);

const workflowSupportsAutoLimits = (workflows: AgentWorkflow[], workflowId?: string | null) => (
    Boolean(workflows.find((workflow) => workflow.id === workflowId)?.supports_auto_limits_override)
);

export interface ConversationRuntime {
    kind: 'normal-thread' | 'builder-test';
    persistent: boolean;
    historyReadOnly: boolean;
}

export interface NormalThreadConversationRuntime extends ConversationRuntime {
    kind: 'normal-thread';
    persistent: true;
    historyReadOnly: false;
}

export interface BuilderTestConversationRuntime extends ConversationRuntime {
    kind: 'builder-test';
    persistent: false;
    historyReadOnly: true;
    spec: Record<string, any>;
    baseWorkflowId: string;
    session: BuilderTestSession;
    onSessionChange: React.Dispatch<React.SetStateAction<BuilderTestSession>>;
}

function threadAdvancedSettingsEqual(
    left: ThreadAdvancedSettingsValue | null,
    right: ThreadAdvancedSettingsValue,
): boolean {
    if (!left) return false;
    return left.contextWindow === right.contextWindow
        && JSON.stringify(left.contextBudget) === JSON.stringify(right.contextBudget)
        && JSON.stringify(left.coverageIterations) === JSON.stringify(right.coverageIterations);
}

function buildAdvancedSettingsPatch(
    value: ThreadAdvancedSettingsValue,
    defaults: ThreadAdvancedSettingsValue,
): Record<string, unknown> {
    const patch: Record<string, unknown> = {};
    if (value.contextWindow !== defaults.contextWindow) {
        patch.context_window = value.contextWindow;
    }
    const budgetPatch: Record<string, number | null> = {};
    (Object.keys(value.contextBudget) as Array<keyof ContextBudgetDefaults>).forEach((key) => {
        const current = value.contextBudget[key];
        const baseline = defaults.contextBudget[key];
        if (current !== undefined && current !== baseline) {
            budgetPatch[key] = current;
        }
    });
    if (Object.keys(budgetPatch).length > 0) {
        patch.context_budget = budgetPatch;
    }
    const coveragePatch: Record<string, number | null> = {};
    Object.keys(defaults.coverageIterations).forEach((key) => {
        const current = value.coverageIterations[key];
        const baseline = defaults.coverageIterations[key];
        if (current !== undefined && current !== baseline) {
            coveragePatch[key] = current;
        }
    });
    if (Object.keys(coveragePatch).length > 0) {
        patch.coverage_iterations = coveragePatch;
    }
    return patch;
}

export interface ChatInterfaceProps {
    activeThread: Thread | null;
    chatSentences: ConversationSentence[];
    setChatSentences: (sentences: ConversationSentence[]) => void;
    setChatPlaybackSourceKey: (sourceKey: string) => void;
    currentChatId: number | null;
    activeSource: 'pdf' | 'chat';
    onJump: (id: number) => void;
    onResetChatId?: () => void;
    onThreadUpdate?: () => void;
    onThreadForked?: (thread: Thread) => void;
    onOpenThread?: (thread: Thread) => void;
    hideInlineLineage?: boolean;
    darkMode?: boolean;
    autoScroll?: boolean;
    isPanelResizing?: boolean;
    onOpenTrace?: (trace: ChatTraceDescriptor) => void;
    onOpenDelegatedRun?: (childRunId: string, childWorkflowId?: string) => void;
    onOpenCanvas?: (canvas: CanvasRef) => void;
    onOpenDocumentCitation?: (target: DocumentCanvasCitationTarget) => void;
    activeDocumentSourceKey?: string | null;
    onOpenMemoryReview?: (draftContent?: string) => void;
    testRuntime?: BuilderTestConversationRuntime;
    deepResearchUrlRestore?: { taskId: string | null } | 'invalid' | null;
}

export type ChatTraceDescriptor = {
    id: string;
    threadId?: string;
    messageId?: string;
    label: string;
    status?: string;
    routeReason?: string;
    traceRefs?: AgentTraceRefs | null;
    runDetails?: AgentRunDetails;
    liveTraceView?: TraceRunView;
    loading?: boolean;
    error?: string;
    running?: boolean;
    activate?: boolean;
    onRunDetailsChange?: (run: AgentRunDetails) => void;
};

const PersistentChatInterface: React.FC<ChatInterfaceProps> = ({
    activeThread,
    chatSentences,
    setChatSentences,
    setChatPlaybackSourceKey,
    currentChatId,
    activeSource,
    onJump,
    onThreadUpdate,
    onThreadForked,
    onOpenThread,
    hideInlineLineage = false,
    onResetChatId,
    darkMode = false,
    autoScroll = true,
    isPanelResizing = false,
    onOpenTrace,
    onOpenDelegatedRun,
    onOpenCanvas,
    onOpenDocumentCitation,
    activeDocumentSourceKey,
    onOpenMemoryReview,
    testRuntime,
    deepResearchUrlRestore = null,
}) => {
    const settingsRegistry = useThreadChatSettingsRegistryOptional();
    const registerThreadSettings = settingsRegistry?.registerSettings;
    const [messages, setMessages] = useState<ChatMessage[]>([]);
    const theme = useTheme();
    const [composerSeed, setComposerSeed] = useState('');
    const [composerSeedVersion, setComposerSeedVersion] = useState(0);
    const [deepResearchComposerSeed, setDeepResearchComposerSeed] = useState('');
    const [deepResearchComposerSeedVersion, setDeepResearchComposerSeedVersion] = useState(0);
    const [deepResearchStructuredSeed, setDeepResearchStructuredSeed] = useState<CanvasComposerSeedDetail | null>(null);
    const [loading, setLoading] = useState(false);
    const normalRuntime = useNormalThreadChatRuntime();
    const builderRuntime = useBuilderTestChatRuntime(testRuntime, setMessages);
    const conversationRuntime: RuntimeState = builderRuntime || normalRuntime;
    const isTestRuntime = conversationRuntime.kind === 'builder-test';

    const [indexingStatus, setIndexingStatus] = useState<ChatComposerIndexingStatusValue>(ChatComposerIndexingStatus.Checking);
    const [useWebSearch, setUseWebSearch] = useState(false);
    const { mode: webSearchMode, setMode: setSharedWebSearchMode } = useWebSearchMode();
    const webSearchModeRef = useRef(webSearchMode);
    const { mode: browserAccessMode, setMode: setSharedBrowserAccessMode } = useBrowserAccessMode();
    const [contextWindow, setContextWindow] = useState<number>(0);
    const {
        contextBudget,
        defaultContextBudget,
        contextBudgetReady,
        setContextBudget,
    } = useContextBudgetState();
    const [replans, setReplans] = useState(1);
    const [replansLimit, setReplansLimit] = useState<number | null>(null);
    const [autoLimits, setAutoLimits] = useState<AutoLimitsSettings | null>(null);
    const [defaultAutoLimits, setDefaultAutoLimits] = useState<AutoLimitsSettings | null>(null);
    const [defaultSystemRole, setDefaultSystemRole] = useState('');
    const [defaultCustomInstructions, setDefaultCustomInstructions] = useState('');
    const [systemRole, setSystemRole] = useState('');
    const [toolCatalog, setToolCatalog] = useState<PromptToolDefinition[]>([]);
    const [toolDisplayCatalog, setToolDisplayCatalog] = useState<ToolDisplayCatalog>({});
    const [toolInstructions, setToolInstructions] = useState<Record<string, string>>({});
    const [customInstructions, setCustomInstructions] = useState('');
    const [settingsDialogOpen, setSettingsDialogOpen] = useState(false);
    const [savingSettings, setSavingSettings] = useState(false);
    const [promptPreview, setPromptPreview] = useState('');
    const [recollectedIds, setRecollectedIds] = useState<Set<string>>(new Set());
    const [clarificationOptions, setClarificationOptions] = useState<ClarificationChoice[] | null>(null);
    const [clarificationDismissSeed, setClarificationDismissSeed] = useState('');
    const clarificationSourceMessageIdRef = useRef<string | null>(null);
    const [hitlWebApproval, setHitlWebApproval] = useState(false);
    const [hitlCanvasPublish, setHitlCanvasPublish] = useState(false);
    const [canvasFormat, setCanvasFormat] = useState<'mdx' | 'tsx'>('mdx');
    const [savingWebSearchMode, setSavingWebSearchMode] = useState(false);
    const [savingBrowserAccessMode, setSavingBrowserAccessMode] = useState(false);
    const [defaultHitlWebApproval, setDefaultHitlWebApproval] = useState(false);

    useEffect(() => {
        webSearchModeRef.current = webSearchMode;
    }, [webSearchMode]);
    const [defaultHitlCanvasPublish, setDefaultHitlCanvasPublish] = useState(false);
    const [defaultCanvasFormat, setDefaultCanvasFormat] = useState<'mdx' | 'tsx'>('mdx');
    const [useReranker, setUseReranker] = useState(false);
    const [defaultUseReranker, setDefaultUseReranker] = useState(false);
    const [advancedDefaults, setAdvancedDefaults] = useState<ThreadAdvancedSettingsValue | null>(null);
    const advancedDefaultsRef = useRef<ThreadAdvancedSettingsValue | null>(null);
    const [advancedSettings, setAdvancedSettings] = useState<ThreadAdvancedSettingsValue | null>(null);
    const [advancedFieldSpecs, setAdvancedFieldSpecs] = useState<
        NonNullable<import('../lib/api').PromptDefaults['advanced_field_specs']>
    >([]);
    const [useMemory, setUseMemory] = useState(true);
    const [useThreadMemory, setUseThreadMemory] = useState(true);
    const [useProjectMemory, setUseProjectMemory] = useState(true);
    const [useGlobalMemory, setUseGlobalMemory] = useState(false);
    const [projectAllowsGlobalMemory, setProjectAllowsGlobalMemory] = useState(false);
    const [agentWorkflowId, setAgentWorkflowId] = useState('');
    const [deepResearchOpen, setDeepResearchOpen] = useState(false);
    const [deepResearchTaskId, setDeepResearchTaskId] = useState<string | null>(null);
    const [deepResearchUrlRestoreError, setDeepResearchUrlRestoreError] = useState<string | null>(null);
    const deepResearchUrlRestoreAppliedRef = useRef(false);
    const [agentWorkflows, setAgentWorkflows] = useState<AgentWorkflow[]>([]);

    // Model selection
    const [llmModel, setLlmModel] = useState('');
    const [availableModels, setAvailableModels] = useState<string[]>([]);

    const [isLlmModelValid, setIsLlmModelValid] = useState<boolean | null>(true);
    const [isLlmToolsSupported, setIsLlmToolsSupported] = useState<boolean | null>(null);
    const [isEmbeddingModelValid, setIsEmbeddingModelValid] = useState<boolean | null>(null);
    const [copiedId, setCopiedId] = useState<string | null>(null);
    const [forkingMessageId, setForkingMessageId] = useState<string | null>(null);
    const [forkDialogMessageId, setForkDialogMessageId] = useState<string | null>(null);
    const [forkProjects, setForkProjects] = useState<Project[]>([]);
    const [lineageThreads, setLineageThreads] = useState<Thread[]>([]);
    const [editingMessageId, setEditingMessageId] = useState<string | null>(null);
    const [editingOriginalText, setEditingOriginalText] = useState('');
    const [agentRunDetails, setAgentRunDetails] = useState<Record<string, AgentRunDetails>>({});
    const [agentRunLoading, setAgentRunLoading] = useState<Record<string, boolean>>({});
    const [agentRunErrors, setAgentRunErrors] = useState<Record<string, string>>({});
    const [openAgentRunIds, setOpenAgentRunIds] = useState<Set<string>>(new Set());
    const [workspaceTraceMessageId, setWorkspaceTraceMessageId] = useState<string | null>(null);
    const workspaceTraceMessageIdRef = useRef<string | null>(null);
    const liveTraceActivatedRunRef = useRef<string | null>(null);
    const [liveExecution, setLiveExecution] = useState<LiveChatExecution | null>(null);
    const [liveCapabilityRevision, setLiveCapabilityRevision] = useState(0);
    const { capabilities: liveRunCapabilities, refresh: refreshLiveRunCapabilities } = useAgentRunCapabilities(
        liveExecution?.runId,
        activeThread?.id,
        `${liveExecution?.canceling}:${liveExecution?.running}:${testRuntime}:${liveCapabilityRevision}`,
    );
    const { events: liveExecutionEvents, append: appendLiveExecutionEvent, reset: resetLiveExecutionEvents } = useBatchedExecutionEvents();
    const liveTraceView = useMemo(() => buildLiveTraceView(liveExecutionEvents), [liveExecutionEvents]);
    const handleAgentRunDetailsChange = useCallback((run: AgentRunDetails) => {
        setAgentRunDetails(prev => ({ ...prev, [run.id]: run }));
    }, []);
    const publishLiveTrace = useCallback((
        snapshot: { runId: string; events: AgentExecutionStreamEnvelope[]; running: boolean; status: string },
        extras: Omit<ChatTraceDescriptor, 'id' | 'running' | 'status'>,
    ) => {
        if (!onOpenTrace) return;
        const tabId = traceTabIdForRun(snapshot.runId, extras.messageId);
        if (!canOpenTraceTab(tabId)) return;
        const activate = extras.activate === true;
        if (activate && isValidTraceId(snapshot.runId)) liveTraceActivatedRunRef.current = snapshot.runId;
        onOpenTrace({
            ...extras,
            id: tabId,
            threadId: extras.threadId || activeThread?.id,
            status: snapshot.status,
            liveTraceView: extras.liveTraceView || buildLiveTraceView(snapshot.events),
            running: snapshot.running,
            onRunDetailsChange: extras.onRunDetailsChange || handleAgentRunDetailsChange,
            activate,
        });
    }, [activeThread?.id, handleAgentRunDetailsChange, onOpenTrace]);
    const [pendingHumanReview, setPendingHumanReview] = useState<PendingHumanReview | null>(null);
    const [humanReviewSubmitting, setHumanReviewSubmitting] = useState<AgentRunResumeAction | null>(null);
    const [humanReviewError, setHumanReviewError] = useState<string | null>(null);
    const [humanReviewEditText, setHumanReviewEditText] = useState('');
    const [humanReviewCapabilityRevision, setHumanReviewCapabilityRevision] = useState(0);
    const { capabilities: humanReviewCapabilities, refresh: refreshHumanReviewCapabilities } = useAgentRunCapabilities(
        pendingHumanReview?.runId,
        activeThread?.id,
        `${pendingHumanReview?.interrupt.interrupt_id}:${pendingHumanReview?.interrupt.status}:${pendingHumanReview?.interrupt.resume_version}:${pendingHumanReview?.interrupt.response_operation}:${humanReviewCapabilityRevision}`,
    );

    useEffect(() => {
        if (!pendingHumanReview?.runId || !activeThread?.id) return;
        void refreshHumanReviewCapabilities();
    }, [
        pendingHumanReview?.runId,
        pendingHumanReview?.interrupt.interrupt_id,
        pendingHumanReview?.interrupt.resume_version,
        activeThread?.id,
        refreshHumanReviewCapabilities,
    ]);

    const messageListRef = useRef<HTMLDivElement | null>(null);
    const messageRefs = useRef<{ [key: number]: HTMLLIElement | null }>({});
    const sentenceCacheRef = useRef<ConversationSentenceCache>(new Map());
    const chatSentencesRef = useRef(chatSentences);
    chatSentencesRef.current = chatSentences;
    const chatRootRef = useRef<HTMLDivElement | null>(null);
    const composerInputRef = useRef<HTMLInputElement | HTMLTextAreaElement | null>(null);
    const humanReviewSubmissionKeyRef = useRef<string | null>(null);
    const manuallyToggledAgentRunsRef = useRef(new Set<string>());
    const activeThreadIdRef = useRef<string | null>(activeThread?.id ?? null);
    activeThreadIdRef.current = activeThread?.id ?? null;

    const visibleMessages = useMemo(
        () => messages.filter((message) => !shouldHideChatInterruptPlaceholder(message)),
        [messages],
    );

    const messageVirtualizer = useVirtualizer({
        count: visibleMessages.length,
        getScrollElement: () => messageListRef.current,
        estimateSize: (index) => visibleMessages[index]?.role === MessageRole.User ? 76 : 180,
        overscan: 8,
        getItemKey: (index) => visibleMessages[index]?.id ?? index,
    });

    const stackedWorkbench = useMediaQuery(`(max-width:${WORKBENCH_AUTO_SIDE_MIN_WIDTH - 1}px)`);

    useEffect(() => {
        let cancelled = false;
        void getPromptTools().then(({ tools }) => {
            if (cancelled) return;
            setToolDisplayCatalog(Object.fromEntries(
                (tools || []).map((tool: PromptToolDefinition) => [tool.id, { display_name: tool.display_name, description: tool.description }]),
            ));
        }).catch(() => {});
        return () => { cancelled = true; };
    }, []);

    useEffect(() => {
        if (!pendingHumanReview?.interrupt || !stackedWorkbench) return undefined;
        window.dispatchEvent(new CustomEvent(DEEP_RESEARCH_REVIEW_WORKBENCH_BOOST_EVENT, { detail: { active: true } }));
        return () => {
            window.dispatchEvent(new CustomEvent(DEEP_RESEARCH_REVIEW_WORKBENCH_BOOST_EVENT, { detail: { active: false } }));
        };
    }, [pendingHumanReview?.interrupt?.interrupt_id, stackedWorkbench]);

    const setComposerText = useCallback((text: string) => {
        if (deepResearchOpen) return;
        setComposerSeed(text);
        setComposerSeedVersion((version) => version + 1);
    }, [deepResearchOpen]);

    const focusComposer = useCallback(() => {
        requestAnimationFrame(() => composerInputRef.current?.focus());
    }, []);

    const seedClarificationComposer = useCallback((text: string) => {
        const sourceMessageId = clarificationSourceMessageIdRef.current;
        if (sourceMessageId) {
            setMessages((current) => current.filter((message) => message.id !== sourceMessageId));
            clarificationSourceMessageIdRef.current = null;
        }
        setClarificationOptions(null);
        setClarificationDismissSeed('');
        setComposerText(text);
        focusComposer();
    }, [focusComposer, setComposerText]);

    useEffect(() => {
        const handleCanvasComposerSeed = (event: Event) => {
            const detail = (event as CustomEvent<CanvasComposerSeedDetail>).detail;
            if (!detail?.text) return;
            if (!shouldAcceptCanvasComposerSeed(detail)) return;
            if (routeCanvasComposerSeed(deepResearchOpen) === 'deep_research') {
                setDeepResearchComposerSeed(detail.text);
                setDeepResearchComposerSeedVersion((version) => version + 1);
                setDeepResearchStructuredSeed(detail);
                return;
            }
            if (!shouldSeedChatComposer(deepResearchOpen)) return;
            setComposerSeed(detail.text);
            setComposerSeedVersion((version) => version + 1);
            focusComposer();
        };
        window.addEventListener(CANVAS_COMPOSER_SEED_EVENT, handleCanvasComposerSeed);
        return () => window.removeEventListener(CANVAS_COMPOSER_SEED_EVENT, handleCanvasComposerSeed);
    }, [deepResearchOpen, focusComposer]);

    const applyThreadSettingsToState = useCallback((
        settings?: Thread['settings'],
        contextWindowOverride?: number,
    ) => {
        setReplans(settings?.replans ?? 1);
        setSystemRole(settings?.system_role ?? defaultSystemRole);
        setToolInstructions(settings?.tool_instructions ?? {});
        setCustomInstructions(settings?.custom_instructions ?? defaultCustomInstructions);
        setHitlWebApproval(webSearchModeRef.current === 'ask');
        setHitlCanvasPublish(settings?.hitl_canvas_publish ?? defaultHitlCanvasPublish);
        setCanvasFormat(settings?.canvas_format === 'tsx' ? 'tsx' : (defaultCanvasFormat ?? 'mdx'));
        setUseReranker(settings?.use_reranker ?? defaultUseReranker);
        setUseMemory(settings?.memory?.memory_enabled ?? true);
        setUseThreadMemory(settings?.memory?.thread_reads_thread_memory ?? true);
        setUseProjectMemory(settings?.memory?.thread_reads_project_memory ?? true);
        setUseGlobalMemory(settings?.memory?.thread_reads_user_memory ?? false);
        setAgentWorkflowId(normalizeAgentWorkflowForUi(settings?.agent_workflow?.workflow_id));
        if (settings?.auto_limits) {
            setAutoLimits(settings.auto_limits);
        }
        const defaults = advancedDefaultsRef.current;
        if (defaults) {
            // The context dropdown is a browser-session selection. A chat
            // refresh can replace activeThread with a newer object whose
            // persisted settings still contain the .env default; never let
            // that refresh overwrite an explicit local selection.
            const savedContextWindow = typeof window !== 'undefined'
                ? Number.parseInt(localStorage.getItem('last_context_window') || '', 10)
                : NaN;
            const resolvedContextWindow = contextWindowOverride
                ?? (Number.isFinite(savedContextWindow) && savedContextWindow > 0 ? savedContextWindow : undefined)
                ?? settings?.context_window
                ?? defaults.contextWindow;
            setContextWindow(resolvedContextWindow);
            const nextAdvancedSettings: ThreadAdvancedSettingsValue = {
                contextWindow: resolvedContextWindow,
                contextBudget: {
                    ...defaults.contextBudget,
                    ...(settings?.context_budget ?? {}),
                },
                coverageIterations: {
                    ...defaults.coverageIterations,
                    ...(settings?.coverage_iterations ?? {}),
                },
            };
            setAdvancedSettings((current) => (
                threadAdvancedSettingsEqual(current, nextAdvancedSettings)
                    ? current
                    : nextAdvancedSettings
            ));
        }
    }, [
        defaultCustomInstructions,
        defaultHitlCanvasPublish,
        defaultSystemRole,
        defaultUseReranker,
    ]);

    const loadProjectMemorySettings = useCallback(async () => {
        const projectId = activeThread?.project_id;
        if (!projectId || isTestRuntime) {
            setProjectAllowsGlobalMemory(false);
            return;
        }
        try {
            const project = await getProject(projectId);
            if (activeThreadIdRef.current !== activeThread?.id) return;
            setProjectAllowsGlobalMemory(
                project.settings_json?.memory?.project_reads_user_memory === true
            );
        } catch (error) {
            console.error('Failed to load project memory settings:', error);
            setProjectAllowsGlobalMemory(false);
        }
    }, [activeThread?.id, activeThread?.project_id, isTestRuntime]);

    // Load messages when thread changes
    useEffect(() => {
        if (activeThread) {
            applyThreadSettingsToState(activeThread.settings);
            loadMessages();
            if (!isTestRuntime) {
                recoverPendingHumanReview(activeThread.id);
            }
            checkIndexStatus();
            loadThreadSettings();
            loadProjectMemorySettings();
            checkEmbeddingModelStatus();
        } else {
            setMessages([]);
            setClarificationOptions(null);
            setIndexingStatus(ChatComposerIndexingStatus.Ready);
            applyThreadSettingsToState(undefined);
            setIsEmbeddingModelValid(null);
            setIsLlmToolsSupported(null);
            setProjectAllowsGlobalMemory(false);
        }
    }, [activeThread?.id, activeThread?.file_count, activeThread?.settings, applyThreadSettingsToState, isTestRuntime, loadProjectMemorySettings]);

    const wasDeepResearchOpenRef = useRef(false);
    useEffect(() => {
        const wasOpen = wasDeepResearchOpenRef.current;
        wasDeepResearchOpenRef.current = deepResearchOpen;
        if (!activeThread || isTestRuntime || deepResearchOpen || !wasOpen) return;
        void loadMessages();
        void recoverPendingHumanReview(activeThread.id);
    }, [deepResearchOpen, activeThread?.id, isTestRuntime]);

    const previousThreadIdRef = useRef<string | null>(activeThread?.id ?? null);
    useEffect(() => {
        const reset = deepResearchStateAfterThreadChange(
            previousThreadIdRef.current,
            activeThread?.id ?? null,
        );
        previousThreadIdRef.current = activeThread?.id ?? null;
        if (reset) {
            deepResearchUrlRestoreAppliedRef.current = false;
            setDeepResearchUrlRestoreError(null);
            setDeepResearchOpen(reset.deepResearchOpen);
            setDeepResearchTaskId(reset.deepResearchTaskId);
            setDeepResearchComposerSeed('');
            setDeepResearchComposerSeedVersion(0);
            setDeepResearchStructuredSeed(null);
            if (!isTestRuntime) {
                if (activeThread?.id) {
                    writeDeepResearchWorkspaceUrlState(activeThread.id, { open: false, taskId: null });
                } else {
                    stripDeepResearchWorkspaceDeepLink();
                }
            }
        }
        if (activeThread) {
            setClarificationOptions(null);
            setEditingMessageId(null);
            setEditingOriginalText('');
            setAgentRunDetails({});
            setAgentRunLoading({});
            setAgentRunErrors({});
            setOpenAgentRunIds(new Set());
            manuallyToggledAgentRunsRef.current.clear();
            setLiveExecution(null);
            resetLiveExecutionEvents();
            setPendingHumanReview(null);
            setHumanReviewSubmitting(null);
            setHumanReviewError(null);
            setHumanReviewEditText('');
        }
    }, [activeThread?.id, isTestRuntime, resetLiveExecutionEvents]);

    useEffect(() => {
        if (isTestRuntime || deepResearchUrlRestoreAppliedRef.current) return;
        if (deepResearchUrlRestore === 'invalid') {
            deepResearchUrlRestoreAppliedRef.current = true;
            setDeepResearchOpen(true);
            setDeepResearchUrlRestoreError('This Deep Research link is invalid or the thread could not be loaded.');
            return;
        }
        if (!activeThread || !deepResearchUrlRestore) return;
        deepResearchUrlRestoreAppliedRef.current = true;
        setDeepResearchOpen(true);
        if (deepResearchUrlRestore.taskId) {
            void listAgentTasks(activeThread.id)
                .then((tasks) => {
                    const match = tasks.find((task) => task.id === deepResearchUrlRestore.taskId);
                    if (match) {
                        setDeepResearchTaskId(match.id);
                    } else {
                        setDeepResearchUrlRestoreError('The requested Deep Research task is not on this thread.');
                    }
                })
                .catch(() => {
                    setDeepResearchUrlRestoreError('Deep Research tasks could not be loaded for this link.');
                });
        }
    }, [activeThread?.id, deepResearchUrlRestore, isTestRuntime]);

    useEffect(() => {
        if (!activeThread || isTestRuntime || !deepResearchOpen) return;
        const desired = { open: true as const, taskId: deepResearchTaskId };
        const current = readDeepResearchWorkspaceUrlState();
        if (current?.open === desired.open && current.taskId === desired.taskId) return;
        writeDeepResearchWorkspaceUrlState(activeThread.id, desired);
    }, [activeThread?.id, deepResearchOpen, deepResearchTaskId, isTestRuntime]);

    useEffect(() => {
        const parentThreadId = activeThread?.thread_metadata?.fork?.parent_thread_id;
        const childThreadIds = Array.isArray(activeThread?.thread_metadata?.fork_children)
            ? activeThread.thread_metadata.fork_children.filter((id): id is string => typeof id === 'string' && id.length > 0)
            : [];
        const hasLineage = !hideInlineLineage && Boolean(parentThreadId || childThreadIds.length > 0);

        if (!hasLineage) {
            setLineageThreads([]);
            return;
        }

        let cancelled = false;
        listThreads()
            .then(response => {
                if (!cancelled) {
                    setLineageThreads(response.threads);
                }
            })
            .catch(() => {
                if (!cancelled) {
                    setLineageThreads([]);
                }
            });

        return () => {
            cancelled = true;
        };
    }, [activeThread?.id, activeThread?.thread_metadata?.fork?.parent_thread_id, activeThread?.thread_metadata?.fork_children, hideInlineLineage]);

    useEffect(() => {
        const loadTools = async () => {
            try {
                const [res, patterns] = await Promise.all([
                    getPromptTools(),
                    listAgentWorkflows().catch((error) => {
                        console.error('Failed to load agent workflows:', error);
                        return { agent_workflows: [] };
                    }),
                ]);
                setToolCatalog(res.tools || []);
                setAgentWorkflows(patterns.agent_workflows || []);
                if (res.defaults) {
                    setReplansLimit(res.defaults.replans_limit);
                    if (res.defaults.auto_limits) {
                        setDefaultAutoLimits(res.defaults.auto_limits);
                        if (!activeThread) {
                            setAutoLimits(res.defaults.auto_limits);
                        }
                    }
                    setDefaultSystemRole(res.defaults.system_role ?? '');
                    setDefaultCustomInstructions(res.defaults.custom_instructions ?? '');
                    setDefaultHitlWebApproval(res.defaults.hitl_web_approval ?? false);
                    setDefaultHitlCanvasPublish(res.defaults.hitl_canvas_publish ?? false);
                    setDefaultCanvasFormat(res.defaults.canvas_format === 'tsx' ? 'tsx' : 'mdx');
                    setDefaultUseReranker(res.defaults.use_reranker ?? false);
                    if (res.defaults.context_window && !localStorage.getItem('last_context_window')) {
                        setContextWindow(res.defaults.context_window);
                    }
                    const advancedValue: ThreadAdvancedSettingsValue = {
                        contextWindow: res.defaults.context_window,
                        contextBudget: res.defaults.context_budget,
                        coverageIterations: res.defaults.coverage_iterations ?? {},
                    };
                    setAdvancedFieldSpecs(res.defaults.advanced_field_specs ?? []);
                    setAdvancedDefaults(advancedValue);
                    advancedDefaultsRef.current = advancedValue;
                    if (!activeThread) {
                        setAdvancedSettings(advancedValue);
                    }
                    if (!activeThread) {
                        setReplans(Math.min(1, res.defaults.replans_limit));
                        setSystemRole(res.defaults.system_role ?? '');
                        setCustomInstructions(res.defaults.custom_instructions ?? '');
                        setHitlWebApproval(res.defaults.hitl_web_approval ?? false);
                        setHitlCanvasPublish(res.defaults.hitl_canvas_publish ?? false);
                        setCanvasFormat(res.defaults.canvas_format === 'tsx' ? 'tsx' : 'mdx');
                        setUseReranker(res.defaults.use_reranker ?? false);
                        setAgentWorkflowId(normalizeAgentWorkflowForUi(res.defaults.agent_workflow?.workflow_id));
                    }
                }
            } catch (error) {
                console.error('Failed to load prompt tools:', error);
                setToolCatalog([]);
                setAgentWorkflows([]);
            }
        };
        loadTools();
    }, [activeThread?.id]);

    const loadThreadSettings = async (preserveContextWindow = false) => {
        const threadId = activeThread?.id;
        if (!threadId) return;
        const contextWindowOverride = preserveContextWindow ? contextWindow : undefined;
        try {
            const settings = await getThreadSettings(threadId);
            if (activeThreadIdRef.current !== threadId) return;
            applyThreadSettingsToState(settings, contextWindowOverride);
        } catch (error) {
            if (activeThreadIdRef.current !== threadId) return;
            console.error('Failed to load thread settings:', error);
            applyThreadSettingsToState(undefined, contextWindowOverride);
        }
    };

    const loadMessages = async (force = false) => {
        if (!activeThread) return;
        // A delegated HITL resume owns the transcript until it reaches its
        // terminal result. Background refreshes can otherwise race the resume
        // and briefly reinsert the parent/child approval bubbles.
        if (!force && humanReviewSubmissionKeyRef.current) return;
        try {
            const response = await getThreadMessages(activeThread.id);
            const persisted = response.messages.map(m => ({
                ...m,
                content: typeof m.content === 'string' ? m.content : String(m.content ?? ''),
                isRecollected: false,
                rewritten_query: m.role === MessageRole.User ? m.context_compact : undefined,
                web_sources: m.role === MessageRole.Assistant
                    ? (m.web_sources?.length ? m.web_sources : inlineWebSources(m.content))
                    : undefined,
                document_sources: m.role === MessageRole.Assistant ? (m.document_sources || []) : undefined,
                agent_run_id: m.agent_run_id,
                agent_run_turn_kind: m.agent_run_turn_kind,
                agent_run_sequence: m.agent_run_sequence,
                agent_trace_refs: m.agent_trace_refs,
                agent_workflow_id: m.agent_workflow_id ?? m.metadata?.agent_workflow_id,
                agent_route: m.agent_route ?? m.metadata?.agent_route,
                agent_route_reason: m.agent_route_reason ?? m.metadata?.agent_route_reason,
                canvas_ref: m.canvas_ref,
            }));
            const temporary = testRuntime?.session.messages.map((message) => (
                builderTestMessageToChatMessage(message, testRuntime.baseWorkflowId)
            )) || [];
            setMessages([...persisted, ...temporary]);
        } catch (error) {
            console.error('Failed to load messages:', error);
        }
    };

    const recoverPendingHumanReview = async (threadId: string) => {
        // Do not recover the same approval while its resume request is in
        // flight. The parent run can remain awaiting_human while the delegated
        // child finishes, which used to create a second transient bubble.
        if (humanReviewSubmissionKeyRef.current) return;
        try {
            // Only restore a review for the latest normal-chat run.  Looking
            // exclusively at awaiting_human runs can resurrect an abandoned
            // approval after a newer run has already completed.
            const response = await listThreadAgentRuns(threadId, { limit: 20 });
            if (activeThreadIdRef.current !== threadId) return;
            // Delegated child runs share the thread and may retain their own
            // interrupt snapshot after the parent has completed. They are
            // trace data, not chat turns, and must never be recovered as a
            // second approval card.
            const chatRuns = (response.agent_runs || []).filter(
                (run) => !run.task_id && !run.parent_run_id,
            );
            const awaitingReview = chatRuns.find((run) => run.status === 'awaiting_human');
            const latest = awaitingReview ?? chatRuns[0];
            if (latest?.status !== 'awaiting_human') {
                setPendingHumanReview(null);
                setHumanReviewEditText('');
                return;
            }
            if (!latest?.id || !latest.pending_interrupt) {
                setPendingHumanReview(null);
                setHumanReviewEditText('');
                return;
            }

            const run = await getAgentRun(latest.id, threadId);
            if (activeThreadIdRef.current !== threadId) return;
            if (run.task_id) {
                setPendingHumanReview(null);
                setHumanReviewEditText('');
                return;
            }
            const interrupt = run.pending_interrupt || latest.pending_interrupt;
            if (shouldDismissRecoveredHumanReview(run)) {
                setPendingHumanReview(null);
                setHumanReviewEditText('');
                return;
            }
            if (!interrupt || (interrupt.status && interrupt.status !== InterruptStatus.Pending)) {
                setPendingHumanReview(null);
                setHumanReviewEditText('');
                return;
            }
            if (typeof interrupt.response_operation === 'string' && interrupt.response_operation.startsWith('task.')) {
                setPendingHumanReview(null);
                setHumanReviewEditText('');
                return;
            }

            const localUserMessageId = `recovered-review-user-${run.id}`;
            const localAssistantMessageId = `recovered-review-asst-${run.id}`;
            setPendingHumanReview({
                runId: run.id,
                interrupt,
                localUserMessageId,
                localAssistantMessageId,
            });
            setHumanReviewError(null);
            setHumanReviewEditText(interrupt.proposed_final_answer || '');
            setAgentRunDetails(prev => ({ ...prev, [run.id]: run }));

            const inputSummary = interrupt.input_summary;
            const recoveredQuestion = typeof inputSummary === 'object' && inputSummary !== null
                ? String(inputSummary.question || '')
                : '';
            setMessages(prev => {
                const recovered = buildRecoveredPendingHumanReviewMessages({
                    run,
                    interruptTitle: interrupt.title || '',
                    recoveredQuestion,
                    localUserMessageId,
                    localAssistantMessageId,
                    existingMessages: prev,
                    interruptRequestedAt: interrupt.requested_at,
                });
                if (!recovered) {
                    return prev;
                }
                return [...prev, ...recovered as ChatMessage[]];
            });
        } catch (error) {
            if (activeThreadIdRef.current !== threadId) return;
            console.error('Failed to recover pending human review:', error);
        }
    };

    const checkIndexStatus = async () => {
        if (!activeThread) return;
        try {
            setIndexingStatus(ChatComposerIndexingStatus.Checking);
            const status = await getThreadIndexStatus(activeThread.id);
            // Map rag-service status ('ready' | 'blocked') to UI status
            if (status.status === EmbeddingReadinessStatus.Ready) {
                setIndexingStatus(ChatComposerIndexingStatus.Ready);
            } else if (status.status === EmbeddingReadinessStatus.Blocked) {
                setIndexingStatus(ChatComposerIndexingStatus.Blocked);
            } else {
                // 'not_ready' means still indexing
                setIndexingStatus(ChatComposerIndexingStatus.Indexing);
            }
            // Update embedding model status from the same endpoint
            if (status.embeddingModelReady !== undefined) {
                setIsEmbeddingModelValid(status.embeddingModelReady);
            }
        } catch (error) {
            console.error('Failed to check index status:', error);
            // Set to error state instead of falsely claiming ready
            setIndexingStatus(ChatComposerIndexingStatus.Error);
            // Don't change embedding model status - keep previous state
        }
    };

    const checkEmbeddingModelStatus = async () => {
        if (!activeThread) return;
        
        setIsEmbeddingModelValid(null);
        
        const result = await withRetry(
            () => checkEmbeddingModelReady(activeThread.embeddingModel),
            {
                maxRetries: 2,
                baseDelay: 1000,
                retryableErrors: (error) => true // All errors are retryable for model checks
            }
        );
        
        if (result.success && result.data !== undefined) {
            setIsEmbeddingModelValid(result.data);
            if (!result.data) {
                setIndexingStatus(ChatComposerIndexingStatus.Blocked);
            }
        } else {
            console.error('Failed to check embedding model status after retries:', result.error);
            setIsEmbeddingModelValid(false);
            setIndexingStatus(ChatComposerIndexingStatus.Error);
        }
    };

    // Publish the active regular-chat transcript to the shared Kokoro player. Deep
    // Research publishes its timeline while that mode is mounted.
    useEffect(() => {
        if (deepResearchOpen) return;
        setChatPlaybackSourceKey(`chat:${activeThread?.id || 'none'}`);
        const nextSentences = deriveConversationSentences(messages, sentenceCacheRef.current);
        publishConversationSentences(nextSentences, chatSentencesRef.current, setChatSentences);
    }, [activeThread?.id, deepResearchOpen, messages, setChatPlaybackSourceKey, setChatSentences]);

    const activeMessageIndex = useMemo(() => {
        if (activeSource !== 'chat' || currentChatId === null) return null;
        return chatSentences[currentChatId]?.itemIndex;
    }, [currentChatId, chatSentences, activeSource]);

    const effectiveToolInstructions = useMemo(() => {
        const merged: Record<string, string> = {};
        toolCatalog.forEach((toolDef) => {
            merged[toolDef.id] = toolInstructions[toolDef.id] || toolDef.default_prompt;
        });
        return merged;
    }, [toolCatalog, toolInstructions]);

    const shouldLoadPromptPreview = settingsDialogOpen || Boolean(activeThread);

    useEffect(() => {
        if (!shouldLoadPromptPreview || !contextBudget) return;
        let cancelled = false;
        const timeoutId = setTimeout(async () => {
            try {
                const res = await getPromptPreview({
                    context_window: contextWindow,
                    context_budget: packingBudgetPayload(contextBudget),
                    system_role: systemRole,
                    tool_instructions: effectiveToolInstructions,
                    custom_instructions: customInstructions,
                    use_web_search: useWebSearch,
                    agent_workflow_id: normalizeAgentWorkflowForUi(agentWorkflowId),
                });
                if (!cancelled) {
                    setPromptPreview(res.prompt || '');
                }
            } catch (error) {
                if (!cancelled) {
                    setPromptPreview('Unable to load prompt preview.');
                }
            }
        }, 200);
        return () => {
            cancelled = true;
            clearTimeout(timeoutId);
        };
    }, [shouldLoadPromptPreview, contextWindow, contextBudget, systemRole, effectiveToolInstructions, customInstructions, useWebSearch, agentWorkflowId]);

    const resetAllSettingsToDefault = () => {
        const defaults: Record<string, string> = {};
        toolCatalog.forEach((toolDef) => {
            defaults[toolDef.id] = toolDef.default_prompt;
        });
        setReplans(Math.min(1, replansLimit ?? 1));
        setSystemRole(defaultSystemRole);
        setToolInstructions(defaults);
        setCustomInstructions(defaultCustomInstructions);
        setUseReranker(defaultUseReranker);
        setHitlCanvasPublish(defaultHitlCanvasPublish);
        setUseMemory(true);
        setUseThreadMemory(true);
        setUseProjectMemory(true);
        setUseGlobalMemory(false);
        setAgentWorkflowId(agentWorkflows.find((workflow) => workflow.is_default)?.id || agentWorkflows[0]?.id || '');
        if (defaultAutoLimits) {
            setAutoLimits(defaultAutoLimits);
        }
        if (advancedDefaults) {
            setAdvancedSettings(advancedDefaults);
            handleContextWindowChange(advancedDefaults.contextWindow);
        }
    };

    const handleAdvancedResetField = (fieldKey: string) => {
        if (!advancedDefaults || !advancedSettings) return;
        if (fieldKey === 'context_window') {
            setAdvancedSettings({ ...advancedSettings, contextWindow: advancedDefaults.contextWindow });
            handleContextWindowChange(advancedDefaults.contextWindow);
            return;
        }
        if (fieldKey in advancedDefaults.coverageIterations) {
            setAdvancedSettings({
                ...advancedSettings,
                coverageIterations: {
                    ...advancedSettings.coverageIterations,
                    [fieldKey]: advancedDefaults.coverageIterations[fieldKey],
                },
            });
            return;
        }
        const budgetKey = fieldKey as keyof ContextBudgetDefaults;
        if (advancedDefaults.contextBudget[budgetKey] !== undefined) {
            setAdvancedSettings({
                ...advancedSettings,
                contextBudget: {
                    ...advancedSettings.contextBudget,
                    [budgetKey]: advancedDefaults.contextBudget[budgetKey] as number,
                },
            });
        }
    };

    const resetToolInstructionToDefault = (toolId: string) => {
        const toolDef = toolCatalog.find((t) => t.id === toolId);
        if (!toolDef) return;
        setToolInstructions((prev) => ({
            ...prev,
            [toolId]: toolDef.default_prompt,
        }));
    };

    const resetSystemRoleToDefault = () => {
        setSystemRole(defaultSystemRole);
    };

    const resetCustomInstructionsToDefault = () => {
        setCustomInstructions('');
    };

    useEffect(() => {
        if (autoScroll && activeMessageIndex !== null) {
            messageVirtualizer.scrollToIndex(activeMessageIndex, {
                align: 'center',
                behavior: 'smooth',
            });
        }
    }, [activeMessageIndex, currentChatId, autoScroll, messageVirtualizer]);

    const scrollToBottom = () => {
        if (autoScroll && messages.length > 0) {
            messageVirtualizer.scrollToIndex(messages.length - 1, {
                align: 'end',
                behavior: 'smooth',
            });
        }
    };

    useEffect(() => {
        if (pendingHumanReview) return;
        scrollToBottom();
    }, [messages.length, autoScroll, pendingHumanReview, clarificationOptions?.length]);

    // Fetch available LLM models
    useEffect(() => {
        fetchAvailableLlmModels()
            .then(setAvailableModels)
            .catch(err => {
                console.error("Failed to fetch models", err);
                setAvailableModels([]);
            });
    }, []);

    const validateLlmModel = useCallback(async (model: string) => {
        if (!model) return;
        try {
            const result = await checkLlmModelReady(model);
            setIsLlmModelValid(result.ready);
            setIsLlmToolsSupported(result.ready ? result.supportsTools : null);
        } catch (err) {
            setIsLlmModelValid(false);
            setIsLlmToolsSupported(null);
        }
    }, []);

    const applyCachedLlmHealth = (model: string) => {
        const cached = peekLlmModelHealth(model);
        if (!cached) return false;
        setIsLlmModelValid(cached.ready);
        setIsLlmToolsSupported(cached.ready ? cached.supportsTools : null);
        return true;
    };

    // Validate LLM model when changed using chat-utils
    const handleLlmModelChange = async (model: string) => {
        setLlmModel(model);
        if (model) {
            // Persist as last selected LLM in browser memory
            if (typeof window !== 'undefined') {
                localStorage.setItem('last_llm_model', model);
            }
        }
        if (!model) {
            setIsLlmModelValid(null);
            setIsLlmToolsSupported(null);
            return;
        }
        if (applyCachedLlmHealth(model)) return;
        setIsLlmModelValid(null);
        setIsLlmToolsSupported(null);
        await validateLlmModel(model);
    };

    useEffect(() => {
        if (llmModel && isLlmModelValid === null) {
            validateLlmModel(llmModel);
        }
    }, [isLlmModelValid, llmModel, validateLlmModel]);

    const handleContextWindowChange = (val: number) => {
        setContextWindow(val);
        setAdvancedSettings((current) => (
            current
                ? { ...current, contextWindow: val }
                : current
        ));
        if (val > 0 && typeof window !== 'undefined') {
            localStorage.setItem('last_context_window', val.toString());
        }
    };

    useEffect(() => {
        setUseWebSearch(webSearchMode !== 'off');
        setHitlWebApproval(webSearchMode === 'ask');
    }, [webSearchMode]);

    const handleBrowserAccessModeChange = (nextMode: BrowserAccessMode) => {
        if (savingBrowserAccessMode) return;
        setSharedBrowserAccessMode(nextMode);
    };

    const handleWebSearchModeChange = async (nextMode: WebSearchMode) => {
        if (savingWebSearchMode) return;
        const previousUseWebSearch = useWebSearch;
        const previousHitlWebApproval = hitlWebApproval;
        const nextUseWebSearch = nextMode !== 'off';
        const nextHitlWebApproval = nextMode === 'ask';

        setUseWebSearch(nextUseWebSearch);
        setHitlWebApproval(nextHitlWebApproval);
        setSharedWebSearchMode(nextMode);

        if (isTestRuntime || !activeThread) return;

        if (typeof window !== 'undefined') {
            localStorage.setItem('last_use_web_search', nextUseWebSearch ? '1' : '0');
        }
        setSavingWebSearchMode(true);
        try {
            await updateThreadSettings(activeThread.id, {
                hitl_web_approval: nextHitlWebApproval,
            });
        } catch (error) {
            console.error('Failed to update internet search mode:', error);
            setUseWebSearch(previousUseWebSearch);
            setHitlWebApproval(previousHitlWebApproval);
            setSharedWebSearchMode(previousUseWebSearch ? (previousHitlWebApproval ? 'ask' : 'on') : 'off');
            if (typeof window !== 'undefined') {
                localStorage.setItem('last_use_web_search', previousUseWebSearch ? '1' : '0');
            }
        } finally {
            setSavingWebSearchMode(false);
        }
    };

    // Polling for indexing and embedding model status
    useEffect(() => {
        if (!activeThread) return;
        if (indexingStatus === ChatComposerIndexingStatus.Blocked || isEmbeddingModelValid === false) return;
        // Keep polling if either indexing is in progress OR embedding model is not yet valid/checked
        if (indexingStatus !== ChatComposerIndexingStatus.Indexing && isEmbeddingModelValid === true) return;

        let intervalId: NodeJS.Timeout | null = null;

        const pollStatus = async () => {
            const result = await withPollingRetry(
                () => getThreadIndexStatus(activeThread.id),
                {
                    maxRetries: 3,
                    interval: 5000,
                    shouldStop: (status) => (
                        (status.status === EmbeddingReadinessStatus.Ready && status.embeddingModelReady === true) ||
                        status.status === EmbeddingReadinessStatus.Blocked ||
                        status.embeddingModelReady === false
                    ),
                    retryableErrors: (error) => isRetryableError(error) // Use smart error classification
                }
            );

            if (result.success && result.data) {
                // Update indexing status
                if (result.data.status === EmbeddingReadinessStatus.Ready) {
                    setIndexingStatus(ChatComposerIndexingStatus.Ready);
                } else if (result.data.status === EmbeddingReadinessStatus.Blocked) {
                    setIndexingStatus(ChatComposerIndexingStatus.Blocked);
                } else {
                    // 'not_ready' means still indexing
                    setIndexingStatus(ChatComposerIndexingStatus.Indexing);
                }

                // Update embedding model status
                if (result.data.embeddingModelReady !== undefined) {
                    setIsEmbeddingModelValid(result.data.embeddingModelReady);
                }
            }

            // Handle polling termination
            if (result.stopped || !result.success) {
                // Clear polling interval
                if (intervalId) {
                    clearInterval(intervalId);
                    intervalId = null;
                }
                
                if (!result.success) {
                    // Handle different error types
                    if (result.resourceNotFound) {
                        // Thread was deleted - reset to initial state
                        setIndexingStatus(ChatComposerIndexingStatus.Checking);
                        setIsEmbeddingModelValid(false);
                    } else {
                        // Other error - set error state
                        setIndexingStatus(ChatComposerIndexingStatus.Error);
                    }
                }
            }
        };

        // Start polling
        pollStatus();

        return () => {
            if (intervalId) {
                clearInterval(intervalId);
            }
        };
    }, [activeThread?.id, indexingStatus, isEmbeddingModelValid]);

    // Load browser memory settings (last selected LLM, context window, and web search) on mount
    useEffect(() => {
        if (typeof window === 'undefined') return;

        const savedLlm = localStorage.getItem('last_llm_model');
        if (savedLlm && !llmModel) {
            setLlmModel(savedLlm);
            const cached = peekLlmModelHealth(savedLlm);
            if (cached) {
                setIsLlmModelValid(cached.ready);
                setIsLlmToolsSupported(cached.ready ? cached.supportsTools : null);
            } else {
                setIsLlmModelValid(null);
                setIsLlmToolsSupported(null);
            }
        }

        const savedCtx = localStorage.getItem('last_context_window');
        if (savedCtx) {
            const ctx = parseInt(savedCtx);
            if (!isNaN(ctx) && ctx > 0) {
                setContextWindow(ctx);
            }
        }

    }, []);

    const cancelQuestionEdit = useCallback(() => {
        setEditingMessageId(null);
        setEditingOriginalText('');
        setComposerText('');
    }, [setComposerText]);

    const handleEditQuestion = useCallback((msg: ChatMessage, event: React.MouseEvent) => {
        event.stopPropagation();
        if (loading || msg.role !== MessageRole.User) return;

        const content = typeof msg.content === 'string' ? msg.content : String(msg.content ?? '');
        setComposerText(content);
        setEditingMessageId(msg.id);
        setEditingOriginalText(content);
        setClarificationOptions(null);
    }, [loading, setComposerText]);

    const updateBuilderTestMessage = builderRuntime?.updateMessage || (() => undefined);

    const builderTestRequestContext = () => ({
        thread_id: activeThread!.id,
        llm_model: llmModel,
        use_web_search: useWebSearch,
        use_reranker: useReranker,
        context_window: contextWindow,
        replans: workflowSupportsReplans(agentWorkflows, testRuntime?.baseWorkflowId || '')
            ? replans
            : undefined,
        system_role_override: systemRole,
        tool_instructions_override: effectiveToolInstructions,
        custom_instructions_override: customInstructions,
        hitl_web_approval: hitlWebApproval,
        // In Builder Test, deliberately turning on the shared internet-search
        // control is the explicit confirmation required by the isolated runtime.
        allow_external_tools: useWebSearch,
        client_timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
        client_locale: navigator.language,
        client_now_iso: new Date().toISOString(),
    });

    const handleBuilderTestSend = async (question: string) => {
        if (!testRuntime || !builderRuntime || !activeThread || loading) return;
        const now = new Date().toISOString();
        const stamp = Date.now();
        const userId = `test-user-${stamp}`;
        const assistantId = `test-assistant-${stamp}`;
        const fingerprint = workflowSpecFingerprint(testRuntime.spec);
        const priorMessages = testRuntime.session.messages;
        testRuntime.onSessionChange({
            threadId: activeThread.id,
            messages: [
                ...priorMessages,
                { id: userId, role: 'user', content: question, createdAt: now, status: 'completed', specFingerprint: fingerprint },
                { id: assistantId, role: 'assistant', content: '', createdAt: now, status: 'sending', specFingerprint: fingerprint },
            ],
        });
        setComposerText('');
        setLoading(true);
        resetLiveExecutionEvents();
        setPendingHumanReview(null);
        setHumanReviewError(null);
        let currentRunId = assistantId;
        let finalAnswer = '';
        let terminalError: string | undefined;
        const traceStream = new LiveTraceStreamController(assistantId);
        setLiveExecution({ messageId: assistantId, running: true });
        try {
            await streamAgentWorkflowBuilderTest({
                ...builderTestRequestContext(),
                builder_session_id: builderRuntime.sessionIdRef.current,
                base_workflow_id: testRuntime.baseWorkflowId,
                spec: testRuntime.spec,
                question,
                transient_messages: transientMessagesForRequest(priorMessages),
                workflow_spec_fingerprint: fingerprint,
            }, (event) => {
                if (event.event !== 'heartbeat') {
                    appendLiveExecutionEvent(event as AgentExecutionStreamEnvelope);
                }
                if (/^(run\.|interrupt\.|approval\.|subagent\.|artifact\.)/.test(event.event)) {
                    setLiveCapabilityRevision((revision) => revision + 1);
                    void refreshLiveRunCapabilities();
                }
                if (event.event === 'run.completed') {
                    finalAnswer = String(event.data?.answer || event.data?.final_output?.answer || '');
                }
                if (event.event === 'run.failed') {
                    terminalError = String(event.data?.error?.raw_message || event.data?.error || 'Workflow test failed.');
                }
                const snapshot = traceStream.append(event as AgentExecutionStreamEnvelope, terminalError);
                currentRunId = snapshot.runId;
                setLiveExecution({
                    messageId: assistantId,
                    runId: snapshot.runId,
                    running: snapshot.running,
                    error: terminalError,
                });
                if (event.event !== 'heartbeat') {
                    publishLiveTrace(snapshot, {
                        messageId: assistantId,
                        label: `Test · ${fingerprint}`,
                        error: terminalError,
                    });
                }
            });
            const runDetails = await getLatestAgentWorkflowBuilderTest(
                builderRuntime.sessionIdRef.current,
                testRuntime.baseWorkflowId,
            );
            const answer = finalAnswer
                || String(runDetails?.result_json?.answer || runDetails?.result_json?.final_answer || 'The workflow completed without a final answer.');
            updateBuilderTestMessage(assistantId, {
                content: answer,
                runId: runDetails?.id || currentRunId,
                status: runDetails?.pending_interrupt ? 'review' : 'completed',
            });
            if (runDetails) {
                setAgentRunDetails((current) => ({ ...current, [runDetails.id]: runDetails }));
                if (runDetails.pending_interrupt) {
                    setPendingHumanReview({
                        runId: runDetails.id,
                        interrupt: runDetails.pending_interrupt,
                        localUserMessageId: userId,
                        localAssistantMessageId: assistantId,
                    });
                    setHumanReviewEditText(runDetails.pending_interrupt.proposed_final_answer || '');
                }
                onOpenTrace?.({
                    id: runDetails.id,
                    threadId: activeThread?.id,
                    messageId: assistantId,
                    label: `Test · ${fingerprint}`,
                    status: runDetails.status,
                    runDetails,
                    liveTraceView: buildRunTraceView(runDetails),
                    running: false,
                    onRunDetailsChange: handleAgentRunDetailsChange,
                });
            }
        } catch (error: any) {
            const cancelled = error?.name === 'AbortError';
            const message = cancelled ? 'Workflow test cancelled.' : error?.message || terminalError || 'Workflow test failed.';
            updateBuilderTestMessage(assistantId, {
                content: message,
                runId: currentRunId,
                status: cancelled ? 'cancelled' : 'failed',
            });
        } finally {
            setLiveExecution(null);
            setLoading(false);
        }
    };

    const handleHumanReviewAction = async (action: AgentRunResumeAction, selectedOptionIds?: string[]): Promise<boolean> => {
        if (!pendingHumanReview || !activeThread) return false;
        const reviewSnapshot = pendingHumanReview;
        const interrupt = reviewSnapshot.interrupt;
        const dismissToolApprovalOnAction = shouldDismissToolApprovalOnAction(interrupt);
        if (dismissToolApprovalOnAction) {
            setPendingHumanReview(null);
            setHumanReviewEditText('');
        }
        const restoreToolApprovalUi = (persistedRun?: AgentRunDetails | null) => {
            if (!dismissToolApprovalOnAction) return;
            if (shouldDismissRecoveredHumanReview(persistedRun)) {
                setPendingHumanReview(null);
                setHumanReviewEditText('');
                return;
            }
            const pending = persistedRun?.pending_interrupt;
            if (pending?.interrupt_id) {
                setPendingHumanReview({
                    ...reviewSnapshot,
                    interrupt: pending as AgentRunPendingInterrupt,
                });
                setHumanReviewEditText(pending.proposed_final_answer || '');
                return;
            }
            setPendingHumanReview(reviewSnapshot);
            setHumanReviewEditText(interrupt.proposed_final_answer || '');
        };
        if (!interrupt.interrupt_id) {
            restoreToolApprovalUi();
            return false;
        }
        const responseOperation = runtimeInterruptResponseOperation(interrupt);
        if (!responseOperation) {
            setHumanReviewError('This human-input request has an invalid runtime response contract.');
            restoreToolApprovalUi();
            return false;
        }
        const reviewAvailability = runtimeOperationAvailability(humanReviewCapabilities, responseOperation);
        const reviewCapabilityStale = !reviewAvailability.enabled
            && reviewAvailability.disabledReason === 'no_pending_interrupt'
            && (!interrupt.status || interrupt.status === InterruptStatus.Pending);
        if (!reviewAvailability.enabled && !reviewCapabilityStale) {
            restoreToolApprovalUi();
            return false;
        }
        if (testRuntime && builderRuntime) {
            setHumanReviewSubmitting(action);
            setHumanReviewError(null);
            resetLiveExecutionEvents();
            setLiveExecution({
                messageId: reviewSnapshot.localAssistantMessageId,
                runId: reviewSnapshot.runId,
                running: true,
            });
            try {
                const traceStream = new LiveTraceStreamController(reviewSnapshot.runId);
                await resumeAgentWorkflowBuilderTest(reviewSnapshot.runId, {
                    ...builderTestRequestContext(),
                    action,
                    interrupt_id: interrupt.interrupt_id,
                    resume_token: interrupt.resume_token || undefined,
                    resume_version: interrupt.resume_version || undefined,
                    selected_option_ids: selectedOptionIds,
                }, (event) => {
                    if (event.event !== 'heartbeat') {
                        appendLiveExecutionEvent(event as AgentExecutionStreamEnvelope);
                    }
                    const snapshot = traceStream.append(event as AgentExecutionStreamEnvelope);
                    if (event.event !== 'heartbeat') {
                        publishLiveTrace(snapshot, {
                            messageId: reviewSnapshot.localAssistantMessageId,
                            label: `Test · ${workflowSpecFingerprint(testRuntime.spec)}`,
                        });
                    }
                });
                const refreshed = await getLatestAgentWorkflowBuilderTest(
                    builderRuntime.sessionIdRef.current,
                    testRuntime.baseWorkflowId,
                );
                const answer = String(
                    refreshed?.result_json?.answer
                    || refreshed?.result_json?.final_answer
                    || 'The workflow test completed.',
                );
                updateBuilderTestMessage(reviewSnapshot.localAssistantMessageId, {
                    content: answer,
                    runId: refreshed?.id || reviewSnapshot.runId,
                    status: refreshed?.pending_interrupt ? 'review' : 'completed',
                });
                if (refreshed) {
                    setAgentRunDetails((current) => ({ ...current, [refreshed.id]: refreshed }));
                    onOpenTrace?.({
                        id: refreshed.id,
                        threadId: activeThread?.id,
                        messageId: reviewSnapshot.localAssistantMessageId,
                        label: `Test · ${workflowSpecFingerprint(testRuntime.spec)}`,
                        status: refreshed.status,
                        runDetails: refreshed,
                        liveTraceView: buildRunTraceView(refreshed),
                        running: false,
                        onRunDetailsChange: handleAgentRunDetailsChange,
                    });
                }
                if (refreshed?.pending_interrupt) {
                    setPendingHumanReview((current) => current ? {
                        ...current,
                        runId: refreshed.id,
                        interrupt: refreshed.pending_interrupt as AgentRunPendingInterrupt,
                    } : current);
                    setHumanReviewEditText(refreshed.pending_interrupt.proposed_final_answer || '');
                } else {
                    setPendingHumanReview(null);
                    setHumanReviewEditText('');
                }
                return true;
            } catch (error: any) {
                setHumanReviewError(error?.message || 'Unable to submit the test review decision.');
                restoreToolApprovalUi();
                return false;
            } finally {
                setLiveExecution(null);
                setHumanReviewSubmitting(null);
            }
        }
        const submissionKey = `${reviewSnapshot.runId}:${interrupt.interrupt_id}:${interrupt.resume_version ?? 1}:${action}`;
        if (humanReviewSubmissionKeyRef.current) {
            restoreToolApprovalUi();
            return false;
        }

        humanReviewSubmissionKeyRef.current = submissionKey;
        setHumanReviewSubmitting(action);
        setHumanReviewError(null);
        let activeInterrupt = interrupt;
        try {
            const freshRun = await getAgentRun(reviewSnapshot.runId, activeThread.id);
            const freshInterrupt = freshRun.pending_interrupt;
            if (
                freshInterrupt?.status === InterruptStatus.Pending
                && freshInterrupt.interrupt_id
            ) {
                activeInterrupt = freshInterrupt as AgentRunPendingInterrupt;
                if (!dismissToolApprovalOnAction) {
                    setPendingHumanReview((current) => (
                        current ? { ...current, interrupt: activeInterrupt } : current
                    ));
                }
            }
        } catch {
            /* Fall back to the interrupt shown in the approval card. */
        }
        const liveMessageId = reviewSnapshot.localAssistantMessageId;
        const resumeAssistantMessage = messages.find((message) => message.id === liveMessageId);
        const resumeTraceLabel = formatAgentTraceIdentity({
            workflowId: resumeAssistantMessage?.agent_workflow_id,
            route: resumeAssistantMessage?.agent_route,
        });
        setMessages((current) => current.map((message) => (
            message.id === liveMessageId ? clearInterruptPlaceholderForLiveRun(message) : message
        )));
        resetLiveExecutionEvents();
        setLiveExecution({ messageId: liveMessageId, runId: reviewSnapshot.runId, running: true });
        setOpenAgentRunIds((current) => new Set(current).add(liveMessageId));
        setLoading(true);
        const traceStream = new LiveTraceStreamController(reviewSnapshot.runId);
        let resumeStreamError: string | undefined;
        try {
            let response: any;
            let terminalError: string | undefined;
            const resumeAbort = new AbortController();
            let resumeTerminalReceived = false;
            const resumeIdleGuard = startAgentRunResumeIdleGuard(resumeAbort.signal, () => {
                if (!resumeTerminalReceived) resumeAbort.abort();
            });
            try {
                await streamResumeAgentRun(reviewSnapshot.runId, {
                    action,
                    interrupt_id: activeInterrupt.interrupt_id,
                    resume_token: activeInterrupt.resume_token || undefined,
                    resume_version: activeInterrupt.resume_version || undefined,
                    selected_option_ids: selectedOptionIds,
                    thread_id: activeThread.id,
                    edited_payload: action === AgentRunResumeActionValue.Edit ? { final_answer: humanReviewEditText } : undefined,
                    client_metadata: { source: 'chat_pending_review_panel' },
                }, (event) => {
                    resumeIdleGuard.touch(event.event);
                    if (event.event !== 'heartbeat') appendLiveExecutionEvent(event);
                    if (/^(run\.|interrupt\.|approval\.|subagent\.|artifact\.)/.test(event.event)) {
                        setLiveCapabilityRevision((revision) => revision + 1);
                        void refreshLiveRunCapabilities();
                        if (
                            humanReviewSubmissionKeyRef.current !== submissionKey
                        ) {
                            setHumanReviewCapabilityRevision((revision) => revision + 1);
                            void refreshHumanReviewCapabilities();
                        }
                    }
                    if (event.event === 'run.failed' && !event.data?.response) {
                        const formatted = formatContextLengthUserMessage(event.data?.error);
                        resumeStreamError = formatted.detail
                            ? `${formatted.title}\n\n${formatted.detail}`
                            : formatted.title;
                    } else if (!isAgentRunResumeProductTerminal(event.event, event.data as Record<string, unknown> | undefined)) {
                        resumeStreamError = undefined;
                    }
                    const snapshot = traceStream.append(
                        event,
                        resumeStreamError,
                        response?.status,
                    );
                    if (isValidTraceId(snapshot.runId)) {
                        setLiveExecution((current) => current?.messageId === liveMessageId
                            ? {
                                ...current,
                                runId: snapshot.runId,
                                running: snapshot.running,
                                error: resumeStreamError,
                            }
                            : current);
                    }
                    if (event.event !== 'heartbeat') {
                        publishLiveTrace(snapshot, {
                            messageId: liveMessageId,
                            label: resumeTraceLabel,
                            routeReason: resumeAssistantMessage?.agent_route_reason,
                            traceRefs: resumeAssistantMessage?.agent_trace_refs,
                            error: resumeStreamError,
                        });
                    }
                    if (!isAgentRunResumeProductTerminal(event.event, event.data as Record<string, unknown> | undefined)) return;
                    const parsed = parseAgentRunResumeStreamEvent(event.event, event.data as Record<string, unknown> | undefined);
                    if (!parsed) return;
                    if (parsed.errorMessage) {
                        terminalError = parsed.errorMessage;
                    } else if (Object.keys(parsed.response).length > 0) {
                        response = parsed.response;
                    }
                    const isFailure = ['__error__', 'run.failed', 'stream.error'].includes(event.event) && !response;
                    if (isFailure && !terminalError) {
                        terminalError = 'Unable to resume the agent run.';
                    }
                    const terminalSnapshot = traceStream.snapshot(event.event, terminalError, response?.status);
                    setLiveExecution((current) => current?.messageId === liveMessageId
                        ? {
                            ...current,
                            runId: terminalSnapshot.runId,
                            running: false,
                            error: isFailure ? terminalError : undefined,
                        }
                        : current);
                    setOpenAgentRunIds((current) => {
                        const next = new Set(current);
                        if (!manuallyToggledAgentRunsRef.current.has(liveMessageId)) next.delete(liveMessageId);
                        return next;
                    });
                    if (response || terminalError) {
                        resumeTerminalReceived = true;
                        resumeAbort.abort();
                    }
                }, resumeAbort.signal);
            } catch (err: any) {
                if (!resumeTerminalReceived && err?.name !== 'AbortError') {
                    throw err;
                }
            } finally {
                resumeIdleGuard.dispose();
            }
            if (!response && terminalError) {
                throw new Error(terminalError);
            }
            if (!response) {
                try {
                    const persisted = await getAgentRun(reviewSnapshot.runId, activeThread.id);
                    if (shouldDismissRecoveredHumanReview(persisted)) {
                        await loadMessages(true);
                        onThreadUpdate?.();
                        setPendingHumanReview(null);
                        setHumanReviewEditText('');
                        setHumanReviewError(null);
                        return true;
                    }
                    if (persisted && isResumeProductTerminalRunStatus(persisted.status)) {
                        await loadMessages(true);
                        onThreadUpdate?.();
                        setPendingHumanReview(null);
                        setHumanReviewEditText('');
                        return true;
                    }
                } catch {
                    /* Fall through to the stream error below. */
                }
                throw new Error(terminalError || 'The resume stream ended before returning a result.');
            }

            const resumedRun = response?.agent_run;
            if (resumedRun?.status === 'awaiting_human' && resumedRun?.pending_interrupt) {
                // A delegated child may return an interim answer before asking
                // for its next approval. Keep that answer out of the chat
                // transcript; it is not the parent workflow's final answer.
                setMessages((current) => current.map((message) => (
                    message.id === liveMessageId
                        ? {
                            ...message,
                            content: '',
                            pending_human_review: true,
                            agent_run_turn_kind: 'assistant_pending_review',
                        }
                        : message
                )));
                setPendingHumanReview({
                    ...reviewSnapshot,
                    runId: resumedRun.id || reviewSnapshot.runId,
                    interrupt: resumedRun.pending_interrupt as AgentRunPendingInterrupt,
                });
                setHumanReviewEditText(resumedRun.pending_interrupt.proposed_final_answer || humanReviewEditText);
                setLoading(false);
                return true;
            }

            const resumedAnswer = String(
                response?.answer
                || response?.outcome?.answer
                || response?.outcome?.final_answer
                || response?.agent_run?.result_json?.answer
                || response?.agent_run?.result_json?.final_answer
                || '',
            ).trim();
            setMessages((current) => current.map((message) => {
                if (message.id !== liveMessageId) return message;
                const next = clearInterruptPlaceholderForLiveRun(message);
                return resumedAnswer ? { ...next, content: resumedAnswer } : next;
            }));
            setPendingHumanReview(null);
            setHumanReviewEditText('');
            await loadMessages(true);
            try {
                const finalRun = await getAgentRun(reviewSnapshot.runId, activeThread.id);
                setAgentRunDetails((current) => ({ ...current, [finalRun.id]: finalRun }));
            } catch {
                // The answer is still usable if retained trace metadata is
                // temporarily unavailable; the normal prefetch will retry.
            }
            onThreadUpdate?.();
            return true;
        } catch (err: any) {
            const errMessage = err?.message || 'Unable to submit review decision.';
            let persistedRun: AgentRunDetails | null = null;
            try {
                persistedRun = await getAgentRun(reviewSnapshot.runId, activeThread.id);
            } catch {
                persistedRun = null;
            }
            if (
                shouldDismissRecoveredHumanReview(persistedRun)
                || isInterruptAlreadyResolvedError(errMessage)
            ) {
                await loadMessages();
                onThreadUpdate?.();
                setPendingHumanReview(null);
                setHumanReviewEditText('');
                setHumanReviewError(null);
                return true;
            }
            setHumanReviewError(errMessage);
            restoreToolApprovalUi(persistedRun);
            return false;
        } finally {
            if (humanReviewSubmissionKeyRef.current === submissionKey) {
                humanReviewSubmissionKeyRef.current = null;
            }
            setOpenAgentRunIds((current) => {
                const next = new Set(current);
                if (!manuallyToggledAgentRunsRef.current.has(liveMessageId)) next.delete(liveMessageId);
                return next;
            });
            setLiveExecution((current) => current?.messageId === liveMessageId ? null : current);
            setHumanReviewSubmitting(null);
            setLoading(false);
        }
    };

    const handleSend = async (
        overrideInput?: string | React.SyntheticEvent,
        options?: { bypassClarification?: boolean },
    ) => {
        const rawTextToSend = typeof overrideInput === 'string' ? overrideInput : '';
        const textToSend = rawTextToSend.trim();
        const editMessageId = editingMessageId;
        const editOriginalText = editingOriginalText.trim();
        const isEditingQuestion = Boolean(editMessageId);

        if (!textToSend) {
            if (isEditingQuestion) {
                cancelQuestionEdit();
            }
            return;
        }
        if (!llmModel || !activeThread || !contextBudget) return;
        if (testRuntime) {
            await handleBuilderTestSend(textToSend);
            return;
        }

        if (isEditingQuestion && textToSend === editOriginalText) {
            cancelQuestionEdit();
            return;
        }

        setComposerText('');
        setClarificationOptions(null);
        setPendingHumanReview(null);
        setHumanReviewEditText('');
        setHumanReviewError(null);
        humanReviewSubmissionKeyRef.current = null;
        setLoading(true);

        const optimisticStamp = Date.now();
        const tempUserMsg: ChatMessage = {
            id: 'temp-user-' + optimisticStamp,
            role: MessageRole.User,
            content: textToSend,
            created_at: new Date().toISOString()
        };
        const tempAssistantMsg: ChatMessage = {
            id: 'temp-assistant-' + optimisticStamp,
            role: MessageRole.Assistant,
            content: '',
            created_at: new Date().toISOString(),
            agent_workflow_id: normalizeAgentWorkflowForUi(agentWorkflowId) || undefined,
        };
        const liveChatTraceIdentity = (chatResponse?: ThreadChatResponse) => formatAgentTraceIdentity({
            workflowId: chatResponse?.agent_workflow_id || tempAssistantMsg.agent_workflow_id || agentWorkflowId,
            route: chatResponse?.agent_route || chatResponse?.route,
        });

        resetLiveExecutionEvents();
        setLiveExecution({ messageId: tempAssistantMsg.id, running: true });
        setOpenAgentRunIds((current) => new Set(current).add(tempAssistantMsg.id));

        let editDeletionCompleted = false;
        let shouldRecoverPendingHumanReview = true;
        try {
            if (isEditingQuestion && editMessageId) {
                const { deleted_ids } = await deleteMessage(editMessageId);
                editDeletionCompleted = true;
                setMessages(prev => prev.filter(m => !deleted_ids.includes(m.id)));
                if (onResetChatId) {
                    onResetChatId();
                }
            }

            setMessages(prev => [...prev, tempUserMsg, tempAssistantMsg]);

            let response: ThreadChatResponse | undefined;
            let terminalStreamError: string | undefined;
            let outputTruncated = false;
            const traceStream = new LiveTraceStreamController(tempAssistantMsg.id);
            await streamThreadChat(
                activeThread.id,
                textToSend,
                llmModel,
                useWebSearch,
                useReranker,
                contextWindow,
                workflowSupportsReplans(agentWorkflows, agentWorkflowId) ? replans : undefined,
                systemRole,
                effectiveToolInstructions,
                customInstructions,
                Boolean(options?.bypassClarification),
                hitlWebApproval,
                (event: AgentExecutionStreamEnvelope) => {
                    if (event.event === 'llm.completed' && event.data?.output_truncated) {
                        outputTruncated = true;
                    }
                    if (event.event !== 'heartbeat') {
                        appendLiveExecutionEvent(event);
                    }
                    if (/^(run\.|interrupt\.|approval\.|subagent\.|artifact\.)/.test(event.event)) {
                        setLiveCapabilityRevision((revision) => revision + 1);
                        void refreshLiveRunCapabilities();
                    }
                    const snapshot = traceStream.append(event, terminalStreamError, response?.status);
                    if (isValidTraceId(snapshot.runId)) {
                        setLiveExecution((current) => current?.messageId === tempAssistantMsg.id
                            ? { ...current, runId: snapshot.runId }
                            : current);
                    }
                    if (isLiveTraceTerminalEvent(event.event)) {
                        if (event.data?.response) response = event.data.response as ThreadChatResponse;
                        const streamClarificationChoices = response
                            ? clarificationChoicesFromPayload(response)
                            : [];
                        if (
                            streamClarificationChoices.length
                            && (
                                event.event === 'run.clarification'
                                || response?.status === 'clarification_required'
                                || event.event === 'interrupt.requested'
                            )
                        ) {
                            setClarificationDismissSeed(textToSend);
                            setClarificationOptions(streamClarificationChoices);
                            clarificationSourceMessageIdRef.current = tempUserMsg.id;
                            setMessages((prev) => prev.filter((message) => message.id !== tempAssistantMsg.id));
                            setLoading(false);
                        }
                        if (
                            event.event === 'interrupt.requested'
                            && response?.status === 'awaiting_human'
                            && response.agent_run_id
                            && response.pending_interrupt
                        ) {
                            setPendingHumanReview({
                                runId: response.agent_run_id,
                                interrupt: response.pending_interrupt,
                                localUserMessageId: response.user_message_id || tempUserMsg.id,
                                localAssistantMessageId: response.assistant_message_id || tempAssistantMsg.id,
                            });
                            setHumanReviewError(null);
                            setHumanReviewEditText(response.pending_interrupt.proposed_final_answer || response.answer || '');
                            setLoading(false);
                        }
                        const rawError = event.data?.error;
                        if (event.event === 'run.failed' && !event.data?.response) {
                            const formatted = formatContextLengthUserMessage(rawError);
                            terminalStreamError = formatted.detail
                                ? `${formatted.title}\n\n${formatted.detail}`
                                : formatted.title;
                        } else {
                            terminalStreamError = undefined;
                        }
                        const terminalSnapshot = traceStream.snapshot(event.event, terminalStreamError, response?.status);
                        setLiveExecution((current) => current?.messageId === tempAssistantMsg.id
                            ? { ...current, runId: terminalSnapshot.runId, running: false, error: terminalStreamError }
                            : current);
                        setOpenAgentRunIds((current) => {
                            const next = new Set(current);
                            if (!manuallyToggledAgentRunsRef.current.has(tempAssistantMsg.id)) next.delete(tempAssistantMsg.id);
                            return next;
                        });
                    }
                    if (event.event !== 'heartbeat') {
                        publishLiveTrace(snapshot, {
                            messageId: tempAssistantMsg.id,
                            label: liveChatTraceIdentity(response),
                            routeReason: response?.agent_route_reason,
                            traceRefs: response?.agent_trace_refs,
                            error: terminalStreamError,
                        });
                    }
                },
                undefined,
                packingBudgetPayload(contextBudget),
                browserAccessMode,
                webSearchMode,
            );
            if (!response) throw new Error(terminalStreamError || 'The chat stream ended before returning a response.');
            const traceWasOpenForTempMessage = workspaceTraceMessageIdRef.current === tempAssistantMsg.id;
            const refreshPersistedTrace = async (messageId: string) => {
                if (!traceWasOpenForTempMessage || !response?.agent_run_id || !activeThread) return;
                setWorkspaceTraceMessageId(messageId);
                workspaceTraceMessageIdRef.current = messageId;
                const label = liveChatTraceIdentity(response);
                try {
                    const run = await getAgentRun(response.agent_run_id, activeThread.id);
                    setAgentRunDetails(prev => ({ ...prev, [run.id]: run }));
                    onOpenTrace?.({
                        id: run.id,
                        threadId: activeThread.id,
                        messageId,
                        label,
                        status: run.status,
                        routeReason: response.agent_route_reason,
                        traceRefs: response.agent_trace_refs,
                        runDetails: run,
                        liveTraceView: mergeLiveAndRetainedTraceViews(
                            buildLiveTraceView(traceStream.snapshot('run.completed', terminalStreamError, response.status).events),
                            buildRunTraceView(run),
                        ),
                        running: false,
                        activate: true,
                        onRunDetailsChange: handleAgentRunDetailsChange,
                    });
                } catch (error: any) {
                    const message = error?.message || 'Unable to load agent run.';
                    setAgentRunErrors(prev => ({
                        ...prev,
                        [response!.agent_run_id!]: message,
                    }));
                    onOpenTrace?.({
                        id: response.agent_run_id,
                        threadId: activeThread.id,
                        messageId,
                        label,
                        status: liveTraceStatusFromEvent('run.completed', terminalStreamError, response.status),
                        routeReason: response.agent_route_reason,
                        traceRefs: response.agent_trace_refs,
                        liveTraceView: buildLiveTraceView(traceStream.snapshot('run.completed', terminalStreamError, response.status).events),
                        running: false,
                        error: message,
                        activate: true,
                        onRunDetailsChange: handleAgentRunDetailsChange,
                    });
                }
            };

            if (response.status === 'cancelled') {
                setMessages(prev => recoverCanceledChat(
                    prev,
                    tempUserMsg.id,
                    tempAssistantMsg.id,
                    textToSend,
                ).messages);
                setOpenAgentRunIds((current) => {
                    const next = new Set(current);
                    next.delete(tempAssistantMsg.id);
                    return next;
                });
                resetLiveExecutionEvents();
                setComposerText('');
                setClarificationOptions(null);
                setClarificationDismissSeed('');
                clarificationSourceMessageIdRef.current = null;
                requestAnimationFrame(() => composerInputRef.current?.focus());
                if (traceWasOpenForTempMessage) {
                    const cancelledRunId = response.agent_run_id || traceStream.snapshot('run.cancelled').runId;
                    if (isValidTraceId(cancelledRunId)) {
                        onOpenTrace?.({
                            id: cancelledRunId,
                            threadId: activeThread.id,
                            messageId: tempAssistantMsg.id,
                            label: liveChatTraceIdentity(response),
                            status: 'cancelled',
                            routeReason: response.agent_route_reason,
                            traceRefs: response.agent_trace_refs,
                            liveTraceView: buildLiveTraceView(traceStream.snapshot('run.cancelled').events),
                            running: false,
                            activate: true,
                            onRunDetailsChange: handleAgentRunDetailsChange,
                        });
                    }
                }
                return;
            }

            if (response.status === 'awaiting_human' && response.agent_run_id && response.pending_interrupt) {
                shouldRecoverPendingHumanReview = false;
                const localUserMessageId = response.user_message_id || ('review-user-' + Date.now());
                const localAssistantMessageId = response.assistant_message_id || ('review-asst-' + Date.now());
                const pendingReview: PendingHumanReview = {
                    runId: response.agent_run_id,
                    interrupt: response.pending_interrupt,
                    localUserMessageId,
                    localAssistantMessageId,
                };

                setPendingHumanReview(pendingReview);
                setHumanReviewError(null);
                setHumanReviewEditText(response.pending_interrupt.proposed_final_answer || response.answer || '');

                setMessages(prev => {
                    const updated = prev.filter(m => m.id !== tempUserMsg.id && m.id !== tempAssistantMsg.id);
                    return [
                        ...updated,
                        {
                            id: localUserMessageId,
                            role: MessageRole.User,
                            content: textToSend,
                            rewritten_query: response.rewritten_query && response.rewritten_query !== textToSend ? response.rewritten_query : undefined,
                            agent_run_id: response.agent_run_id,
                            agent_run_turn_kind: 'user_prompt',
                            agent_trace_refs: response.agent_trace_refs,
                            agent_workflow_id: response.agent_workflow_id,
                                                        agent_route: response.agent_route || response.route,
                            agent_route_reason: response.agent_route_reason,
                            created_at: new Date().toISOString()
                        },
                        {
                            id: localAssistantMessageId,
                            role: MessageRole.Assistant,
                            content: response.pending_interrupt.title || 'Human review required before the agent can continue.',
                            agent_run_id: response.agent_run_id,
                            agent_run_turn_kind: 'assistant_pending_review',
                            agent_trace_refs: response.agent_trace_refs,
                            agent_workflow_id: response.agent_workflow_id,
                                                        agent_route: response.agent_route || response.route,
                            agent_route_reason: response.agent_route_reason,
                            pending_human_review: true,
                            created_at: new Date().toISOString()
                        },
                    ];
                });

                try {
                    const run = await getAgentRun(response.agent_run_id, activeThread.id);
                    setAgentRunDetails(prev => ({ ...prev, [run.id]: run }));
                    if (traceWasOpenForTempMessage) {
                        setWorkspaceTraceMessageId(localAssistantMessageId);
                        workspaceTraceMessageIdRef.current = localAssistantMessageId;
                        onOpenTrace?.({
                            id: run.id,
                            threadId: activeThread.id,
                            messageId: localAssistantMessageId,
                            label: liveChatTraceIdentity(response),
                            status: run.status,
                            routeReason: response.agent_route_reason,
                            traceRefs: response.agent_trace_refs,
                            runDetails: run,
                            liveTraceView: mergeLiveAndRetainedTraceViews(
                                buildLiveTraceView(traceStream.snapshot('interrupt.requested', terminalStreamError, response.status).events),
                                buildRunTraceView(run),
                            ),
                            running: false,
                            activate: true,
                            onRunDetailsChange: handleAgentRunDetailsChange,
                        });
                    }
                } catch (error: any) {
                    setAgentRunErrors(prev => ({
                        ...prev,
                        [response.agent_run_id!]: error?.message || 'Unable to load agent run.',
                    }));
                    if (traceWasOpenForTempMessage) {
                        setWorkspaceTraceMessageId(localAssistantMessageId);
                        workspaceTraceMessageIdRef.current = localAssistantMessageId;
                        onOpenTrace?.({
                            id: response.agent_run_id,
                            threadId: activeThread.id,
                            messageId: localAssistantMessageId,
                            label: liveChatTraceIdentity(response),
                            status: 'review',
                            routeReason: response.agent_route_reason,
                            traceRefs: response.agent_trace_refs,
                            liveTraceView: buildLiveTraceView(traceStream.snapshot('interrupt.requested').events),
                            running: false,
                            error: error?.message || 'Unable to load agent run.',
                            activate: true,
                            onRunDetailsChange: handleAgentRunDetailsChange,
                        });
                    }
                }

                if (isEditingQuestion) {
                    setEditingMessageId(null);
                    setEditingOriginalText('');
                }
                return;
            }

            // Handle ambiguous query / clarification options
            const terminalClarificationChoices = clarificationChoicesFromPayload(response);
            if (terminalClarificationChoices.length) {
                setClarificationDismissSeed(textToSend);
                setClarificationOptions(terminalClarificationChoices);
                clarificationSourceMessageIdRef.current = tempUserMsg.id;
                setMessages((prev) => prev.filter((message) => message.id !== tempAssistantMsg.id));
                if (isEditingQuestion) {
                    setEditingMessageId(null);
                    setEditingOriginalText('');
                }
                return;
            } else {
                // Normal flow: update messages with real IDs and add assistant response
                setMessages(prev => {
                    const updated = prev.filter(m => m.id !== tempUserMsg.id && m.id !== tempAssistantMsg.id);
                    const finalMessages = [...updated];

                    finalMessages.push({
                        id: response.user_message_id || ('final-user-' + Date.now()),
                        role: MessageRole.User,
                        content: textToSend, // Keep original input
                        rewritten_query: response.rewritten_query && response.rewritten_query !== textToSend ? response.rewritten_query : undefined,
                        agent_run_id: response.agent_run_id,
                        agent_run_turn_kind: response.agent_run_turn_kind,
                        agent_run_sequence: response.agent_run_sequence,
                        agent_trace_refs: response.agent_trace_refs,
                        agent_workflow_id: response.agent_workflow_id,
                                                agent_route: response.agent_route || response.route,
                        agent_route_reason: response.agent_route_reason,
                        created_at: new Date().toISOString()
                    });

                    if ((response.assistant_message_id || response.answer) && !response.clarification_options?.length) {
                        finalMessages.push({
                            id: response.assistant_message_id || ('assistant-' + Date.now()),
                            role: MessageRole.Assistant,
                            content: typeof response.answer === 'string' ? response.answer : String(response.answer ?? ''),
                            reasoning: response.reasoning || '',
                            reasoning_available: !!response.reasoning_available,
                            reasoning_format: response.reasoning_format || ReasoningFormat.None,
                            web_sources: response.web_sources?.length
                                ? response.web_sources
                                : inlineWebSources(response.answer),
                            document_sources: response.document_sources || [],
                            agent_run_id: response.agent_run_id,
                            agent_run_turn_kind: response.agent_run_turn_kind,
                            agent_run_sequence: response.agent_run_sequence,
                            agent_trace_refs: response.agent_trace_refs,
                            agent_workflow_id: response.agent_workflow_id,
                                                        agent_route: response.agent_route || response.route,
                            agent_route_reason: response.agent_route_reason,
                            output_truncated: outputTruncated || undefined,
                            created_at: new Date().toISOString()
                        });
                    }

                    return finalMessages;
                });
                void refreshPersistedTrace(response.assistant_message_id || response.agent_run_id || traceStream.snapshot('run.completed').runId);

                // Mark recollected messages
                if (response.used_chat_ids && response.used_chat_ids.length > 0) {
                    setRecollectedIds(new Set(response.used_chat_ids));
                    // Clear recollection highlight after 10 seconds
                    setTimeout(() => setRecollectedIds(new Set()), 10000);
                }
                // Notify parent that thread was updated
                if (onThreadUpdate) {
                    onThreadUpdate();
                }
                if (isEditingQuestion) {
                    setEditingMessageId(null);
                    setEditingOriginalText('');
                }
            }

        } catch (err: any) {
            console.error(err);
            const errorMessage: ChatMessage = {
                id: 'error-' + Date.now(),
                role: MessageRole.Assistant,
                content: `Error: ${err.message || "Failed to get response."}`,
                created_at: new Date().toISOString()
            };
            if (editDeletionCompleted) {
                await loadMessages();
                setEditingMessageId(null);
                setEditingOriginalText('');
                setMessages(prev => [...prev, errorMessage]);
            } else {
                // Remove optimistic message and show error
                setMessages(prev => {
                    const updated = prev.filter(m => m.id !== tempUserMsg.id && m.id !== tempAssistantMsg.id);
                    return [
                        ...updated,
                        tempUserMsg,
                        errorMessage
                    ];
                });
            }
        } finally {
            setLiveExecution((current) => current?.messageId === tempAssistantMsg.id ? null : current);
            setLoading(false);
            if (activeThread?.id && !testRuntime && shouldRecoverPendingHumanReview) {
                void recoverPendingHumanReview(activeThread.id);
            }
        }
    };

    const handleStopChat = async () => {
        const execution = liveExecution;
        if (
            !activeThread
            || !canRequestChatCancellation(execution)
            || !isRuntimeOperationEnabled(liveRunCapabilities, 'run.cancel')
        ) return;
        setLiveExecution((current) => current?.runId === execution.runId
            ? { ...current, canceling: true, error: undefined }
            : current);
        try {
            const clearCanceledOptimisticTurn = () => {
                setMessages((current) => {
                    const activeIndex = current.findIndex((message) => message.id === execution.messageId);
                    if (activeIndex < 0) return current;
                    const removeIds = new Set([execution.messageId]);
                    const previous = current[activeIndex - 1];
                    if (previous?.id.startsWith('temp-user-')) removeIds.add(previous.id);
                    return current.filter((message) => !removeIds.has(message.id));
                });
                setComposerText('');
                setClarificationOptions(null);
                setClarificationDismissSeed('');
                clarificationSourceMessageIdRef.current = null;
            };
            if (testRuntime) {
                await cancelAgentWorkflowBuilderTest(execution.runId);
                clearCanceledOptimisticTurn();
                return;
            }
            const result = await cancelChatAgentRun(execution.runId, activeThread.id);
            await refreshLiveRunCapabilities();
            clearCanceledOptimisticTurn();
            if (result.status === 'already_terminal') {
                setLiveExecution((current) => current?.runId === execution.runId
                    ? { ...current, canceling: false }
                    : current);
            }
        } catch (error: any) {
            setLiveExecution((current) => current?.runId === execution.runId
                ? {
                    ...current,
                    canceling: false,
                    error: error?.message || 'Unable to stop this chat run.',
                }
                : current);
        }
    };

    const handleDeleteMessage = useCallback(async (messageId: string, event: React.MouseEvent) => {
        event.stopPropagation();
        if (!confirm('Delete this message?')) return;

        // Frontend-only messages (error responses and their paired user messages) are never
        // persisted to the backend, so we remove them directly from local state.
        const isTempId = messageId.startsWith('error-') ||
            messageId.startsWith('temp-user-') ||
            messageId.startsWith('final-user-') ||
            messageId.startsWith('assistant-') ||
            messageId.startsWith('clarify-user-') ||
            messageId.startsWith('clarify-asst-') ||
            messageId.startsWith('review-user-') ||
            messageId.startsWith('review-asst-');
        if (isTempId) {
            setMessages(prev => {
                const idx = prev.findIndex(m => m.id === messageId);
                if (idx === -1) return prev;
                const msg = prev[idx];
                const isLocalUser = (id: string) =>
                    id.startsWith('temp-user-') ||
                    id.startsWith('final-user-') ||
                    id.startsWith('clarify-user-') ||
                    id.startsWith('review-user-');
                const isLocalAssistant = (id: string) =>
                    id.startsWith('error-') ||
                    id.startsWith('assistant-') ||
                    id.startsWith('clarify-asst-') ||
                    id.startsWith('review-asst-');

                // Deleting a local assistant message also removes its preceding local user message.
                if (msg.role === MessageRole.Assistant && idx > 0) {
                    const prevMsg = prev[idx - 1];
                    if (isLocalUser(prevMsg.id)) {
                        return prev.filter((_, i) => i !== idx && i !== idx - 1);
                    }
                }
                // Deleting a local user message also removes its following local assistant message.
                if (msg.role === MessageRole.User && idx < prev.length - 1) {
                    const nextMsg = prev[idx + 1];
                    if (isLocalAssistant(nextMsg.id)) {
                        return prev.filter((_, i) => i !== idx && i !== idx + 1);
                    }
                }
                return prev.filter(m => m.id !== messageId);
            });
            if (onResetChatId) onResetChatId();
            return;
        }

        try {
            const { deleted_ids } = await deleteMessage(messageId);
            setMessages(prev => prev.filter(m => !deleted_ids.includes(m.id)));
            if (editingMessageId && deleted_ids.includes(editingMessageId)) {
                setEditingMessageId(null);
                setEditingOriginalText('');
                setComposerText('');
            }

            // Critical: If the current active chat sentence belongs to a deleted message, 
            // reset the chat ID selection to prevent out-of-bounds access.
            if (onResetChatId) {
                onResetChatId();
            }

            if (onThreadUpdate) {
                onThreadUpdate();
            }
        } catch (error) {
            console.error('Failed to delete message:', error);
        }
    }, [editingMessageId, onResetChatId, onThreadUpdate, setComposerText]);

    const handleSaveThreadSettings = async () => {
        if (!activeThread) return;
        if (isTestRuntime) {
            // Builder Test settings are intentionally local to this page session.
            // State is already updated by the dialog controls, so applying only
            // closes the dialog and never mutates the selected real thread.
            setSettingsDialogOpen(false);
            return;
        }
        try {
            setSavingSettings(true);
            const nextSettings: Record<string, any> = {
                system_role: systemRole,
                tool_instructions: effectiveToolInstructions,
                custom_instructions: customInstructions,
                hitl_web_approval: hitlWebApproval,
                hitl_canvas_publish: hitlCanvasPublish,
                canvas_format: canvasFormat,
                use_reranker: useReranker,
                memory: {
                    memory_enabled: useMemory,
                    thread_reads_thread_memory: useThreadMemory,
                    thread_reads_project_memory: useProjectMemory,
                    thread_reads_user_memory: useGlobalMemory,
                },
            };
            const normalizedWorkflowId = normalizeAgentWorkflowForUi(agentWorkflowId);
            if (normalizedWorkflowId) {
                nextSettings.agent_workflow = { workflow_id: normalizedWorkflowId };
            }
            if (workflowSupportsReplans(agentWorkflows, agentWorkflowId) && replansLimit !== null) {
                nextSettings.replans = Math.max(1, Math.min(replansLimit, replans));
            }
            if (workflowSupportsAutoLimits(agentWorkflows, agentWorkflowId) && autoLimits) {
                nextSettings.auto_limits = autoLimits;
            }
            if (advancedSettings && advancedDefaults) {
                Object.assign(nextSettings, buildAdvancedSettingsPatch(advancedSettings, advancedDefaults));
            }
            const saved = await updateThreadSettings(activeThread.id, nextSettings);
            applyThreadSettingsToState(saved);
            setSettingsDialogOpen(false);
        } catch (error) {
            console.error('Failed to save thread settings:', error);
        } finally {
            setSavingSettings(false);
        }
    };

    const handleOpenThreadSettings = () => {
        void loadThreadSettings(true);
        loadProjectMemorySettings();
        setSettingsDialogOpen(true);
    };

    const refreshAgentWorkflows = useCallback(async () => {
        try {
            const patterns = await listAgentWorkflows();
            setAgentWorkflows(patterns.agent_workflows || []);
        } catch (error) {
            console.error('Failed to refresh agent workflows:', error);
        }
    }, []);

    const handleCloseThreadSettings = () => {
        setSettingsDialogOpen(false);
        // Cancel restores persisted prompt settings, but the context dropdown
        // is a live per-session override and must remain selected.
        void loadThreadSettings(true);
    };

    useEffect(() => {
        if (!registerThreadSettings) return;
        if (!activeThread) {
            registerThreadSettings(null);
            return;
        }
        registerThreadSettings({
            description: isTestRuntime
                ? 'Initialized from the selected thread. Changes apply only to this temporary Builder Test session and are not saved to the thread.'
                : undefined,
            saveLabel: isTestRuntime ? 'Apply to test' : undefined,
            replans,
            replansLimit,
            autoLimits,
            defaultAutoLimits,
            useReranker,
            hitlCanvasPublish,
            canvasFormat,
            useMemory,
            useThreadMemory,
            useProjectMemory,
            useGlobalMemory,
            projectAllowsGlobalMemory,
            agentWorkflowId,
            agentWorkflowIsCustom: !isBuiltinAgentWorkflow(agentWorkflows, agentWorkflowId),
            agentWorkflows,
            systemRole,
            toolInstructions,
            customInstructions,
            toolCatalog,
            effectiveToolInstructions,
            promptPreview,
            saving: savingSettings,
            onReplansChange: (value) => setReplans(value),
            onAutoLimitsChange: (value) => setAutoLimits(value),
            onRerankerChange: (checked) => setUseReranker(checked),
            onHitlCanvasPublishChange: (checked) => setHitlCanvasPublish(checked),
            onCanvasFormatChange: (value) => setCanvasFormat(value),
            onMemoryChange: (checked) => setUseMemory(checked),
            onThreadMemoryChange: (checked) => setUseThreadMemory(checked),
            onProjectMemoryChange: (checked) => setUseProjectMemory(checked),
            onGlobalMemoryChange: (checked) => setUseGlobalMemory(checked),
            onAgentWorkflowChange: (value) => setAgentWorkflowId(value),
            onAgentWorkflowMenuOpen: refreshAgentWorkflows,
            onSystemRoleChange: (value) => setSystemRole(value),
            onToolInstructionChange: (toolId, value) =>
                setToolInstructions((prev) => ({
                    ...prev,
                    [toolId]: value,
                })),
            onCustomInstructionsChange: (value) => setCustomInstructions(value),
            onResetAll: resetAllSettingsToDefault,
            onResetSystemRole: resetSystemRoleToDefault,
            onResetToolInstruction: resetToolInstructionToDefault,
            onResetCustomInstructions: resetCustomInstructionsToDefault,
            advancedSettings,
            advancedDefaults,
            advancedFieldSpecs,
            onAdvancedChange: (value) => {
                setAdvancedSettings(value);
                handleContextWindowChange(value.contextWindow);
            },
            onAdvancedResetField: handleAdvancedResetField,
            onAdvancedResetSection: () => {
                if (advancedDefaults) {
                    setAdvancedSettings(advancedDefaults);
                    handleContextWindowChange(advancedDefaults.contextWindow);
                }
            },
            onSave: () => { void handleSaveThreadSettings(); },
            onReset: () => { void loadThreadSettings(); },
        });
        return () => {
            registerThreadSettings(null);
        };
    }, [
        activeThread,
        agentWorkflowId,
        agentWorkflows,
        customInstructions,
        effectiveToolInstructions,
        hitlCanvasPublish,
        isTestRuntime,
        projectAllowsGlobalMemory,
        promptPreview,
        registerThreadSettings,
        autoLimits,
        defaultAutoLimits,
        replans,
        replansLimit,
        savingSettings,
        systemRole,
        toolCatalog,
        toolInstructions,
        useGlobalMemory,
        useMemory,
        useProjectMemory,
        useReranker,
        useThreadMemory,
        advancedDefaults,
        advancedFieldSpecs,
        advancedSettings,
    ]);

    const handleCopy = useCallback((text: string, messageId: string) => {
        navigator.clipboard.writeText(text);
        setCopiedId(messageId);
        setTimeout(() => setCopiedId(null), 2000);
    }, []);

    const handleReadAloud = useCallback((messageIdx: number) => {
        const firstSentence = chatSentences.find(s => s.itemIndex === messageIdx);
        if (firstSentence) onJump(firstSentence.id);
    }, [chatSentences, onJump]);

    const handleForkFromMessage = useCallback(async (messageId: string, event: React.MouseEvent) => {
        event.stopPropagation();
        if (!activeThread) return;
        setForkDialogMessageId(messageId);
        if (forkProjects.length === 0) {
            try {
                const response = await listProjects();
                setForkProjects(response.projects || []);
            } catch (error) {
                console.error('Failed to load projects for fork dialog:', error);
            }
        }
    }, [activeThread, forkProjects.length]);

    const submitMessageFork = async (options: { name?: string; targetProjectId?: string; memoryCopyMode?: MemoryCopyMode }) => {
        if (!activeThread || !forkDialogMessageId) return;
        try {
            setForkingMessageId(forkDialogMessageId);
            const forked = await forkThread(activeThread.id, { messageId: forkDialogMessageId, ...options });
            setForkDialogMessageId(null);
            onThreadForked?.(forked);
        } catch (error) {
            console.error('Failed to fork thread from message:', error);
            alert('Failed to fork thread from this message.');
        } finally {
            setForkingMessageId(null);
        }
    };

    const formatAgentWorkflowLabel = useCallback((msg: ChatMessage) => {
        return formatAgentTraceIdentity({
            workflowId: msg.agent_workflow_id || testRuntime?.baseWorkflowId || agentWorkflowId,
        });
    }, [agentWorkflowId, testRuntime?.baseWorkflowId]);

    const formatMessageTraceIdentity = useCallback((msg: ChatMessage, response?: ThreadChatResponse) => (
        formatAgentTraceIdentity({
            workflowId: response?.agent_workflow_id || msg.agent_workflow_id || testRuntime?.baseWorkflowId || agentWorkflowId,
            route: response?.agent_route || response?.route || msg.agent_route,
        })
    ), [agentWorkflowId, testRuntime?.baseWorkflowId]);

    const prefetchedAgentRunIdsRef = useRef<Set<string>>(new Set());
    useEffect(() => {
        if (!activeThread?.id || isTestRuntime) return;
        const pending = messages
            .filter((msg) => msg.role === MessageRole.Assistant && msg.agent_run_id && isValidTraceId(msg.agent_run_id))
            .map((msg) => msg.agent_run_id as string)
            .filter((runId) => !agentRunDetails[runId] && !prefetchedAgentRunIdsRef.current.has(runId));
        if (!pending.length) return;
        let cancelled = false;
        pending.forEach((runId) => prefetchedAgentRunIdsRef.current.add(runId));
        void (async () => {
            await Promise.all(pending.map(async (runId) => {
                try {
                    const run = await getAgentRun(runId, activeThread.id);
                    if (cancelled) return;
                    setAgentRunDetails((prev) => ({ ...prev, [runId]: run }));
                } catch {
                    // Child delegation links appear once run metadata is persisted.
                }
            }));
        })();
        return () => {
            cancelled = true;
        };
    }, [activeThread?.id, agentRunDetails, isTestRuntime, messages]);

    const handleOpenAgentRun = useCallback(async (msg: ChatMessage) => {
        const liveForMessage = liveExecution?.messageId === msg.id
            && (liveExecution.running || msg.pending_human_review || !msg.agent_run_id)
            ? liveExecution
            : null;
        const runId = msg.agent_run_id || liveForMessage?.runId;
        const tabId = traceTabIdForRun(runId, msg.id);
        setWorkspaceTraceMessageId(msg.id);
        workspaceTraceMessageIdRef.current = msg.id;
        if (isValidTraceId(runId)) liveTraceActivatedRunRef.current = runId;
        onOpenTrace?.({
            id: tabId,
            threadId: activeThread?.id,
            messageId: msg.id,
            label: formatMessageTraceIdentity(msg),
            status: liveForMessage?.running ? 'running' : (isValidTraceId(runId) ? agentRunDetails[runId]?.status : 'running'),
            routeReason: msg.agent_route_reason,
            traceRefs: msg.agent_trace_refs,
            runDetails: isValidTraceId(runId) ? agentRunDetails[runId] : undefined,
            liveTraceView: liveForMessage ? liveTraceView : undefined,
            loading: !isValidTraceId(runId) || Boolean(agentRunLoading[runId as string]),
            error: liveForMessage?.error || (isValidTraceId(runId) ? agentRunErrors[runId] : undefined),
            running: Boolean(liveForMessage?.running),
            activate: true,
            onRunDetailsChange: handleAgentRunDetailsChange,
        });
        if (!runId || !isValidTraceId(runId) || !activeThread) return;
        if (agentRunDetails[runId] || agentRunLoading[runId]) return;

        setAgentRunLoading(prev => ({ ...prev, [runId]: true }));
        setAgentRunErrors(prev => {
            const next = { ...prev };
            delete next[runId];
            return next;
        });
        try {
            const run = await getAgentRun(runId, activeThread.id);
            setAgentRunDetails(prev => ({ ...prev, [runId]: run }));
        } catch (error: any) {
            setAgentRunErrors(prev => ({
                ...prev,
                [runId]: error?.message || 'Unable to load agent run.',
            }));
        } finally {
            setAgentRunLoading(prev => ({ ...prev, [runId]: false }));
        }
    }, [
        activeThread,
        agentRunDetails,
        agentRunErrors,
        agentRunLoading,
        handleAgentRunDetailsChange,
        formatMessageTraceIdentity,
        liveExecution,
        liveTraceView,
        onOpenTrace,
    ]);

    useEffect(() => {
        if (!workspaceTraceMessageId || !onOpenTrace) return;
        const msg = messages.find((candidate) => candidate.id === workspaceTraceMessageId);
        if (!msg) {
            if (!workspaceTraceMessageId.startsWith('temp-assistant-') && !workspaceTraceMessageId.startsWith('test-assistant-')) {
                workspaceTraceMessageIdRef.current = null;
                setWorkspaceTraceMessageId(null);
            }
            return;
        }
        workspaceTraceMessageIdRef.current = workspaceTraceMessageId;
        const liveForMessage = liveExecution?.messageId === msg.id
            && (liveExecution.running || msg.pending_human_review || !msg.agent_run_id)
            ? liveExecution
            : null;
        const runId = msg.agent_run_id || liveForMessage?.runId;
        const tabId = traceTabIdForRun(runId, msg.id);
        onOpenTrace({
            id: tabId,
            threadId: activeThread?.id,
            messageId: msg.id,
            label: formatMessageTraceIdentity(msg),
            status: liveForMessage?.running ? 'running' : (isValidTraceId(runId) ? agentRunDetails[runId]?.status : 'running'),
            routeReason: msg.agent_route_reason,
            traceRefs: msg.agent_trace_refs,
            runDetails: isValidTraceId(runId) ? agentRunDetails[runId] : undefined,
            liveTraceView: liveForMessage ? liveTraceView : undefined,
            loading: !isValidTraceId(runId) || Boolean(agentRunLoading[runId as string]),
            error: liveForMessage?.error || (isValidTraceId(runId) ? agentRunErrors[runId] : undefined),
            running: Boolean(liveForMessage?.running),
            activate: false,
            onRunDetailsChange: handleAgentRunDetailsChange,
        });
    }, [
        activeThread?.id,
        agentRunDetails,
        agentRunErrors,
        agentRunLoading,
        formatMessageTraceIdentity,
        handleAgentRunDetailsChange,
        liveExecution,
        liveTraceView,
        messages,
        onOpenTrace,
        workspaceTraceMessageId,
    ]);

    if (!activeThread) {
        if (deepResearchOpen && deepResearchUrlRestoreError && !isTestRuntime) {
            return (
                <Paper elevation={0} sx={{ height: '100%', p: 3 }}>
                    <Alert severity="error" sx={{ mb: 2 }}>{deepResearchUrlRestoreError}</Alert>
                    <Button
                        variant="outlined"
                        onClick={() => {
                            setDeepResearchOpen(false);
                            setDeepResearchUrlRestoreError(null);
                            stripDeepResearchWorkspaceDeepLink();
                        }}
                    >
                        Dismiss
                    </Button>
                </Paper>
            );
        }
        return (
            <Paper elevation={0} sx={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', p: 3, bgcolor: theme.palette.background.default, color: theme.palette.text.primary }}>
                <Box sx={{ textAlign: "center" }}>
                    <Typography variant="h6" color="text.secondary" gutterBottom>
                        No Thread Selected
                    </Typography>
                    <Typography variant="body2" color="text.secondary">
                        Create or select a thread from the sidebar to start chatting
                    </Typography>
                </Box>
            </Paper>
        );
    }

    const closeDeepResearch = () => {
        setDeepResearchOpen(false);
        setDeepResearchUrlRestoreError(null);
        if (activeThread) {
            writeDeepResearchWorkspaceUrlState(activeThread.id, { open: false, taskId: null });
        }
    };

    if (deepResearchOpen && !isTestRuntime) {
        if (deepResearchUrlRestoreError) {
            return (
                <Paper elevation={0} sx={{ height: '100%', p: 3 }}>
                    <Alert severity="error" sx={{ mb: 2 }}>{deepResearchUrlRestoreError}</Alert>
                    <Button variant="outlined" onClick={closeDeepResearch}>Back to chat</Button>
                </Paper>
            );
        }
        return <DeepResearchTaskPanel
            threadId={activeThread.id}
            models={availableModels}
            model={llmModel}
            contextWindow={contextWindow}
            contextBudget={contextBudget}
            defaultContextBudget={defaultContextBudget}
            contextBudgetDisabled={!contextBudgetReady || Boolean(deepResearchTaskId)}
            selectedTaskId={deepResearchTaskId}
            composerSeed={deepResearchComposerSeed}
            composerSeedVersion={deepResearchComposerSeedVersion}
            structuredComposerSeed={deepResearchStructuredSeed}
            embeddingControl={<EmbeddingModelReadinessIndicator model={activeThread.embeddingModel} ready={isEmbeddingModelValid} showStatusLabel />}
            renderWebControl={(mode, disabled) => <WebSearchModeControl
                mode={mode}
                disabled={savingWebSearchMode || disabled}
                onChange={handleWebSearchModeChange}
            />}
            renderBrowserControl={(mode, disabled) => <BrowserAccessModeControl
                mode={mode}
                disabled={savingBrowserAccessMode || disabled}
                onChange={handleBrowserAccessModeChange}
            />}
            webSearchMode={webSearchMode}
            browserAccessMode={browserAccessMode}
            onModelChange={(model) => void handleLlmModelChange(model)}
            onContextWindowChange={handleContextWindowChange}
            onContextBudgetChange={setContextBudget}
            onTaskSelect={(taskId) => {
                setDeepResearchTaskId(taskId);
                writeDeepResearchWorkspaceUrlState(activeThread.id, { open: true, taskId });
            }}
            onBack={closeDeepResearch}
            onOpenTrace={onOpenTrace}
            onSaveToMemory={onOpenMemoryReview}
            onOpenCanvas={onOpenCanvas}
            chatSentences={chatSentences}
            setChatSentences={setChatSentences}
            setChatPlaybackSourceKey={setChatPlaybackSourceKey}
            currentChatId={currentChatId}
            activeSource={activeSource}
            onJump={onJump}
            autoScroll={autoScroll}
        />;
    }

    const forkInfo = activeThread.thread_metadata?.fork;
    const childThreadIds = Array.isArray(activeThread.thread_metadata?.fork_children)
        ? activeThread.thread_metadata.fork_children.filter((id): id is string => typeof id === 'string' && id.length > 0)
        : [];
    const hasLineage = !isTestRuntime && !hideInlineLineage && Boolean(forkInfo || childThreadIds.length > 0);
    const lineageThreadsById = new Map(lineageThreads.map(thread => [thread.id, thread]));
    const latestUserMessageId = [...messages].reverse().find(m => m.role === MessageRole.User)?.id ?? null;
    const pendingReviewInterrupt = pendingHumanReview?.interrupt ?? null;
    const clarificationOpen = Boolean(clarificationOptions?.length);
    const pendingReviewContract = classifyPendingInterrupt(pendingReviewInterrupt);
    const pendingReviewOperation = pendingReviewContract.valid ? pendingReviewContract.responseOperation : undefined;
    const pendingReviewAvailability = pendingReviewOperation
        ? runtimeOperationAvailability(humanReviewCapabilities, pendingReviewOperation)
        : { visible: false, enabled: false, disabledReason: 'invalid_interrupt_response_operation' };
    const pendingReviewContractInvalid = Boolean(pendingReviewInterrupt && !pendingReviewContract.valid);
    const pendingReviewInputEnabled = pendingReviewOperation && pendingReviewInterrupt && (
        pendingReviewAvailability.enabled
        || (
            pendingReviewAvailability.disabledReason === 'no_pending_interrupt'
            && (!pendingReviewInterrupt.status || pendingReviewInterrupt.status === InterruptStatus.Pending)
        )
    );
    const toolApprovalSheetOpen = chatToolApprovalReplacesComposer(pendingReviewInterrupt);
    const stackedHumanReviewLayout = chatHumanReviewUsesStackedDecisionLayout(pendingReviewInterrupt);
    const reviewTranscriptMaxHeight = stackedHumanReviewLayout && stackedWorkbench
        ? REVIEW_STACKED_TRANSCRIPT_MAX_HEIGHT
        : REVIEW_TRANSCRIPT_EXPANDED_MAX_HEIGHT;
    const reviewDecisionMinHeight = stackedHumanReviewLayout && stackedWorkbench
        ? REVIEW_STACKED_DECISION_COLUMN_MIN_HEIGHT
        : REVIEW_DECISION_COLUMN_MIN_HEIGHT;
    const reviewControlsLocked = Boolean(humanReviewSubmitting);
    const pendingHumanReviewPanel = pendingReviewInterrupt ? (
        <HumanReviewDecisionPanel
            interrupt={pendingReviewInterrupt}
            submitting={humanReviewSubmitting}
            error={humanReviewError}
            editText={humanReviewEditText}
            toolCatalog={toolDisplayCatalog}
            disabled={!reviewControlsLocked && (
                !pendingReviewAvailability.visible || !pendingReviewInputEnabled
            )}
            disabledReason={reviewControlsLocked ? undefined : (
                pendingReviewInputEnabled ? undefined : pendingReviewAvailability.disabledReason
            )}
            rootRef={chatRootRef}
            onEditTextChange={setHumanReviewEditText}
            onAction={(action, options) => void handleHumanReviewAction(action, options?.selectedOptionIds)}
        />
    ) : null;

    return (
        <ConversationPanelTemplate
            ref={chatRootRef}
            transcriptDataTestId="chat-message-list"
            sx={{
                p: 1,
                cursor: 'default',
                ...(stackedHumanReviewLayout ? { overflow: 'hidden', overflowX: 'hidden' } : {}),
            }}
            decisionBeforeTranscript={stackedHumanReviewLayout}
            transcriptSx={stackedHumanReviewLayout ? {
                flex: '0 0 auto',
                maxHeight: reviewTranscriptMaxHeight,
                minHeight: 0,
            } : stackedWorkbench ? {
                flex: '1 1 auto',
                minHeight: 'min(44vh, 320px)',
            } : clarificationOpen ? {
                flex: '1 1 0',
                minHeight: 0,
            } : undefined}
            decisionSx={stackedHumanReviewLayout ? {
                flex: '1 1 0',
                minHeight: reviewDecisionMinHeight,
                overflow: 'hidden',
                display: 'flex',
                flexDirection: 'column',
            } : clarificationOpen ? {
                flex: '0 0 auto',
                minHeight: 0,
                overflow: 'visible',
            } : undefined}
            header={(
            <ConversationHeader
                models={availableModels}
                model={llmModel}
                contextWindow={contextWindow}
                contextBudget={contextBudget}
                defaultContextBudget={defaultContextBudget}
                onModelChange={(model) => void handleLlmModelChange(model)}
                onContextWindowChange={handleContextWindowChange}
                onContextBudgetChange={setContextBudget}
                contextBudgetDisabled={!contextBudgetReady}
                leading={(
                    <>
                    <EmbeddingModelReadinessIndicator
                        model={activeThread.embeddingModel}
                        ready={isEmbeddingModelValid}
                        showStatusLabel
                    />
                    {hasLineage && (
                        <Tooltip
                            title={
                                <ThreadLineageTooltipContent
                                    thread={activeThread}
                                    threadsById={lineageThreadsById}
                                    onOpenThread={onOpenThread}
                                />
                            }
                            arrow
                            enterDelay={300}
                            leaveDelay={150}
                            disableInteractive={false}
                        >
                            <IconButton
                                size="small"
                                aria-label="Thread lineage"
                                sx={{ p: 0.5 }}
                            >
                                <CallSplitIcon fontSize="small" />
                            </IconButton>
                        </Tooltip>
                    )}
                    </>
                )}
                beforeModelControls={(
                    <Box sx={{ display: 'flex', gap: 0.25, alignItems: 'center' }}>
                        <WebSearchModeControl
                            mode={webSearchMode}
                            disabled={savingWebSearchMode}
                            onChange={handleWebSearchModeChange}
                        />
                        <BrowserAccessModeControl
                            mode={browserAccessMode}
                            disabled={savingBrowserAccessMode}
                            onChange={handleBrowserAccessModeChange}
                        />
                    </Box>
                )}
                trailingActions={(
                    !isTestRuntime && <DeepResearchTaskPicker
                        threadId={activeThread.id}
                        selectedTaskId={deepResearchTaskId}
                        onSelect={(taskId) => {
                            setDeepResearchTaskId(taskId);
                            setDeepResearchOpen(true);
                            writeDeepResearchWorkspaceUrlState(activeThread.id, { open: true, taskId });
                        }}
                    />
                )}
            />
            )}
            transcript={(
            <ConversationTranscriptFrame
                ref={messageListRef}
            >
                <Box
                    sx={{
                        height: `${messageVirtualizer.getTotalSize()}px`,
                        width: '100%',
                        position: 'relative',
                    }}
                >
                    {messageVirtualizer.getVirtualItems().map((virtualItem) => {
                        const msg = visibleMessages[virtualItem.index];
                        if (!msg) return null;
                        const liveForMessage = liveExecution?.messageId === msg.id ? liveExecution : null;
                        const showAgentRunDebug = msg.role === MessageRole.Assistant && Boolean(msg.agent_run_id || liveForMessage);
                        return (
                            <Box
                                key={virtualItem.key}
                                data-index={virtualItem.index}
                                ref={(node: HTMLDivElement | null) => {
                                    messageVirtualizer.measureElement(node);
                                    messageRefs.current[virtualItem.index] = node?.firstElementChild as HTMLLIElement | null;
                                }}
                                sx={{
                                    position: 'absolute',
                                    top: 0,
                                    left: 0,
                                    width: '100%',
                                    transform: `translateY(${virtualItem.start}px)`,
                                }}
                            >
                                <ChatMessageItem
                                    msg={msg}
                                    index={virtualItem.index}
                                    isRecollected={recollectedIds.has(msg.id)}
                                    isActive={activeMessageIndex === virtualItem.index}
                                    isEditing={editingMessageId === msg.id}
                                    isOlderQuestion={msg.role === MessageRole.User && latestUserMessageId !== null && msg.id !== latestUserMessageId}
                                    copied={copiedId === msg.id}
                                    liveForMessage={liveForMessage}
                                    showAgentRunDebug={showAgentRunDebug}
                                    forking={forkingMessageId === msg.id}
                                    loading={loading}
                                    isTestRuntime={isTestRuntime}
                                    onCopy={handleCopy}
                                    onReadAloud={handleReadAloud}
                                    onForkFromMessage={handleForkFromMessage}
                                    onEditQuestion={handleEditQuestion}
                                    onDeleteMessage={handleDeleteMessage}
                                    onOpenAgentRun={handleOpenAgentRun}
                                    onOpenDelegatedRun={onOpenDelegatedRun}
                                    delegatedChildRuns={
                                        msg.agent_run_id && isValidTraceId(msg.agent_run_id)
                                            ? delegatedChildRunsFromRunDetails(agentRunDetails[msg.agent_run_id])
                                            : []
                                    }
                                    onOpenCanvas={onOpenCanvas}
                                    onOpenDocumentCitation={onOpenDocumentCitation}
                                    activeDocumentSourceKey={activeDocumentSourceKey}
                                    formatAgentWorkflowLabel={formatAgentWorkflowLabel}
                                />
                            </Box>
                        );
                    })}
                </Box>

            </ConversationTranscriptFrame>
            )}
            decision={clarificationOptions?.length ? (
                <ResizableDecisionPanel
                    title="I need a bit more clarification. Did you mean:"
                    variant="clarification"
                    rootRef={chatRootRef}
                    horizontalInset={1}
                    compact={false}
                    bottomSheet
                    sheetRatioBounds={{ min: 0.18, max: 0.82 }}
                    showResizeHandle
                    onClose={() => {
                        setClarificationOptions(null);
                        if (clarificationDismissSeed.trim()) {
                            setComposerSeed(clarificationDismissSeed);
                            setComposerSeedVersion((version) => version + 1);
                        }
                        setClarificationDismissSeed('');
                    }}
                >
                    <DecisionChoiceList
                        presentation="editable"
                        choices={clarificationOptions.map((choice, index) => ({
                            id: String(index),
                            label: choice.text,
                            text: choice.text,
                        }))}
                        disabled={loading}
                        onSelect={(_selectedChoice, text) => {
                            seedClarificationComposer(text);
                        }}
                        onCustomSubmit={(text) => {
                            seedClarificationComposer(text);
                        }}
                        customPlaceholder="Type your own question"
                    />
                </ResizableDecisionPanel>
            ) : pendingReviewContractInvalid ? (
                <Alert severity="error">This human-input request has an invalid runtime response contract.</Alert>
            ) : pendingHumanReviewPanel && !toolApprovalSheetOpen ? (
                pendingHumanReviewPanel
            ) : undefined}
            composer={toolApprovalSheetOpen && pendingHumanReviewPanel ? (
            <Box
                data-testid="chat-tool-approval-composer-slot"
                sx={{ display: 'flex', flexDirection: 'column', flexShrink: 0, minHeight: 0 }}
            >
                {pendingHumanReviewPanel}
            </Box>
            ) : (
            <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1, flexShrink: 0, minHeight: 0 }}>
                {editingMessageId && (
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, px: 1 }}>
                        <Chip
                            icon={<EditIcon sx={{ fontSize: '0.9rem !important' }} />}
                            label="Editing question"
                            size="small"
                            color="warning"
                            sx={{ maxWidth: 'calc(100% - 3rem)', '& .MuiChip-label': { overflow: 'hidden', textOverflow: 'ellipsis' } }}
                        />
                        <Tooltip title="Cancel edit">
                            <IconButton
                                size="small"
                                onClick={cancelQuestionEdit}
                                disabled={loading}
                                sx={{ flex: '0 0 auto' }}
                            >
                                <CloseIcon fontSize="small" />
                            </IconButton>
                        </Tooltip>
                    </Box>
                )}

                <ChatComposer
                    inputRef={composerInputRef}
                    seedText={composerSeed}
                    seedVersion={composerSeedVersion}
                    loading={loading}
                    llmModel={llmModel}
                    isLlmModelValid={isLlmModelValid}
                    isLlmToolsSupported={isLlmToolsSupported}
                    isEmbeddingModelValid={isEmbeddingModelValid}
                    indexingStatus={indexingStatus}
                    liveExecution={liveExecution}
                    liveRunCapabilities={liveRunCapabilities}
                    isTestRuntime={isTestRuntime}
                    humanReviewPending={composerHumanReviewPending(pendingReviewInterrupt)}
                    clarificationPending={Boolean(clarificationOptions?.length)}
                    onSubmit={(text) => void handleSend(text)}
                    onStop={handleStopChat}
                    onOpenSettings={handleOpenThreadSettings}
                    onOpenMemoryReview={onOpenMemoryReview}
                />
            </Box>
            )}
            footer={(
            <>
            <ChatSettingsDialog
                open={settingsDialogOpen}
                onClose={handleCloseThreadSettings}
                onSave={handleSaveThreadSettings}
                saving={savingSettings}
                description={isTestRuntime
                    ? 'Initialized from the selected thread. Changes apply only to this temporary Builder Test session and are not saved to the thread.'
                    : undefined}
                saveLabel={isTestRuntime ? 'Apply to test' : undefined}
                replans={replans}
                replansLimit={replansLimit}
                autoLimits={autoLimits}
                defaultAutoLimits={defaultAutoLimits}
                useReranker={useReranker}
                hitlCanvasPublish={hitlCanvasPublish}
                canvasFormat={canvasFormat}
                useMemory={useMemory}
                useThreadMemory={useThreadMemory}
                useProjectMemory={useProjectMemory}
                useGlobalMemory={useGlobalMemory}
                projectAllowsGlobalMemory={projectAllowsGlobalMemory}
                agentWorkflowId={agentWorkflowId}
                agentWorkflowIsCustom={!isBuiltinAgentWorkflow(agentWorkflows, agentWorkflowId)}
                agentWorkflows={agentWorkflows}
                systemRole={systemRole}
                toolInstructions={toolInstructions}
                customInstructions={customInstructions}
                toolCatalog={toolCatalog}
                effectiveToolInstructions={effectiveToolInstructions}
                promptPreview={promptPreview}
                onReplansChange={(value) => setReplans(value)}
                onAutoLimitsChange={(value) => setAutoLimits(value)}
                onRerankerChange={(checked) => setUseReranker(checked)}
                onHitlCanvasPublishChange={(checked) => setHitlCanvasPublish(checked)}
                onCanvasFormatChange={(value) => setCanvasFormat(value)}
                onMemoryChange={(checked) => setUseMemory(checked)}
                onThreadMemoryChange={(checked) => setUseThreadMemory(checked)}
                onProjectMemoryChange={(checked) => setUseProjectMemory(checked)}
                onGlobalMemoryChange={(checked) => setUseGlobalMemory(checked)}
                onAgentWorkflowChange={(value) => {
                    setAgentWorkflowId(value);
                }}
                onAgentWorkflowMenuOpen={refreshAgentWorkflows}
                onSystemRoleChange={(value) => setSystemRole(value)}
                onToolInstructionChange={(toolId, value) =>
                    setToolInstructions((prev) => ({
                        ...prev,
                        [toolId]: value,
                    }))
                }
                onCustomInstructionsChange={(value) => setCustomInstructions(value)}
                onResetAll={resetAllSettingsToDefault}
                onResetSystemRole={resetSystemRoleToDefault}
                onResetToolInstruction={resetToolInstructionToDefault}
                onResetCustomInstructions={resetCustomInstructionsToDefault}
                advancedSettings={advancedSettings}
                advancedDefaults={advancedDefaults}
                advancedFieldSpecs={advancedFieldSpecs}
                onAdvancedChange={(value) => {
                    setAdvancedSettings(value);
                    handleContextWindowChange(value.contextWindow);
                }}
                onAdvancedResetField={handleAdvancedResetField}
                onAdvancedResetSection={() => {
                    if (advancedDefaults) {
                        setAdvancedSettings(advancedDefaults);
                        handleContextWindowChange(advancedDefaults.contextWindow);
                    }
                }}
            />
            <ThreadForkDialog
                open={Boolean(forkDialogMessageId)}
                sourceThread={activeThread}
                projects={forkProjects}
                fromMessageId={forkDialogMessageId}
                submitting={Boolean(forkingMessageId)}
                onClose={() => setForkDialogMessageId(null)}
                onSubmit={submitMessageFork}
            />
            </>
            )}
        />
    );
};

const ChatInterface: React.FC<ChatInterfaceProps> = (props) => {
    return <PersistentChatInterface {...props} />;
};

export default ChatInterface;
