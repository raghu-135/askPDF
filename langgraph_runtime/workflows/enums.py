"""String enums for agent workflow contracts and runtime states."""

from enum import Enum


class InterruptStatus(str, Enum):
    PENDING = "pending"
    RESUMED = "resumed"
    REJECTED = "rejected"
    EXPIRED = "expired"


class AgentRunResumeAction(str, Enum):
    APPROVE = "approve"
    APPROVE_FOR_SCOPE = "approve_for_scope"
    APPROVE_SELECTED = "approve_selected"
    REJECT = "reject"
    EDIT = "edit"
    CONTINUE_WITHOUT = "continue_without"
    ACCEPT = "accept"
    ACCEPT_EDITED = "accept_edited"
    REVISE = "revise"


class HitlMode(str, Enum):
    APPROVAL = "approval"
    CHOICE = "choice"
    REVIEW = "review"


class HitlPhase(str, Enum):
    BEFORE = "before"
    AFTER = "after"
    INSIDE_TOOL = "inside_tool"


class HitlSelectionMode(str, Enum):
    SINGLE = "single"
    MULTI = "multi"
    SINGLE_OR_MULTI = "single_or_multi"


class HitlInterruptType(str, Enum):
    HUMAN_REVIEW = "human_review"
    OPTION_REVIEW = "option_review"


class HitlRejectBehavior(str, Enum):
    RESUME = "resume"


class RouterRoute(str, Enum):
    DOCUMENT = "document"
    THREAD_CONVERSATION_HISTORY = "thread_conversation_history"
    DURABLE_MEMORY = "durable_memory"
    THREAD_EVENTS = "thread_events"
    WEB = "web"
    COMPOUND = "compound"
    DIRECT = "direct"
    CLARIFY = "clarify"


class PlannerRoute(str, Enum):
    EXECUTE = "execute"
    DIRECT = "direct"
    CLARIFY = "clarify"


class EvaluatorRoute(str, Enum):
    ANSWER = "answer"
    REPLAN = "replan"
    ANSWER_BUDGET_EXHAUSTED = "answer_budget_exhausted"


class AnswerQualityRoute(str, Enum):
    PASS = "pass"
    REVISE = "revise"
    FINALIZE_CAUTIOUS = "finalize_cautious"


class CorrectiveRetrievalRoute(str, Enum):
    SYNTHESIZE = "synthesize"
    CORRECT = "correct"
    INSUFFICIENT = "insufficient"


class GroundedAnswerRoute(str, Enum):
    PASS = "pass"
    REVISE = "revise"
    CORRECT = "correct"
    FINALIZE_CAUTIOUS = "finalize_cautious"


class AutoOrchestratorRoute(str, Enum):
    DELEGATE = "delegate"
    PLAN_APPROVAL = "plan_approval"
    DECLINE = "decline"


class RouteFunctionId(str, Enum):
    ROUTER = "router_route"
    PLANNER = "planner_route"
    EVALUATOR = "evaluator_route"
    HITL_GATE = "hitl_gate_route"
    PARALLEL_DISPATCH = "parallel_dispatch_route"
    SERIAL_DISPATCH = "serial_dispatch_route"
    ANSWER_QUALITY = "answer_quality_route"
    CORRECTIVE_RETRIEVAL = "corrective_retrieval_route"
    GROUNDED_ANSWER = "grounded_answer_route"
    DEEP_TASK_DISPATCH = "deep_task_dispatch_route"
    DEEP_TASK_PLANNER_ROUTE = "deep_task_planner_route"
    DEEP_TASK = "deep_task_route"
    BUDGET_REVIEW = "budget_review_route"
    AUTO_ORCHESTRATOR = "auto_orchestrator_route"


class WorkflowNodeType(str, Enum):
    CONTEXT_LOADER = "context_loader"
    ROUTER = "router"
    PLANNER = "planner"
    RETRIEVAL_WORKER = "retrieval_worker"
    THREAD_CONVERSATION_HISTORY_WORKER = "thread_conversation_history_worker"
    DURABLE_MEMORY_WORKER = "durable_memory_worker"
    THREAD_EVENTS_WORKER = "thread_events_worker"
    WEB_WORKER = "web_worker"
    EVIDENCE_EVALUATOR = "evidence_evaluator"
    REPLANNER = "replanner"
    DIRECT_ANSWER = "direct_answer"
    SYNTHESIZER = "synthesizer"
    FINALIZER = "finalizer"
    HITL_GATE = "hitl_gate"
    PARALLEL_DISPATCH = "parallel_dispatch"
    SERIAL_DISPATCH = "serial_dispatch"
    AGGREGATOR = "aggregator"
    ANSWER_EVALUATOR = "answer_evaluator"
    ANSWER_REVISER = "answer_reviser"
    RETRIEVAL_QUALITY_GRADER = "retrieval_quality_grader"
    GROUNDED_ANSWER_VERIFIER = "grounded_answer_verifier"
    DEEP_TASK_PLANNER = "deep_task_planner"
    DEEP_TASK_SCHEDULER = "deep_task_scheduler"
    DEEP_RESEARCH_SUBAGENT = "deep_research_subagent"
    DEEP_COORDINATOR = "deep_coordinator"
    DEEP_TASK_SYNTHESIZER = "deep_task_synthesizer"
    EVIDENCE_CRITIC = "evidence_critic"
    AUTO_ORCHESTRATOR = "auto_orchestrator"
    WORKFLOW_DELEGATE = "workflow_delegate"
    DELEGATE_SYNTHESIZER = "delegate_synthesizer"


class ToolName(str, Enum):
    GET_THREAD_SHAPE = "get_thread_shape"
    SEARCH_KNOWLEDGE = "search_knowledge"
    INSPECT_DOCUMENT = "inspect_document"
    READ_CONTEXT = "read_context"
    SEARCH_THREAD_CONVERSATION_HISTORY = "search_thread_conversation_history"
    SEARCH_DURABLE_MEMORY = "search_durable_memory"
    SEARCH_THREAD_EVENTS = "search_thread_events"
    SEARCH_WEB = "search_web"
    BROWSER_NAVIGATE = "browser_navigate"
    BROWSER_SNAPSHOT = "browser_snapshot"
    BROWSER_ACT = "browser_act"
    BROWSER_READ = "browser_read"
    BROWSER_SAVE_TO_THREAD = "browser_save_to_thread"
    WIKIPEDIA = "wikipedia"
    WIKIDATA = "wikidata"
    ARXIV = "arxiv"
    PUB_MED = "pub_med"
    PUBMED = "pubmed"
    SEMANTIC_SCHOLAR_LEGACY = "semanticscholar"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    STACK_EXCHANGE = "stack_exchange"
    YAHOO_FINANCE_NEWS = "yahoo_finance_news"
    ASK_FOR_CLARIFICATION = "ask_for_clarification"
    PUBLISH_CANVAS = "research_canvas"


class GraphSentinel(str, Enum):
    START = "START"
    END = "END"


class NodeCategory(str, Enum):
    CONTEXT = "context"
    CONTROL = "control"
    RETRIEVAL = "retrieval"
    THREAD_CONVERSATION_HISTORY = "thread_conversation_history"
    DURABLE_MEMORY = "durable_memory"
    THREAD_EVENTS = "thread_events"
    WEB = "web"
    BROWSER = "browser"
    ANSWER = "answer"
    HUMAN_REVIEW = "human_review"
    EXTERNAL_RESEARCH = "external_research"
    LONG_RUNNING_TASK = "long_running_task"


class EvidenceKind(str, Enum):
    DOCUMENT = "document"
    THREAD_CONVERSATION_HISTORY = "thread_conversation_history"
    DURABLE_MEMORY = "durable_memory"
    THREAD_EVENTS = "thread_events"
    WEB = "web"


class NodeCapability(str, Enum):
    CONTEXT_PREFETCH = "context.prefetch"
    ROUTE_INTENT = "route.intent"
    CLARIFY = "clarify"
    PLAN_EXECUTION = "plan.execution"
    PLAN_REPLAN = "plan.replan"
    RETRIEVAL_DOCUMENT = "retrieval.document"
    RETRIEVAL_THREAD_CONVERSATION_HISTORY = "retrieval.thread_conversation_history"
    RETRIEVAL_DURABLE_MEMORY = "retrieval.durable_memory"
    RETRIEVAL_THREAD_EVENTS = "retrieval.thread_events"
    RETRIEVAL_WEB = "retrieval.web"
    EXTERNAL_RESEARCH = "external_research"
    EVALUATE_EVIDENCE = "evaluate.evidence"
    ANSWER_DIRECT = "answer.direct"
    ANSWER_SYNTHESIZE = "answer.synthesize"
    ANSWER_FINAL = "answer.final"
    HITL_INTERRUPT = "hitl.interrupt"
    PARALLEL_DISPATCH = "parallel.dispatch"
    PARALLEL_AGGREGATE = "parallel.aggregate"
    SERIAL_DISPATCH = "serial.dispatch"
    EVALUATE_ANSWER = "evaluate.answer"
    REVISE_ANSWER = "answer.revise"
    GRADE_RETRIEVAL = "evaluate.retrieval_quality"
    VERIFY_GROUNDED_ANSWER = "evaluate.answer_grounding"
    TASK_PLAN = "task.plan"
    TASK_SCHEDULE = "task.schedule"
    TASK_DELEGATE = "task.delegate"
    TASK_AGGREGATE = "task.aggregate"
    CONTEXT_COMPACT = "context.compact"
    TASK_CONTROL = "task.control"
    TASK_SYNTHESIZE = "task.synthesize"
    EVIDENCE_CRITIQUE = "evidence.critique"


class ContextPolicyMode(str, Enum):
    PREFETCH = "prefetch"
    ROUTE = "route"
    PLAN = "plan"
    APPEND_EVIDENCE = "append_evidence"
    EVALUATE_EVIDENCE = "evaluate_evidence"
    ASSEMBLE_ANSWER = "assemble_answer"
    FINALIZE = "finalize"
    INTERRUPT = "interrupt"


class ContextBudget(str, Enum):
    REQUEST = "request"
    BOUNDED = "bounded"
    BOUNDED_PREFETCH = "bounded_prefetch"
    TOOL_QUERY = "tool_query"
    EVIDENCE_PACKET = "evidence_packet"
    BOUNDED_EVIDENCE = "bounded_evidence"
    BOUNDED_SUMMARY = "bounded_summary"
    DECISION = "decision"
    ANSWER = "answer"


class TraceSpanKind(str, Enum):
    CONTEXT = "context"
    CONTROL = "control"
    TOOL_WORKER = "tool_worker"
    ANSWER = "answer"
    HUMAN_REVIEW = "human_review"


class TracePayloadMode(str, Enum):
    BOUNDED = "bounded"


class NodeEventStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    INTERRUPTED = "interrupted"


class TraceStatus(str, Enum):
    ERROR = "error"


class DebugGraphNodeStatus(str, Enum):
    ACTIVE = "active"
    PLANNED = "planned"
    INACTIVE = "inactive"
    ERROR = "error"


class PromptProfile(str, Enum):
    ROUTER = "router"
    PLANNER = "planner"
    EVALUATOR_REPLANNER = "evaluator_replanner"
    CORRECTIVE_SELF_RAG = "corrective_self_rag"
    AUTO = "auto"


class AgentCheckpointerMode(str, Enum):
    MEMORY = "memory"
    POSTGRES = "postgres"


class WorkflowRuntimeKind(str, Enum):
    COMPILED_RAG = "compiled_rag"


class EvidenceCompressionMode(str, Enum):
    NONE = "none"
    COMPACT = "compact"


class PlannerRiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ToolContractId(str, Enum):
    THREAD_SHAPE = "thread_shape"
    DOCUMENT_SEARCH_KNOWLEDGE = "document_search_knowledge"
    DOCUMENT_INSPECTION = "document_inspection"
    DOCUMENT_PDF_PAGE_VIEW = "document_pdf_page_view"
    DOCUMENT_CONTEXT = "document_context"
    THREAD_CONVERSATION_HISTORY = "thread_conversation_history"
    DURABLE_MEMORY = "durable_memory"
    THREAD_EVENTS = "thread_events"
    LIVE_WEB_RECON = "live_web_recon"
    BROWSER_NAVIGATE = "browser_navigate"
    BROWSER_SNAPSHOT = "browser_snapshot"
    BROWSER_ACT = "browser_act"
    BROWSER_READ = "browser_read"
    BROWSER_SAVE_TO_THREAD = "browser_save_to_thread"
    WIKIPEDIA_REFERENCE = "wikipedia_reference"
    WIKIDATA_REFERENCE = "wikidata_reference"
    ARXIV_RESEARCH = "arxiv_research"
    PUBMED_RESEARCH = "pubmed_research"
    SEMANTIC_SCHOLAR_RESEARCH = "semantic_scholar_research"
    STACKEXCHANGE_REFERENCE = "stackexchange_reference"
    YAHOO_FINANCE_NEWS = "yahoo_finance_news"
    CLARIFY_INTENT = "clarify_intent"
    RESEARCH_CANVAS_PUBLISH = "research_canvas_publish"


ROUTER_ROUTES = {route.value for route in RouterRoute}
PLANNER_ROUTES = {route.value for route in PlannerRoute}
EVALUATOR_ROUTES = {route.value for route in EvaluatorRoute}
ANSWER_QUALITY_ROUTES = {route.value for route in AnswerQualityRoute}
CORRECTIVE_RETRIEVAL_ROUTES = {route.value for route in CorrectiveRetrievalRoute}
GROUNDED_ANSWER_ROUTES = {route.value for route in GroundedAnswerRoute}
AUTO_ORCHESTRATOR_ROUTES = frozenset(route.value for route in AutoOrchestratorRoute)
HITL_ACTIONS = {action.value for action in AgentRunResumeAction}
RESUME_ACTIONS = {
    AgentRunResumeAction.APPROVE.value,
    AgentRunResumeAction.APPROVE_FOR_SCOPE.value,
    AgentRunResumeAction.APPROVE_SELECTED.value,
    AgentRunResumeAction.EDIT.value,
    AgentRunResumeAction.CONTINUE_WITHOUT.value,
}
HITL_PHASES = {phase.value for phase in HitlPhase}
HITL_MODES = {mode.value for mode in HitlMode}
HITL_SELECTION_MODES = {mode.value for mode in HitlSelectionMode}
TERMINAL_INTERRUPT_STATUSES = {
    InterruptStatus.RESUMED.value,
    InterruptStatus.REJECTED.value,
    InterruptStatus.EXPIRED.value,
}
