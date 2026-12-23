export type AgentTaskContractError = {
  code: 'task_configuration_invalid';
  message: string;
  missing_fields?: string[];
};

const WEB_SEARCH_MODES = new Set(['off', 'ask', 'on']);
const BROWSER_ACCESS_MODES = new Set(['off', 'ask', 'on']);
const PACKING_RATIO_KEYS = [
  'usable_ratio',
  'recent_ratio',
  'semantic_ratio',
  'durable_memory_ratio',
  'document_ratio',
  'memory_expanded_ratio',
] as const;

function isOpenUnitRatio(value: unknown): boolean {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 && value <= 1;
}

function validateContextBudget(budget: unknown): string[] {
  if (budget == null) return [];
  if (typeof budget !== 'object' || budget === null) return ['configuration.context_budget'];
  const missing: string[] = [];
  const record = budget as Record<string, unknown>;
  for (const key of PACKING_RATIO_KEYS) {
    if (!isOpenUnitRatio(record[key])) missing.push(`configuration.context_budget.${key}`);
  }
  if (missing.length) return missing;
  const sliceSum = PACKING_RATIO_KEYS
    .filter((key) => key !== 'usable_ratio')
    .reduce((sum, key) => sum + Number(record[key] || 0), 0);
  if (sliceSum > 1) missing.push('configuration.context_budget.prefetch_slice_sum');
  return missing;
}

export function validateAgentTaskContract(task: {
  id?: string;
  thread_id?: string;
  workflow_id?: string;
  objective?: string;
  status?: string;
  version?: number;
  configuration?: Record<string, unknown> | null;
}): AgentTaskContractError | null {
  const missingFields: string[] = [];
  for (const field of ['id', 'thread_id', 'workflow_id', 'objective', 'status'] as const) {
    const value = task[field];
    if (value == null || (typeof value === 'string' && !value.trim())) missingFields.push(field);
  }
  const version = task.version;
  if (typeof version !== 'number' || !Number.isInteger(version) || version < 1) {
    missingFields.push('version');
  }
  const config = task.configuration;
  if (config == null || typeof config !== 'object') {
    missingFields.push('configuration');
  } else {
    const llmModel = String(config.llm_model || '').trim();
    if (!llmModel) missingFields.push('configuration.llm_model');
    const contextWindow = config.context_window;
    if (typeof contextWindow !== 'number' || !Number.isInteger(contextWindow) || contextWindow < 2048) {
      missingFields.push('configuration.context_window');
    }
    const webMode = String(config.web_search_mode || '').trim();
    if (!WEB_SEARCH_MODES.has(webMode)) missingFields.push('configuration.web_search_mode');
    const browserMode = String(config.browser_access_mode || '').trim();
    if (!BROWSER_ACCESS_MODES.has(browserMode)) missingFields.push('configuration.browser_access_mode');
    if (config.context_budget != null) {
      missingFields.push(...validateContextBudget(config.context_budget));
    }
  }
  if (!missingFields.length) return null;
  return {
    code: 'task_configuration_invalid',
    message: 'This Deep Research task has invalid or missing configuration.',
    missing_fields: [...new Set(missingFields)],
  };
}

export function isAgentTaskContractInvalid(task: {
  contract_status?: 'invalid' | null;
  configuration?: Record<string, unknown> | null;
  id?: string;
  thread_id?: string;
  workflow_id?: string;
  objective?: string;
  status?: string;
  version?: number;
}): boolean {
  if (task.contract_status === 'invalid') return true;
  return validateAgentTaskContract(task) !== null;
}