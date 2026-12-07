// SPDX-License-Identifier: AGPL-3.0-only

import type { StreamFn } from '@earendil-works/pi-agent-core';
import type { Api, Model } from '@earendil-works/pi-ai';
import {
  type AgentSession,
  type CreateAgentSessionOptions,
  createAgentSession,
  type ExtensionFactory,
  SettingsManager,
} from '@earendil-works/pi-coding-agent';
import { PI_RETRY_SETTINGS } from './retry-settings.js';

export interface SessionBudget {
  readonly contextWindow: number;
  readonly inputLimitTokens: number;
  readonly inputLimitSource: 'model-context-window' | 'explicit-override';
  readonly inputHeadroomTokens: number;
  readonly triggerTokens: number;
  readonly reserveTokens: number;
  readonly keepRecentTokens: number;
  readonly summaryMaxOutputTokens: number;
  readonly summaryPrefixMaxOutputTokens: number;
  readonly serializationHeadroomTokens: number;
}

function positiveInteger(name: string, value: string | undefined, fallback: number): number {
  if (value === undefined) return fallback;
  if (!/^[1-9]\d*$/.test(value) || !Number.isSafeInteger(Number(value))) {
    throw new Error(`${name} must be a positive safe integer.`);
  }
  return Number(value);
}

/** Resolve once per session. No provider's public input limit is inferred for another route. */
export function resolveSessionBudget(
  model: Pick<Model<Api>, 'contextWindow' | 'maxTokens'>,
  env: NodeJS.ProcessEnv = process.env,
): SessionBudget {
  if (!Number.isSafeInteger(model.contextWindow) || model.contextWindow <= 0) {
    throw new Error('Session budgets require a positive model contextWindow.');
  }
  const quarterWindow = Math.max(1, Math.floor(model.contextWindow / 4));
  const inputLimitTokens = positiveInteger(
    'SHANNON_AI_INPUT_LIMIT_TOKENS',
    env.SHANNON_AI_INPUT_LIMIT_TOKENS,
    model.contextWindow,
  );
  const inputHeadroomTokens = positiveInteger(
    'SHANNON_AI_INPUT_HEADROOM_TOKENS',
    env.SHANNON_AI_INPUT_HEADROOM_TOKENS,
    Math.min(65_536, quarterWindow),
  );
  const requestedSummaryTokens = positiveInteger(
    'SHANNON_AI_SUMMARY_MAX_OUTPUT_TOKENS',
    env.SHANNON_AI_SUMMARY_MAX_OUTPUT_TOKENS,
    Math.min(13_107, quarterWindow),
  );
  const modelOutputLimit = model.maxTokens > 0 ? model.maxTokens : Number.POSITIVE_INFINITY;
  const summaryMaxOutputTokens = Math.min(requestedSummaryTokens, modelOutputLimit);
  const keepRecentTokens = Math.min(20_000, Math.max(1, Math.floor(model.contextWindow / 3)));
  const serializationHeadroomTokens = Math.min(4_096, Math.max(1, Math.floor(model.contextWindow / 16)));
  const triggerTokens = inputLimitTokens - inputHeadroomTokens;
  if (
    inputLimitTokens > model.contextWindow ||
    inputHeadroomTokens < serializationHeadroomTokens ||
    triggerTokens <= keepRecentTokens + summaryMaxOutputTokens ||
    (env.SHANNON_AI_SUMMARY_MAX_OUTPUT_TOKENS !== undefined && requestedSummaryTokens > modelOutputLimit)
  ) {
    throw new Error(
      'Invalid session budgets: input must fit the model context, with room for retained history, summary, and serialization.',
    );
  }
  // Keep the earlier Pi ratio between history and prefix allowances (80% and 50%
  // of the same reserve), including its rounding. The input trigger is independent.
  const prefixTokens = Math.floor(Math.ceil(requestedSummaryTokens / 0.8) / 2);
  return Object.freeze({
    contextWindow: model.contextWindow,
    inputLimitTokens,
    inputLimitSource: env.SHANNON_AI_INPUT_LIMIT_TOKENS === undefined ? 'model-context-window' : 'explicit-override',
    inputHeadroomTokens,
    triggerTokens,
    reserveTokens: model.contextWindow - triggerTokens,
    keepRecentTokens,
    summaryMaxOutputTokens,
    summaryPrefixMaxOutputTokens: Math.min(modelOutputLimit, prefixTokens),
    serializationHeadroomTokens,
  });
}

export function createSessionSettings(model: Model<Api>): SettingsManager {
  const budget = resolveSessionBudget(model);
  return SettingsManager.inMemory({
    retry: PI_RETRY_SETTINGS,
    compaction: { enabled: true, reserveTokens: budget.reserveTokens, keepRecentTokens: budget.keepRecentTokens },
  });
}

// Pi 1.5 passes the preparation's signal to each summary request. A split turn
// may start directly with its prefix, or summarize history first. Scope the
// allowances to that compaction, including retries, across concurrent sessions.
type SummaryPass = 'history' | 'prefix';
const summaryPasses = new WeakMap<AbortSignal, SummaryPass[]>();

export const sessionBudgetExtension: ExtensionFactory = (pi) => {
  pi.on('session_before_compact', ({ preparation, signal }) => {
    const split = preparation.isSplitTurn && preparation.turnPrefixMessages.length > 0;
    const passes: SummaryPass[] = [];
    if (!split || preparation.messagesToSummarize.length > 0) passes.push('history');
    if (split) passes.push('prefix');
    summaryPasses.set(signal, passes);
  });
};

type Payload = Record<string, unknown>;

function isPayload(value: unknown): value is Payload {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Estimate the complete envelope, including nested tool schemas and provider-specific context. */
export function estimateSerializedInputTokens(payload: unknown): number {
  if (!isPayload(payload)) throw new Error('Session input budget requires an object provider payload.');
  return Math.ceil(JSON.stringify(payload).length / 4);
}

function cappedOutput(existing: unknown, limit: number): number {
  if (existing === undefined) return limit;
  if (typeof existing !== 'number' || !Number.isSafeInteger(existing) || existing < 1) {
    throw new Error('Summary output cap requires a positive integer provider limit.');
  }
  return Math.min(existing, limit);
}

/** Budgeted Claude thinking shares the output ceiling and needs at least 1,024 tokens. */
function fitClaudeThinking(fields: Payload, maxTokens: number): Payload {
  const thinking = fields.thinking;
  if (!isPayload(thinking) || thinking.type !== 'enabled') return fields;
  if (maxTokens <= 1024) throw new Error('Summary output cap is too small for enabled Claude thinking.');
  // Keep Pi's 1,024-token allowance for the written answer where possible.
  const budgetTokens = cappedOutput(thinking.budget_tokens, Math.max(1024, maxTokens - 1024));
  return { ...fields, thinking: { ...thinking, budget_tokens: budgetTokens } };
}

/** Apply the cap after Pi's serializer and existing payload hooks have selected the wire fields. */
function capSummaryPayload(body: Payload, model: Model<Api>, limit: number): Payload {
  switch (model.api) {
    case 'openai-responses':
    case 'azure-openai-responses':
      // Pi omits this field for Sign in with ChatGPT and gateways that reject it.
      if (body.max_output_tokens === undefined) return body;
      return { ...body, max_output_tokens: cappedOutput(body.max_output_tokens, limit) };
    case 'openai-codex-responses': {
      // This serializer always omits the field, including on endpoints that accept it.
      if (model.compat && 'supportsMaxOutputTokens' in model.compat && model.compat.supportsMaxOutputTokens === false) {
        return body;
      }
      return { ...body, max_output_tokens: cappedOutput(body.max_output_tokens, limit) };
    }
    case 'openai-completions': {
      // Pi selects one of the two fields from the endpoint's compatibility settings.
      if ('max_tokens' in body && 'max_completion_tokens' in body) {
        throw new Error('Ambiguous Chat Completions output cap: both token limit fields were set.');
      }
      if ('max_tokens' in body) return { ...body, max_tokens: cappedOutput(body.max_tokens, limit) };
      return { ...body, max_completion_tokens: cappedOutput(body.max_completion_tokens, limit) };
    }
    case 'anthropic-messages': {
      const maxTokens = cappedOutput(body.max_tokens, limit);
      return { ...fitClaudeThinking(body, maxTokens), max_tokens: maxTokens };
    }
    case 'bedrock-converse-stream': {
      const config = isPayload(body.inferenceConfig) ? body.inferenceConfig : {};
      const maxTokens = cappedOutput(config.maxTokens, limit);
      const fields = body.additionalModelRequestFields;
      return {
        ...body,
        inferenceConfig: { ...config, maxTokens },
        ...(isPayload(fields) && { additionalModelRequestFields: fitClaudeThinking(fields, maxTokens) }),
      };
    }
    case 'pi-messages': {
      const options = isPayload(body.options) ? body.options : {};
      return { ...body, options: { ...options, maxTokens: cappedOutput(options.maxTokens, limit) } };
    }
    case 'google-generative-ai':
    case 'google-vertex': {
      const config = isPayload(body.config) ? body.config : {};
      return { ...body, config: { ...config, maxOutputTokens: cappedOutput(config.maxOutputTokens, limit) } };
    }
    case 'mistral-conversations':
      return { ...body, maxTokens: cappedOutput(body.maxTokens, limit) };
    default:
      throw new Error(`No summary output cap is defined for Pi API ${model.api}.`);
  }
}

export function budgetProviderPayload(
  payload: unknown,
  model: Model<Api>,
  budget: SessionBudget,
  summaryMaxTokens?: number,
): unknown {
  const estimatedInput = estimateSerializedInputTokens(payload);
  if (estimatedInput > budget.inputLimitTokens - budget.serializationHeadroomTokens) {
    throw new Error(
      `SHANNON_INPUT_BUDGET_EXCEEDED: serialized input estimate ${estimatedInput} exceeds the available context size of ${budget.inputLimitTokens - budget.serializationHeadroomTokens} tokens. No provider request was sent.`,
    );
  }
  if (summaryMaxTokens === undefined) return payload;
  const availableOutput = model.contextWindow - estimatedInput - budget.serializationHeadroomTokens;
  if (availableOutput < 1) throw new Error('Session input budget leaves no room for summary output.');
  return capSummaryPayload(payload as Payload, model, Math.min(summaryMaxTokens, availableOutput));
}

async function checkSummaryResult(stream: ReturnType<StreamFn>, passes: SummaryPass[], maxTokens: number) {
  // Pi consumes result() for both history and split-turn summaries. Reject an
  // unusable response here, before Pi adds file lists and persists a checkpoint.
  const events = await stream;
  const response = await events.result();
  // Pi handles provider failures and truncated responses, including its native retry policy.
  if (response.stopReason === 'error' || response.stopReason === 'length') return events;
  if (response.stopReason !== 'stop') throw new Error(`Summary generation ended with ${response.stopReason}.`);
  if (!response.content.some((block) => block.type === 'text' && block.text.trim())) {
    throw new Error('Summary generation returned no text.');
  }
  if (response.usage.output > maxTokens) {
    throw new Error(`Summary used ${response.usage.output} output tokens, exceeding its ${maxTokens}-token cap.`);
  }
  passes.shift();
  return events;
}

export function installSessionBudget(session: Pick<AgentSession, 'agent'>, budget: SessionBudget): void {
  const stream = session.agent.streamFunction;
  session.agent.streamFunction = (model, context, options) => {
    const passes = options?.signal && summaryPasses.get(options.signal);
    const allowance = passes?.[0] === 'prefix' ? budget.summaryPrefixMaxOutputTokens : budget.summaryMaxOutputTokens;
    const summaryMaxTokens = passes?.length ? Math.min(options?.maxTokens ?? allowance, allowance) : undefined;
    const events = stream(model, context, {
      ...options,
      ...(summaryMaxTokens === undefined ? {} : { maxTokens: summaryMaxTokens }),
      onPayload: async (payload, requestModel) => {
        const replacement = await options?.onPayload?.(payload, requestModel);
        return budgetProviderPayload(
          replacement === undefined ? payload : replacement,
          requestModel,
          budget,
          summaryMaxTokens,
        );
      },
    });
    return passes && summaryMaxTokens !== undefined ? checkSummaryResult(events, passes, summaryMaxTokens) : events;
  };
}

/** All four Shannon session constructors go through this wrapper before their first prompt. */
export async function createBudgetedAgentSession(options: CreateAgentSessionOptions) {
  if (!options.model) throw new Error('Budgeted sessions require an explicitly selected model.');
  const budget = resolveSessionBudget(options.model);
  const result = await createAgentSession(options);
  installSessionBudget(result.session, budget);
  return result;
}
