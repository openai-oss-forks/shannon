import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { AssistantMessageEventStream } from '@earendil-works/pi-ai';
import { getBuiltinModels, getBuiltinProviders } from '@earendil-works/pi-ai/providers/all';
import { streamSimple as streamCodex } from '@earendil-works/pi-ai/api/openai-codex-responses';
import { compact, DefaultResourceLoader, generateSummaryWithUsage, ModelRuntime, SessionManager, shouldCompact } from '@earendil-works/pi-coding-agent';
import {
  budgetProviderPayload,
  createBudgetedAgentSession,
  createSessionSettings,
  estimateSerializedInputTokens,
  installSessionBudget,
  resolveSessionBudget,
  sessionBudgetExtension,
} from '../dist/ai/pi/session-budgets.js';

// Synthetic descriptor for exercising compaction without a live provider.
const model = {
  id: 'offline-model', name: 'offline-model', provider: 'openai-codex', api: 'openai-codex-responses',
  baseUrl: 'https://offline.invalid', reasoning: true, input: ['text'],
  contextWindow: 400_000, maxTokens: 128_000,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
};
const budget = resolveSessionBudget(model, {});
const zeroCost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 };
const usage = { input: 100, output: 5, cacheRead: 0, cacheWrite: 0, totalTokens: 105, cost: zeroCost };
const message = (stopReason = 'stop') => ({
  role: 'assistant', api: model.api, provider: model.provider, model: model.id,
  content: [{ type: 'text', text: 'Complete offline summary.' }], stopReason, usage, timestamp: 1,
});

function fakeSession(stream) {
  return { agent: { streamFunction: stream } };
}

function applySummaryHook(preparation = { isSplitTurn: false }) {
  let hook;
  sessionBudgetExtension({ on(event, fn) { assert.equal(event, 'session_before_compact'); hook = fn; } });
  const { signal } = new AbortController();
  hook({ preparation, signal });
  return signal;
}

test('descriptor input limit, headroom, and summary budgets are independent', () => {
  assert.deepEqual(budget, {
    contextWindow: 400_000, inputLimitTokens: 400_000, inputLimitSource: 'model-context-window',
    inputHeadroomTokens: 65_536, triggerTokens: 334_464, reserveTokens: 65_536,
    keepRecentTokens: 20_000, summaryMaxOutputTokens: 13_107,
    summaryPrefixMaxOutputTokens: 8_192, serializationHeadroomTokens: 4_096,
  });
  const native = resolveSessionBudget({ ...model, contextWindow: 372_000 }, {});
  assert.equal(native.inputLimitTokens, 372_000);
  assert.equal(native.triggerTokens, 306_464);
  assert.equal(native.summaryMaxOutputTokens, budget.summaryMaxOutputTokens);
});

test('only an explicit override can introduce a lower input cap', () => {
  const override = resolveSessionBudget(model, { SHANNON_AI_INPUT_LIMIT_TOKENS: '280000' });
  assert.equal(override.inputLimitSource, 'explicit-override');
  assert.equal(override.triggerTokens, 214_464);
  assert.equal(override.reserveTokens, 185_536);
  assert.equal(override.summaryMaxOutputTokens, 13_107);
});

test('default summaries respect lower model output limits on both Pi summary paths', () => {
  for (const maxTokens of [4096, 8192]) {
    const descriptor = { contextWindow: 128_000, maxTokens };
    const bounded = resolveSessionBudget(descriptor, {});
    assert.equal(bounded.keepRecentTokens, 20_000);
    assert.equal(bounded.summaryMaxOutputTokens, maxTokens);
    assert.equal(bounded.summaryPrefixMaxOutputTokens, maxTokens);
    assert.throws(() => resolveSessionBudget(descriptor, { SHANNON_AI_SUMMARY_MAX_OUTPUT_TOKENS: String(maxTokens + 1) }));
  }
});

test('small-context defaults leave usable space for input, retained history and summary', () => {
  const descriptor = { contextWindow: 8192, maxTokens: 4096 };
  const small = resolveSessionBudget(descriptor, {});
  assert.equal(small.serializationHeadroomTokens, 512);
  assert.equal(small.triggerTokens, 6144);
  assert.equal(small.keepRecentTokens, 2730);
  assert.equal(small.summaryMaxOutputTokens, 2048);
  assert.equal(small.summaryPrefixMaxOutputTokens, 1280);
  assert.throws(() => resolveSessionBudget(descriptor, { SHANNON_AI_INPUT_HEADROOM_TOKENS: '7000' }));
  assert.throws(() => resolveSessionBudget(descriptor, { SHANNON_AI_SUMMARY_MAX_OUTPUT_TOKENS: '4000' }));
});

test('all built-in Pi model descriptors admit a default session budget', () => {
  for (const provider of getBuiltinProviders()) {
    for (const descriptor of getBuiltinModels(provider)) {
      const resolved = resolveSessionBudget(descriptor, {});
      assert(resolved.summaryMaxOutputTokens > 0);
      if (descriptor.maxTokens > 0) assert(resolved.summaryMaxOutputTokens <= descriptor.maxTokens);
      assert(resolved.triggerTokens > resolved.keepRecentTokens + resolved.summaryMaxOutputTokens);
    }
  }
});

test('reject invalid or incompatible overrides before session startup', () => {
  for (const bad of ['0', '-1', 'NaN', '1.5', '200000junk', '9007199254740992']) {
    assert.throws(() => resolveSessionBudget(model, { SHANNON_AI_INPUT_LIMIT_TOKENS: bad }));
  }
  assert.throws(() => resolveSessionBudget(model, { SHANNON_AI_INPUT_LIMIT_TOKENS: '500000' }));
  assert.throws(() => resolveSessionBudget(model, { SHANNON_AI_INPUT_HEADROOM_TOKENS: '1' }));
  assert.throws(() => resolveSessionBudget(model, { SHANNON_AI_SUMMARY_MAX_OUTPUT_TOKENS: '200000' }));
});

test('native Pi trigger uses the new input headroom at the exact boundary', () => {
  const settings = createSessionSettings(model).getCompactionSettings();
  assert.equal(settings.reserveTokens, 65_536);
  assert.equal(shouldCompact(334_464, model.contextWindow, settings), false);
  assert.equal(shouldCompact(334_465, model.contextWindow, settings), true);
  assert.equal(settings.keepRecentTokens, 20_000);
});

test('real Pi split-turn compaction retains each cap across retries, high effort, and usage', async () => {
  const observed = [];
  const session = fakeSession((_model, _context, options) => {
    observed.push(options);
    const response = observed.length === 1 ? { ...message('error'), errorMessage: 'server_busy' } : message();
    return { result: async () => response };
  });
  installSessionBudget(session, budget);
  const preparation = {
    firstKeptEntryId: 'kept-entry', messagesToSummarize: [{ role: 'user', content: 'History', timestamp: 1 }],
    turnPrefixMessages: [{ role: 'user', content: 'Prefix', timestamp: 2 }], isSplitTurn: true,
    tokensBefore: 334_465, fileOps: { read: new Set(['evidence.txt']), written: new Set(), edited: new Set() },
    settings: { enabled: true, reserveTokens: budget.reserveTokens, keepRecentTokens: 20_000 },
  };
  const signal = applySummaryHook(preparation);
  const result = await compact(preparation, model, 'offline', undefined, undefined, signal, 'high',
    session.agent.streamFunction, undefined, { enabled: true, maxRetries: 1, baseDelayMs: 1 });
  assert.deepEqual(observed.map((o) => o.maxTokens), [13_107, 13_107, 8_192]);
  assert(observed.every((o) => o.reasoning === 'high' && o.cacheRetention === 'none'));
  assert.equal(preparation.settings.reserveTokens, budget.reserveTokens);
  assert.equal(result.usage.output, 10);
  assert.equal(result.usage.input, 200);
  assert.deepEqual(result.details.readFiles, ['evidence.txt']);

  const prefixOnly = { ...preparation, messagesToSummarize: [] };
  await compact(prefixOnly, model, 'offline', undefined, undefined, applySummaryHook(prefixOnly),
    'high', session.agent.streamFunction);
  assert.deepEqual(observed.slice(3).map((o) => o.maxTokens), [8_192]);
});

test('larger input reserve cannot expand a summary request allowance', async () => {
  let captured;
  const session = fakeSession((_model, _context, options) => {
    captured = options;
    return { result: async () => message() };
  });
  installSessionBudget(session, budget);
  await generateSummaryWithUsage([{ role: 'user', content: 'History', timestamp: 1 }], model,
    185_536, 'offline', undefined, applySummaryHook(), undefined, undefined, 'high', session.agent.streamFunction);
  assert.equal(captured.maxTokens, 13_107);
});

test('truncated native summaries fail instead of becoming checkpoints', async () => {
  await assert.rejects(() => generateSummaryWithUsage([{ role: 'user', content: 'History', timestamp: 1 }], model,
    budget.reserveTokens, 'offline', undefined, undefined, undefined, undefined, 'high',
    () => ({ result: async () => message('length') })), /summary is incomplete/);
});

test('normal requests and post-compaction requests retain their original output settings', async () => {
  const captured = [];
  const session = fakeSession((_model, _context, options) => { captured.push(options); return { result: async () => message() }; });
  installSessionBudget(session, budget);
  const signal = applySummaryHook();
  session.agent.streamFunction(model, { messages: [] }, { maxTokens: 80_000, reasoning: 'high' });
  await session.agent.streamFunction(model, { messages: [] }, { signal, reasoning: 'high' });
  session.agent.streamFunction(model, { messages: [] }, { maxTokens: 80_000, reasoning: 'high' });
  assert.deepEqual(captured.map((o) => o.maxTokens), [80_000, 13_107, 80_000]);
  assert(!('max_output_tokens' in await captured[0].onPayload({ input: [] }, model)));
  assert.equal((await captured[1].onPayload({ input: [] }, model)).max_output_tokens, 13_107);
  assert(!('max_output_tokens' in await captured[2].onPayload({ input: [] }, model)));
});

test('composes previous payload hook and rejects large tool results before network dispatch', async () => {
  let options;
  const session = fakeSession((_m, _c, o) => { options = o; return {}; });
  installSessionBudget(session, budget);
  session.agent.streamFunction(model, { messages: [] }, {
    onPayload: (body) => ({ ...body, input: [{ type: 'function_call_output', output: 'x'.repeat(1_600_000) }] }),
  });
  await assert.rejects(() => options.onPayload({ input: [] }, model), /SHANNON_INPUT_BUDGET_EXCEEDED/);
  assert(estimateSerializedInputTokens({ instructions: 'x'.repeat(4000), tools: [{ description: 'x'.repeat(4000) }] }) > 2000);
});

test('serialized-input guard accepts its exact estimate boundary', () => {
  const body = { input: [{ type: 'message', content: 'Offline' }] };
  const estimate = estimateSerializedInputTokens(body);
  assert.equal(budgetProviderPayload(body, model, { ...budget, inputLimitTokens: estimate + 4096 }), body);
  assert.throws(() => budgetProviderPayload(body, model, { ...budget, inputLimitTokens: estimate + 4095 }), /no provider request/i);
});

test('summary cap never expands a provider clamp or overfills the total context', () => {
  assert.equal(budgetProviderPayload({ input: [], max_output_tokens: 1024 }, model, budget, 13107).max_output_tokens, 1024);
  const body = { input: [{ type: 'message', content: 'x'.repeat(390_000 * 4) }] };
  const estimate = estimateSerializedInputTokens(body);
  assert.equal(budgetProviderPayload(body, model, budget, 13107).max_output_tokens, 400_000 - estimate - 4096);
});

test('real native Codex serializer emits an explicit summary cap; no model call', async () => {
  let actual;
  const jwt = `offline.${Buffer.from(JSON.stringify({ 'https://api.openai.com/auth': { chatgpt_account_id: 'offline' } })).toString('base64url')}.offline`;
  const sentinel = 'OFFLINE_PAYLOAD_CAPTURE_STOP';
  const session = fakeSession((m, context, options) => streamCodex(m, context, {
    ...options, apiKey: jwt, transport: 'sse', maxRetries: 0,
    onPayload: async (payload, requestModel) => {
      actual = await options.onPayload(payload, requestModel);
      throw new Error(sentinel); // Called before the transport can send anything.
    },
  }));
  installSessionBudget(session, budget);
  const events = await session.agent.streamFunction(model, { messages: [{ role: 'user', content: 'Offline', timestamp: 1 }] },
    { signal: applySummaryHook(), maxTokens: 8_192, reasoning: 'high' });
  const response = await events.result();
  assert.match(response.errorMessage, new RegExp(sentinel));
  assert.equal(actual.max_output_tokens, 8_192);
  assert.equal(actual.reasoning.effort, 'high');
  assert.equal(actual.model, model.id);
  assert.equal(actual.store, false);
});

test('real Pi session loads the budget hook even with filesystem extensions disabled', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'shannon-budget-test-'));
  let session;
  try {
    const observed = [];
    const runtime = await ModelRuntime.create({
      modelsPath: null, allowModelNetwork: false, refreshOnCreate: false,
      modelsStorePath: join(cwd, 'models'),
      credentials: { read: async () => undefined, list: async () => [], modify: async () => undefined, delete: async () => {} },
    });
    runtime.registerProvider('offline-budgets', {
      api: 'openai-responses', baseUrl: 'https://offline.invalid', apiKey: 'synthetic-offline-value',
      models: [{ ...model, api: 'openai-responses' }],
      streamSimple: (m, context, options) => {
        const stream = new AssistantMessageEventStream();
        (async () => {
          const payload = await options.onPayload({ model: m.id, input: context.messages, max_output_tokens: options.maxTokens }, m);
          observed.push({ options, payload });
          stream.push({ type: 'done', reason: 'stop', message: { ...message(), api: m.api, provider: m.provider } });
          stream.end();
        })().catch((error) => {
          stream.push({ type: 'error', reason: 'error', error: { ...message('error'), errorMessage: String(error) } });
          stream.end();
        });
        return stream;
      },
    });
    const selected = runtime.getModel('offline-budgets', model.id);
    assert(selected);
    const settings = createSessionSettings(selected);
    const loader = new DefaultResourceLoader({
      cwd, agentDir: cwd, settingsManager: settings,
      noExtensions: true, extensionFactories: [sessionBudgetExtension],
      noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
    });
    await loader.reload();
    assert.deepEqual(loader.getExtensions().errors, []);
    const manager = SessionManager.inMemory(cwd);
    manager.appendMessage({ role: 'user', content: 'History '.repeat(20_000), timestamp: 1 });
    manager.appendMessage(message());
    manager.appendMessage({ role: 'user', content: 'Recent history '.repeat(10_000), timestamp: 2 });
    manager.appendMessage({ ...message(), timestamp: 2 });
    manager.appendMessage({ role: 'user', content: 'Continue the scan.', timestamp: 2 });
    ({ session } = await createBudgetedAgentSession({
      cwd, agentDir: cwd, model: selected, thinkingLevel: 'high', modelRuntime: runtime,
      sessionManager: manager, settingsManager: settings, resourceLoader: loader, noTools: 'all',
    }));
    const result = await session.compact();
    assert.equal(observed.length, 1);
    assert.equal(observed[0].options.maxTokens, 13_107);
    assert.equal(observed[0].payload.max_output_tokens, 13_107);
    assert.equal(observed[0].options.reasoning, 'high');
    assert.equal(settings.getCompactionReserveTokens(), 65_536);
    assert.equal(result.usage.output, 5);
    assert.equal(manager.getEntries().filter((entry) => entry.type === 'compaction').length, 1);
  } finally {
    session?.dispose();
    await rm(cwd, { recursive: true, force: true });
  }
});

test('every production session constructor imports the common budgets and wrapper', async () => {
  for (const filename of ['pi-executor.ts', 'task-tool.ts', 'capella-agent-executor.ts', 'task-formation-executor.ts']) {
    const source = await readFile(new URL(`../src/ai/pi/${filename}`, import.meta.url), 'utf8');
    assert.match(source, /createBudgetedAgentSession as createAgentSession/);
    assert.match(source, /createSessionSettings\((selection|config)\.model\)/);
    assert.doesNotMatch(source, /SettingsManager\.inMemory/);
    if (filename !== 'task-tool.ts') assert.match(source, /extensionFactories: \[sessionBudgetExtension\]/);
    else assert.match(source, /const resourceLoader = await config\.createResourceLoader\(\)/);
  }
});
