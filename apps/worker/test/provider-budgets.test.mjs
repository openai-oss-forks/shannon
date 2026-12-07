import assert from 'node:assert/strict';
import { test } from 'node:test';
import { isContextOverflow } from '@earendil-works/pi-ai';
import { streamSimple as streamAnthropic } from '@earendil-works/pi-ai/api/anthropic-messages';
import { streamSimple as streamResponses } from '@earendil-works/pi-ai/api/openai-responses';
import { streamSimple as streamPiMessages } from '@earendil-works/pi-ai/api/pi-messages';
import { budgetProviderPayload, resolveSessionBudget } from '../dist/ai/pi/session-budgets.js';

const model = {
  id: 'fixture', name: 'Fixture', provider: 'fixture', api: 'pi-messages',
  baseUrl: 'https://fixture.invalid', reasoning: true, input: ['text'],
  contextWindow: 200_000, maxTokens: 64_000,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
};
const budget = resolveSessionBudget(model, {});
const context = { messages: [{ role: 'user', content: 'Summarize the prior work.', timestamp: 1 }] };

test('Pi Messages rejects oversized nested messages and tools before fetch', async () => {
  const oversized = 'x'.repeat(4 * budget.inputLimitTokens);
  for (const input of [
    { messages: [{ role: 'user', content: oversized, timestamp: 1 }] },
    { ...context, tools: [{ name: 'read', description: 'Read', parameters: { type: 'string', description: oversized } }] },
  ]) {
    let calls = 0;
    const stream = streamPiMessages(model, input, {
      apiKey: 'fixture',
      onPayload: (payload) => budgetProviderPayload(payload, model, budget),
      fetch: async () => { calls++; throw new Error('unexpected request'); },
    });
    const response = await stream.result();
    assert.match(response.errorMessage, /SHANNON_INPUT_BUDGET_EXCEEDED/);
    assert.ok(isContextOverflow(response, model.contextWindow), 'Pi can compact and retry oversized input');
    assert.equal(calls, 0);
  }
});

test('Anthropic fixed thinking fits within the total summary cap on the wire', async () => {
  const selected = { ...model, api: 'anthropic-messages' };
  let wire;
  const limit = 8192;
  const stream = streamAnthropic(selected, context, {
    apiKey: 'fixture', maxTokens: limit, reasoning: 'high', maxRetries: 0,
    onPayload: (payload) => budgetProviderPayload(payload, selected, budget, limit),
    fetch: async (request, init) => {
      wire = JSON.parse(init?.body ?? await request.text());
      return new Response('{}', { status: 400 });
    },
  });
  await stream.result();
  assert.equal(wire.max_tokens, limit);
  assert.equal(wire.thinking.type, 'enabled');
  assert.equal(wire.thinking.budget_tokens, limit - 1024);
});

test('summary caps use the field chosen by each pinned Pi serializer', async (t) => {
  // Codex Responses has its own serializer test (including its OAuth request envelope).
  for (const [api, capOf, extra] of [
    ['pi-messages', (p) => p.options.maxTokens],
    ['openai-responses', (p) => p.max_output_tokens],
    ['azure-openai-responses', (p) => p.max_output_tokens],
    ['openai-completions', (p) => p.max_completion_tokens, { compat: { maxTokensField: 'max_completion_tokens' } }],
    ['openai-completions', (p) => p.max_tokens, { compat: { maxTokensField: 'max_tokens' } }],
    ['mistral-conversations', (p) => p.maxTokens],
    ['google-generative-ai', (p) => p.config.maxOutputTokens],
    ['google-vertex', (p) => p.config.maxOutputTokens],
    ['bedrock-converse-stream', (p) => p.inferenceConfig.maxTokens, { id: 'anthropic.claude-fixture' }],
    ['anthropic-messages', (p) => p.max_tokens, { compat: { forceAdaptiveThinking: true } }],
  ]) {
    await t.test(api, async () => {
      const { streamSimple } = await import(`@earendil-works/pi-ai/api/${api}`);
      const selected = { ...model, api, ...extra };
      let before;
      let capped;
      const options = {
        apiKey: 'fixture', maxTokens: 8192, reasoning: 'high', maxRetries: 0, env: {},
        onPayload: (payload) => {
          before = payload;
          capped = budgetProviderPayload(payload, selected, budget, 4096);
          throw new Error('captured before dispatch');
        },
      };
      const response = await streamSimple(selected, context, options).result();
      assert.match(response.errorMessage, /captured before dispatch/);
      assert(capOf(before) >= 8192);
      assert.equal(capOf(capped), 4096);
      assert.equal(capOf(budgetProviderPayload(capped, selected, budget, 8192)), 4096);
      if (api === 'bedrock-converse-stream') assert.equal(capped.additionalModelRequestFields.thinking.budget_tokens, 3072);
      if (api === 'anthropic-messages') assert.deepEqual(capped.thinking, before.thinking);
    });
  }
});

test('an impossible Claude thinking budget fails before dispatch', () => {
  assert.throws(() => budgetProviderPayload(
    { thinking: { type: 'enabled', budget_tokens: 16384 } }, { ...model, api: 'anthropic-messages' }, budget, 1024,
  ), /too small for enabled Claude thinking/);
});

test('Responses preserves the omitted cap for Sign in with ChatGPT and incompatible gateways', async () => {
  for (const overrides of [
    { provider: 'openai', baseUrl: 'https://api.openai.com/v1' },
    { compat: { supportsMaxOutputTokens: false } },
  ]) {
    const selected = { ...model, api: 'openai-responses', ...overrides };
    let body;
    const result = await streamResponses(selected, context, {
      apiKey: 'fixture', maxTokens: 8192, maxRetries: 0,
      onPayload: (payload) => {
        body = budgetProviderPayload(payload, selected, budget, 4096);
        throw new Error('captured before dispatch');
      },
    }).result();
    assert.match(result.errorMessage, /captured before dispatch/);
    assert.equal('max_output_tokens' in body, false);
  }
});

test('a Codex gateway can opt out of the serialized summary cap', () => {
  const selected = { ...model, api: 'openai-codex-responses', compat: { supportsMaxOutputTokens: false } };
  const payload = { input: [] };
  assert.equal(budgetProviderPayload(payload, selected, budget, 4096), payload);
});

test('reject ambiguous or invalid output caps supplied by a prior hook', () => {
  const selected = { ...model, api: 'openai-completions' };
  assert.throws(() => budgetProviderPayload(
    { max_tokens: 1024, max_completion_tokens: 8192 }, selected, budget, 4096,
  ), /both token limit fields/);
  assert.throws(() => budgetProviderPayload({ max_tokens: 0 }, selected, budget, 4096), /positive integer/);
});
