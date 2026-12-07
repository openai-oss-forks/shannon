import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { AssistantMessageEventStream } from '@earendil-works/pi-ai';
import { ModelRuntime, SessionManager } from '@earendil-works/pi-coding-agent';
import { runPiPrompt } from '../dist/ai/pi/pi-executor.js';

const model = {
  id: 'offline', name: 'offline', api: 'openai-responses', baseUrl: 'https://offline.invalid',
  reasoning: false, input: ['text'], contextWindow: 400_000, maxTokens: 16_384,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
};
const usage = { input: 100, output: 5, totalTokens: 105, cacheRead: 0, cacheWrite: 0, cost: { ...model.cost, total: 0 } };
const message = (text, stopReason = 'stop') => ({
  role: 'assistant', model: model.id, api: model.api, provider: 'offline-test',
  timestamp: 1, usage, stopReason, content: text ? [{ type: 'text', text }] : [],
});

// Drive Shannon's real executor through Pi's automatic overflow and checkpoint paths.
// Only the provider and the in-memory session's starting history are fixtures.
async function runOverflow(t, summary, continuation = message('Continued after recovery.')) {
  const cwd = await mkdtemp(join(tmpdir(), 'shannon-overflow-'));
  t.after(() => rm(cwd, { recursive: true, force: true }));
  const previousEnv = process.env;
  process.env = { ...previousEnv, PI_CODING_AGENT_DIR: cwd, SHANNON_AI_MODEL: 'offline-test:offline' };
  t.after(() => { process.env = previousEnv; });
  const fetch = t.mock.method(globalThis, 'fetch', () => { throw new Error('Unexpected network request'); });
  const runtime = await ModelRuntime.create({
    modelsPath: null, modelsStorePath: join(cwd, 'models'), refreshOnCreate: false, allowModelNetwork: false,
    credentials: { read: async () => undefined, list: async () => [], modify: async () => {}, delete: async () => {} },
  });
  const calls = [];
  runtime.registerProvider('offline-test', {
    api: model.api, baseUrl: model.baseUrl, apiKey: 'fixture', models: [model],
    streamSimple(_model, _context, options) {
      const isSummary = options.cacheRetention === 'none';
      let response = summary;
      if (!isSummary) {
        response = calls.length === 0
          ? { ...message('', 'error'), errorMessage: 'maximum context length exceeded' }
          : continuation;
      }
      calls.push(isSummary ? 'summary' : 'turn');
      const stream = new AssistantMessageEventStream();
      if (response.stopReason === 'error' || response.stopReason === 'aborted') {
        stream.push({ type: 'error', reason: response.stopReason, error: response });
      } else {
        stream.push({ type: 'done', reason: response.stopReason, message: response });
      }
      stream.end();
      return stream;
    },
  });
  t.mock.method(ModelRuntime, 'create', async () => runtime);

  const manager = SessionManager.inMemory(cwd);
  for (const text of ['Earlier history '.repeat(10_000), 'Recent history '.repeat(10_000)]) {
    manager.appendMessage({ role: 'user', content: text, timestamp: 1 });
    manager.appendMessage(message('Recorded.'));
  }
  t.mock.method(SessionManager, 'inMemory', () => manager);
  const result = await runPiPrompt('Continue.', cwd, '', 'Overflow fixture', null, null, { info() {}, warn() {}, error() {} });
  assert.equal(fetch.mock.callCount(), 0);
  return { result, calls, checkpoints: manager.getEntries().filter(entry => entry.type === 'compaction') };
}

for (const [label, summary] of [
  ['provider abort', message('', 'aborted')],
  ['provider abort with partial text', message('Partial summary', 'aborted')],
  ['empty summary', message('  ')],
  ['truncated summary', message('Partial summary', 'length')],
  ['over-budget summary', { ...message('Summary'), usage: { ...usage, output: 13_108, totalTokens: 13_208 } }],
  ['tool-use stop', message('Partial summary', 'toolUse')],
  ['deferred response with partial text', message('Partial summary', 'deferred')],
  ['provider error', { ...message('', 'error'), errorMessage: 'Permanent summary failure' }],
]) {
  test(`overflow recovery rejects ${label} before saving a checkpoint or resuming`, async t => {
    const { result, calls, checkpoints } = await runOverflow(t, summary);
    assert.equal(result.success, false);
    assert.deepEqual(checkpoints, []);
    assert.deepEqual(calls, ['turn', 'summary']);
  });
}

test('a complete overflow summary saves a checkpoint and clears the recovered error', async t => {
  const { result, calls, checkpoints } = await runOverflow(t, message('Complete summary.'));
  assert.equal(result.success, true, result.error);
  assert.equal(result.result, 'Continued after recovery.');
  assert.equal(checkpoints.length, 1);
  assert.match(checkpoints[0].summary, /Complete summary\./);
  assert.deepEqual(calls, ['turn', 'summary', 'turn']);
});

for (const continuation of [
  message('', 'aborted'),
  { ...message('', 'error'), errorMessage: 'Permanent continuation failure' },
]) {
  test(`a valid checkpoint preserves a subsequent ${continuation.stopReason} outcome`, async t => {
    const { result, calls, checkpoints } = await runOverflow(t, message('Complete summary.'), continuation);
    assert.equal(result.success, false);
    assert.equal(checkpoints.length, 1);
    assert.deepEqual(calls, ['turn', 'summary', 'turn']);
  });
}
