import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { setMode } from './mode.js';

test('the start command forwards configured budgets by name and respects environment precedence', async (t) => {
  const home = await mkdtemp(path.join(os.tmpdir(), 'shannon-config-'));
  t.after(() => rm(home, { recursive: true, force: true }));
  t.mock.method(os, 'homedir', () => home);
  const originalEnv = process.env;
  t.after(() => {
    process.env = originalEnv;
  });
  process.env = {};
  const { buildEnvFlags, loadEnv } = await import('./env.js');
  setMode('npx');

  const keys = [
    'SHANNON_AI_INPUT_LIMIT_TOKENS',
    'SHANNON_AI_INPUT_HEADROOM_TOKENS',
    'SHANNON_AI_SUMMARY_MAX_OUTPUT_TOKENS',
  ];
  assert.ok(keys.every((key) => !buildEnvFlags().includes(key)));

  const dir = path.join(home, '.shannon');
  await mkdir(dir);
  await writeFile(
    path.join(dir, 'config.toml'),
    [
      '[core]',
      'model = "openai:test"',
      'input_limit_tokens = 160000',
      'input_headroom_tokens = 32768',
      'summary_max_output_tokens = 8192',
      '[openai]',
      'api_key = "fixture"',
    ].join('\n'),
    { mode: 0o600 },
  );
  process.env.SHANNON_AI_INPUT_HEADROOM_TOKENS = '24000';
  loadEnv();
  assert.deepEqual(
    keys.map((key) => process.env[key]),
    ['160000', '24000', '8192'],
  );
  const flags = buildEnvFlags();
  for (const key of keys) assert.equal(flags[flags.indexOf(key) - 1], '-e');
});
