# Session budgets

Shannon reserves room for recent messages when Pi compacts a long session. The input headroom determines when compaction starts. A separate output limit determines how long the summary can be. These settings apply to the parent session, delegated tasks, task formation and Capella.

| Environment variable | Key in the `[core]` section of `config.toml` | Default |
| --- | --- | --- |
| `SHANNON_AI_INPUT_LIMIT_TOKENS` | `input_limit_tokens` | The selected model’s context window |
| `SHANNON_AI_INPUT_HEADROOM_TOKENS` | `input_headroom_tokens` | 65,536 tokens or a quarter of the context window, whichever is smaller |
| `SHANNON_AI_SUMMARY_MAX_OUTPUT_TOKENS` | `summary_max_output_tokens` | Up to 13,107 tokens for history and 8,192 for a split-turn prefix. The model’s output limit and context window can lower these defaults. |

Set positive whole numbers in the environment or `.env` for source builds. The packaged CLI also accepts integer values in `~/.shannon/config.toml`. Environment variables take precedence. The CLI forwards configured values to the worker at startup.

Pi starts compaction when usage exceeds the input limit minus the input headroom. For example, with a 160,000-token input limit and 32,768 tokens of headroom, the trigger is 127,232. Pi retains up to 20,000 tokens of recent history, capped at a third of the model’s context window. Shannon checks that the configured budgets fit the selected model when it creates the session.

On Pi’s built-in transports, Shannon estimates input size from the serialized request, including tool definitions and results, before dispatch. The estimate uses one token per four JSON characters and keeps a further margin of up to 4,096 tokens, capped at a sixteenth of the context window. Tokenization varies by provider and content. Set an explicit input limit when the endpoint accepts less than the model’s total context window.

Shannon asks the provider to cap each summary and preserves any smaller limit set by the provider. On the Responses API, Pi omits `max_output_tokens` for Sign in with ChatGPT and for endpoints configured with `compat.supportsMaxOutputTokens` set to `false`. For the Codex Responses API, Shannon sends the field by default. If your Codex gateway rejects it, set `"compat": { "supportsMaxOutputTokens": false }` in its [model configuration](ai-providers.md#custom-model-configuration). When the field is omitted, the provider controls generation length and Shannon can enforce the cap only from reported output usage after generation.

A custom Pi stream must invoke the payload hook to apply the request limits. Summary generation fails before dispatch if the hook encounters an unknown API dialect. Before saving a checkpoint, Shannon requires a complete summary with text and checks the reported output against the cap for that summary. An aborted, empty, truncated or over-budget response fails recovery.

Run the offline worker and CLI regression suites with `pnpm --filter @shannon/worker test:budgets` and `pnpm --filter @keygraph/shannon test:budgets`.
