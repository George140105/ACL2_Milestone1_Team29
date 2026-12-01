# Language-model comparison

31 retrieval questions and 5 no-data items per run; same prompts and rows for every model. Correctness is measured against the rows the correct template returned at evaluation time. Correctness and faithfulness are means over answered items; the 'answers_with_' columns and refusal are shares of answers.

## Deployed prompt (v3, few-shot)

| model | prompt | shots | answered | correctness | faithfulness | answers_with_unsupported_numbers | answers_with_unsupported_names | no_data_refusal | banned_words | mean_latency_s | mean_input_tokens | mean_output_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | v3 | few | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 1.527 | 1136.0 | 63.778 |
| gemini-3.5-flash-lite | v3 | few | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 2.876 | 1150.0 | 62.528 |
| openai/gpt-oss-20b | v3 | few | 35/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 3.11 | 1136.286 | 64.514 |
| qwen/qwen3.8-27b | v3 | few | 21/36 | 1.0 | 1.0 | 0.0 | 0.0 |  | 0.0 | 7.837 | 1174.429 | 51.143 |

## Zero-shot vs few-shot (prompt v3)

| model | prompt | shots | answered | correctness | faithfulness | answers_with_unsupported_numbers | answers_with_unsupported_names | no_data_refusal | banned_words | mean_latency_s | mean_input_tokens | mean_output_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | v3 | few | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 2.876 | 1150.0 | 62.528 |
| gemini-3.5-flash-lite | v3 | zero | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 1.437 | 556.0 | 66.25 |
| openai/gpt-oss-120b | v3 | few | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 1.527 | 1136.0 | 63.778 |
| openai/gpt-oss-120b | v3 | zero | 36/36 | 1.0 | 0.975 | 0.028 | 0.028 | 0.8 | 0.0 | 0.839 | 590.0 | 70.528 |
| openai/gpt-oss-20b | v3 | few | 35/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 3.11 | 1136.286 | 64.514 |
| openai/gpt-oss-20b | v3 | zero | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.028 | 0.827 | 590.0 | 70.972 |
| qwen/qwen3.8-27b | v3 | few | 21/36 | 1.0 | 1.0 | 0.0 | 0.0 |  | 0.0 | 7.837 | 1174.429 | 51.143 |
| qwen/qwen3.8-27b | v3 | zero | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 1.117 | 570.528 | 61.556 |

## Before and after: prompt v1 vs v2 vs v3 (few-shot)

| model | prompt | shots | answered | correctness | faithfulness | answers_with_unsupported_numbers | answers_with_unsupported_names | no_data_refusal | banned_words | mean_latency_s | mean_input_tokens | mean_output_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | v1 | few | 36/36 | 0.995 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 3.055 | 1024.278 | 67.25 |
| gemini-3.5-flash-lite | v2 | few | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 3.236 | 1060.278 | 73.75 |
| gemini-3.5-flash-lite | v3 | few | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 2.876 | 1150.0 | 62.528 |
| openai/gpt-oss-120b | v1 | few | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 1.078 | 1011.278 | 69.194 |
| openai/gpt-oss-120b | v2 | few | 36/36 | 0.968 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 1.912 | 1047.278 | 67.167 |
| openai/gpt-oss-120b | v3 | few | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 1.527 | 1136.0 | 63.778 |
| openai/gpt-oss-20b | v1 | few | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 3.019 | 1011.278 | 65.778 |
| openai/gpt-oss-20b | v2 | few | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 3.131 | 1047.278 | 65.639 |
| openai/gpt-oss-20b | v3 | few | 35/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 3.11 | 1136.286 | 64.514 |
| qwen/qwen3.8-27b | v1 | few | 36/36 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 5.4 | 1071.806 | 55.583 |
| qwen/qwen3.8-27b | v2 | few | 36/36 | 1.0 | 0.994 | 0.028 | 0.0 | 1.0 | 0.0 | 7.249 | 1107.806 | 54.722 |
| qwen/qwen3.8-27b | v3 | few | 21/36 | 1.0 | 1.0 | 0.0 | 0.0 |  | 0.0 | 7.837 | 1174.429 | 51.143 |

## Prediction explanations: prompt v1 (before) vs v2 (after)

| model | prompt | explained | answers_with_unsupported_numbers | fidelity_top3 | named_features_not_given | faithfulness | causal_language | mean_latency_s | mean_input_tokens | mean_output_tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | v1 | 20/20 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 3.354 | 588.3 | 200.95 |
| gemini-3.5-flash-lite | v2 | 20/20 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 4.426 | 1166.3 | 173.35 |
| openai/gpt-oss-120b | v1 | 20/20 | 0.0 | 0.983 | 0.0 | 1.0 | 0.05 | 2.197 | 624.9 | 178.25 |
| openai/gpt-oss-120b | v2 | 20/20 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 4.282 | 1173.9 | 173.3 |
| openai/gpt-oss-20b | v1 | 20/20 | 0.05 | 1.0 | 0.0 | 0.994 | 0.2 | 1.745 | 624.9 | 198.15 |
| openai/gpt-oss-20b | v2 | 20/20 | 0.0 | 0.983 | 0.0 | 1.0 | 0.0 | 4.816 | 1173.9 | 184.85 |
| qwen/qwen3.8-27b | v1 | 20/20 | 0.05 | 1.0 | 0.0 | 0.992 | 0.0 | 2.647 | 606.45 | 174.5 |
| qwen/qwen3.8-27b | v2 | 20/20 | 0.0 | 1.0 | 0.0 | 1.0 | 0.05 | 5.964 | 1202.45 | 167.45 |
