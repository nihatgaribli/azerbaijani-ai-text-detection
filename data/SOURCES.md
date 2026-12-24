# Sources

## Text

| Source | Use | Licence |
|---|---|---|
| [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), `azj_Latn`, train files, revision `af9c13333eb981300149d5ca60a8e9d659b276b9` | All human passages; every record carries its crawl date | ODC-By for the corpus; the pages belong to their authors |

## Models that wrote the machine passages

Called on 23 and 24 December 2026 through Kaggle's Model Proxy, default settings, one user message.

| Name in the files | Provider | In training |
|---|---|---|
| `anthropic/claude-sonnet-5@default` | Anthropic | no |
| `google/gemini-3-flash-preview` | Google | no |
| `google/gemini-3.1-flash-lite-preview` | Google | yes |
| `openai/gpt-5.4-nano-2026-03-17` | OpenAI | yes |
| `openai/gpt-oss-120b` | OpenAI, open weights | yes |

The providers do not claim the outputs, and we found no rule against publishing them, but their terms limit what may be done with them. As read on 24 December 2026:

| Provider | Limit | Source |
|---|---|---|
| Anthropic | No training of an AI model on outputs without its prior authorization. No exception for classifiers is stated. | [Usage Policy](https://www.anthropic.com/legal/aup), 8 December 2026 |
| Google | The general terms forbid "using AI-generated content from our services to develop machine learning models or related AI technology". The Gemini API terms forbid developing models that compete with the service. | [Terms of Service](https://policies.google.com/terms), 30 July 2026; [Gemini API terms](https://ai.google.dev/gemini-api/terms), 23 March 2026 |
| OpenAI (GPT-5.4-nano) | No use of outputs for models that compete with or replace OpenAI's. The Services Agreement allows classifiers if they are not distributed to third parties. | [Usage Policies](https://openai.com/policies/usage-policies/), 17 December 2026; [Services Agreement](https://openai.com/policies/services-agreement/), 1 January 2026 |
| gpt-oss-120b | Apache 2.0; its usage policy asks only that the law be followed | [Model page](https://huggingface.co/openai/gpt-oss-120b) |

These pages do not say how they apply to people who receive the passages from us. We publish the passages so that our results can be checked and other detectors evaluated. Do not train generative models on them, and do not train any model on the Claude or Gemini passages unless the provider's terms or its permission allow it. Our own detectors were trained on passages by Gemini 3.1 Flash-Lite, GPT-5.4-nano and gpt-oss-120b, never on those by Claude; their weights are not distributed.

This is our reading, not legal advice. The terms may have changed since.

## Models used for detection and restoration

| Model | Revision |
|---|---|
| `Qwen/Qwen3-1.7B-Base` | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` |
| `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| `meta-llama/Llama-3.2-3B` | `13afe5124825b4f3751f836b40dafda64c1ed062` |
| `ai-forever/mGPT-1.3B-azerbaijan` | `8f14207dab731f745712d769bee2745543206117` |
| `google/gemma-4-E2B` | `433813a669639fd7eaa83155828e9000ed357d53` |
| `google/gemma-4-E2B-it` | `4adf15748de9e1a0097b6274cee9c15836c41c37` |
| `fakespot-ai/roberta-base-ai-text-detection-v1` | `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db` |
| `Hello-SimpleAI/chatgpt-detector-roberta` | `d2b342c61775d5dd0221808a79983ed3b86ffd86` |
| `xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |
| `microsoft/mdeberta-v3-base` | `a0484667b22365f84929a935b5e50a51f71f159d` |
| `google/byt5-small`, base of the restorer | `68377bdc18a2ffec8a0533fef03b1c513a4dd49d` |
