# strands-imagera

Tools that let a [Strands](https://strandsagents.com) agent make images, videos, voices, music and 3D models with the
[Imagera API](https://platform.imagera.ai/docs). One key reaches more than 400 models. We make both the API and this package.

The agent finds a model, reads which inputs it takes, sees the price and runs it. You set one budget, and a run that would go
over it is never started.

## Install

```bash
pip install "strands-agents[openai]" git+https://github.com/alexadams6ix/strands-imagera
export IMAGERA_API_KEY=ima_sk_test_...
```

Create the key at [platform.imagera.ai/keys](https://platform.imagera.ai/keys). A **Test** key is free: every run answers with a
sample file and nothing is charged.

## Use it

```python
import os
from strands import Agent
from strands.models.openai import OpenAIModel
from strands_imagera import ImageraTools

# The model that talks to you. Any model Strands supports will do; this one runs on the same key.
model = OpenAIModel(
    client_args={"api_key": os.environ["IMAGERA_API_KEY"], "base_url": "https://api.imagera.ai/llm/v1"},
    model_id="deepseek/deepseek-v4.1-flash",
    params={"max_tokens": 8000},
)
media = ImageraTools(budget_usd=0.50)

agent = Agent(model=model, tools=media.tools)
agent("Make a square picture of a paper boat in the rain with z-image. Give me the link and the price.")

print(media.spent_usd)
```

Already using another model with Strands? Keep it and pass only the tools. If you name no model at all, Strands asks Amazon
Bedrock, which needs AWS credentials.

The language model above needs a live key with a balance. Test keys cover media only, so with a Test key take a model from
somewhere else.

| Tool | What the agent does with it |
|---|---|
| `find_media_models` | lists models for images, video, audio or 3D, cheapest first |
| `describe_media_model` | reads the inputs of one model |
| `generate_media` | asks the price, runs the model, returns links to the files |
| `get_media_run` | looks up a run that took longer than `wait_seconds` |

## What it can spend

`budget_usd` is the most all runs of one `ImageraTools` object may cost together. It is 1 dollar unless you change it. The price
comes from the API before each run, for the exact inputs. When a provider fails, a backup server can finish the run at a higher
price; the budget counts that higher price until the run is over. Failed runs cost nothing and are taken off the total.

You can also give the key its own spending cap when you create it. That one holds even if your program forgets.

If the line drops while a run is being sent, the request is repeated under the same idempotency key, so it is charged once. When
no answer comes at all, the price stays counted, and the agent is told to call the tool again with the same input: that finds
the same run. Once a run has started, trouble on the line never looks like a failed run; the agent gets the id to ask again.

The budget covers media only. A language model on the same key is billed for itself.

## Language models on the same key

Strands reaches them through its OpenAI provider, as in the example above. Set `max_tokens` yourself: without it a reply stops at
4,096 tokens. Models and prices: [imagera.ai/llm-api](https://imagera.ai/llm-api).

## TypeScript

There is no TypeScript package. [`examples/agent.ts`](examples/agent.ts) is one tool for one model with a price limit
per picture, with our npm client `imagera`.

## Good to know

- A link opens the file for everybody who has it, for up to 365 days. It becomes part of the conversation, so the language model
  and your traces see it too.
- Files are kept in your Imagera library. Videos are deleted there after 7 to 90 days, depending on your plan, so download
  what you want to keep.
- Inputs that take a picture or a clip want a public link. `POST /v1/files` in the
  [API docs](https://platform.imagera.ai/docs/files) turns a file of yours into one.
- The tests run against a stand-in for the API: `pip install -e ".[dev]" && pytest`.

MIT licence. Questions: [open an issue](https://github.com/alexadams6ix/strands-imagera/issues).
