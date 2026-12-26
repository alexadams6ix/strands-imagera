"""A Strands agent that thinks with a model from Imagera and makes pictures with its tools."""

import os

from strands import Agent
from strands.models.openai import OpenAIModel

from strands_imagera import ImageraTools

model = OpenAIModel(
    client_args={"api_key": os.environ["IMAGERA_API_KEY"], "base_url": "https://api.imagera.ai/llm/v1"},
    model_id="deepseek/deepseek-v4.1-flash",
    params={"max_tokens": 4000},
)
media = ImageraTools(budget_usd=0.50)

agent = Agent(model=model, tools=media.tools)
agent("Make a square picture of a paper boat in the rain with z-image. Give me the link and the price.")
