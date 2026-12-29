// One tool, one model, one price limit.
// npm install @strands-agents/sdk openai imagera zod
import { Agent, tool } from '@strands-agents/sdk'
import { OpenAIModel } from '@strands-agents/sdk/models/openai'
import { Imagera } from 'imagera'
import { z } from 'zod'

const imagera = new Imagera() // reads IMAGERA_API_KEY
const MAX_USD = 0.1

const makePicture = tool({
  name: 'make_picture',
  description: 'Make one picture from a description. Returns a link and the price in US dollars.',
  inputSchema: z.object({
    prompt: z.string().describe('What the picture shows'),
    aspect_ratio: z.enum(['1:1', '4:3', '3:4', '16:9', '9:16']).default('1:1'),
  }),
  callback: async (input) => {
    // held_usd is what a backup server may cost at most. It is missing when it equals usd.
    const { usd, held_usd: most = usd } = await imagera.pricing.estimate('z-image', input)
    if (most > MAX_USD) return `Not started: this picture can cost $${most}, the limit is $${MAX_USD}.`
    const result = await imagera.subscribe('z-image', input, { idempotencyKey: crypto.randomUUID() })
    return { url: result.images?.[0]?.url ?? null, usd }
  },
})

const model = new OpenAIModel({
  api: 'chat',
  apiKey: process.env.IMAGERA_API_KEY,
  clientConfig: { baseURL: 'https://api.imagera.ai/llm/v1' },
  modelId: 'deepseek/deepseek-v4.1-flash',
  maxTokens: 8000,
})

const agent = new Agent({ model, tools: [makePicture] })
await agent.invoke('Make a square picture of a paper boat in the rain. Give me the link and the price.')
