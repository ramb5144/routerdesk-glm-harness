export type ModelDefinition = {
  id: string;
  name: string;
  provider: string;
  providerMark: string;
  accent: string;
  description: string;
  context: string;
  tier: 'Frontier' | 'Open weights' | 'Fast' | 'Uncensored';
  input: string;
  supportsAgentTools?: false;
};

export const models: ModelDefinition[] = [
  {
    id: 'openai/gpt-6-astra',
    name: 'GPT-6 Astra',
    provider: 'OpenAI',
    providerMark: 'A',
    accent: '#78c6a3',
    description: 'Deep reasoning and agentic work',
    context: '1.05M',
    tier: 'Frontier',
    input: 'Text, images, files',
  },
  {
    id: 'moonshotai/kimi-k3',
    name: 'Kimi K3',
    provider: 'Moonshot AI',
    providerMark: 'K',
    accent: '#80bfff',
    description: 'Long-horizon multimodal work',
    context: '1M',
    tier: 'Open weights',
    input: 'Text, images, video',
  },
  {
    id: 'aws/glm-5.3-flash-iq1s',
    name: 'GLM 5.3 on my AWS',
    provider: 'Your AWS',
    providerMark: 'G',
    accent: '#b19cff',
    description: 'Your IQ1S weights, sandbox tools, streaming',
    context: '8K',
    tier: 'Uncensored',
    input: 'Text',
  },
  {
    id: 'z-ai/glm-5.3',
    name: 'GLM 5.3',
    provider: 'Z.ai',
    providerMark: 'G',
    accent: '#b19cff',
    description: 'Coding, tools, and automation',
    context: '1.31M',
    tier: 'Open weights',
    input: 'Text',
  },
  {
    id: 'anthropic/claude-opus-5',
    name: 'Claude Opus 5',
    provider: 'Anthropic',
    providerMark: 'C',
    accent: '#e7a47c',
    description: 'Careful analysis and writing',
    context: '1M',
    tier: 'Frontier',
    input: 'Text, images, files',
  },
  {
    id: 'google/gemini-3.8-flash',
    name: 'Gemini 3.8 Flash',
    provider: 'Google',
    providerMark: '✦',
    accent: '#8ab4f8',
    description: 'Fast multimodal answers',
    context: '1.05M',
    tier: 'Fast',
    input: 'Text, images, files, audio, video',
  },
  {
    id: 'deepseek/deepseek-v4-pro-0813',
    name: 'DeepSeek V4 Pro',
    provider: 'DeepSeek',
    providerMark: 'D',
    accent: '#7898ff',
    description: 'Reasoning at a lower cost',
    context: '1.05M',
    tier: 'Open weights',
    input: 'Text',
  },
  {
    id: 'qwen/qwen3.8-max-0902',
    name: 'Qwen3.8 Max',
    provider: 'Qwen',
    providerMark: 'Q',
    accent: '#a687ff',
    description: 'Multilingual flagship model',
    context: '1M',
    tier: 'Frontier',
    input: 'Text, images, video',
  },
  {
    id: 'x-ai/grok-4.6',
    name: 'Grok 4.6',
    provider: 'xAI',
    providerMark: 'X',
    accent: '#d9ddd9',
    description: 'Fast general-purpose reasoning',
    context: '500K',
    tier: 'Frontier',
    input: 'Text, images, files',
  },
  {
    id: 'cognitivecomputations/dolphin-mistral-24b-venice-edition',
    name: 'Venice Uncensored',
    provider: 'Venice',
    providerMark: 'V',
    accent: '#ef9c75',
    description: 'Uncensored steerable chat · no Mac tools',
    context: '128K',
    tier: 'Uncensored',
    input: 'Text',
    supportsAgentTools: false,
  },
  {
    id: 'thedrummer/cydonia-24b-v4.1',
    name: 'Cydonia 24B v4.1',
    provider: 'TheDrummer',
    providerMark: 'C',
    accent: '#e58ca8',
    description: 'Uncensored creative chat · no Mac tools',
    context: '131K',
    tier: 'Uncensored',
    input: 'Text',
    supportsAgentTools: false,
  },
];

export const defaultModelId = models[0].id;

export function getModel(modelId: string) {
  return models.find((model) => model.id === modelId) ?? models[0];
}
