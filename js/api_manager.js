// js/api_manager.js

const PROVIDER_PRESETS = {
    "openai": {
        name: "OpenAI",
        type: "openai",
        api_base: "https://api.openai.com/v1/chat/completions"
    },
    "google": {
        name: "Google Gemini",
        type: "google",
        api_base: "https://generativelanguage.googleapis.com/v1beta/models"
    },
    "anthropic": {
        name: "Anthropic",
        type: "anthropic",
        api_base: "https://api.anthropic.com/v1/messages"
    }
};

/**
 * Base class for all LLM Providers.
 * Defines the interface that all providers must implement.
 */
class LLMProvider {
    constructor(config) {
        this.api_base = config.api_base;
        this.api_key = config.api_key;
    }

    /**
     * Sends a chat completion request to the provider.
     * @param {string} model - The model identifier (e.g., 'gpt-4', 'gemini-pro').
     * @param {Array} messages - Array of message objects [{role: 'user', content: '...'}].
     * @param {Object} options - Additional options like temperature, max_tokens, json_mode.
     * @returns {Promise<string>} - The content of the assistant's response.
     */
    async chat(model, messages, options) {
        throw new Error("Method 'chat' must be implemented.");
    }

    /**
     * Standardizes the error response.
     * @param {Error} error 
     */
    handleError(error) {
        console.error("LLM Provider Error:", error);
        throw error;
    }
}

/**
 * Implementation for OpenAI-compatible APIs (OpenAI, LocalAI, vLLM, etc.)
 */
class OpenAIProvider extends LLMProvider {
    async chat(model, messages, options) {
        const headers = {
            "Content-Type": "application/json",
            "Authorization": `Bearer ${this.api_key}`
        };

        const body = {
            model: model,
            messages: messages,
            temperature: options.temperature,
            max_completion_tokens: options.max_tokens
        };

        if (options.json_mode) {
            body.response_format = { type: "json_object" };
        }

        try {
            const response = await fetch(this.api_base, {
                method: "POST",
                headers: headers,
                body: JSON.stringify(body)
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error?.message || `HTTP Error ${response.status}`);
            }

            const data = await response.json();
            return data.choices[0].message.content;
        } catch (error) {
            this.handleError(error);
        }
    }
}

/**
 * Implementation for Google Gemini API
 */
class GeminiProvider extends LLMProvider {
    constructor(config) {
        super(config);
        // Gemini uses the API key in the URL, usually.
        // Base URL example: https://generativelanguage.googleapis.com/v1beta/models
    }

    async chat(model, messages, options) {
        // Construct URL: {base}/{model}:generateContent?key={key}
        const url = `${this.api_base}/${model}:generateContent?key=${this.api_key}`;
        
        const headers = {
            "Content-Type": "application/json"
        };

        // Convert OpenAI-style messages to Gemini contents
        const contents = messages.map(msg => ({
            role: msg.role === 'assistant' ? 'model' : 'user',
            parts: [{ text: msg.content }]
        }));

        const body = {
            contents: contents,
            generationConfig: {
                temperature: options.temperature,
                maxOutputTokens: options.max_tokens
            }
        };

        if (options.json_mode) {
            // Gemini JSON mode handling might differ
            body.generationConfig.responseMimeType = "application/json";
        }

        try {
            const response = await fetch(url, {
                method: "POST",
                headers: headers,
                body: JSON.stringify(body)
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error?.message || `HTTP Error ${response.status}`);
            }

            const data = await response.json();

            // Check if the response structure is as expected
            if (!data.candidates || !data.candidates[0] || !data.candidates[0].content || !data.candidates[0].content.parts || !data.candidates[0].content.parts[0]) {
                
                if (data.candidates && data.candidates[0] && data.candidates[0].finishReason === "MAX_TOKENS") {
                     throw new Error("Gemini API Error: The model hit the maximum token limit before generating a response. Please increase the 'Max Tokens' setting in Options.");
                }

                console.error("Gemini API Error: Unexpected response structure", data);
                throw new Error(`Gemini API Error: Unexpected response structure. Received: ${JSON.stringify(data)}`);
            }

            // Extract text from Gemini response structure
            return data.candidates[0].content.parts[0].text;
        } catch (error) {
            this.handleError(error);
        }
    }
}

/**
 * Implementation for Anthropic API
 */
class AnthropicProvider extends LLMProvider {
    async chat(model, messages, options) {
        const headers = {
            "x-api-key": this.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "anthropic-dangerous-direct-browser-access": "true"
        };

        // Anthropic system prompt is separate
        let systemPrompt = "";
        const filteredMessages = messages.filter(msg => {
            if (msg.role === 'system') {
                systemPrompt += msg.content + "\n";
                return false;
            }
            return true;
        });

        const body = {
            model: model,
            messages: filteredMessages,
            max_tokens: options.max_tokens,
            temperature: options.temperature,
            system: systemPrompt || undefined
        };

        try {
            const response = await fetch(this.api_base, { // https://api.anthropic.com/v1/messages
                method: "POST",
                headers: headers,
                body: JSON.stringify(body)
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error?.message || `HTTP Error ${response.status}`);
            }

            const data = await response.json();
            return data.content[0].text;
        } catch (error) {
            this.handleError(error);
        }
    }
}

/**
 * Factory to create providers.
 */
class ProviderFactory {
    static create(type, config) {
        switch (type) {
            case 'openai':
                return new OpenAIProvider(config);
            case 'google':
                return new GeminiProvider(config);
            case 'anthropic':
                return new AnthropicProvider(config);
            default:
                throw new Error(`Unknown provider type: ${type}`);
        }
    }
}
