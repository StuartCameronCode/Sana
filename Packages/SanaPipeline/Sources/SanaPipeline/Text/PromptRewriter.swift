// SPDX-License-Identifier: Apache-2.0
// Port of sana_mlx/prompt.PromptRewriter with mlx-swift-lm: Qwen3-4B-Instruct-2507 (MLX 4-bit), the same system
// prompt and example, greedy decoding, thinking disabled. Wording may differ from Python (not a parity target).

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import SanaVideoMLX

public final class PromptRewriter {
    let container: ModelContainer

    public init(container: ModelContainer) { self.container = container }

    public static func load(folder: URL) async throws -> PromptRewriter {
        PromptRewriter(container: try await loadModelContainer(from: folder, using: TransformersTokenizerLoader()))
    }

    public static func messages(_ prompt: String, duration: Double) -> [[String: any Sendable]] {
        [
            ["role": "system", "content": PromptConstants.rewriteSystemPrompt],
            ["role": "user", "content": PromptConstants.exampleUser],
            ["role": "assistant", "content": PromptConstants.exampleAssistant],
            ["role": "user", "content": AVPrompt.rewriteUserMessage(prompt, duration: duration)],
        ]
    }

    /// Generates the raw answer for one plain prompt.
    public func generate(_ prompt: String, duration: Double, maxTokens: Int = 1024) async throws -> String {
        let input = UserInput(messages: Self.messages(prompt, duration: duration), additionalContext: ["enable_thinking": false])
        let prepared = try await container.prepare(input: input)
        var text = ""
        for await item in try await container.generate(input: prepared, parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0)) {
            try Task.checkCancellation()
            if case .chunk(let s) = item { text += s }
        }
        return text
    }

    /// Structured input passes through (formatted); a failed parse falls back to formatting the original prompt.
    public func rewrite(_ prompt: String, duration: Double, maxTokens: Int = 1024) async throws -> String {
        if AVPrompt.parse(prompt) != nil { return AVPrompt.format(prompt) }
        let answer = try await generate(prompt, duration: duration, maxTokens: maxTokens)
        if let fields = AVPrompt.parse(answer.trimmingCharacters(in: .whitespacesAndNewlines)),
            let description = fields[AVPrompt.fields[0]], !description.isEmpty
        {
            return AVPrompt.format(fields: fields)
        }
        return AVPrompt.format(prompt)
    }
}
