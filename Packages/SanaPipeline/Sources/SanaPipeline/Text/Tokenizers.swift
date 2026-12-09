// SPDX-License-Identifier: Apache-2.0
// swift-transformers tokenizers for the text encoder (SanaVideoMLX.TextTokenizer) and for mlx-swift-lm
// (MLXLMCommon.TokenizerLoader), as in mlx-swift-lm's integration docs.

import Foundation
import MLXLMCommon
import SanaVideoMLX
import Tokenizers

/// The text encoder's tokenizer: ids without special tokens.
public struct HFTextTokenizer: TextTokenizer, Sendable {
    let upstream: any Tokenizers.Tokenizer

    public static func load(folder: URL) async throws -> HFTextTokenizer {
        HFTextTokenizer(upstream: try await AutoTokenizer.from(modelFolder: folder))
    }

    public func encode(_ text: String) throws -> [Int] {
        upstream.encode(text: text, addSpecialTokens: false)
    }
}

struct TokenizerBridge: MLXLMCommon.Tokenizer {
    let upstream: any Tokenizers.Tokenizer

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }
    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

public struct TransformersTokenizerLoader: MLXLMCommon.TokenizerLoader {
    public init() {}
    public func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        TokenizerBridge(upstream: try await AutoTokenizer.from(modelFolder: directory))
    }
}

/// Counts prompt tokens like `TextFeatureExtractor.numTokens` with the tokenizer only (no model in memory), for
/// the app's token meter.
public struct PromptTokenCounter: Sendable {
    let tokenizer: any TextTokenizer & Sendable
    public let prefixLength: Int
    public let maxLength: Int

    public init(tokenizer: any TextTokenizer & Sendable, maxLength: Int = 1024) throws {
        self.tokenizer = tokenizer
        self.maxLength = maxLength
        prefixLength = try tokenizer.encode(TextFeatureExtractor.templatePrefix).count
    }

    public static func load(folder: URL, maxLength: Int = 1024) async throws -> PromptTokenCounter {
        try PromptTokenCounter(tokenizer: try await HFTextTokenizer.load(folder: folder), maxLength: maxLength)
    }

    public func count(_ prompt: String) throws -> Int {
        try tokenizer.encode(TextFeatureExtractor.applyTemplate(prompt)).count - prefixLength
    }
}
