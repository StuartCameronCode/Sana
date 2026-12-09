import Foundation
import MLX
import Testing
@testable import SanaVideoMLX

/// Character-level tokenizer: one id per character (as the Python test's FakeTokenizer).
struct FakeTokenizer: TextTokenizer {
    func encode(_ text: String) throws -> [Int] { text.unicodeScalars.map { Int($0.value) % 97 } }
}

enum TinyText {
    static var meta: [String: Any] { Fixtures.phase2Meta("text") as! [String: Any] }
    nonisolated(unsafe) static let model: Qwen3TextModel = {
        let model = Qwen3TextModel(try! Qwen3TextConfig(json: meta["config"] as! [String: Any]))
        let weights = Qwen3TextModel.remapWeights(Fixtures.prefixed(Fixtures.phase2.0, "text.weight."))
        try! model.update(parameters: .unflattened(weights), verify: .all)
        return model
    }()
    static var taps: [Int] { (meta["layers"] as! [NSNumber]).map(\.intValue) }
}

@Suite(.serialized) struct TextEncoderTests {
    @Test func remapDropsVisionAndHead() {
        let w = ["model.language_model.norm.weight": MLXArray(1), "model.visual.blocks.0.x": MLXArray(2), "lm_head.weight": MLXArray(3)]
        #expect(Array(Qwen3TextModel.remapWeights(w).keys) == ["norm.weight"])
    }

    @Test func mropeReducesToDefaultRope() throws {
        var config: [String: Any] = [
            "hidden_size": 8, "num_hidden_layers": 1, "intermediate_size": 8, "num_attention_heads": 1,
            "rms_norm_eps": 1e-6, "vocab_size": 4, "num_key_value_heads": 1, "max_position_embeddings": 8, "head_dim": 8,
            "tie_word_embeddings": true, "rope_theta": 5e6,
            "rope_scaling": ["rope_type": "default", "mrope_section": [2, 1, 1], "mrope_interleaved": true],
        ]
        #expect(try Qwen3TextConfig(json: config).ropeTheta == 5e6)
        config["rope_scaling"] = ["rope_type": "yarn"]
        #expect(throws: SanaError.self) { _ = try Qwen3TextConfig(json: config) }
        // transformers >= 5 nests rope_theta under rope_parameters.
        config["rope_scaling"] = nil
        config["rope_theta"] = nil
        config["rope_parameters"] = ["rope_type": "default", "rope_theta": 1e6]
        #expect(try Qwen3TextConfig(json: ["text_config": config]).ropeTheta == 1e6)
    }

    @Test func hiddenStateTapsMatchTransformers() {
        let ids = Fixtures.phase2.0["text.input_ids"]!.asType(.int32).asArray(Int32.self).map(Int.init)
        let taps = TinyText.model.hiddenStates(ids, taps: TinyText.taps)
        expectClose(taps[0], Fixtures.phase2.0["text.taps"]!, 1e-4)
    }

    @Test func prefixRemovalPaddingAndTruncation() throws {
        let encoder = try TextFeatureExtractor(model: TinyText.model, tokenizer: FakeTokenizer(), taps: TinyText.taps, maxLength: 64)
        let (t, meta) = Fixtures.extra
        #expect(encoder.prefixLength == (Fixtures.extraMeta("text_prefix_length") as! NSNumber).intValue)
        let suffix = PromptConstants.template.components(separatedBy: "{}")[1].count
        var (features, mask) = try encoder("hi")
        #expect(features.shape == [1, 64, 3 * 64])
        #expect(mask.sum().item(Int.self) == 2 + suffix)
        #expect(abs(features[0, (2 + suffix)...]).max().item(Float.self) == 0)
        expectClose(features, t["text.hi.features"]!, 1e-4)
        #expect(arrayEqual(mask.asType(.uint8), t["text.hi.mask"]!).item(Bool.self))
        (features, mask) = try encoder(String(repeating: "x", count: 100))
        #expect(mask.all().item(Bool.self))
        #expect(try encoder.numTokens(String(repeating: "x", count: 100)) == 100 + suffix)
        #expect(try encoder.numTokens(String(repeating: "x", count: 100)) == (Fixtures.extraMeta("text_num_tokens_long") as! NSNumber).intValue)
        expectClose(features, t["text.long.features"]!, 1e-4)
        _ = meta
    }
}

@Suite struct PromptTests {
    static var python: [String: Any] { Fixtures.extraMeta("prompt") as! [String: Any] }

    @Test func constantsAreVerbatim() {
        let p = Self.python
        #expect(AVPrompt.fields == p["FIELDS"] as! [String])
        #expect(PromptConstants.template == p["TEMPLATE"] as! String)
        #expect(PromptConstants.rewriteSystemPrompt == p["REWRITE_SYSTEM_PROMPT"] as! String)
        #expect(PromptConstants.exampleUser == p["EXAMPLE_USER"] as! String)
        #expect(PromptConstants.exampleAssistant == p["EXAMPLE_ASSISTANT"] as! String)
        #expect(AVPrompt.rewriteUserMessage(" a dog ", duration: 5) == p["user_message_5"] as! String)
        #expect(AVPrompt.rewriteUserMessage("a dog", duration: 2.5) == p["user_message_2_5"] as! String)
    }

    @Test func parseAndFormatCases() {
        for case let c as [String: Any] in Self.python["cases"] as! [Any] {
            let text = c["text"] as! String
            let parsed = c["parsed"] as? [String: String]
            #expect(AVPrompt.parse(text) == parsed, "parse \(text.debugDescription)")
            #expect(AVPrompt.format(text) == c["formatted"] as! String, "format \(text.debugDescription)")
        }
    }
}
