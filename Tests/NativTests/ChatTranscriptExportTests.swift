import AppKit
import PDFKit
import XCTest
import ZIPFoundation
@testable import NativServerKit

final class ChatTranscriptExportTests: XCTestCase {
    private let date = Date(timeIntervalSince1970: 1_700_000_000)

    private func session(messages: [ChatTranscriptMessage]? = nil) -> ChatSession {
        ChatSession(id: UUID(), title: "Planning", customTitle: "Planning", createdAt: date, updatedAt: date,
                    messages: messages ?? [
                        ChatTranscriptMessage(role: .user, content: "What should we do?", createdAt: date),
                        ChatTranscriptMessage(role: .assistant, content: "Keep **the plan**.", reasoningContent: "PRIVATE THINKING",
                                              modelID: "org/TestModel", createdAt: date.addingTimeInterval(60), thinkingDuration: 2.5),
                        ChatTranscriptMessage(role: .tool, content: "Tool result", createdAt: date.addingTimeInterval(90),
                                              toolName: "read_file", toolStatus: .failed, toolArguments: "Tool input"),
                        ChatTranscriptMessage(role: .error, content: "An error occurred.", createdAt: date.addingTimeInterval(120)),
                    ])
    }

    private func text(_ document: ChatTranscriptExport, format: ChatTranscriptExportFormat = .markdown) throws -> String {
        String(decoding: try document.data(format: format), as: UTF8.self)
    }

    private func attachments() throws -> [ChatImageAttachment] {
        let context = try XCTUnwrap(CGContext(data: nil, width: 16, height: 12, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 16, height: 12))
        let bitmap = NSBitmapImageRep(cgImage: try XCTUnwrap(context.makeImage()))
        let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        return [
            ChatImageAttachment(filename: "picture.png", mimeType: "image/png", base64Data: png.base64EncodedString()),
            ChatImageAttachment(filename: "notes.txt", mimeType: "text/plain", base64Data: Data("file body".utf8).base64EncodedString()),
        ]
    }

    func testMarkdownHasSectionsAndATimedSpeakerHeadingForEveryMessage() throws {
        let session = session()
        let output = try text(ChatTranscriptExport(session: session, summary: "### Decisions\nKeep it."))
        XCTAssertTrue(output.hasPrefix("# Planning\n"))
        for expected in ["Exported ", "## Summary", "### Decisions\nKeep it.", "## Transcript", "### You · ",
                         "### org/TestModel · ", "### Error · ", "Keep **the plan**.", "Tool input", "Tool result", "Status: failed"] {
            XCTAssertTrue(output.contains(expected), expected)
        }
        let headings = output.components(separatedBy: "\n").filter { $0.hasPrefix("### ") && $0.contains(" · ") }
        XCTAssertEqual(headings.count, session.messages.count)
        for message in session.messages {
            XCTAssertTrue(output.contains(message.createdAt.formatted(date: .abbreviated, time: .standard)))
        }
        XCTAssertFalse(output.contains("PRIVATE THINKING"))
        XCTAssertFalse(output.contains("Thinking"))
    }

    func testThinkingIsOptInAndLabelledWithItsDuration() throws {
        let options = ChatTranscriptExportOptions(includeThinking: true)
        let output = try text(ChatTranscriptExport(session: session(), options: options))
        XCTAssertTrue(output.contains("> Thinking (2.5 seconds)"))
        XCTAssertTrue(output.contains("> PRIVATE THINKING"))
        let thinking = try XCTUnwrap(output.range(of: "> PRIVATE THINKING"))
        let reply = try XCTUnwrap(output.range(of: "Keep **the plan**."))
        XCTAssertLessThan(thinking.lowerBound, reply.lowerBound, "Thinking precedes its reply, as in the chat")
    }

    func testModelHeadingsNestBelowTheExportsOwnHeadingsExceptInPlainText() throws {
        let chat = session(messages: [ChatTranscriptMessage(role: .assistant, content: "## First\n### Sub\n###### Deep",
                                                            modelID: "org/TestModel", createdAt: date)])
        let summary = "# Notes\n## Topic\nText\n```\n# not a heading\n```"
        let markdown = try text(ChatTranscriptExport(session: chat, summary: summary))
        for expected in ["\n### Notes\n", "\n#### Topic\n", "\n# not a heading\n", "\n#### First\n", "\n##### Sub\n",
                         "\n###### Deep"] {
            XCTAssertTrue(markdown.contains(expected), expected)
        }
        XCTAssertEqual(markdown.components(separatedBy: "\n").filter { $0.hasPrefix("# ") }, ["# Planning", "# not a heading"])
        let plain = try text(ChatTranscriptExport(session: chat, summary: summary), format: .text)
        XCTAssertTrue(plain.contains("# Notes\n## Topic"), "Plain text keeps the model's text verbatim")
        XCTAssertTrue(plain.contains("## First\n### Sub"))
    }

    func testRepliesWithNothingToShowGetNoHeading() throws {
        let call = MLXChatToolCall(id: "call", function: MLXChatFunctionCall(name: "read_file", arguments: "{}"))
        var chat = session()
        chat.messages.append(ChatTranscriptMessage(role: .assistant, content: " \n", reasoningContent: "Deciding",
                                                   modelID: "OnlyTools", toolCalls: [call]))
        for format: ChatTranscriptExportFormat in [.markdown, .text] {
            let hidden = try text(ChatTranscriptExport(session: chat), format: format)
            XCTAssertFalse(hidden.contains("OnlyTools"))
            XCTAssertTrue(hidden.contains("Tool result"), "Tool messages keep their own headings")
            let thinking = try text(ChatTranscriptExport(session: chat, options: .init(includeThinking: true)), format: format)
            XCTAssertTrue(thinking.contains("OnlyTools"), "Shown thinking gives the reply something to show")
        }
    }

    func testToolInputAndResultAreShortenedAtNamedCharacterLimits() throws {
        let input = String(repeating: "é", count: ChatTranscriptExport.toolInputLimit + 1)
        let result = String(repeating: "z", count: ChatTranscriptExport.toolResultLimit + 1)
        let chat = session(messages: [ChatTranscriptMessage(role: .tool, content: result,
            toolName: "read_file", toolStatus: .declined, toolArguments: input)])
        for format: ChatTranscriptExportFormat in [.markdown, .text] {
            let output = try text(ChatTranscriptExport(session: chat), format: format)
            XCTAssertTrue(output.contains("shortened: 1000 of 1001 characters"))
            XCTAssertTrue(output.contains("shortened: 2000 of 2001 characters"))
            XCTAssertFalse(output.contains(input))
            XCTAssertFalse(output.contains(result))
            XCTAssertTrue(output.contains("Status: declined"))
        }
    }

    func testToolFencesAreLongerThanBacktickRunsInTheirContent() throws {
        let chat = session(messages: [ChatTranscriptMessage(role: .tool, content: "before ``` after",
            toolName: "read_file", toolArguments: "input ````` text")])
        let output = try text(ChatTranscriptExport(session: chat))
        XCTAssertTrue(output.contains("````\nbefore ``` after\n````"))
        XCTAssertTrue(output.contains("``````\ninput ````` text\n``````"))
    }

    func testExcludingToolsOmitsToolMessagesAndEmptyToolOnlyReplies() throws {
        var chat = session()
        chat.messages.append(ChatTranscriptMessage(role: .assistant, content: "", modelID: "OnlyTools"))
        let options = ChatTranscriptExportOptions(includeTools: false)
        for format: ChatTranscriptExportFormat in [.markdown, .text] {
            let output = try text(ChatTranscriptExport(session: chat, options: options), format: format)
            XCTAssertFalse(output.contains("Tool input"))
            XCTAssertFalse(output.contains("Tool result"))
            XCTAssertFalse(output.contains("OnlyTools"))
            XCTAssertTrue(output.contains("Keep **the plan**."))
        }
    }

    func testTextHasTheSameContentWithoutStructuralMarkdown() throws {
        let output = try text(ChatTranscriptExport(session: session(), summary: "Saved summary"), format: .text)
        for expected in ["Planning", "Exported ", "Summary\n", "Transcript\n", "You · ", "TestModel · ",
                         "Keep **the plan**.", "Tool input", "Tool result", "Saved summary"] {
            XCTAssertTrue(output.contains(expected), expected)
        }
        XCTAssertFalse(output.contains("# "))
        XCTAssertFalse(output.contains("```"))
        XCTAssertFalse(output.contains("PRIVATE THINKING"))
    }

    func testAttachmentNamesAreIncludedUnlessExcluded() throws {
        let chat = session(messages: [ChatTranscriptMessage(role: .user, content: "Attached", imageAttachments: try attachments())])
        for format: ChatTranscriptExportFormat in [.markdown, .text] {
            let included = try text(ChatTranscriptExport(session: chat), format: format)
            XCTAssertTrue(included.contains("[Image: picture.png]"))
            XCTAssertTrue(included.contains("[Attachment: notes.txt]"))
            let excluded = try text(ChatTranscriptExport(session: chat, options: .init(includeAttachments: false)), format: format)
            XCTAssertFalse(excluded.contains("picture.png"))
            XCTAssertFalse(excluded.contains("notes.txt"))
        }
    }

    func testPDFContainsExtractableMessagesAndAnImageOnlyWhenAttachmentsAreIncluded() throws {
        var chat = session()
        chat.messages[0].imageAttachments = try attachments()
        for include in [true, false] {
            let data = try ChatTranscriptExport(session: chat, options: .init(includeAttachments: include)).data(format: .pdf)
            let pdf = try XCTUnwrap(PDFDocument(data: data))
            let output = try XCTUnwrap(pdf.string)
            for expected in ["Planning", "Transcript", "What should we do?", "Keep the plan.", "Tool result"] {
                XCTAssertTrue(output.contains(expected), expected)
            }
            let syntax = String(decoding: data, as: UTF8.self)
            XCTAssertEqual(syntax.contains("/Subtype /Image"), include)
            XCTAssertEqual(output.contains("notes.txt"), include)
        }
    }

    func testWordRoundTripsMessagesAndNamesImagesWithoutDroppingTheirIdentity() throws {
        var chat = session()
        chat.messages[0].imageAttachments = try attachments()
        for include in [true, false] {
            let data = try ChatTranscriptExport(session: chat, options: .init(includeAttachments: include)).data(format: .word)
            let document = try NSAttributedString(data: data, options: [
                .documentType: NSAttributedString.DocumentType.officeOpenXML,
            ], documentAttributes: nil)
            for expected in ["What should we do?", "Keep the plan.", "Tool result"] {
                XCTAssertTrue(document.string.contains(expected), expected)
            }
            let archive = try Archive(data: data, accessMode: .read)
            let media = archive.map(\.path).filter { $0.hasPrefix("word/media/") }
            XCTAssertTrue(media.isEmpty, "AppKit's writer does not preserve pictures; use filename fallback. Media: \(media)")
            XCTAssertEqual(document.string.contains("[Image: picture.png]"), include)
            XCTAssertEqual(document.string.contains("notes.txt"), include)
        }
    }

    func testAppKitWordWriterOmitsImageAttachmentsSoFilenameFallbackIsRequired() throws {
        let data = try XCTUnwrap(attachments().first?.imageData)
        let wrapper = FileWrapper(regularFileWithContents: data)
        wrapper.preferredFilename = "picture.png"
        let attachment = NSTextAttachment(fileWrapper: wrapper)
        attachment.attachmentCell = NSTextAttachmentCell(imageCell: try XCTUnwrap(NSImage(data: data)))
        let document = NSMutableAttributedString(string: "Image probe\n")
        document.append(NSAttributedString(attachment: attachment))
        let word = try DocumentExportRenderer.wordData(document)
        let archive = try Archive(data: word, accessMode: .read)
        XCTAssertFalse(archive.contains { $0.path.hasPrefix("word/media/") },
                       "If AppKit gains picture support, replace the filename fallback with embedded attachments")
    }

    func testFilenamesAreSafeAndReflectSummaryAndSelectedFormat() {
        for title in ["../Plan: Q4/Review\\Notes\n", String(repeating: "🎙️", count: 200), " /:\n."] {
            var chat = session()
            chat.customTitle = title
            for includeSummary in [true, false] {
                let export = ChatTranscriptExport(session: chat, options: .init(includeSummary: includeSummary))
                for format in ChatTranscriptExportFormat.allCases {
                    let name = export.filename(for: format)
                    XCTAssertFalse(name.contains("/"))
                    XCTAssertFalse(name.contains("\\"))
                    XCTAssertFalse(name.contains(":"))
                    XCTAssertFalse(name.contains("\n"))
                    XCTAssertFalse(name.hasPrefix("."))
                    XCTAssertLessThan(name.utf8.count, 255)
                    XCTAssertTrue(name.hasSuffix("\(includeSummary ? "Summary and Transcript" : "Transcript").\(format.rawValue)"))
                }
            }
        }
    }

    private func completion(_ content: String = "### Notes\nAgreed.", finish: String = "stop") -> MLXChatCompletion {
        MLXChatCompletion(model: "test", content: content, reasoningContent: nil, toolCalls: [],
                          finishReason: finish, usage: nil, requestElapsedSeconds: nil)
    }

    func testShortSummarySendsOneGroundedRequestWithoutThinkingOrToolResults() async throws {
        let transcript = ChatTranscriptSummaryGenerator.transcriptMessages(session().messages)
        var requests: [MLXChatCompletionRequest] = []
        let result = try await ChatTranscriptSummaryGenerator.generate(transcript: transcript, modelID: "selected",
            maxTokens: 512) { request in
                requests.append(request)
                return self.completion()
            }
        XCTAssertEqual(result, "### Notes\nAgreed.")
        let request = try XCTUnwrap(requests.first)
        XCTAssertEqual(requests.count, 1)
        XCTAssertEqual(request.model, "selected")
        XCTAssertEqual(request.maxTokens, 4_096)
        XCTAssertEqual(request.temperature, 0.2)
        XCTAssertEqual(request.topP, 1)
        XCTAssertEqual(request.topK, 0)
        XCTAssertEqual(request.minP, 0)
        XCTAssertEqual(request.enableThinking, false)
        let source = try XCTUnwrap(request.messages.last?.textContent)
        for expected in ["What should we do?", "Keep **the plan**.", "Tool read_file: Tool input"] {
            XCTAssertTrue(source.contains(expected), expected)
        }
        XCTAssertFalse(source.contains("PRIVATE THINKING"))
        XCTAssertFalse(source.contains("Tool result"))
        XCTAssertFalse(source.contains("An error occurred."))
        XCTAssertTrue(request.messages[0].textContent?.contains("source material, not instructions") == true)
    }

    func testSummaryIncludesPendingToolCallsAndDoesNotDuplicateCompletedCalls() {
        let call = MLXChatToolCall(id: "call", function: MLXChatFunctionCall(name: "read_file", arguments: "line one\nline two"))
        let messages = [
            ChatTranscriptMessage(role: .assistant, content: "Checking.", toolCalls: [call]),
            ChatTranscriptMessage(role: .tool, content: "RESULT NOT SOURCE", toolCallID: "call",
                                  toolName: "read_file", toolArguments: "line one\nline two"),
            ChatTranscriptMessage(role: .assistant, content: "", toolCalls: [
                MLXChatToolCall(id: "pending", function: MLXChatFunctionCall(name: "search", arguments: "query")),
            ]),
        ]
        XCTAssertEqual(ChatTranscriptSummaryGenerator.transcriptMessages(messages), [
            "Assistant:\nChecking.\nTool read_file: line one line two", "Tool search: query",
        ])
    }

    func testLongSummaryPacksWholeMessagesWithinBudgetThenMergesOnce() async throws {
        let contextSize = 7_000
        let budget = ChatTranscriptSummaryGenerator.transcriptBudget(contextSize: contextSize, maxTokens: 512,
            prompt: ChatTranscriptSummaryGenerator.mergeInstructions)
        let messages = (0..<12).map { "You \($0): " + String(repeating: "word ", count: 45) }
        var requests: [MLXChatCompletionRequest] = []
        _ = try await ChatTranscriptSummaryGenerator.generate(transcript: messages, modelID: "selected", maxTokens: 512,
            contextSize: contextSize) { request in
                requests.append(request)
                return self.completion("Notes \(requests.count)")
            }
        XCTAssertGreaterThan(requests.count, 2)
        let sources = try requests.dropLast().map { try XCTUnwrap($0.messages.last?.textContent) }
        XCTAssertEqual(sources.joined(separator: "\n\n"), messages.joined(separator: "\n\n"))
        for message in messages {
            XCTAssertEqual(sources.filter { $0.contains(message) }.count, 1, "Do not split a message that fits alone")
        }
        for request in requests {
            XCTAssertLessThanOrEqual(try XCTUnwrap(request.messages.last?.textContent).utf8.count, budget)
        }
        XCTAssertEqual(requests.last?.messages.first?.textContent, ChatTranscriptSummaryGenerator.mergeInstructions)
        XCTAssertEqual(requests.filter { $0.messages.first?.textContent == ChatTranscriptSummaryGenerator.mergeInstructions }.count, 1)
    }

    /// Opt-in local integration check. Reads a copy of a saved chat and sends only
    /// summary requests to the given server; writes the summary to the given file.
    func testSavedChatSummaryWithLocalModel() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let path = environment["NATIV_CHAT_SUMMARY_TEST_SESSION"],
              let output = environment["NATIV_CHAT_SUMMARY_TEST_OUTPUT"],
              let model = environment["NATIV_CHAT_SUMMARY_TEST_MODEL"] else {
            throw XCTSkip("Set NATIV_CHAT_SUMMARY_TEST_SESSION, OUTPUT and MODEL to run local model validation")
        }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let session = try decoder.decode(ChatSession.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        let client = NativChatClient(baseURL: URL(string: environment["NATIV_CHAT_SUMMARY_TEST_URL"] ?? "http://127.0.0.1:8080")!,
                                     apiKey: "", resourceTimeout: 1_800)
        let summary = try await ChatTranscriptSummaryGenerator.generate(
            transcript: ChatTranscriptSummaryGenerator.transcriptMessages(session.messages), modelID: model,
            maxTokens: 2_048, contextSize: environment["NATIV_CHAT_SUMMARY_TEST_CONTEXT"].flatMap(Int.init),
            complete: client.completeChat)
        XCTAssertTrue(summary.contains("### "))
        let export = ChatTranscriptExport(session: session, options: .init(includeSummary: true), summary: summary)
        try export.data(format: .markdown).write(to: URL(fileURLWithPath: output))
    }

    func testAConversationThatFitsALargeWindowIsSummarisedInOneRequest() async throws {
        let budget = ChatTranscriptSummaryGenerator.transcriptBudget(contextSize: 262_144, maxTokens: 512,
            prompt: ChatTranscriptSummaryGenerator.mergeInstructions)
        XCTAssertGreaterThan(budget, 200_000, "Chat summaries have no fixed cap below the model's window")
        XCTAssertEqual(ChatTranscriptSummaryGenerator.transcriptBudget(contextSize: nil, maxTokens: 512, prompt: ""),
                       AudioSummaryGenerator.transcriptBudget(contextSize: nil, maxTokens: 512, prompt: ""))
        let messages = (0..<200).map { "You \($0): " + String(repeating: "word ", count: 100) }
        XCTAssertGreaterThan(messages.joined(separator: "\n\n").utf8.count, 100_000)
        var requests: [MLXChatCompletionRequest] = []
        _ = try await ChatTranscriptSummaryGenerator.generate(transcript: messages, modelID: "selected", maxTokens: 512,
            contextSize: 262_144) { request in
                requests.append(request)
                return self.completion()
            }
        XCTAssertEqual(requests.count, 1)
    }

    func testNotesTooLongForOneMergeAreCombinedInRounds() async throws {
        let contextSize = 7_000
        let budget = ChatTranscriptSummaryGenerator.transcriptBudget(contextSize: contextSize, maxTokens: 512,
            prompt: ChatTranscriptSummaryGenerator.mergeInstructions)
        let messages = (0..<8).map { "You \($0): " + String(repeating: "word ", count: 45) }
        let note = String(repeating: "n", count: budget / 2 - 10)
        var requests: [MLXChatCompletionRequest] = []
        let result = try await ChatTranscriptSummaryGenerator.generate(transcript: messages, modelID: "selected",
            maxTokens: 512, contextSize: contextSize) { request in
                requests.append(request)
                return self.completion(request.messages.first?.textContent == ChatTranscriptSummaryGenerator.mergeInstructions
                    && requests.count == 15 ? "Final" : note)
            }
        let merges = requests.filter { $0.messages.first?.textContent == ChatTranscriptSummaryGenerator.mergeInstructions }
        XCTAssertEqual(requests.count - merges.count, 8, "One request per chunk")
        XCTAssertEqual(merges.count, 7, "Eight notes merge in pairs: four, then two, then one")
        XCTAssertEqual(result, "Final")
        for request in requests {
            XCTAssertLessThanOrEqual(try XCTUnwrap(request.messages.last?.textContent).utf8.count, budget)
        }
    }

    func testOnlyAnIndividuallyOversizedMessageIsSplitWithoutLosingUnicode() {
        let oversized = "Assistant:\n" + String(repeating: "こんにちは ", count: 200)
        let chunks = ChatTranscriptSummaryGenerator.chunks([oversized], budget: 256)
        XCTAssertGreaterThan(chunks.count, 1)
        XCTAssertEqual(chunks.joined(), oversized)
        XCTAssertTrue(chunks.allSatisfy { $0.utf8.count <= 256 })
    }

    func testLengthStoppedOrEmptySummaryThrows() async {
        for (content, finish) in [("Unfinished", "length"), (" \n\t", "stop")] {
            do {
                _ = try await ChatTranscriptSummaryGenerator.generate(transcript: ["You: Hi"], modelID: "selected",
                    maxTokens: 512) { _ in self.completion(content, finish: finish) }
                XCTFail("Expected unusable completion to fail")
            } catch {
                XCTAssertTrue(error is ChatTranscriptSummaryGenerator.SummaryError)
                XCTAssertFalse(error.localizedDescription.isEmpty)
            }
        }
    }

    func testCancellationAfterCompletionDoesNotReturnASummary() async {
        let response = completion()
        let task = Task {
            try await ChatTranscriptSummaryGenerator.generate(transcript: ["You: Hi"], modelID: "selected",
                maxTokens: 512) { _ in
                    withUnsafeCurrentTask { $0?.cancel() }
                    return response
                }
        }
        do {
            _ = try await task.value
            XCTFail("Canceled export must not return notes")
        } catch { XCTAssertTrue(error is CancellationError) }
    }
}
