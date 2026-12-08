import AppKit
import Observation
@testable import NativServerKit
import UniformTypeIdentifiers
import XCTest

@MainActor
final class ChatViewModelTests: XCTestCase {
    func testSessionWithoutSettingsProfileDecodesAndSelectedProfileRoundTrips() throws {
        var session = ChatSession(id: UUID(), title: "Legacy", createdAt: .now, updatedAt: .now, messages: [])
        let encoder = JSONEncoder()
        let legacyData = try encoder.encode(session)
        let legacyObject = try XCTUnwrap(JSONSerialization.jsonObject(with: legacyData) as? [String: Any])
        XCTAssertNil(legacyObject["settingsProfileID"])
        XCTAssertNil(try JSONDecoder().decode(ChatSession.self, from: legacyData).settingsProfileID)
        session.settingsProfileID = UUID()
        XCTAssertEqual(try JSONDecoder().decode(ChatSession.self, from: encoder.encode(session)), session)
    }

    func testBranchAndArchivePreserveSettingsProfile() throws {
        let session = ChatSession(id: UUID(), title: "Source", createdAt: .now, updatedAt: .now,
                                  messages: [], settingsProfileID: UUID())
        XCTAssertEqual(ChatConversationBranch.make(from: session, messages: []).settingsProfileID, session.settingsProfileID)
        let archive = ChatArchive(chat: session, modelRepositoryID: "org/model", systemPrompt: "")
        XCTAssertEqual(archive.chat.settingsProfileID, session.settingsProfileID)
        let decoded = try JSONDecoder().decode(ChatArchive.self, from: JSONEncoder().encode(archive))
        XCTAssertEqual(decoded.chat.settingsProfileID, session.settingsProfileID)
        XCTAssertEqual(try ChatArchiveCodec.importedSession(from: decoded).settingsProfileID, session.settingsProfileID)
    }

    func testNewChatUsesLiveDefaultSettingsProfile() async throws {
        let directory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".lane/session-default-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        var defaultID: UUID? = UUID()
        let chat = ChatViewModel(sessionDirectory: directory, defaultSettingsProfileID: { defaultID })
        while chat.isLoadingSessions { await Task.yield() }
        let firstID = try XCTUnwrap(chat.currentSessionID)
        XCTAssertEqual(chat.currentSettingsProfileID, defaultID)
        defaultID = UUID()
        chat.createSession(projectID: UUID())
        XCTAssertNotEqual(chat.currentSessionID, firstID)
        XCTAssertEqual(chat.currentSettingsProfileID, defaultID)
    }

    func testCachedTokensFollowTheSelectedChatInEachWindow() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ChatSessionStore(chatDirectory: directory)
        func session(cachedTokens: Int?) -> ChatSession {
            ChatSession(id: UUID(), title: "Cache test", createdAt: .now, updatedAt: .now, messages: [
                ChatTranscriptMessage(role: .user, content: "Hello"),
                ChatTranscriptMessage(role: .assistant, content: "Hello", responseMetrics: .init(cachedTokens: 99)),
                // Tool-only responses also carry cache usage, even when hidden in the transcript.
                ChatTranscriptMessage(
                    role: .assistant, content: "", responseMetrics: .init(cachedTokens: cachedTokens),
                    toolCalls: [.init(id: "read-1", function: .init(name: "read", arguments: "{}"))]
                ),
            ])
        }
        let first = session(cachedTokens: 768)
        let second = session(cachedTokens: 0)
        let legacy = session(cachedTokens: nil)
        for value in [first, second, legacy] { XCTAssertTrue(store.saveSession(value)) }
        let firstWindow = ChatViewModel(sessionDirectory: directory)
        let secondWindow = ChatViewModel(sessionDirectory: directory)
        firstWindow.selectSession(first.id)
        secondWindow.selectSession(second.id)
        XCTAssertEqual(firstWindow.currentSessionLatestResponseMetrics?.cachedTokens, 768)
        XCTAssertEqual(secondWindow.currentSessionLatestResponseMetrics?.cachedTokens, 0)

        firstWindow.selectSession(legacy.id)
        XCTAssertNil(firstWindow.currentSessionLatestResponseMetrics?.cachedTokens)
        XCTAssertEqual(secondWindow.currentSessionLatestResponseMetrics?.cachedTokens, 0)
        firstWindow.createSession()
        XCTAssertNil(firstWindow.currentSessionLatestResponseMetrics)
    }

    func testDraftChangesNotifyComposerReadersWithoutPublishingTranscriptChanges() {
        let subject = ChatViewModel()
        var transcriptNotifications = 0
        let subscription = subject.objectWillChange.sink { transcriptNotifications += 1 }
        defer { subscription.cancel() }
        let composerChange = expectation(description: "Composer observes the draft")
        withObservationTracking {
            _ = subject.draft
            _ = subject.canSend(isRunning: true, selectedModelID: "model")
        } onChange: {
            composerChange.fulfill()
        }

        subject.draft = "Hello"

        XCTAssertEqual(transcriptNotifications, 0, "Typing must not invalidate transcript observers")
        XCTAssertTrue(subject.canSend(isRunning: true, selectedModelID: "model"))
        wait(for: [composerChange], timeout: 0.1)
    }

    func testInitialComposerAndRequestStateIsIdle() {
        let subject = ChatViewModel()

        XCTAssertEqual(subject.draft, "")
        XCTAssertTrue(subject.pendingImageAttachments.isEmpty)
        XCTAssertFalse(subject.hasPendingRequests)
        XCTAssertFalse(subject.isCurrentSessionSending)
        XCTAssertTrue(subject.currentSessionQueuedPrompts.isEmpty)
    }

    func testCanSendRequiresRunningServerModelAndContent() {
        let subject = ChatViewModel()

        subject.draft = "Hello"

        XCTAssertFalse(subject.canSend(isRunning: false, selectedModelID: "model"))
        XCTAssertFalse(subject.canSend(isRunning: true, selectedModelID: nil))
        XCTAssertFalse(subject.canSend(isRunning: true, selectedModelID: ""))
        XCTAssertTrue(subject.canSend(isRunning: true, selectedModelID: "model"))

        subject.draft = "  \n  "

        XCTAssertFalse(subject.canSend(isRunning: true, selectedModelID: "model"))
    }

    func testPendingAttachmentEnablesSendAndCanBeRemoved() {
        let subject = ChatViewModel()
        let attachment = ChatImageAttachment(
            filename: "reference.png",
            mimeType: "image/png",
            base64Data: "AA=="
        )

        subject.stageAttachment(attachment)

        XCTAssertEqual(subject.pendingImageAttachments, [attachment])
        XCTAssertTrue(subject.canSend(isRunning: true, selectedModelID: "model"))

        subject.removePendingImageAttachment(attachment.id)

        XCTAssertTrue(subject.pendingImageAttachments.isEmpty)
        XCTAssertFalse(subject.canSend(isRunning: true, selectedModelID: "model"))
    }

    func testPastingTextDoesNotSetAttachmentImportError() {
        let subject = ChatViewModel()
        let pasteboard = NSPasteboard(name: NSPasteboard.Name(UUID().uuidString))
        pasteboard.clearContents()
        pasteboard.setString("Plain text", forType: .string)

        XCTAssertFalse(subject.attachAttachments(from: pasteboard))
        XCTAssertNil(subject.attachmentImportError)
        XCTAssertTrue(subject.pendingImageAttachments.isEmpty)
    }

    func testDroppedImageProviderStagesAttachment() async throws {
        let subject = ChatViewModel()
        let provider = NSItemProvider()
        let png = try XCTUnwrap(Data(base64Encoded:
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        ))
        provider.registerDataRepresentation(
            forTypeIdentifier: UTType.png.identifier,
            visibility: .all
        ) { completion in
            completion(png, nil)
            return nil
        }
        let attachmentStaged = expectation(description: "Dropped image is staged")
        let subscription = subject.$pendingImageAttachments.dropFirst().sink { attachments in
            if !attachments.isEmpty {
                attachmentStaged.fulfill()
            }
        }
        defer { subscription.cancel() }

        XCTAssertTrue(subject.loadAttachments(from: [provider]))
        await fulfillment(of: [attachmentStaged], timeout: 1)
        XCTAssertEqual(subject.pendingImageAttachments.count, 1)
        XCTAssertEqual(subject.pendingImageAttachments[0].filename, "Dropped Image.png")
        XCTAssertNil(subject.attachmentImportError)
    }

    func testDroppedDocumentURLStagesAttachmentInsteadOfPastingPath() throws {
        let subject = ChatViewModel()
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("Nativ-Dropped-Document-\(UUID().uuidString).txt")
        try Data("Document contents".utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let pasteboard = NSPasteboard(name: NSPasteboard.Name(UUID().uuidString))
        pasteboard.clearContents()
        pasteboard.writeObjects([url as NSURL])

        XCTAssertTrue(subject.attachAttachments(from: pasteboard))
        XCTAssertEqual(subject.pendingImageAttachments.count, 1)
        XCTAssertEqual(subject.pendingImageAttachments[0].filename, url.lastPathComponent)
        XCTAssertEqual(subject.pendingImageAttachments[0].chatAttachmentKind, .document(.plainText))
        XCTAssertNil(subject.attachmentImportError)
    }

    func testUnavailableReasonUsesServerAndModelPreconditions() {
        let subject = ChatViewModel()

        XCTAssertEqual(
            subject.unavailableReason(isRunning: false, selectedModelID: "model"),
            "Server is stopped."
        )
        XCTAssertEqual(
            subject.unavailableReason(isRunning: true, selectedModelID: nil),
            "Choose a model in Models."
        )
        XCTAssertNil(subject.unavailableReason(isRunning: true, selectedModelID: "model"))
    }

    func testGeneratedChatTitlesUseTypographicEllipsis() {
        let title = ChatSession.defaultTitle(
            for: [ChatTranscriptMessage(role: .user, content: String(repeating: "a", count: 80))]
        )

        XCTAssertEqual(title.count, 56)
        XCTAssertTrue(title.hasSuffix("…"))
    }
}

private final class RecoveryRequestRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var requests: [MLXJSONValue] = []
    var values: [MLXJSONValue] { lock.withLock { requests } }
    func append(_ request: MLXJSONValue) { lock.withLock { requests.append(request) } }
}

@MainActor
final class ChatResponseResumptionTests: XCTestCase {
    func testOnlyUnavailableCheckpointsEndResumption() {
        for message in [
            "This response checkpoint is no longer available. Regenerate the response to continue.",
            "The inference checkpoint is no longer available. Regenerate the response.",
            "The inference checkpoint expired. Regenerate the response.",
            "The inference checkpoint was evicted to release cache memory. Regenerate the response.",
            "The model was unloaded. Regenerate the response.",
        ] {
            XCTAssertTrue(NativChatError.httpStatus(409, #"{"error":{"message":"\#(message)"}}"#).isContinuationUnavailable)
            XCTAssertTrue(NativChatError.httpStatus(409, #"{"detail":"\#(message)"}"#).isContinuationUnavailable)
            XCTAssertTrue(NativChatError.serverError(message).isContinuationUnavailable)
            XCTAssertFalse(NativChatError.httpStatus(503, message).isContinuationUnavailable)
        }
        for message in ["Invalid response checkpoint.", "Invalid response checkpoint text offsets.",
                        "The interrupted response has not started generating yet.", "Conflict"] {
            XCTAssertFalse(NativChatError.httpStatus(409, message).isContinuationUnavailable)
        }
    }

    func testExpiredCheckpointReturnsToNormalComposerAndPersistsAcrossBothAPIs() async throws {
        for responses in [false, true] {
            let requests = RecoveryRequestRecorder()
            let server = try ChatTimeoutHTTPFixture(delays: [0], responder: { headers, data in
                if headers.hasPrefix("GET /health ") {
                    return (200, #"{"effective_context_limit":8192}"#)
                }
                if headers.hasPrefix("POST /v1/responses/input_tokens ") {
                    return (200, #"{"input_tokens":100}"#)
                }
                let request = (try? MLXJSONValue(jsonData: data)) ?? .null
                requests.append(request)
                if request["continuation"] != nil {
                    return (409, #"{"error":{"message":"This response checkpoint is no longer available. Regenerate the response to continue."}}"#)
                }
                let event = responses
                    ? #"{"type":"response.completed","response":{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"A fresh answer."}]}]}}"#
                    : #"{"choices":[{"delta":{"content":"A fresh answer."},"finish_reason":"stop"}]}"#
                return (200, "data: \(event)\n\ndata: [DONE]\n\n")
            })
            let url = try await server.start()
            defer { server.stop() }
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: directory) }
            let chat = try await stoppedChat(directory: directory, responses: responses)
            let original = chat.messages
            let sessionID = try XCTUnwrap(chat.currentSessionID)
            let response = try XCTUnwrap(original.last)
            let settings = NativSettings(languageModelID: "model", serverHost: "127.0.0.1",
                                         serverPort: try XCTUnwrap(url.port), compactionEnabled: responses)
            chat.draft = "Keep this draft"

            chat.resumeResponse(settings: settings, languageModelSupportsTools: false, languageModelSupportsVision: false)
            try await waitForRecovery(chat)

            XCTAssertEqual(requests.values.count, 1, "Expiry must not silently regenerate")
            XCTAssertEqual(chat.messages.map(\.id), original.map(\.id))
            XCTAssertEqual(chat.messages.last?.content, response.content)
            XCTAssertEqual(chat.messages.last?.reasoningContent, response.reasoningContent)
            XCTAssertFalse(chat.messages.last?.isInterrupted == true)
            XCTAssertNil(chat.messages.last?.continuation)
            XCTAssertFalse(chat.canResumeResponse)
            XCTAssertEqual(chat.draft, "Keep this draft")
            XCTAssertTrue(chat.canSend(isRunning: true, selectedModelID: "model"))
            XCTAssertFalse(chat.shouldResumeFromComposer)
            XCTAssertNil(chat.responseResumptionError)
            chat.draft = ""
            XCTAssertFalse(chat.shouldResumeFromComposer, "An empty composer returns to normal Send mode")
            XCTAssertFalse(chat.canSend(isRunning: true, selectedModelID: "model"))

            let reloaded = ChatViewModel(sessionDirectory: directory)
            try await waitForRecovery(reloaded)
            XCTAssertEqual(reloaded.currentSessionID, sessionID)
            XCTAssertFalse(reloaded.canResumeResponse)
            XCTAssertFalse(reloaded.shouldResumeFromComposer)
            XCTAssertNil(reloaded.messages.last?.continuation)
            XCTAssertNil(reloaded.responseResumptionError)
            reloaded.resumeResponse(settings: settings, languageModelSupportsTools: false, languageModelSupportsVision: false)
            try await waitForRecovery(reloaded)

            XCTAssertEqual(requests.values.count, 1, "The expired checkpoint must not be retried or regenerated")
            XCTAssertEqual(reloaded.messages.map(\.id), original.map(\.id))
            XCTAssertEqual(Array(reloaded.messages.dropLast()), Array(original.dropLast()))
            XCTAssertEqual(reloaded.messages.last?.content, response.content)
            XCTAssertEqual(reloaded.messages.last?.reasoningContent, response.reasoningContent)
            reloaded.draft = "A new question"
            XCTAssertTrue(reloaded.canSend(isRunning: true, selectedModelID: "model"))
            let history = ChatViewModel.completionMessages(systemPrompt: "System",
                transcript: reloaded.messages[...], includesImages: true)
            XCTAssertEqual(history.last?.textContent, response.content, "The partial answer remains ordinary conversation history")
        }
    }

    func testRetryableFailuresKeepCheckpointAndResumeAction() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let chat = try await stoppedChat(directory: directory, responses: false)
        let original = chat.messages
        let response = try XCTUnwrap(original.last)
        let errors: [Error] = [URLError(.timedOut), NativChatError.httpStatus(503, "Unavailable"),
                              NativChatError.httpStatus(409, "The interrupted response has not started generating yet.")]
        for error in errors {
            chat.recordResumptionFailure(error, responseID: response.id, in: try XCTUnwrap(chat.currentSessionID))
            XCTAssertEqual(chat.messages, original)
            XCTAssertTrue(chat.shouldResumeFromComposer)
            XCTAssertEqual(chat.responseResumptionError, error.localizedDescription)
        }
    }

    func testAdvertisedTimeoutStartsAtStopAndDoesNotExtendOnRepeatedCancellation() throws {
        var response = ChatTranscriptMessage(role: .assistant, content: "Partial")
        response.continuation = try JSONDecoder().decode(MLXGenerationContinuation.self,
            from: Data(#"{"id":"saved","cursor":1,"content":7,"reasoning":0,"responses":false,"idle_timeout_seconds":60}"#.utf8))
        XCTAssertNil(response.continuationExpiresAt, "Streaming events do not start the idle clock")
        let stoppedAt = Date(timeIntervalSince1970: 1_000)
        response.markInterrupted(at: stoppedAt)
        XCTAssertEqual(response.continuationExpiresAt, stoppedAt.addingTimeInterval(60))
        response.markInterrupted(at: stoppedAt.addingTimeInterval(20))
        XCTAssertEqual(response.continuationExpiresAt, stoppedAt.addingTimeInterval(60))
        let reloaded = try JSONDecoder().decode(ChatTranscriptMessage.self, from: JSONEncoder().encode(response))
        XCTAssertEqual(reloaded.continuationExpiresAt, response.continuationExpiresAt)
        XCTAssertNil(ChatResponseResumption.pending(in: [
            ChatTranscriptMessage(role: .user, content: "Task"), reloaded
        ]), "An expired deadline must block a resume even before the timer callback")
    }

    func testAutomaticExpiryPreservesDraftAndHistoryAndDoesNotResetOnLoad() async throws {
        for age in [0.0, 10.0] {
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: directory) }
            let chat = try await stoppedChat(directory: directory, responses: false, timeout: 0.25,
                                             stoppedAt: Date().addingTimeInterval(-age))
            let original = chat.messages
            chat.draft = "My next question"
            for _ in 0..<200 {
                if chat.messages.last?.isInterrupted == false { break }
                try await Task.sleep(for: .milliseconds(10))
            }
            XCTAssertFalse(chat.messages.last?.isInterrupted == true)
            XCTAssertNil(chat.messages.last?.continuation)
            XCTAssertNil(chat.messages.last?.continuationExpiresAt)
            XCTAssertFalse(chat.canResumeResponse)
            XCTAssertNil(chat.responseResumptionError)
            XCTAssertEqual(chat.draft, "My next question")
            XCTAssertEqual(chat.messages.map(\.id), original.map(\.id))
            XCTAssertEqual(chat.messages.map(\.content), original.map(\.content))
            XCTAssertEqual(chat.messages.map(\.reasoningContent), original.map(\.reasoningContent))
            let reloaded = ChatViewModel(sessionDirectory: directory)
            try await waitForRecovery(reloaded)
            XCTAssertFalse(reloaded.canResumeResponse)
            XCTAssertNil(reloaded.messages.last?.continuation)
        }
    }

    func testChangingChatsCancelsOldTimerAndExpiredChatClearsOnReturn() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let chat = try await stoppedChat(directory: directory, responses: false, timeout: 0.2)
        let stoppedID = try XCTUnwrap(chat.currentSessionID)
        chat.createSession()
        let newID = chat.currentSessionID
        chat.draft = "Draft in another chat"
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertEqual(chat.currentSessionID, newID)
        XCTAssertTrue(chat.messages.isEmpty)
        XCTAssertEqual(chat.draft, "Draft in another chat")
        chat.selectSession(stoppedID)
        XCTAssertFalse(chat.canResumeResponse)
        for _ in 0..<200 {
            if chat.messages.last?.continuation == nil { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertNil(chat.messages.last?.continuation)
        XCTAssertFalse(chat.messages.last?.isInterrupted == true)
    }

    func testOldExpiryDoesNotInterruptAnActiveResume() async throws {
        let server = try ChatTimeoutHTTPFixture(delays: [0, 3], responder: { headers, _ in
            if headers.hasPrefix("GET /health ") {
                return (200, #"{"effective_context_limit":8192}"#)
            }
            return (200, "data: {\"choices\":[{\"delta\":{\"content\":\" Resumed.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
        })
        let url = try await server.start()
        defer { server.stop() }
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let chat = try await stoppedChat(directory: directory, responses: false, timeout: 2)
        let original = try XCTUnwrap(chat.messages.last)
        XCTAssertTrue(chat.canResumeResponse)
        let settings = NativSettings(languageModelID: "model", serverHost: "127.0.0.1",
                                    serverPort: try XCTUnwrap(url.port), compactionEnabled: false)
        chat.resumeResponse(settings: settings, languageModelSupportsTools: false, languageModelSupportsVision: false)
        let deadline = try XCTUnwrap(original.continuationExpiresAt)
        try await Task.sleep(for: .seconds(max(0, deadline.timeIntervalSinceNow) + 0.1))
        XCTAssertTrue(chat.isCurrentSessionSending)
        XCTAssertEqual(chat.messages.last?.continuation, original.continuation)
        try await waitForRecovery(chat)
        XCTAssertEqual(chat.messages.last?.id, original.id)
        XCTAssertEqual(chat.messages.last?.content, original.content + " Resumed.")
        XCTAssertFalse(chat.canResumeResponse)
        XCTAssertNil(chat.messages.last?.continuationExpiresAt)
    }

    private func stoppedChat(directory: URL, responses: Bool, timeout: TimeInterval? = nil,
                             stoppedAt: Date = Date()) async throws -> ChatViewModel {
        let call = MLXChatToolCall(id: "read", function: .init(name: "read_file", arguments: "{}"))
        var response = ChatTranscriptMessage(role: .assistant, content: "An unfinished answer",
                                             reasoningContent: "An unfinished thought", modelID: "model")
        let timeoutField = timeout.map { ",\"idle_timeout_seconds\":\($0)" } ?? ""
        response.continuation = try JSONDecoder().decode(MLXGenerationContinuation.self,
            from: Data(#"{"id":"expired","cursor":2,"content":20,"reasoning":21,"responses":\#(responses)\#(timeoutField)}"#.utf8))
        response.markInterrupted(at: stoppedAt)
        let messages = [ChatTranscriptMessage(role: .user, content: "Original task"),
                        ChatTranscriptMessage(role: .assistant, content: "", toolCalls: [call]),
                        ChatTranscriptMessage(role: .tool, content: "Saved tool result", toolCallID: call.id,
                                              toolName: "read_file", toolStatus: .succeeded), response]
        let session = ChatSession(id: UUID(), title: "Recovery", createdAt: Date(), updatedAt: Date(), messages: messages)
        XCTAssertTrue(ChatSessionStore(chatDirectory: directory).saveSession(session))
        let chat = ChatViewModel(sessionDirectory: directory)
        try await waitForRecovery(chat)
        return chat
    }

    private func waitForRecovery(_ chat: ChatViewModel) async throws {
        for _ in 0..<1_000 {
            if !chat.isLoadingSessions && !chat.hasPendingRequests { break }
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTAssertFalse(chat.isLoadingSessions)
        XCTAssertFalse(chat.hasPendingRequests)
    }

    func testCheckpointTravelsWithResponseDeltaAndBothRequestFormats() throws {
        var stream = MLXResponseStream()
        let delta = try XCTUnwrap(stream.consume(#"{"type":"response.output_text.delta","delta":" unfinished","continuation":{"id":"saved","cursor":17,"content":11,"reasoning":8,"responses":true,"idle_timeout_seconds":60}}"#))
        XCTAssertEqual(delta.content, " unfinished")
        let checkpoint = try XCTUnwrap(delta.continuation)
        XCTAssertEqual(checkpoint.cursor, 17)
        XCTAssertEqual(checkpoint.idleTimeoutSeconds, 60)
        var request = MLXChatCompletionRequest(model: "model", messages: [
            .init(role: "user", content: "Original task"), .init(role: "assistant", content: " unfinished")
        ], maxTokens: 100, temperature: 0, topK: 0, topP: 1, minP: 0)
        request.resumable = true
        request.continuation = checkpoint
        let expected = try MLXJSONValue(jsonData: JSONEncoder().encode(checkpoint))
        let chat = try MLXJSONValue(jsonData: JSONEncoder().encode(request))
        XCTAssertEqual(chat["continuation"], expected)
        XCTAssertNil(chat["transient_context"])
        let responseRequest = try NativResponsesClient(baseURL: URL(string: "http://localhost:8080")!, tenant: "test")
            .makeResponseRequest(request, input: NativResponsesClient.inputItems(request.messages), compactThreshold: 4_096)
        let response = try MLXJSONValue(jsonData: XCTUnwrap(responseRequest.httpBody))
        XCTAssertEqual(response["continuation"], expected)
        XCTAssertNil(response["transient_context"])
    }

    func testResumeReusesTheResponseRowAndPreservesPartialTextAndReasoning() throws {
        let user = ChatTranscriptMessage(role: .user, content: "Explain this")
        var response = ChatTranscriptMessage(role: .assistant, content: "The answer is",
            reasoningContent: "Considering", modelID: "model")
        response.isInterrupted = true
        var settings = NativSettings()
        settings.languageModelID = "model"
        var resumed = ChatResponseResumption.streamingMessage(from: response, settings: settings)
        XCTAssertEqual(resumed.id, response.id)
        XCTAssertEqual(resumed.content, response.content)
        XCTAssertEqual(resumed.reasoningContent, response.reasoningContent)
        XCTAssertTrue(resumed.isStreaming)
        XCTAssertFalse(resumed.isInterrupted)

        resumed.content += " 42."
        let items = ChatTranscriptPresentation.items(from: [user, resumed])
        XCTAssertEqual(items.count, 2)
        XCTAssertEqual(items.last?.id, response.id)
        guard case .message(let visible) = items.last else { return XCTFail("Expected the original response row") }
        XCTAssertEqual(visible.content, "The answer is 42.")

        resumed.isInterrupted = true
        resumed.isStreaming = false
        let restarted = ChatResponseResumption.streamingMessage(from: resumed, settings: settings)
        XCTAssertEqual(restarted.id, response.id)
        XCTAssertEqual(restarted.content, "The answer is 42.")
        let restored = try JSONDecoder().decode(ChatTranscriptMessage.self, from: JSONEncoder().encode(resumed))
        XCTAssertEqual(ChatResponseResumption.pending(in: [user, restored])?.responseMessageID, response.id)
    }

    func testResumeRemovesTheCancellationPlaceholderBeforeAppending() {
        for role in [ChatTranscriptMessage.Role.error, .assistant] {
            var response = ChatTranscriptMessage(role: role, content: "Response canceled.", reasoningContent: "Thinking")
            response.isInterrupted = true
            let resumed = ChatResponseResumption.streamingMessage(from: response, settings: NativSettings())
            XCTAssertEqual(resumed.id, response.id)
            XCTAssertEqual(resumed.role, .assistant)
            XCTAssertTrue(resumed.content.isEmpty)
            XCTAssertEqual(resumed.reasoningContent, "Thinking")
        }
    }

    func testOnlyTheLatestInterruptedResponseCanResume() {
        let user = ChatTranscriptMessage(role: .user, content: "Explain this")
        var response = ChatTranscriptMessage(role: .assistant, content: "First,")
        XCTAssertNil(ChatResponseResumption.pending(in: [user, response]))
        response.isInterrupted = true
        XCTAssertEqual(ChatResponseResumption.pending(in: [user, response]),
                       ChatResponseResumption(userMessageID: user.id, responseMessageID: response.id))
        XCTAssertNil(ChatResponseResumption.pending(in: [user, response,
            ChatTranscriptMessage(role: .user, content: "A different question")]))
        XCTAssertNil(ChatResponseResumption.pending(in: [user, response,
            ChatTranscriptMessage(role: .assistant, content: "the rest of the answer.")]))
        response.isStreaming = true
        XCTAssertNil(ChatResponseResumption.pending(in: [user, response]))
    }

    func testStopBeforeFirstTokenAndDuringReasoningRemainResumable() {
        let user = ChatTranscriptMessage(role: .user, content: "Explain this")
        for role in [ChatTranscriptMessage.Role.error, .assistant] {
            var response = ChatTranscriptMessage(role: role, content: "Response canceled.",
                reasoningContent: role == .assistant ? "Considering the question" : "")
            response.isInterrupted = true
            XCTAssertEqual(ChatResponseResumption.pending(in: [user, response])?.responseMessageID, response.id)
        }
    }

    func testResumeFollowsToolReceiptsButPrecedesQueuedUserMessages() throws {
        let user = ChatTranscriptMessage(role: .user, content: "Update the file")
        let call = MLXChatToolCall(id: "write", function: .init(name: "write_file", arguments: "{}"))
        var response = ChatTranscriptMessage(role: .assistant, content: "Updating", toolCalls: [call])
        response.isInterrupted = true
        let receipt = ChatTranscriptMessage(role: .tool, content: "Cancelled", toolCallID: call.id,
                                           toolName: call.function?.name, toolStatus: .cancelled)
        let queued = ChatTranscriptMessage(role: .user, content: "Next request")
        XCTAssertEqual(ChatResponseResumption.pending(in: [user, response, receipt])?.responseMessageID, response.id)
        XCTAssertEqual(ChatResponseResumption.insertionAnchor(after: response.id, in: [user, response]), response.id)
        XCTAssertEqual(ChatResponseResumption.insertionAnchor(after: response.id,
            in: [user, response, receipt, queued]), receipt.id)
        XCTAssertNil(ChatResponseResumption.insertionAnchor(after: UUID(), in: [user, response]))

        let history = ChatViewModel.completionMessages(systemPrompt: "System",
            transcript: [user, response, receipt][...], includesImages: true)
        var request = MLXChatCompletionRequest(model: "model", messages: history, maxTokens: 100,
                                              temperature: 0, topK: 0, topP: 1, minP: 0)
        request.resumable = true
        XCTAssertEqual(history.map(\.role), ["system", "user", "assistant", "tool"])
        XCTAssertEqual(history[2].toolCalls, [call])
        XCTAssertEqual(history[2].textContent, "Updating")
        XCTAssertEqual(history[3].toolCallID, call.id)
        let wire = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(request)) as? [String: Any])
        XCTAssertNil(wire["transient_context"])
        XCTAssertEqual(wire["resumable"] as? Bool, true)
        XCTAssertEqual((wire["messages"] as? [Any])?.count, 4)
        let input = try NativResponsesClient.inputItems(history)
        let responsesRequest = try NativResponsesClient(baseURL: URL(string: "http://localhost:8080")!, tenant: "resume")
            .makeResponseRequest(request, input: input, compactThreshold: 4_096)
        let responsesWire = try MLXJSONValue(jsonData: XCTUnwrap(responsesRequest.httpBody))
        XCTAssertNil(responsesWire["transient_context"])
        XCTAssertEqual(responsesWire["resumable"], .bool(true))
        XCTAssertEqual(responsesWire["input"], .array(input))
    }

    func testInterruptionSurvivesPersistenceAndLegacyMessagesDefaultToCompleted() throws {
        var response = ChatTranscriptMessage(role: .assistant, content: "A partial answer")
        response.isInterrupted = true
        response.continuation = try JSONDecoder().decode(MLXGenerationContinuation.self,
            from: Data(#"{"id":"checkpoint","cursor":23,"content":16,"reasoning":0,"responses":true}"#.utf8))
        let restored = try JSONDecoder().decode(ChatTranscriptMessage.self, from: JSONEncoder().encode(response))
        XCTAssertTrue(restored.isInterrupted)
        XCTAssertEqual(restored.continuation, response.continuation)
        XCTAssertEqual(restored.content, response.content)
        response.isInterrupted = false
        let legacyData = try JSONEncoder().encode(response)
        XCTAssertFalse(String(decoding: legacyData, as: UTF8.self).contains("isInterrupted"))
        XCTAssertFalse(try JSONDecoder().decode(ChatTranscriptMessage.self, from: legacyData).isInterrupted)
    }

    func testLegacyRestartStateLoadsAsOrdinaryHistory() throws {
        let user = ChatTranscriptMessage(role: .user, content: "Original task")
        var response = ChatTranscriptMessage(role: .assistant, content: "A partial answer",
                                             reasoningContent: "A partial thought")
        response.isInterrupted = true
        response.continuation = try JSONDecoder().decode(MLXGenerationContinuation.self,
            from: Data(#"{"id":"expired","cursor":23,"content":16,"reasoning":0,"responses":true}"#.utf8))
        var legacy = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(response)) as? [String: Any])
        legacy["requiresRestart"] = true
        let restored = try JSONDecoder().decode(ChatTranscriptMessage.self,
            from: JSONSerialization.data(withJSONObject: legacy))
        XCTAssertEqual(restored.content, response.content)
        XCTAssertEqual(restored.reasoningContent, response.reasoningContent)
        XCTAssertFalse(restored.isInterrupted)
        XCTAssertNil(restored.continuation)
        XCTAssertNil(ChatResponseResumption.pending(in: [user, restored]))
        let saved = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(restored)) as? [String: Any])
        XCTAssertNil(saved["requiresRestart"])
    }

    func testLoadedChatOffersResumeWithoutConsumingDraftAndRespectsEditingAndWindowOwnership() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let user = ChatTranscriptMessage(role: .user, content: "Explain this")
        var response = ChatTranscriptMessage(role: .assistant, content: "First,")
        response.isInterrupted = true
        let session = ChatSession(id: UUID(), title: "Resume", createdAt: Date(), updatedAt: Date(),
                                  messages: [user, response])
        XCTAssertTrue(ChatSessionStore(chatDirectory: directory).saveSession(session))
        let activity = InferenceActivityCoordinator()
        let chat = ChatViewModel(inferenceActivity: activity, sessionDirectory: directory)
        for _ in 0..<1_000 {
            if !chat.isLoadingSessions { break }
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTAssertFalse(chat.isLoadingSessions)
        XCTAssertTrue(chat.canResumeResponse)
        XCTAssertTrue(chat.shouldResumeFromComposer)
        chat.draft = "Unsent draft"
        XCTAssertTrue(chat.canResumeResponse)
        XCTAssertFalse(chat.shouldResumeFromComposer)
        chat.beginEditingUserMessage(user.id)
        XCTAssertFalse(chat.canResumeResponse)
        chat.cancelPromptEditing()
        XCTAssertEqual(chat.draft, "Unsent draft")
        XCTAssertTrue(chat.canResumeResponse)
        chat.draft = ""
        XCTAssertTrue(chat.shouldResumeFromComposer)
        let attachment = ChatImageAttachment(filename: "photo.png", mimeType: "image/png", base64Data: "AA==")
        chat.stageAttachment(attachment)
        XCTAssertFalse(chat.shouldResumeFromComposer)
        chat.removePendingImageAttachment(attachment.id)
        XCTAssertTrue(chat.shouldResumeFromComposer)
        let operationID = UUID()
        XCTAssertTrue(activity.begin(resource: .chat(session.id), windowID: UUID(), operationID: operationID))
        XCTAssertFalse(chat.canResumeResponse)
        activity.end(resource: .chat(session.id), operationID: operationID)
        XCTAssertTrue(chat.canResumeResponse)
        chat.createSession()
        XCTAssertFalse(chat.canResumeResponse)
    }
}

final class MediaAssetPersistenceTests: XCTestCase {
    func testChatSessionStoresBinaryOutsideJSONAndLoadsSummaryLazily() throws {
        let fixture = try makeFixture()
        let payload = Data(repeating: 0xAB, count: 2 * 1_024 * 1_024)
        let attachment = ChatImageAttachment(
            filename: "large.png",
            mimeType: "image/png",
            base64Data: payload.base64EncodedString()
        )
        let now = Date()
        let session = ChatSession(
            id: UUID(),
            title: "Asset test",
            createdAt: now,
            updatedAt: now,
            messages: [ChatTranscriptMessage(role: .user, content: "hello", imageAttachments: [attachment])]
        )

        fixture.chatStore.saveSession(session)

        let json = try String(contentsOf: fixture.chatStore.sessionURL(for: session.id), encoding: .utf8)
        XCTAssertFalse(json.contains("base64Data"))
        XCTAssertTrue(json.contains("relativePath"))
        XCTAssertLessThan(json.utf8.count, 10_000)

        let loaded = try XCTUnwrap(fixture.chatStore.loadSessions().first)
        let migratedAsset = try XCTUnwrap(loaded.messages[0].imageAttachments[0].asset)
        XCTAssertEqual(fixture.mediaStore.data(for: migratedAsset), payload)
    }

    func testLegacyCacheMigrationIsIdempotentAndRemovesOriginal() throws {
        let fixture = try makeFixture()
        let sessions = fixture.legacyChat.appendingPathComponent("Sessions", isDirectory: true)
        try FileManager.default.createDirectory(at: sessions, withIntermediateDirectories: true)
        let payload = Data(repeating: 0xCD, count: 512 * 1_024)
        let now = Date()
        let session = ChatSession(
            id: UUID(),
            title: "Legacy",
            createdAt: now,
            updatedAt: now,
            messages: [ChatTranscriptMessage(
                role: .user,
                content: "legacy",
                imageAttachments: [ChatImageAttachment(
                    filename: "legacy.png",
                    mimeType: "image/png",
                    base64Data: payload.base64EncodedString()
                )]
            )]
        )
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let legacyURL = sessions.appendingPathComponent("\(session.id.uuidString).json")
        try encoder.encode(session).write(to: legacyURL)

        XCTAssertEqual(fixture.chatStore.loadSessions().map(\.id), [session.id])
        XCTAssertEqual(fixture.chatStore.loadSessions().map(\.id), [session.id])
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacyURL.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.legacyChat.path))
        let migratedJSON = try String(contentsOf: fixture.chatStore.sessionURL(for: session.id), encoding: .utf8)
        XCTAssertFalse(migratedJSON.contains("base64Data"))
        let migratedAsset = try XCTUnwrap(
            fixture.chatStore.loadSession(id: session.id)?.messages[0].imageAttachments[0].asset
        )
        XCTAssertEqual(fixture.mediaStore.data(for: migratedAsset), payload)
    }

    func testDeletedMigratedChatStaysDeletedAfterSaveAndRelaunch() throws {
        let fixture = try makeFixture()
        let legacySessions = fixture.legacyChat.appendingPathComponent("Sessions", isDirectory: true)
        try FileManager.default.createDirectory(at: legacySessions, withIntermediateDirectories: true)
        let now = Date()
        let session = ChatSession(
            id: UUID(), title: "Legacy", createdAt: now, updatedAt: now,
            messages: [ChatTranscriptMessage(role: .user, content: "legacy")]
        )
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let legacyURL = legacySessions.appendingPathComponent("\(session.id.uuidString).json")
        try encoder.encode(session).write(to: legacyURL)
        XCTAssertEqual(fixture.chatStore.loadSessions().map(\.id), [session.id])

        fixture.chatStore.deleteSession(id: session.id)
        XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.chatStore.sessionURL(for: session.id).path))
        let replacement = ChatSession(
            id: UUID(), title: "New chat", createdAt: now, updatedAt: now, messages: []
        )
        XCTAssertTrue(fixture.chatStore.saveSession(replacement))

        let relaunchedStore = ChatSessionStore(
            chatDirectory: fixture.root.appendingPathComponent("Chat", isDirectory: true),
            legacyChatDirectory: fixture.legacyChat,
            mediaStore: fixture.mediaStore
        )
        XCTAssertNil(relaunchedStore.loadSession(id: session.id))
        XCTAssertEqual(relaunchedStore.loadSessions().map(\.id), [replacement.id])
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacyURL.path))
    }

    func testDeletedLegacyTranscriptStaysDeletedAfterRelaunch() throws {
        let fixture = try makeFixture()
        try FileManager.default.createDirectory(at: fixture.legacyChat, withIntermediateDirectories: true)
        let legacyURL = fixture.legacyChat.appendingPathComponent("current.json")
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        try encoder.encode([ChatTranscriptMessage(role: .user, content: "old transcript")])
            .write(to: legacyURL)
        let session = try XCTUnwrap(fixture.chatStore.loadSessions().first)

        fixture.chatStore.deleteSession(id: session.id)
        let relaunchedStore = ChatSessionStore(
            chatDirectory: fixture.root.appendingPathComponent("Chat", isDirectory: true),
            legacyChatDirectory: fixture.legacyChat,
            mediaStore: fixture.mediaStore
        )
        XCTAssertTrue(relaunchedStore.loadSessions().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacyURL.path))
    }

    func testFailedLegacyChatMigrationRetriesBeforeMarkingComplete() throws {
        let fixture = try makeFixture()
        let legacySessions = fixture.legacyChat.appendingPathComponent("Sessions", isDirectory: true)
        try FileManager.default.createDirectory(at: legacySessions, withIntermediateDirectories: true)
        let now = Date()
        let session = ChatSession(
            id: UUID(), title: "Legacy", createdAt: now, updatedAt: now,
            messages: [ChatTranscriptMessage(role: .user, content: "legacy")]
        )
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        try encoder.encode(session).write(to: legacySessions.appendingPathComponent("\(session.id.uuidString).json"))

        let destination = fixture.chatStore.sessionURL(for: session.id).deletingLastPathComponent()
        try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        // A regular file prevents the session directory from being created on the first attempt.
        try Data().write(to: destination)
        XCTAssertTrue(fixture.chatStore.loadSessions().isEmpty)
        XCTAssertTrue(FileManager.default.fileExists(atPath: legacySessions.appendingPathComponent("\(session.id.uuidString).json").path))
        try FileManager.default.removeItem(at: destination)

        let relaunchedStore = ChatSessionStore(
            chatDirectory: fixture.root.appendingPathComponent("Chat", isDirectory: true),
            legacyChatDirectory: fixture.legacyChat,
            mediaStore: fixture.mediaStore
        )
        XCTAssertEqual(relaunchedStore.loadSessions().map(\.id), [session.id])
        relaunchedStore.deleteSession(id: session.id)
        XCTAssertTrue(relaunchedStore.loadSessions().isEmpty)
    }

    func testDeletedMigratedImageSessionStaysDeletedAfterRelaunch() throws {
        let fixture = try makeFixture()
        let legacyDirectory = fixture.root.appendingPathComponent("LegacyImages", isDirectory: true)
        let legacySessions = legacyDirectory.appendingPathComponent("Sessions", isDirectory: true)
        try FileManager.default.createDirectory(at: legacySessions, withIntermediateDirectories: true)
        let now = Date()
        let session = ImageGenerationSession(
            id: UUID(), title: "Legacy image", createdAt: now, updatedAt: now,
            modelKind: .imageGeneration, modelID: "test/model", draftSettings: ImageRequestSettings(),
            activeReference: nil, turns: []
        )
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let legacyURL = legacySessions.appendingPathComponent("\(session.id.uuidString).json")
        try encoder.encode(session).write(to: legacyURL)
        let store = ImageGenerationSessionStore(
            imageDirectory: fixture.root.appendingPathComponent("Images", isDirectory: true),
            legacyImageDirectory: legacyDirectory,
            mediaStore: fixture.mediaStore
        )
        XCTAssertEqual(store.loadSessions().map(\.id), [session.id])
        store.deleteSession(id: session.id)

        let relaunchedStore = ImageGenerationSessionStore(
            imageDirectory: fixture.root.appendingPathComponent("Images", isDirectory: true),
            legacyImageDirectory: legacyDirectory,
            mediaStore: fixture.mediaStore
        )
        XCTAssertNil(relaunchedStore.loadSession(id: session.id))
        XCTAssertTrue(relaunchedStore.loadSessions().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacyURL.path))
    }

    func testCompletedMigrationCleansRemainingOriginalsWithoutRestoringDeletedSessions() throws {
        let fixture = try makeFixture()
        // Simulate a migration completed by an older build, with originals still present and destinations deleted.
        for (legacyName, destinationName) in [("LegacyChat", "Chat"), ("LegacyImages", "Images")] {
            let legacySessions = fixture.root.appendingPathComponent(legacyName).appendingPathComponent("Sessions")
            let destination = fixture.root.appendingPathComponent(destinationName)
            try FileManager.default.createDirectory(at: legacySessions, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
            try Data("{}".utf8).write(to: legacySessions.appendingPathComponent("deleted.json"))
            try Data().write(to: destination.appendingPathComponent(".legacy-cache-migration-complete"))
        }

        XCTAssertTrue(fixture.chatStore.loadSessions().isEmpty)
        let imageStore = ImageGenerationSessionStore(
            imageDirectory: fixture.root.appendingPathComponent("Images"),
            legacyImageDirectory: fixture.root.appendingPathComponent("LegacyImages"),
            mediaStore: fixture.mediaStore
        )
        XCTAssertTrue(imageStore.loadSessions().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.legacyChat.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.root.appendingPathComponent("LegacyImages").path))
    }

    func testLegacyCleanupPreservesCurrentVersionAndUnrelatedFiles() throws {
        let fixture = try makeFixture()
        let now = Date()
        var session = ChatSession(
            id: UUID(), title: "Current", createdAt: now, updatedAt: now,
            messages: [ChatTranscriptMessage(role: .user, content: "current content")]
        )
        XCTAssertTrue(fixture.chatStore.saveSession(session))
        let legacySessions = fixture.legacyChat.appendingPathComponent("Sessions")
        try FileManager.default.createDirectory(at: legacySessions, withIntermediateDirectories: true)
        session.messages = [ChatTranscriptMessage(role: .user, content: "outdated content")]
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let legacyURL = legacySessions.appendingPathComponent("\(session.id.uuidString).json")
        try encoder.encode(session).write(to: legacyURL)
        let unrelatedURL = fixture.legacyChat.appendingPathComponent("unrelated.txt")
        try Data("keep".utf8).write(to: unrelatedURL)

        XCTAssertEqual(fixture.chatStore.loadSessions().first?.messages.first?.content, "current content")
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacyURL.path))
        XCTAssertEqual(try String(contentsOf: unrelatedURL, encoding: .utf8), "keep")
    }

    func testLegacyOriginalIsRetainedIfDestinationCannotBeDecoded() throws {
        let fixture = try makeFixture()
        let legacySessions = fixture.legacyChat.appendingPathComponent("Sessions")
        try FileManager.default.createDirectory(at: legacySessions, withIntermediateDirectories: true)
        let now = Date()
        let session = ChatSession(
            id: UUID(), title: "Legacy", createdAt: now, updatedAt: now,
            messages: [ChatTranscriptMessage(role: .user, content: "recoverable content")]
        )
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let legacyURL = legacySessions.appendingPathComponent("\(session.id.uuidString).json")
        try encoder.encode(session).write(to: legacyURL)
        let destination = fixture.chatStore.sessionURL(for: session.id)
        try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("invalid JSON".utf8).write(to: destination)

        XCTAssertTrue(fixture.chatStore.loadSessions().isEmpty)
        XCTAssertTrue(FileManager.default.fileExists(atPath: legacyURL.path))
        try FileManager.default.removeItem(at: destination)
        XCTAssertEqual(fixture.chatStore.loadSessions().map(\.id), [session.id])
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacyURL.path))
    }

    func testSharedAssetIsDeletedOnlyAfterLastOwnerIsRemoved() throws {
        let fixture = try makeFixture()
        let reference = try fixture.mediaStore.store(
            Data([1, 2, 3]),
            mimeType: "image/png",
            filename: "shared.png"
        )
        let url = try XCTUnwrap(fixture.mediaStore.fileURL(for: reference))
        fixture.mediaStore.updateOwner("chat:a", assets: [reference])
        fixture.mediaStore.updateOwner("image:b", assets: [reference])

        fixture.mediaStore.removeOwner("chat:a", orphanGracePeriod: 0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path))

        fixture.mediaStore.removeOwner("image:b", orphanGracePeriod: 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
    }

    func testImageGenerationSessionPersistsAssetReference() throws {
        let fixture = try makeFixture()
        let payload = Data(repeating: 0xEF, count: 1_024 * 1_024)
        let generated = GeneratedImage(
            imageData: payload,
            mimeType: "image/png",
            width: 512,
            height: 512,
            seed: 42,
            path: nil,
            revisedPrompt: nil,
            mediaStore: fixture.mediaStore
        )
        let now = Date()
        let session = ImageGenerationSession(
            id: UUID(),
            title: "Generated",
            createdAt: now,
            updatedAt: now,
            modelKind: .imageGeneration,
            modelID: "test/model",
            draftSettings: ImageRequestSettings(),
            activeReference: nil,
            turns: [ImageGenerationTurn(
                id: UUID(),
                prompt: "a cat",
                referenceImages: [],
                modelID: "test/model",
                settings: ImageRequestSettings(),
                createdAt: now,
                outputs: [generated],
                status: .completed,
                errorMessage: nil
            )]
        )

        fixture.imageStore.saveSession(session)

        let json = try String(contentsOf: fixture.imageStore.sessionURL(for: session.id), encoding: .utf8)
        XCTAssertFalse(json.contains("imageData"))
        XCTAssertLessThan(json.utf8.count, 12_000)
        XCTAssertEqual(fixture.imageStore.loadSessions().first?.summary.resultCount, 1)
        let outputAsset = try XCTUnwrap(
            fixture.imageStore.loadSession(id: session.id)?.turns[0].outputs[0].asset
        )
        XCTAssertEqual(fixture.mediaStore.data(for: outputAsset), payload)
    }

    private func makeFixture() throws -> (
        root: URL,
        legacyChat: URL,
        mediaStore: MediaAssetStore,
        chatStore: ChatSessionStore,
        imageStore: ImageGenerationSessionStore
    ) {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("NativMediaTests-\(UUID().uuidString)", isDirectory: true)
        let legacyChat = root.appendingPathComponent("LegacyChat", isDirectory: true)
        let mediaStore = MediaAssetStore(rootDirectory: root.appendingPathComponent("Media", isDirectory: true))
        let chatStore = ChatSessionStore(
            chatDirectory: root.appendingPathComponent("Chat", isDirectory: true),
            legacyChatDirectory: legacyChat,
            mediaStore: mediaStore
        )
        let imageStore = ImageGenerationSessionStore(
            imageDirectory: root.appendingPathComponent("Images", isDirectory: true),
            mediaStore: mediaStore
        )
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        return (root, legacyChat, mediaStore, chatStore, imageStore)
    }
}

@MainActor
final class ChatSessionSynchronizationTests: XCTestCase {
    @MainActor
    private struct Fixture {
        let root: URL
        let store: ChatSessionStore
        let hub = PersistedDataChangeHub()
    }

    private func fixture(_ sessions: [ChatSession]) throws -> Fixture {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let store = ChatSessionStore(
            chatDirectory: root.appendingPathComponent("Chat"),
            mediaStore: MediaAssetStore(rootDirectory: root.appendingPathComponent("Media"))
        )
        for session in sessions { XCTAssertTrue(store.saveSession(session)) }
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        return Fixture(root: root, store: store)
    }

    private func session(_ title: String, age: TimeInterval = 0) -> ChatSession {
        let date = Date(timeIntervalSince1970: 1_700_000_000 + age)
        return ChatSession(id: UUID(), title: title, customTitle: title,
                           createdAt: date, updatedAt: date,
                           messages: [ChatTranscriptMessage(role: .user, content: title, createdAt: date)])
    }

    private func subject(_ fixture: Fixture, hub: PersistedDataChangeHub? = nil,
                         windowID: UUID = UUID(),
                         activity: InferenceActivityCoordinator = .init(),
                         search: ChatSearchLibrary = .init()) -> ChatViewModel {
        ChatViewModel(windowID: windowID, persistedDataChanges: hub ?? fixture.hub,
                      inferenceActivity: activity,
                      projectStore: ChatProjectStore(storageURL: fixture.root.appendingPathComponent("Projects.json")),
                      sessionDirectory: fixture.root.appendingPathComponent("Chat"),
                      searchLibrary: search)
    }

    private func loaded(_ subjects: ChatViewModel...) async throws {
        for _ in 0..<1_000 {
            if subjects.allSatisfy({ !$0.isLoadingSessions }) { return }
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTFail("Conversation bootstrap did not finish")
        throw CancellationError()
    }

    private func notify(_ id: UUID, in fixture: Fixture) {
        fixture.hub.send(.chatSession(id), originWindowID: UUID())
    }

    func testNotificationUpdatesOnlyTheChangedConversation() async throws {
        let selected = session("Selected", age: 2)
        var changed = session("Before", age: 1)
        let unrelated = session("Unrelated")
        let fixture = try fixture([selected, changed, unrelated])
        let receiver = subject(fixture)
        try await loaded(receiver)
        // An unreadable unrelated file must not remove an already loaded conversation.
        try Data("invalid JSON".utf8).write(to: fixture.store.sessionURL(for: unrelated.id))
        changed.customTitle = "After"
        changed.messages[0].content = "Updated content"
        XCTAssertTrue(fixture.store.saveSession(changed))

        notify(changed.id, in: fixture)

        XCTAssertEqual(receiver.sessions.count, 3)
        XCTAssertEqual(receiver.sessions.first { $0.id == changed.id }?.title, "After")
        XCTAssertTrue(receiver.conversationText(for: changed.id)?.contains("Updated content") == true)
        XCTAssertTrue(receiver.conversationText(for: unrelated.id)?.contains("Unrelated") == true)
        XCTAssertEqual(receiver.currentSessionID, selected.id)
        XCTAssertEqual(receiver.messages, selected.messages)
    }

    func testConversationTextLabelsEachToolResultByItsTool() async throws {
        var chat = session("Tools")
        chat.messages += [
            ChatTranscriptMessage(role: .tool, content: "Three results", toolName: ChatWebSearchToolRegistry.toolName),
            ChatTranscriptMessage(role: .tool, content: "exit 0", toolName: ChatTerminalToolRegistry.toolName),
            ChatTranscriptMessage(role: .tool, content: "A lighthouse", toolName: ChatImageToolRegistry.generateToolName),
            ChatTranscriptMessage(role: .tool, content: "Pages 1-2", toolName: "mcp__docs__read_pdf"),
        ]
        let fixture = try fixture([chat])
        let receiver = subject(fixture)
        try await loaded(receiver)

        let text = try XCTUnwrap(receiver.conversationText(for: chat.id))

        XCTAssertTrue(text.contains("Web search:\nThree results"), text)
        XCTAssertTrue(text.contains("Command:\nexit 0"), text)
        XCTAssertTrue(text.contains("Image generation:\nA lighthouse"), text)
        XCTAssertTrue(text.contains("Read pdf:\nPages 1-2"), text)
    }

    func testPublicReloadStillReadsTheEntireLibrary() async throws {
        let current = session("Current", age: 2)
        var other = session("Before")
        let fixture = try fixture([current, other])
        let receiver = subject(fixture)
        try await loaded(receiver)
        other.customTitle = "After"
        XCTAssertTrue(fixture.store.saveSession(other))
        let added = session("Added", age: 3)
        XCTAssertTrue(fixture.store.saveSession(added))

        receiver.reloadPersistedSessions()

        XCTAssertEqual(receiver.sessions, fixture.store.loadSessions().map(\.summary).sorted(by: ChatSessionSummary.recencySort))
        XCTAssertEqual(receiver.currentSessionID, current.id)
    }

    func testNewConversationIsInsertedOnceAndSortedByRecency() async throws {
        let original = session("Original")
        let fixture = try fixture([original])
        let receiver = subject(fixture)
        try await loaded(receiver)
        let added = session("New", age: 10)
        XCTAssertTrue(fixture.store.saveSession(added))
        notify(added.id, in: fixture)
        notify(added.id, in: fixture)
        XCTAssertEqual(receiver.sessions.map(\.id), [added.id, original.id])
        XCTAssertEqual(receiver.currentSessionID, original.id)
    }

    func testCurrentConversationUpdatePreservesComposer() async throws {
        var current = session("Current")
        let fixture = try fixture([current])
        let receiver = subject(fixture)
        try await loaded(receiver)
        receiver.draft = "Unsent draft"
        let attachment = ChatImageAttachment(filename: "draft.png", mimeType: "image/png", base64Data: "AA==")
        receiver.stageAttachment(attachment)
        current.messages.append(ChatTranscriptMessage(role: .assistant, content: "New response", createdAt: current.createdAt))
        XCTAssertTrue(fixture.store.saveSession(current))
        notify(current.id, in: fixture)
        XCTAssertEqual(receiver.messages, current.messages)
        XCTAssertEqual(receiver.draft, "Unsent draft")
        XCTAssertEqual(receiver.pendingImageAttachments, [attachment])
    }

    func testDeletingBackgroundConversationPreservesCurrentAndDraft() async throws {
        let current = session("Current", age: 2)
        let background = session("Background")
        let fixture = try fixture([current, background])
        let receiver = subject(fixture)
        try await loaded(receiver)
        receiver.draft = "Keep this"
        fixture.store.deleteSession(id: background.id)
        notify(background.id, in: fixture)
        XCTAssertEqual(receiver.sessions.map(\.id), [current.id])
        XCTAssertEqual(receiver.currentSessionID, current.id)
        XCTAssertEqual(receiver.draft, "Keep this")
    }

    func testDeletingCurrentConversationSelectsNewestRemainingAndClearsComposer() async throws {
        let current = session("Current", age: 3)
        let next = session("Next", age: 2)
        let oldest = session("Oldest")
        let fixture = try fixture([current, next, oldest])
        let receiver = subject(fixture)
        try await loaded(receiver)
        receiver.draft = "Discard this"
        receiver.stageAttachment(ChatImageAttachment(filename: "draft.png", mimeType: "image/png", base64Data: "AA=="))
        fixture.store.deleteSession(id: current.id)
        notify(current.id, in: fixture)
        XCTAssertEqual(receiver.currentSessionID, next.id)
        XCTAssertEqual(receiver.messages, next.messages)
        XCTAssertTrue(receiver.draft.isEmpty)
        XCTAssertTrue(receiver.pendingImageAttachments.isEmpty)
        XCTAssertEqual(receiver.sessions.map(\.id), [next.id, oldest.id])
    }

    func testDeletingLastConversationCreatesOneReplacementAcrossWindows() async throws {
        let original = session("Only")
        let fixture = try fixture([original])
        let first = subject(fixture)
        let second = subject(fixture)
        try await loaded(first, second)
        fixture.store.deleteSession(id: original.id)
        notify(original.id, in: fixture)
        XCTAssertEqual(first.sessions.count, 1)
        XCTAssertEqual(first.sessions.map(\.id), second.sessions.map(\.id))
        XCTAssertEqual(first.sessions.map(\.title), second.sessions.map(\.title))
        XCTAssertEqual(first.sessions.map(\.messageCount), [0])
        XCTAssertEqual(second.sessions.map(\.messageCount), [0])
        XCTAssertEqual(first.currentSessionID, second.currentSessionID)
        XCTAssertNotEqual(first.currentSessionID, original.id)
        XCTAssertTrue(first.messages.isEmpty)
        XCTAssertTrue(second.messages.isEmpty)
    }

    func testMissingAndMalformedChangedFilesMatchFullReload() async throws {
        let current = session("Current", age: 3)
        let corrupt = session("Corrupt", age: 2)
        let removed = session("Removed")
        let fixture = try fixture([current, corrupt, removed])
        let receiver = subject(fixture)
        let reference = subject(fixture, hub: .init())
        try await loaded(receiver, reference)
        try Data("broken".utf8).write(to: fixture.store.sessionURL(for: corrupt.id))
        fixture.store.deleteSession(id: removed.id)
        notify(corrupt.id, in: fixture)
        notify(removed.id, in: fixture)
        notify(UUID(), in: fixture)
        reference.reloadPersistedSessions()
        XCTAssertEqual(receiver.sessions, reference.sessions)
        XCTAssertEqual(receiver.messages, reference.messages)
        XCTAssertEqual(receiver.currentSessionID, reference.currentSessionID)
    }

    func testOwnAndImageNotificationsDoNotReloadChats() async throws {
        var original = session("Before")
        let fixture = try fixture([original])
        let windowID = UUID()
        let receiver = subject(fixture, windowID: windowID)
        try await loaded(receiver)
        original.customTitle = "After"
        XCTAssertTrue(fixture.store.saveSession(original))
        fixture.hub.send(.chatSession(original.id), originWindowID: windowID)
        fixture.hub.send(.imageGenerationSession(original.id), originWindowID: UUID())
        XCTAssertEqual(receiver.sessions.first?.title, "Before")
        notify(original.id, in: fixture)
        XCTAssertEqual(receiver.sessions.first?.title, "After")
    }

    func testNotificationsDuringBootstrapReconcileMultipleIDs() async throws {
        var first = session("First")
        let removed = session("Removed", age: 1)
        let current = session("Current", age: 3)
        let fixture = try fixture([first, removed, current])
        let receiver = subject(fixture)
        XCTAssertTrue(receiver.isLoadingSessions)
        first.customTitle = "Updated during startup"
        XCTAssertTrue(fixture.store.saveSession(first))
        fixture.store.deleteSession(id: removed.id)
        let added = session("Added", age: 2)
        XCTAssertTrue(fixture.store.saveSession(added))
        for id in [first.id, removed.id, added.id, first.id] { notify(id, in: fixture) }
        try await loaded(receiver)
        XCTAssertEqual(receiver.sessions, fixture.store.loadSessions().map(\.summary).sorted(by: ChatSessionSummary.recencySort))
        XCTAssertEqual(receiver.currentSessionID, current.id)
    }

    func testMetadataAndBulkChangesMatchFullReloadAcrossFourWindows() async throws {
        let chats = (0..<5).map { session("Chat \($0)", age: Double($0)) }
        let fixture = try fixture(chats)
        let sender = subject(fixture)
        let receivers = (0..<3).map { _ in subject(fixture) }
        let reference = subject(fixture, hub: .init())
        try await loaded(sender, receivers[0], receivers[1], receivers[2], reference)
        let operations: [() -> Void] = [
            { sender.renameSession(chats[0].id, to: "Renamed") },
            { sender.setPinned(chats[1].id, pinned: true) },
            { sender.applyPinnedOrder([chats[2].id, chats[1].id]) },
            { sender.applySessionOrder(chats.reversed().map(\.id)) },
        ]
        for operation in operations {
            operation()
            reference.reloadPersistedSessions()
            for receiver in receivers {
                XCTAssertEqual(receiver.sessions, reference.sessions)
                XCTAssertEqual(receiver.currentSessionID, reference.currentSessionID)
                XCTAssertEqual(receiver.messages, reference.messages)
                for chat in chats {
                    XCTAssertEqual(receiver.conversationText(for: chat.id), reference.conversationText(for: chat.id))
                }
            }
        }
    }

    func testSearchTracksChangedAddedAndDeletedConversations() async throws {
        var changed = session("Original")
        let current = session("Current", age: 2)
        let fixture = try fixture([current, changed])
        let receiver = subject(fixture)
        try await loaded(receiver)
        try await receiver.searchLibrary.ready()
        changed.messages[0].content = "zebrafish"
        XCTAssertTrue(fixture.store.saveSession(changed))
        notify(changed.id, in: fixture)
        try await receiver.searchLibrary.ready()
        try await receiver.searchLibrary.ready()
        let result = try await receiver.searchLibrary.worker.search("zebrafish")
        XCTAssertEqual(result.messages.map(\.sessionID), [changed.id])
        let old = try await receiver.searchLibrary.worker.search("Original")
        XCTAssertTrue(old.messages.isEmpty)
        fixture.store.deleteSession(id: changed.id)
        notify(changed.id, in: fixture)
        try await receiver.searchLibrary.ready()
        let deleted = try await receiver.searchLibrary.worker.search("zebrafish")
        XCTAssertTrue(deleted.messages.isEmpty)
        let added = session("platypus", age: 3)
        XCTAssertTrue(fixture.store.saveSession(added))
        notify(added.id, in: fixture)
        try await receiver.searchLibrary.ready()
        let inserted = try await receiver.searchLibrary.worker.search("platypus")
        XCTAssertEqual(inserted.messages.map(\.sessionID), [added.id])
    }

    func testUnrelatedChangePreservesPromptEditingAndRestoresOriginalDraft() async throws {
        let current = session("Current", age: 2)
        var other = session("Other")
        let fixture = try fixture([current, other])
        let receiver = subject(fixture)
        try await loaded(receiver)
        receiver.draft = "Original draft"
        receiver.beginEditingUserMessage(current.messages[0].id)
        receiver.draft = "Edited prompt"
        other.customTitle = "Renamed elsewhere"
        XCTAssertTrue(fixture.store.saveSession(other))
        notify(other.id, in: fixture)
        XCTAssertEqual(receiver.promptEditContext?.messageID, current.messages[0].id)
        XCTAssertEqual(receiver.draft, "Edited prompt")
        receiver.cancelPromptEditing()
        XCTAssertEqual(receiver.draft, "Original draft")
    }

    func testCurrentDeletionDiscardsPromptEditing() async throws {
        let current = session("Current", age: 2)
        let other = session("Other")
        let fixture = try fixture([current, other])
        let receiver = subject(fixture)
        try await loaded(receiver)
        receiver.beginEditingUserMessage(current.messages[0].id)
        receiver.draft = "Edited prompt"
        fixture.store.deleteSession(id: current.id)
        notify(current.id, in: fixture)
        XCTAssertNil(receiver.promptEditContext)
        XCTAssertTrue(receiver.draft.isEmpty)
        XCTAssertEqual(receiver.currentSessionID, other.id)
    }

    func testSharedSearchAndRemoteInferenceOwnershipRemainIntact() async throws {
        let current = session("Current", age: 2)
        let other = session("Other")
        let fixture = try fixture([current, other])
        let activity = InferenceActivityCoordinator()
        let search = ChatSearchLibrary()
        let senderID = UUID()
        let sender = subject(fixture, windowID: senderID, activity: activity, search: search)
        let receiver = subject(fixture, activity: activity, search: search)
        try await loaded(sender, receiver)
        try await search.ready()
        let operationID = UUID()
        XCTAssertTrue(activity.begin(resource: .chat(current.id), windowID: senderID, operationID: operationID))
        defer { activity.end(resource: .chat(current.id), operationID: operationID) }
        XCTAssertFalse(receiver.canModifySession(current.id))
        sender.renameSession(current.id, to: "Owned elsewhere")
        sender.renameSession(other.id, to: "Background update")
        XCTAssertEqual(receiver.sessions, sender.sessions)
        XCTAssertFalse(receiver.canModifySession(current.id))
        XCTAssertEqual(receiver.currentSessionID, current.id)
        try await search.ready()
        XCTAssertNil(search.error)
    }

    func testRepeatedMixedNotificationsMatchFullReload() async throws {
        let current = session("Current", age: 10_000)
        var background = (0..<20).map { session("Background \($0)", age: Double($0)) }
        let fixture = try fixture([current] + background)
        let receiver = subject(fixture)
        let reference = subject(fixture, hub: .init())
        try await loaded(receiver, reference)
        for step in 0..<60 {
            let id: UUID
            switch step % 3 {
            case 0:
                let added = session("Added \(step)", age: Double(step + 100))
                background.append(added)
                XCTAssertTrue(fixture.store.saveSession(added))
                id = added.id
            case 1:
                let index = step % background.count
                background[index].messages.append(ChatTranscriptMessage(role: .assistant, content: "Reply \(step)"))
                background[index].customTitle = "Updated \(step)"
                background[index].pinned = step.isMultiple(of: 2)
                background[index].updatedAt = Date(timeIntervalSince1970: 1_700_001_000 + Double(step))
                XCTAssertTrue(fixture.store.saveSession(background[index]))
                id = background[index].id
            default:
                id = background.removeFirst().id
                fixture.store.deleteSession(id: id)
            }
            notify(id, in: fixture)
            reference.reloadPersistedSessions()
            XCTAssertEqual(receiver.sessions, reference.sessions, "Step \(step)")
            XCTAssertEqual(receiver.currentSessionID, current.id)
            XCTAssertEqual(receiver.messages, reference.messages)
            for chat in background {
                XCTAssertEqual(receiver.conversationText(for: chat.id), reference.conversationText(for: chat.id))
            }
        }
    }

    func testTargetedLoadStillMigratesEmbeddedAttachments() async throws {
        var current = session("Current")
        let fixture = try fixture([current])
        let receiver = subject(fixture)
        try await loaded(receiver)
        let payload = Data([1, 2, 3, 4])
        current.messages[0].imageAttachments = [ChatImageAttachment(
            filename: "legacy.png", mimeType: "image/png", base64Data: payload.base64EncodedString())]
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        try encoder.encode(current).write(to: fixture.store.sessionURL(for: current.id))
        notify(current.id, in: fixture)
        let attachment = try XCTUnwrap(receiver.messages.first?.imageAttachments.first)
        let asset = try XCTUnwrap(attachment.asset)
        XCTAssertEqual(MediaAssetStore.shared.data(for: asset), payload)
        let json = try String(contentsOf: fixture.store.sessionURL(for: current.id), encoding: .utf8)
        XCTAssertFalse(json.contains("base64Data"))
        XCTAssertTrue(json.contains("relativePath"))
    }
}
