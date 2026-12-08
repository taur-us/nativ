import AppKit
import NativServerKit
import SwiftUI

extension ControlPanelView {
    func exportRecentTranscript(_ recent: ControlPanelRecentSession) {
        guard transcriptExportTask == nil, case .chat(let sessionID) = recent.selection,
              let session = chat.transcriptExportSnapshot(for: sessionID) else { return }
        let panel = NSSavePanel()
        panel.title = "Export Transcript"
        panel.prompt = "Export"
        panel.canCreateDirectories = true
        let accessory = ChatTranscriptExportAccessory(panel: panel, session: session)
        panel.accessoryView = accessory.view
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let options = accessory.options
        let format = accessory.format
        let document = ChatTranscriptExport(session: session, options: options)
        let transcript = ChatTranscriptSummaryGenerator.transcriptMessages(session.messages)
        let settings = model.settings.normalized()
        if options.includeSummary {
            guard model.isRunning, !model.isModelLoading, settings.languageModelID != nil else {
                chatImportAlert = .failed("Start the server and select a language model before exporting a summary. Wait for the model to finish loading.")
                return
            }
            transcriptExportTitle = document.title
        }
        transcriptExportTask = Task { @MainActor in
            do {
                var document = document
                if options.includeSummary, let modelID = settings.languageModelID {
                    // Same window as chat requests: the server's limit for the loaded model,
                    // narrowed by the model's own configuration when it is stored locally.
                    var contextSize = try? await NativResponsesClient(
                        baseURL: settings.serverBaseURL, apiKey: settings.serverAPIKey, tenant: sessionID.uuidString
                    ).contextLimit(for: modelID)
                    for path in settings.localModelSearchPaths.all {
                        let metadata = await LocalModelDiscovery.configurationMetadata(repoID: modelID, path: path)
                        if let size = metadata?.contextSize, size > 0 {
                            contextSize = min(contextSize ?? size, size)
                            break
                        }
                    }
                    let client = NativChatClient(baseURL: settings.serverBaseURL, apiKey: settings.serverAPIKey,
                                                 resourceTimeout: 1_800)
                    document.summary = try await ChatTranscriptSummaryGenerator.generate(
                        transcript: transcript, modelID: modelID, maxTokens: settings.maxTokens,
                        contextSize: contextSize, complete: client.completeChat)
                }
                let snapshot = document
                let rendering = Task.detached(priority: .userInitiated) {
                    try Task.checkCancellation()
                    return try snapshot.data(format: format)
                }
                let data = try await withTaskCancellationHandler {
                    try await rendering.value
                } onCancel: {
                    rendering.cancel()
                }
                try Task.checkCancellation()
                // Commit only after summary and rendering succeed; cancellation never writes a partial export.
                try data.write(to: url, options: .atomic)
                transcriptExportTitle = nil
                transcriptExportTask = nil
            } catch {
                transcriptExportTitle = nil
                transcriptExportTask = nil
                // Cancel was the person's own choice; the request's cancellation error is not news.
                if !Task.isCancelled {
                    chatImportAlert = .failed(error.localizedDescription)
                }
            }
        }
    }
}

/// The save panel retains the controls; this controller lives through its modal run.
@MainActor
private final class ChatTranscriptExportAccessory: NSObject {
    let view: NSStackView
    private let panel: NSSavePanel
    private let session: ChatSession
    private let formats = NSPopUpButton()
    private let summary = NSButton(checkboxWithTitle: "Include a summary", target: nil, action: nil)
    private let thinking = NSButton(checkboxWithTitle: "Include thinking", target: nil, action: nil)
    private let tools = NSButton(checkboxWithTitle: "Include tool calls and results", target: nil, action: nil)
    private let attachments = NSButton(checkboxWithTitle: "Include images and attached files", target: nil, action: nil)
    private var suggestedName: String

    var format: ChatTranscriptExportFormat {
        ChatTranscriptExportFormat.allCases[formats.indexOfSelectedItem]
    }

    var options: ChatTranscriptExportOptions {
        ChatTranscriptExportOptions(includeSummary: summary.state == .on, includeThinking: thinking.state == .on,
                                    includeTools: tools.state == .on, includeAttachments: attachments.state == .on)
    }

    init(panel: NSSavePanel, session: ChatSession) {
        self.panel = panel
        self.session = session
        suggestedName = panel.nameFieldStringValue
        view = NSStackView()
        super.init()
        formats.addItems(withTitles: ChatTranscriptExportFormat.allCases.map(\.title))
        formats.target = self
        formats.action = #selector(updatePanel)
        summary.target = self
        summary.action = #selector(updatePanel)
        tools.state = .on
        attachments.state = .on
        let formatRow = NSStackView(views: [NSTextField(labelWithString: "Format"), formats])
        let explanation = NSTextField(wrappingLabelWithString:
            "The chat's model writes the summary when you export. The chat itself is not changed.")
        explanation.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        explanation.textColor = .secondaryLabelColor
        view.orientation = .vertical
        view.alignment = .leading
        view.spacing = 8
        view.edgeInsets = NSEdgeInsets(top: 8, left: 20, bottom: 8, right: 20)
        for item in [formatRow, summary, explanation, thinking, tools, attachments] {
            view.addArrangedSubview(item)
        }
        explanation.widthAnchor.constraint(equalToConstant: 420).isActive = true
        view.setFrameSize(view.fittingSize)
        updatePanel()
    }

    @objc private func updatePanel() {
        panel.allowedContentTypes = [format.contentType]
        let name = ChatTranscriptExport.filename(
            title: session.displayTitle, includeSummary: options.includeSummary, format: format)
        let current = panel.nameFieldStringValue
        // Keep a name the person typed; only its extension follows the format.
        panel.nameFieldStringValue = current == suggestedName
            ? name : (current as NSString).deletingPathExtension + "." + format.rawValue
        suggestedName = name
    }
}
