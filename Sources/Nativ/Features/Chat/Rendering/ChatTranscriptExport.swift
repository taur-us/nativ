import AppKit
import UniformTypeIdentifiers

enum ChatTranscriptExportFormat: String, CaseIterable, Sendable {
    case markdown = "md"
    case pdf
    case word = "docx"
    case text = "txt"

    var title: String {
        switch self {
        case .markdown: "Markdown"
        case .pdf: "PDF"
        case .word: "Word"
        case .text: "Plain text"
        }
    }

    var contentType: UTType {
        switch self {
        case .markdown: UTType(filenameExtension: "md") ?? .plainText
        case .pdf: .pdf
        case .word: UTType(filenameExtension: "docx") ?? .data
        case .text: .utf8PlainText
        }
    }
}

struct ChatTranscriptExportOptions: Sendable {
    var includeSummary = false
    var includeThinking = false
    var includeTools = true
    var includeAttachments = true
}

/// Immutable saved-message snapshot; export never changes the source chat.
struct ChatTranscriptExport: Sendable {
    static let toolInputLimit = 1_000
    static let toolResultLimit = 2_000

    struct Attachment: Sendable {
        let filename: String
        let isImage: Bool
        let data: Data?
    }

    struct Message: Sendable {
        let speaker: String
        let time: Date
        let content: String
        let thinking: String
        let thinkingDuration: TimeInterval?
        let isTool: Bool
        let toolInput: String
        let toolStatus: String?
        let attachments: [Attachment]
    }

    let title: String
    let exportedAt: Date
    let messages: [Message]
    let options: ChatTranscriptExportOptions
    var summary: String?

    init(session: ChatSession, options: ChatTranscriptExportOptions = .init(), summary: String? = nil,
         exportedAt: Date = Date()) {
        title = session.displayTitle
        self.exportedAt = exportedAt
        self.options = options
        self.summary = summary
        messages = session.messages.map { message in
            let speaker: String
            switch message.role {
            case .user: speaker = "You"
            case .assistant:
                speaker = message.modelID.map { NativFormatting.truncateModelName($0, maxLength: 60) } ?? "Assistant"
            case .tool:
                let activity = ChatToolUsageKind(toolName: message.toolName).activityName(count: 1)
                speaker = activity.prefix(1).uppercased() + activity.dropFirst()
            case .error: speaker = "Error"
            }
            return Message(
                speaker: speaker, time: message.createdAt, content: message.content,
                thinking: message.reasoningContent, thinkingDuration: message.thinkingDuration,
                isTool: message.role == .tool,
                toolInput: message.toolArguments ?? "",
                toolStatus: message.toolStatus == .succeeded ? nil
                    : message.toolStatus == .cancelled ? "canceled" : message.toolStatus?.rawValue,
                attachments: options.includeAttachments ? message.imageAttachments.map {
                    Attachment(filename: $0.filename, isImage: $0.mimeType.hasPrefix("image/"), data: $0.imageData)
                } : [])
        }
    }

    func filename(for format: ChatTranscriptExportFormat) -> String {
        Self.filename(title: title, includeSummary: options.includeSummary, format: format)
    }

    static func filename(title: String, includeSummary: Bool, format: ChatTranscriptExportFormat) -> String {
        let invalid = CharacterSet(charactersIn: "/\\:").union(.controlCharacters)
        var name = title.components(separatedBy: invalid).joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines.union(CharacterSet(charactersIn: ".")))
        while name.utf8.count > 160 { name.removeLast() }
        if name.isEmpty { name = "Chat" }
        return "\(name) - \(includeSummary ? "Summary and Transcript" : "Transcript").\(format.rawValue)"
    }

    /// Tool messages follow the tools option; any other message needs something to show,
    /// so a reply that only called tools has no heading of its own.
    private var visibleMessages: [Message] {
        messages.filter {
            if $0.isTool { return options.includeTools }
            return !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !$0.attachments.isEmpty
                || (options.includeThinking && !$0.thinking.isEmpty)
        }
    }

    private var metadata: String {
        "Exported \(exportedAt.formatted(date: .long, time: .shortened))"
    }

    private func heading(_ message: Message) -> String {
        "\(message.speaker) · \(message.time.formatted(date: .abbreviated, time: .standard))"
    }

    private func thinkingLabel(_ message: Message) -> String {
        guard let duration = message.thinkingDuration else { return "Thinking" }
        return "Thinking (\(duration.formatted(.number.precision(.fractionLength(1)))) seconds)"
    }

    static func shortened(_ text: String, limit: Int) -> String {
        guard text.count > limit else { return text }
        return "\(text.prefix(limit))\n(shortened: \(limit) of \(text.count) characters)"
    }

    static let summaryHeadingLevel = 3
    static let messageHeadingLevel = 4
    private static let deepestHeadingLevel = 6

    /// Shift a Markdown text's ATX headings so the shallowest sits at `level`, keeping
    /// their relative depth, so model-written headings stay below the export's own.
    /// Headings in code blocks and setext headings are left as written.
    static func nestingHeadings(_ markdown: String, under level: Int) -> String {
        let headings = MarkdownParser.parse(markdown).filter { $0.kind == "heading" }
        guard let shallowest = headings.map(\.level).min(), shallowest < level else { return markdown }
        var lines = markdown.components(separatedBy: "\n")
        for heading in headings where (1...lines.count).contains(heading.startLine) {
            let line = lines[heading.startLine - 1]
            let marks = line.drop { $0 == " " }
            guard marks.hasPrefix("#") else { continue }
            let depth = marks.prefix { $0 == "#" }.count
            let nested = min(deepestHeadingLevel, depth + level - shallowest)
            lines[heading.startLine - 1] = String(line.prefix(line.count - marks.count))
                + String(repeating: "#", count: nested) + marks.dropFirst(depth)
        }
        return lines.joined(separator: "\n")
    }

    private static func fenced(_ text: String) -> String {
        let longest = text.split(omittingEmptySubsequences: false, whereSeparator: { $0 != "`" })
            .map(\.count).max() ?? 0
        let fence = String(repeating: "`", count: max(3, longest + 1))
        return "\(fence)\n\(text)\n\(fence)"
    }

    func data(format: ChatTranscriptExportFormat) throws -> Data {
        switch format {
        case .markdown, .text:
            return Data(textDocument(markdown: format == .markdown).utf8)
        case .pdf:
            return try DocumentExportRenderer.pdfData(attributedDocument(format: format), title: title)
        case .word:
            return try DocumentExportRenderer.wordData(attributedDocument(format: format))
        }
    }

    private func textDocument(markdown: Bool) -> String {
        var sections = [(markdown ? "# " : "") + title, metadata]
        if let summary {
            sections += [(markdown ? "## " : "") + "Summary",
                         markdown ? Self.nestingHeadings(summary, under: Self.summaryHeadingLevel) : summary]
        }
        sections.append((markdown ? "## " : "") + "Transcript")
        for message in visibleMessages {
            sections.append((markdown ? "### " : "") + heading(message))
            // Thinking comes before its reply, as in the chat.
            if options.includeThinking, !message.thinking.isEmpty {
                let value = thinkingLabel(message) + "\n\n" + message.thinking
                sections.append(markdown ? value.components(separatedBy: "\n").map { "> " + $0 }.joined(separator: "\n") : value)
            }
            if message.isTool {
                for (label, value, limit) in [("Input", message.toolInput, Self.toolInputLimit),
                                               ("Result", message.content, Self.toolResultLimit)] {
                    let value = Self.shortened(value, limit: limit)
                    sections += [label, markdown ? Self.fenced(value) : value]
                }
                if let status = message.toolStatus { sections.append("Status: \(status)") }
            } else if !message.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                sections.append(markdown
                    ? Self.nestingHeadings(message.content, under: Self.messageHeadingLevel) : message.content)
            }
            sections += message.attachments.map { "[\($0.isImage ? "Image" : "Attachment"): \($0.filename)]" }
        }
        return sections.joined(separator: "\n\n")
    }

    private func attributedDocument(format: ChatTranscriptExportFormat) -> NSAttributedString {
        let document = NSMutableAttributedString(string: "")
        document.append(DocumentExportRenderer.text(title + "\n", size: 22, bold: true))
        document.append(DocumentExportRenderer.text(metadata + "\n\n", size: 10))
        if let summary {
            document.append(DocumentExportRenderer.text("Summary\n", size: 16, bold: true))
            DocumentExportRenderer.append(
                MarkdownParser.parse(Self.nestingHeadings(summary, under: Self.summaryHeadingLevel)), to: document)
        }
        document.append(DocumentExportRenderer.text("Transcript\n", size: 16, bold: true))
        for message in visibleMessages {
            document.append(DocumentExportRenderer.text(heading(message) + "\n", size: 12, bold: true))
            if options.includeThinking, !message.thinking.isEmpty {
                let thinking = NSMutableAttributedString(string: "")
                thinking.append(DocumentExportRenderer.text(thinkingLabel(message) + "\n", bold: true))
                DocumentExportRenderer.append(MarkdownParser.parse(message.thinking), to: thinking)
                let paragraph = NSMutableParagraphStyle()
                paragraph.headIndent = 20
                paragraph.firstLineHeadIndent = 20
                paragraph.paragraphSpacing = 6
                thinking.addAttributes([.foregroundColor: NSColor.gray, .paragraphStyle: paragraph],
                                       range: NSRange(location: 0, length: thinking.length))
                document.append(thinking)
            }
            if message.isTool {
                document.append(DocumentExportRenderer.text("Input\n" + Self.shortened(message.toolInput, limit: Self.toolInputLimit) + "\n"))
                document.append(DocumentExportRenderer.text("Result\n" + Self.shortened(message.content, limit: Self.toolResultLimit) + "\n"))
                if let status = message.toolStatus {
                    document.append(DocumentExportRenderer.text("Status: \(status)\n"))
                }
            } else {
                DocumentExportRenderer.append(
                    MarkdownParser.parse(Self.nestingHeadings(message.content, under: Self.messageHeadingLevel)),
                    to: document)
            }
            for attachment in message.attachments {
                document.append(DocumentExportRenderer.text("[\(attachment.isImage ? "Image" : "Attachment"): \(attachment.filename)]\n"))
                // AppKit's Office Open XML writer drops picture attachments;
                // Word retains the filename above instead of a blank object.
                if format == .pdf, attachment.isImage, let data = attachment.data {
                    DocumentExportRenderer.appendImage(data, to: document)
                }
            }
            document.append(DocumentExportRenderer.text("\n"))
        }
        return document
    }
}
