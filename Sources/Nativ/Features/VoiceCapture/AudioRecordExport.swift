import AppKit
import UniformTypeIdentifiers

enum AudioRecordExportFormat: String, CaseIterable, Sendable {
    case pdf
    case docx
    case text = "txt"

    var title: String {
        rawValue.uppercased()
    }

    var contentType: UTType {
        switch self {
        case .pdf: .pdf
        case .docx: UTType(filenameExtension: "docx") ?? .data
        case .text: .utf8PlainText
        }
    }
}

/// A snapshot of the saved content, independent of playback and later regeneration.
struct AudioRecordExport: Sendable {
    let record: AudioTranscriptionRecord

    var isAvailable: Bool {
        record.summary?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false
            && !record.transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    enum ExportError: LocalizedError {
        case unavailableContent

        var errorDescription: String? {
            "Generate a summary and transcript before exporting this recording."
        }
    }

    func filename(for format: AudioRecordExportFormat) -> String {
        let invalid = CharacterSet(charactersIn: "/\\:").union(.controlCharacters)
        var title = record.displayTitle.components(separatedBy: invalid).joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines.union(CharacterSet(charactersIn: ".")))
        // Leave space for the content suffix and extension, including multibyte titles.
        while title.utf8.count > 160 { title.removeLast() }
        if title.isEmpty { title = "Recording" }
        return "\(title) - Summary and Transcript.\(format.rawValue)"
    }

    func write(to url: URL, format: AudioRecordExportFormat) throws {
        try data(format: format).write(to: url, options: .atomic)
    }

    func data(format: AudioRecordExportFormat) throws -> Data {
        guard isAvailable else { throw ExportError.unavailableContent }
        if format == .text {
            // Keep the saved summary markup and verbatim transcript in the editable text export.
            let sections = sections.map { "\($0.title)\n\n\($0.text)" }
            return Data(([record.displayTitle, metadata] + sections).joined(separator: "\n\n").utf8)
        }

        let document = attributedDocument()
        switch format {
        case .pdf:
            return try DocumentExportRenderer.pdfData(document, title: record.displayTitle)
        case .docx:
            return try DocumentExportRenderer.wordData(document)
        case .text:
            preconditionFailure("Plain text is handled before document formatting")
        }
    }

    private var metadata: String {
        "Recorded \(record.recordedAt.formatted(date: .long, time: .shortened))"
    }

    private var sections: [(title: String, text: String, markdown: Bool)] {
        [
            ("Summary", record.summary ?? "", true),
            ("Transcript", record.displayTranscript, false),
        ]
    }

    private func attributedDocument() -> NSAttributedString {
        let document = NSMutableAttributedString(string: "")
        document.append(DocumentExportRenderer.text(record.displayTitle + "\n", size: 22, bold: true))
        document.append(DocumentExportRenderer.text(metadata + "\n\n", size: 10))
        for section in sections {
            document.append(DocumentExportRenderer.text(section.title + "\n", size: 16, bold: true))
            if section.markdown {
                DocumentExportRenderer.append(MarkdownParser.parse(section.text), to: document)
            } else {
                document.append(DocumentExportRenderer.text(section.text + "\n"))
            }
            document.append(DocumentExportRenderer.text("\n"))
        }
        return document
    }
}
