import AppKit
import CoreText
import ImageIO

/// Shared typography, Markdown rendering and pagination for readable exports.
enum DocumentExportRenderer {
    static let pageSize = CGSize(width: 595, height: 842)
    static let margin: CGFloat = 50

    private static let imageKey = NSAttributedString.Key("NativExportImage")

    private final class ImageRun {
        let image: CGImage
        let size: CGSize

        init(image: CGImage) {
            self.image = image
            let scale = min(1, (pageSize.width - margin * 2) / CGFloat(image.width),
                            (pageSize.height - margin * 2 - 40) / CGFloat(image.height))
            size = CGSize(width: CGFloat(image.width) * scale, height: CGFloat(image.height) * scale)
        }
    }

    static func appendImage(_ data: Data, to document: NSMutableAttributedString) {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return }
        let run = ImageRun(image: image)
        // CTFrameDraw ignores NSTextAttachment. Reserve a full image-sized run,
        // then paint its CGImage at the run's baseline on the corresponding page.
        var callbacks = CTRunDelegateCallbacks(
            version: kCTRunDelegateVersion1, dealloc: { _ in },
            getAscent: { Unmanaged<ImageRun>.fromOpaque($0).takeUnretainedValue().size.height },
            getDescent: { _ in 0 },
            getWidth: { Unmanaged<ImageRun>.fromOpaque($0).takeUnretainedValue().size.width })
        guard let delegate = CTRunDelegateCreate(&callbacks, Unmanaged.passUnretained(run).toOpaque()) else { return }
        document.append(NSAttributedString(string: "\u{FFFC}", attributes: [
            imageKey: run, NSAttributedString.Key(kCTRunDelegateAttributeName as String): delegate,
        ]))
        document.append(text("\n"))
    }

    enum ExportError: LocalizedError {
        case pdfGenerationFailed

        var errorDescription: String? {
            switch self {
            case .pdfGenerationFailed: "The PDF could not be created. Try exporting as Word or plain text."
            }
        }
    }

    static func wordData(_ document: NSAttributedString) throws -> Data {
        // AppKit's Office Open XML converter uses the text system. Serialize on
        // the main thread; document construction and Core Text PDF drawing need not.
        if !Thread.isMainThread {
            // Foundation does not mark attributed strings Sendable. This private
            // immutable copy is accessed synchronously, never by two threads.
            nonisolated(unsafe) let copy = NSAttributedString(attributedString: document)
            return try DispatchQueue.main.sync { try wordData(copy) }
        }
        return try document.data(
            from: NSRange(location: 0, length: document.length),
            documentAttributes: [
                .documentType: NSAttributedString.DocumentType.officeOpenXML,
                .paperSize: Self.pageSize,
                .leftMargin: Self.margin, .rightMargin: Self.margin,
                .topMargin: Self.margin, .bottomMargin: Self.margin,
            ])
    }

    static func text(_ value: String, size: CGFloat = 11, bold: Bool = false)
        -> NSAttributedString
    {
        let paragraph = NSMutableParagraphStyle()
        paragraph.lineSpacing = 3
        paragraph.paragraphSpacing = 6
        let font = NSFont(name: bold ? "Helvetica-Bold" : "Helvetica", size: size)
            ?? .systemFont(ofSize: size, weight: bold ? .bold : .regular)
        return NSAttributedString(string: value, attributes: [
            .font: font, .foregroundColor: NSColor.black, .paragraphStyle: paragraph,
        ])
    }

    static func append(
        _ nodes: [MarkdownNode], to result: NSMutableAttributedString, indent: Int = 0
    ) {
        for node in nodes {
            switch node.kind {
            case "list":
                for (index, item) in node.children.enumerated() {
                    let marker = item.checked.map { $0 ? "☑" : "☐" }
                        ?? (node.ordered ? "\(node.start + index)." : "•")
                    result.append(text(String(repeating: "    ", count: indent) + marker + " "))
                    append(item.children, to: result, indent: indent + 1)
                }
            case "block_quote":
                append(node.children, to: result, indent: indent)
            case "table":
                for row in node.children {
                    for (index, cell) in row.children.enumerated() {
                        if index > 0 { result.append(text("  |  ")) }
                        result.append(inline(cell.children))
                    }
                    result.append(text("\n"))
                }
            case "thematic_break":
                result.append(text("—\n"))
            case "code_block":
                let code = NSMutableAttributedString(attributedString: text(node.literal + "\n"))
                code.addAttribute(.font, value: NSFont.monospacedSystemFont(ofSize: 10, weight: .regular),
                                  range: NSRange(location: 0, length: code.length))
                result.append(code)
            default:
                let size: CGFloat = node.kind == "heading" ? max(12, 18 - CGFloat(node.level)) : 11
                let value = node.children.isEmpty
                    ? text(node.literal, size: size, bold: node.kind == "heading")
                    : inline(node.children, size: size, bold: node.kind == "heading")
                result.append(value)
                result.append(text("\n"))
            }
        }
    }

    private static func inline(_ nodes: [MarkdownNode], size: CGFloat = 11, bold: Bool = false)
        -> NSAttributedString
    {
        let result = NSMutableAttributedString(string: "")
        for node in nodes {
            let value: NSMutableAttributedString
            switch node.kind {
            case "softbreak", "linebreak":
                value = NSMutableAttributedString(attributedString: text(node.kind == "softbreak" ? " " : "\n"))
            default:
                value = NSMutableAttributedString(attributedString: node.children.isEmpty
                    ? text(node.literal, size: size, bold: bold)
                    : inline(node.children, size: size, bold: bold || node.kind == "strong"))
            }
            let range = NSRange(location: 0, length: value.length)
            if node.kind == "emph" {
                value.enumerateAttribute(.font, in: range) { font, range, _ in
                    guard let font = font as? NSFont else { return }
                    let descriptor = font.fontDescriptor.withSymbolicTraits(
                        font.fontDescriptor.symbolicTraits.union(.italic))
                    if let italic = NSFont(descriptor: descriptor, size: font.pointSize) {
                        value.addAttribute(.font, value: italic, range: range)
                    }
                }
            } else if node.kind == "code" {
                value.addAttribute(.font, value: NSFont.monospacedSystemFont(ofSize: size, weight: .regular), range: range)
            } else if node.kind == "strikethrough" {
                value.addAttribute(.strikethroughStyle, value: NSUnderlineStyle.single.rawValue, range: range)
            } else if node.kind == "link", let url = URL(string: node.destination) {
                value.addAttribute(.link, value: url, range: range)
                // Core Text and Word converters may omit link annotations; retain the destination.
                if value.string != node.destination {
                    value.append(text(" (\(node.destination))", size: size))
                }
            } else if node.kind == "image", value.length == 0 {
                value.append(text(node.destination))
            }
            result.append(value)
        }
        return result
    }

    static func pdfData(_ document: NSAttributedString, title: String) throws -> Data {
        let data = NSMutableData()
        var page = CGRect(origin: .zero, size: Self.pageSize)
        guard let consumer = CGDataConsumer(data: data),
              let context = CGContext(consumer: consumer, mediaBox: &page, [
                kCGPDFContextTitle: title,
                kCGPDFContextCreator: "Nativ",
              ] as CFDictionary)
        else { throw ExportError.pdfGenerationFailed }
        let framesetter = CTFramesetterCreateWithAttributedString(document)
        let path = CGPath(rect: page.insetBy(dx: Self.margin, dy: Self.margin), transform: nil)
        var offset = 0
        var pageNumber = 1
        while offset < document.length {
            let frame = CTFramesetterCreateFrame(framesetter, CFRange(location: offset, length: 0), path, nil)
            let visible = CTFrameGetVisibleStringRange(frame)
            guard visible.length > 0 else {
                context.closePDF()
                throw ExportError.pdfGenerationFailed
            }
            context.beginPDFPage(nil)
            CTFrameDraw(frame, context)
            let lines = CTFrameGetLines(frame) as! [CTLine]
            var origins = [CGPoint](repeating: .zero, count: lines.count)
            CTFrameGetLineOrigins(frame, CFRange(location: 0, length: 0), &origins)
            for (line, origin) in zip(lines, origins) {
                for run in CTLineGetGlyphRuns(line) as! [CTRun] {
                    let attributes = CTRunGetAttributes(run) as NSDictionary
                    guard let picture = attributes[imageKey] as? ImageRun else { continue }
                    let x = CTLineGetOffsetForStringIndex(line, CTRunGetStringRange(run).location, nil)
                    context.draw(picture.image, in: CGRect(
                        origin: CGPoint(x: margin + origin.x + x, y: margin + origin.y), size: picture.size))
                }
            }
            let footer = CTLineCreateWithAttributedString(Self.text("\(pageNumber)", size: 9))
            context.textPosition = CGPoint(x: page.midX, y: 25)
            CTLineDraw(footer, context)
            context.endPDFPage()
            offset += visible.length
            pageNumber += 1
        }
        // Finalize the PDF before copying the mutable data.
        context.closePDF()
        return data as Data
    }
}
