import Foundation
import CoreGraphics
import CoreText

// Renders 1280x720 30fps RGBA frames of the Meend Studio HUD directly to stdout for ffmpeg.
struct Marker: Decodable {
    let x: Double
    let name: String
    let in_scale: Bool
    let is_root: Bool
    let is_black: Bool
    let cents: Double
}

struct NoteTarget: Decodable {
    let index: Int
    let label: String
    let lyric: String
    let x: Double
    let y: Double
    let z: Double
}

struct FrameData: Decodable {
    let elapsed_s: Double
    let total_s: Double
    let phrase_index: Int
    let phrase_count: Int
    let phrase_title: String
    let phrase_subtitle: String
    let scale_name: String
    let instrument_name: String
    let active: Bool
    let note_index: Int
    let x: Double
    let rx: Double
    let y: Double
    let z: Double
    let note_name: String
    let cents: Double
    let hz: Double
    let markers: [Marker]
    let notes: [NoteTarget]
    let wave: [Double]
    let spectrum: [Double]
}

struct DemoTimeline: Decodable {
    let width: Int
    let height: Int
    let fps: Int
    let title: String
    let artist: String
    let frames: [FrameData]
}

struct TrailPt {
    let x: CGFloat
    let y: CGFloat
    let z: CGFloat
    let frameIdx: Int
}

func color(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1.0) -> CGColor {
    CGColor(colorSpace: CGColorSpaceCreateDeviceRGB(), components: [r, g, b, a])!
}

let fontCache = NSMutableDictionary()
func getFont(_ name: String, _ size: CGFloat) -> CTFont {
    let key = "\(name)-\(size)"
    if let f = fontCache[key] { return f as! CTFont }
    let f = CTFontCreateWithName(name as CFString, size, nil)
    fontCache[key] = f
    return f
}

// Helper: draw text using top-left UI coordinates (converts cleanly into CG bottom-left Y)
func drawText(
    _ ctx: CGContext,
    _ text: String,
    x: CGFloat,
    yTop: CGFloat,
    size: CGFloat,
    col: CGColor,
    bold: Bool = false,
    mono: Bool = true,
    align: Int = 0, // 0=left, 1=center, 2=right
    height: CGFloat
) {
    let fontName: String
    if mono {
        fontName = bold ? "Menlo-Bold" : "Menlo-Regular"
    } else {
        fontName = bold ? "HelveticaNeue-Bold" : "HelveticaNeue-Medium"
    }
    let font = getFont(fontName, size)
    let attrs: [CFString: Any] = [
        kCTFontAttributeName: font,
        kCTForegroundColorAttributeName: col,
    ]
    let attrStr = CFAttributedStringCreate(nil, text as CFString, attrs as CFDictionary)!
    let line = CTLineCreateWithAttributedString(attrStr)
    let bounds = CTLineGetBoundsWithOptions(line, [])
    var drawX = x
    if align == 1 { drawX = x - bounds.width * 0.5 }
    else if align == 2 { drawX = x - bounds.width }
    let drawY = height - yTop - size * 0.85

    ctx.saveGState()
    ctx.textMatrix = .identity
    ctx.textPosition = CGPoint(x: drawX, y: drawY)
    CTLineDraw(line, ctx)
    ctx.restoreGState()
}

func fillRoundedRect(_ ctx: CGContext, x: CGFloat, yTop: CGFloat, w: CGFloat, h: CGFloat, r: CGFloat, H: CGFloat, fill: CGColor?, stroke: CGColor?, lineWidth: CGFloat = 1.0) {
    let rect = CGRect(x: x, y: H - yTop - h, width: w, height: h)
    let path = CGPath(roundedRect: rect, cornerWidth: r, cornerHeight: r, transform: nil)
    if let f = fill {
        ctx.setFillColor(f)
        ctx.addPath(path)
        ctx.fillPath()
    }
    if let s = stroke {
        ctx.setStrokeColor(s)
        ctx.setLineWidth(lineWidth)
        ctx.addPath(path)
        ctx.strokePath()
    }
}

func fmtTime(_ sec: Double) -> String {
    let s = max(0, Int(sec.rounded()))
    return String(format: "%d:%02d", s / 60, s % 60)
}

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: render_hud_frames <timeline.json>\n", stderr)
    exit(1)
}

let jsonURL = URL(fileURLWithPath: CommandLine.arguments[1])
let rawData = try Data(contentsOf: jsonURL)
let timeline = try JSONDecoder().decode(DemoTimeline.self, from: rawData)

let W = timeline.width
let H = timeline.height
let Wf = CGFloat(W)
let Hf = CGFloat(H)
let bytesPerRow = W * 4
var pixelBuf = [UInt8](repeating: 0, count: bytesPerRow * H)

let cs = CGColorSpaceCreateDeviceRGB()
let stdoutHandle = FileHandle.standardOutput

var trails: [TrailPt] = []
var lastPhraseIdx = -1

pixelBuf.withUnsafeMutableBytes { rawPtr in
    guard let ctx = CGContext(
        data: rawPtr.baseAddress,
        width: W,
        height: H,
        bitsPerComponent: 8,
        bytesPerRow: bytesPerRow,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else {
        fputs("Failed to create CGContext\n", stderr)
        exit(1)
    }

    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)

    for (fIdx, fr) in timeline.frames.enumerated() {
        if fr.phrase_index != lastPhraseIdx {
            trails.removeAll(keepingCapacity: true)
            lastPhraseIdx = fr.phrase_index
        }

        // Background
        ctx.setFillColor(color(0.027, 0.035, 0.051))
        ctx.fill(CGRect(x: 0, y: 0, width: Wf, height: Hf))

        // 1. TOP BRAND + SONG HEADER BAR (y: 12..82)
        fillRoundedRect(
            ctx, x: 16, yTop: 12, w: Wf - 32, h: 68, r: 10, H: Hf,
            fill: color(0.067, 0.086, 0.133), stroke: color(1, 1, 1, 0.22), lineWidth: 1.0
        )

        // Meend SVG glide emblem
        ctx.saveGState()
        ctx.setStrokeColor(color(1.0, 0.79, 0.34))
        ctx.setLineWidth(3.2)
        ctx.setLineCap(.round)
        ctx.move(to: CGPoint(x: 32, y: Hf - 56))
        ctx.addCurve(to: CGPoint(x: 56, y: Hf - 32), control1: CGPoint(x: 42, y: Hf - 56), control2: CGPoint(x: 44, y: Hf - 32))
        ctx.addCurve(to: CGPoint(x: 72, y: Hf - 30), control1: CGPoint(x: 64, y: Hf - 32), control2: CGPoint(x: 66, y: Hf - 42))
        ctx.strokePath()
        ctx.setFillColor(color(1.0, 0.52, 0.35))
        ctx.fillEllipse(in: CGRect(x: 28.5, y: Hf - 59.5, width: 7, height: 7))
        ctx.setFillColor(color(0.28, 0.94, 0.89))
        ctx.fillEllipse(in: CGRect(x: 68.5, y: Hf - 33.5, width: 7, height: 7))
        ctx.restoreGState()

        drawText(ctx, "MEEND", x: 86, yTop: 22, size: 22, col: color(0.97, 0.98, 1.0), bold: true, mono: false, align: 0, height: Hf)
        drawText(ctx, "3D CONTINUOUS TRACKPAD INSTRUMENT", x: 86, yTop: 50, size: 10.5, col: color(0.68, 0.73, 0.83), bold: true, mono: true, align: 0, height: Hf)

        // Center Song & Phrase Title
        drawText(
            ctx,
            "\(timeline.title.uppercased())  ·  PHRASE \(fr.phrase_index + 1)/\(fr.phrase_count)",
            x: Wf * 0.5, yTop: 20, size: 14, col: color(1.0, 0.82, 0.40), bold: true, mono: true, align: 1, height: Hf
        )
        drawText(
            ctx,
            "\(fr.phrase_title)  —  \(fr.scale_name)",
            x: Wf * 0.5, yTop: 43, size: 12.5, col: color(0.92, 0.95, 0.99), bold: false, mono: false, align: 1, height: Hf
        )

        // Right live badge & clock
        fillRoundedRect(
            ctx, x: Wf - 254, yTop: 23, w: 224, h: 24, r: 6, H: Hf,
            fill: color(0.08, 0.25, 0.24, 0.9), stroke: color(0.28, 0.94, 0.89, 0.75), lineWidth: 1.0
        )
        drawText(
            ctx,
            "● LIVE DEMO · \(fmtTime(fr.elapsed_s)) / \(fmtTime(fr.total_s))",
            x: Wf - 142, yTop: 29, size: 11, col: color(0.58, 0.98, 0.95), bold: true, mono: true, align: 1, height: Hf
        )
        drawText(
            ctx,
            "\(fr.instrument_name.uppercased()) · 48kHz C++ DSP",
            x: Wf - 30, yTop: 53, size: 10, col: color(0.68, 0.73, 0.83), bold: true, mono: true, align: 2, height: Hf
        )

        // Full-song progress bar under header (y: 86..92)
        let progW = (Wf - 32) * CGFloat(min(1.0, max(0.0, fr.elapsed_s / max(0.1, fr.total_s))))
        fillRoundedRect(ctx, x: 16, yTop: 86, w: Wf - 32, h: 6, r: 3, H: Hf, fill: color(0.11, 0.14, 0.22), stroke: nil)
        if progW > 4 {
            fillRoundedRect(ctx, x: 16, yTop: 86, w: progW, h: 6, r: 3, H: Hf, fill: color(0.28, 0.94, 0.89), stroke: nil)
        }

        // 2. LYRIC & SARGAM RIBBON (y: 98..134)
        fillRoundedRect(
            ctx, x: 16, yTop: 98, w: Wf - 32, h: 36, r: 8, H: Hf,
            fill: color(0.063, 0.078, 0.118), stroke: color(1, 1, 1, 0.14), lineWidth: 1.0
        )
        let nCount = max(1, fr.notes.count)
        let chipGap: CGFloat = 6
        let innerW = Wf - 52
        let chipW = min(132, (innerW - chipGap * CGFloat(nCount - 1)) / CGFloat(nCount))
        let totalChipsW = chipW * CGFloat(nCount) + chipGap * CGFloat(nCount - 1)
        var cxStart = (Wf - totalChipsW) * 0.5
        for nt in fr.notes {
            let isNow = fr.active && nt.index == fr.note_index
            let isPast = nt.index < fr.note_index
            let bg = isNow ? color(0.12, 0.34, 0.34, 0.95) : (isPast ? color(0.08, 0.22, 0.17, 0.85) : color(0.10, 0.13, 0.20))
            let bd = isNow ? color(0.28, 0.94, 0.89) : (isPast ? color(0.31, 0.96, 0.71, 0.7) : color(1, 1, 1, 0.18))
            fillRoundedRect(ctx, x: cxStart, yTop: 103, w: chipW, h: 26, r: 6, H: Hf, fill: bg, stroke: bd, lineWidth: isNow ? 1.6 : 1.0)
            let txt = nt.lyric.isEmpty ? nt.label : "\(nt.label) · \(nt.lyric)"
            let tc = isNow ? color(1, 1, 1) : (isPast ? color(0.62, 0.98, 0.85) : color(0.81, 0.85, 0.92))
            drawText(ctx, txt, x: cxStart + chipW * 0.5, yTop: 110, size: 11, col: tc, bold: isNow, mono: true, align: 1, height: Hf)
            cxStart += chipW + chipGap
        }

        // 3. CONTINUOUS MEEND FINGERBOARD SURFACE (y: 142..524)
        let surfX: CGFloat = 16
        let surfY: CGFloat = 142
        let surfW: CGFloat = Wf - 32
        let surfH: CGFloat = 382
        fillRoundedRect(
            ctx, x: surfX, yTop: surfY, w: surfW, h: surfH, r: 11, H: Hf,
            fill: color(0.055, 0.062, 0.102), stroke: color(1, 1, 1, 0.20), lineWidth: 1.2
        )

        // Horizontal Y bands
        ctx.setStrokeColor(color(1, 1, 1, 0.06))
        ctx.setLineWidth(1.0)
        for i in 1..<4 {
            let yy = Hf - (surfY + surfH * CGFloat(i) / 4.0)
            ctx.move(to: CGPoint(x: surfX + 1, y: yy))
            ctx.addLine(to: CGPoint(x: surfX + surfW - 1, y: yy))
            ctx.strokePath()
        }

        // Scale vertical guide lines + high-contrast pitch labels
        let padTop = surfY + 38
        let padBot = surfY + surfH - 36
        let usableH = padBot - padTop
        for mk in fr.markers {
            let mx = surfX + CGFloat(mk.x) * surfW
            let isCenter = mk.is_root && abs(mk.x - 0.5) < 0.03
            if isCenter {
                ctx.setStrokeColor(color(0.28, 0.94, 0.89, 0.65))
                ctx.setLineWidth(2.0)
            } else if mk.is_root {
                ctx.setStrokeColor(color(1.0, 0.79, 0.34, 0.55))
                ctx.setLineWidth(1.6)
            } else if mk.in_scale {
                ctx.setStrokeColor(color(0.92, 0.95, 0.99, mk.is_black ? 0.20 : 0.32))
                ctx.setLineWidth(1.0)
            } else {
                ctx.setStrokeColor(color(1, 1, 1, 0.07))
                ctx.setLineWidth(1.0)
            }
            ctx.move(to: CGPoint(x: mx, y: Hf - padTop))
            ctx.addLine(to: CGPoint(x: mx, y: Hf - padBot))
            ctx.strokePath()

            if mk.is_root || mk.in_scale {
                let lx = max(surfX + 18, min(surfX + surfW - 18, mx))
                let lcol = isCenter ? color(0.49, 0.98, 0.94) : (mk.is_root ? color(1.0, 0.82, 0.41) : color(0.88, 0.92, 0.97, 0.82))
                drawText(ctx, mk.name, x: lx, yTop: surfY + 13, size: mk.is_root ? 11.5 : 10, col: lcol, bold: mk.is_root, mono: true, align: 1, height: Hf)
            }
        }

        // Convert tutorial note beacons into surface points
        func notePt(_ xNorm: Double, _ yNorm: Double) -> CGPoint {
            let px = surfX + CGFloat(xNorm) * surfW
            let pyTop = padTop + CGFloat(1.0 - yNorm) * usableH
            return CGPoint(x: px, y: Hf - pyTop)
        }

        // Draw curved continuous meend melody path
        let bPts = fr.notes.map { notePt($0.x, $0.y) }
        if bPts.count >= 2 {
            for i in 0..<(bPts.count - 1) {
                let a = bPts[i]
                let b = bPts[i + 1]
                let dx = b.x - a.x
                let arch: CGFloat = abs(dx) < 12 ? 22 : (dx >= 0 ? 1 : -1) * min(24, abs(dx) * 0.14)
                let cp = CGPoint(x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 + arch)

                let segDone = i + 1 < fr.note_index
                let segNow = fr.active && i + 1 == fr.note_index
                ctx.saveGState()
                ctx.move(to: a)
                ctx.addQuadCurve(to: b, control: cp)
                ctx.setLineCap(.round)
                if segNow {
                    ctx.setStrokeColor(color(0.28, 0.94, 0.89))
                    ctx.setLineWidth(6.5)
                } else if segDone {
                    ctx.setStrokeColor(color(0.31, 0.96, 0.71, 0.85))
                    ctx.setLineWidth(5.0)
                } else {
                    ctx.setStrokeColor(color(0.60, 0.84, 1.0, 0.42))
                    ctx.setLineWidth(3.0)
                    ctx.setLineDash(phase: 0, lengths: [6, 5])
                }
                ctx.strokePath()
                ctx.restoreGState()
            }
        }

        // Draw Swara & Lyric medallions
        for (idx, nt) in fr.notes.enumerated() {
            let pt = bPts[idx]
            let isNow = fr.active && idx == fr.note_index
            let isDone = idx < fr.note_index
            let r: CGFloat = isNow ? 18 : 13.5

            ctx.setFillColor(isNow ? color(0.05, 0.24, 0.26, 0.96) : (isDone ? color(0.06, 0.20, 0.15, 0.95) : color(0.07, 0.10, 0.16, 0.92)))
            ctx.fillEllipse(in: CGRect(x: pt.x - r, y: pt.y - r, width: r * 2, height: r * 2))
            ctx.setStrokeColor(isNow ? color(0.28, 0.94, 0.89) : (isDone ? color(0.31, 0.96, 0.71) : color(0.68, 0.73, 0.83, 0.75)))
            ctx.setLineWidth(isNow ? 2.8 : 1.6)
            ctx.strokeEllipse(in: CGRect(x: pt.x - r, y: pt.y - r, width: r * 2, height: r * 2))

            let ptTop = Hf - pt.y
            drawText(ctx, isDone ? "✓" : nt.label, x: pt.x, yTop: ptTop - 6.5, size: isNow ? 11.5 : 10, col: color(1, 1, 1), bold: true, mono: true, align: 1, height: Hf)

            if !nt.lyric.isEmpty {
                let lyOff: CGFloat = r + (idx % 2 == 0 ? 12 : 26)
                let lyTop = min(surfY + surfH - 22, ptTop + lyOff)
                drawText(ctx, nt.lyric, x: pt.x, yTop: lyTop - 5, size: 10.5, col: isNow ? color(1.0, 0.90, 0.62) : (isDone ? color(0.62, 0.98, 0.85) : color(0.81, 0.85, 0.92)), bold: isNow, mono: true, align: 1, height: Hf)
            }
        }

        // Append & render luminous calligraphy pitch-ribbon trail for live Ghost Performer Orb
        if fr.active && fr.z > 0.02 {
            let gp = notePt(fr.rx, fr.y)
            trails.append(TrailPt(x: gp.x, y: gp.y, z: CGFloat(fr.z), frameIdx: fIdx))
        }
        trails.removeAll { fIdx - $0.frameIdx > 38 }

        if trails.count >= 2 {
            for i in 1..<trails.count {
                let a = trails[i - 1]
                let b = trails[i]
                let age = max(0.0, 1.0 - CGFloat(fIdx - b.frameIdx) / 38.0)
                ctx.saveGState()
                ctx.setStrokeColor(color(1.0, 0.72, 0.32, age * age * (0.28 + 0.65 * b.z)))
                ctx.setLineWidth(3.0 + 12.0 * b.z * age)
                ctx.setLineCap(.round)
                ctx.move(to: CGPoint(x: a.x, y: a.y))
                ctx.addLine(to: CGPoint(x: b.x, y: b.y))
                ctx.strokePath()
                ctx.restoreGState()
            }
        }

        // Glowing Ghost Performer Orb + Live Pitch Readout Pill
        if fr.active && fr.z > 0.02 {
            let gp = notePt(fr.rx, fr.y)
            let orbR: CGFloat = 14 + 34 * CGFloat(fr.z)

            // Soft radial glow
            let gColors = [color(0.28, 0.94, 0.89, 0.75), color(1.0, 0.79, 0.34, 0.25), color(0.28, 0.94, 0.89, 0.0)] as CFArray
            if let grad = CGGradient(colorsSpace: cs, colors: gColors, locations: [0.0, 0.5, 1.0]) {
                ctx.drawRadialGradient(grad, startCenter: gp, startRadius: 2, endCenter: gp, endRadius: orbR * 2.0, options: [])
            }
            ctx.setStrokeColor(color(0.58, 0.98, 0.95))
            ctx.setLineWidth(2.8)
            ctx.strokeEllipse(in: CGRect(x: gp.x - orbR, y: gp.y - orbR, width: orbR * 2, height: orbR * 2))
            ctx.setFillColor(color(1, 1, 1))
            ctx.fillEllipse(in: CGRect(x: gp.x - 6, y: gp.y - 6, width: 12, height: 12))

            // Floating live note & frequency tag above orb
            let sgn = fr.cents >= 0 ? "+" : ""
            let tag = String(format: "%@ %@%.0f¢ · %.0f Hz · Z:%d%%", fr.note_name, sgn, fr.cents, fr.hz, Int((fr.z * 100).rounded()))
            let tagW: CGFloat = 216
            let tx = max(surfX + 10, min(surfX + surfW - tagW - 10, gp.x - tagW * 0.5))
            let tyTop = max(surfY + 34, (Hf - gp.y) - orbR - 30)
            fillRoundedRect(ctx, x: tx, yTop: tyTop, w: tagW, h: 22, r: 5, H: Hf, fill: color(0.04, 0.06, 0.10, 0.94), stroke: color(0.28, 0.94, 0.89), lineWidth: 1.2)
            drawText(ctx, tag, x: tx + tagW * 0.5, yTop: tyTop + 5, size: 10.5, col: color(1, 1, 1), bold: true, mono: true, align: 1, height: Hf)
        }

        // Bottom axis chips inside fingerboard
        drawText(ctx, "X PITCH (22-SHRUTI JI)   ·   Y TIMBRE ARC   ·   Z PRESSURE SWELL   ·   TANPURA DRONE ON", x: surfX + 16, yTop: surfY + surfH - 22, size: 10, col: color(0.76, 0.82, 0.91), bold: true, mono: true, align: 0, height: Hf)

        // 4. BOTTOM LIVE ACOUSTICS PANEL: OSCILLOSCOPE + 36-BAND HARMONIC SPECTRUM (y: 534..706)
        let acX: CGFloat = 16
        let acY: CGFloat = 534
        let acW: CGFloat = Wf - 32
        let acH: CGFloat = 172
        fillRoundedRect(
            ctx, x: acX, yTop: acY, w: acW, h: acH, r: 11, H: Hf,
            fill: color(0.035, 0.045, 0.075), stroke: color(1, 1, 1, 0.18), lineWidth: 1.0
        )
        drawText(ctx, "02  LIVE STEREO OSCILLOSCOPE", x: acX + 14, yTop: acY + 12, size: 10.5, col: color(0.28, 0.94, 0.89), bold: true, mono: true, align: 0, height: Hf)
        let splitX = acX + acW * 0.46
        drawText(ctx, "36-BAND HARMONIC FFT SPECTRUM", x: splitX + 16, yTop: acY + 12, size: 10.5, col: color(1.0, 0.79, 0.34), bold: true, mono: true, align: 0, height: Hf)

        // Center divider
        ctx.setStrokeColor(color(1, 1, 1, 0.14))
        ctx.setLineWidth(1.0)
        ctx.move(to: CGPoint(x: splitX, y: Hf - (acY + 32)))
        ctx.addLine(to: CGPoint(x: splitX, y: Hf - (acY + acH - 14)))
        ctx.strokePath()

        // Oscilloscope waveform
        let waveTop = acY + 34
        let waveBot = acY + acH - 16
        let waveMidY = Hf - (waveTop + waveBot) * 0.5
        let waveAmpH = (waveBot - waveTop) * 0.46
        ctx.setStrokeColor(color(1, 1, 1, 0.10))
        ctx.move(to: CGPoint(x: acX + 14, y: waveMidY))
        ctx.addLine(to: CGPoint(x: splitX - 14, y: waveMidY))
        ctx.strokePath()

        if fr.wave.count > 2 {
            let spanW = (splitX - 14) - (acX + 14)
            ctx.saveGState()
            ctx.setStrokeColor(color(0.31, 0.96, 0.71))
            ctx.setLineWidth(2.4)
            for (i, v) in fr.wave.enumerated() {
                let wx = acX + 14 + CGFloat(i) / CGFloat(fr.wave.count - 1) * spanW
                let clamped = max(-1.0, min(1.0, v * 1.55))
                let wy = waveMidY + CGFloat(clamped) * waveAmpH
                if i == 0 { ctx.move(to: CGPoint(x: wx, y: wy)) }
                else { ctx.addLine(to: CGPoint(x: wx, y: wy)) }
            }
            ctx.strokePath()
            ctx.restoreGState()
        }

        // 36-band harmonic spectrum bars
        if !fr.spectrum.isEmpty {
            let sx0 = splitX + 16
            let sw = (acX + acW - 16) - sx0
            let barW = sw / CGFloat(fr.spectrum.count)
            let maxBarH = waveBot - waveTop
            let baseY = Hf - waveBot
            for (i, v) in fr.spectrum.enumerated() {
                let norm = CGFloat(max(0.0, min(1.0, v)))
                let bh = max(3.0, norm * maxBarH)
                let bx = sx0 + CGFloat(i) * barW
                let rCol = 0.28 + 0.72 * norm
                let gCol = 0.94 - 0.18 * norm
                let bCol = 0.89 - 0.55 * norm
                ctx.setFillColor(color(rCol, gCol, bCol, 0.92))
                ctx.fill(CGRect(x: bx + 1.5, y: baseY, width: max(2.0, barW - 3.5), height: bh))
            }
        }

        // Write raw RGBA frame to stdout
        let frameData = Data(bytesNoCopy: rawPtr.baseAddress!, count: bytesPerRow * H, deallocator: .none)
        stdoutHandle.write(frameData)
    }
}
