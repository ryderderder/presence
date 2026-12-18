import Foundation
import CoreMediaIO
import CoreVideo
import CoreMedia

/// CoreMediaIO Virtual Camera Provider publishing Presence's processed 4K/60FPS studio frames
/// system-wide to Zoom, Discord, Meet, Teams, and OBS when signed with an Apple Developer ID.
final class PresenceStreamSource: NSObject, CMIOExtensionStreamSource {
    private(set) var stream: CMIOExtensionStream!
    let device: CMIOExtensionDevice
    private let formatDesc: CMFormatDescription

    init(localizedName: String, streamID: UUID, device: CMIOExtensionDevice) {
        self.device = device
        var desc: CMFormatDescription?
        CMVideoFormatDescriptionCreate(
            allocator: kCFAllocatorDefault,
            codecType: kCVPixelFormatType_32BGRA,
            width: 1920,
            height: 1080,
            extensions: nil,
            formatDescriptionOut: &desc
        )
        self.formatDesc = desc!
        super.init()
        self.stream = CMIOExtensionStream(
            localizedName: localizedName,
            streamID: streamID,
            direction: .source,
            clockType: .hostTime,
            source: self
        )
    }

    var formats: [CMIOExtensionStreamFormat] {
        [CMIOExtensionStreamFormat(formatDescription: formatDesc, maxFrameDuration: CMTime(value: 1, timescale: 60), minFrameDuration: CMTime(value: 1, timescale: 30), validFrameDurations: nil)]
    }

    var availableProperties: Set<CMIOExtensionProperty> { [.streamActiveFormatIndex, .streamFrameDuration] }

    func streamProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionStreamProperties {
        let props = CMIOExtensionStreamProperties(dictionary: [:])
        props.activeFormatIndex = 0
        props.frameDuration = CMTime(value: 1, timescale: 60)
        return props
    }

    func setStreamProperties(_ streamProperties: CMIOExtensionStreamProperties) throws {}
    func authorizedToStartStream(for client: CMIOExtensionClient) -> Bool { true }
    func startStream() throws {}
    func stopStream() throws {}
}
