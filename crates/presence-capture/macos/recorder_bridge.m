#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

@interface PresenceHardwareRecorder : NSObject
@property (nonatomic, strong) AVAssetWriter *writer;
@property (nonatomic, strong) AVAssetWriterInput *videoInput;
@property (nonatomic, strong) AVAssetWriterInputPixelBufferAdaptor *adaptor;
@property (nonatomic, assign) uint32_t width;
@property (nonatomic, assign) uint32_t height;
@property (nonatomic, assign) BOOL started;
@property (nonatomic, assign) int64_t lastPtsMicros;
@end

@implementation PresenceHardwareRecorder

- (instancetype)initWithPath:(NSString *)path width:(uint32_t)w height:(uint32_t)h fps:(uint32_t)fps {
    self = [super init];
    if (!self) return nil;

    NSURL *url = [NSURL fileURLWithPath:path];
    [[NSFileManager defaultManager] removeItemAtURL:url error:nil];

    NSError *err = nil;
    _writer = [[AVAssetWriter alloc] initWithURL:url fileType:AVFileTypeMPEG4 error:&err];
    if (!_writer || err) return nil;

    // Broadcast-grade Apple Media Engine hardware H.264 bitrate (scales cleanly to 4K 60fps)
    uint64_t pixelsPerSec = (uint64_t)w * (uint64_t)h * (uint64_t)MAX(fps, 30u);
    NSUInteger bitrate = (NSUInteger)MIN(MAX(pixelsPerSec / 12, 8000000ULL), 42000000ULL);

    NSDictionary *videoSettings = @{
        AVVideoCodecKey: AVVideoCodecTypeH264,
        AVVideoWidthKey: @(w),
        AVVideoHeightKey: @(h),
        AVVideoCompressionPropertiesKey: @{
            AVVideoAverageBitRateKey: @(bitrate),
            AVVideoExpectedSourceFrameRateKey: @(MAX(fps, 30u)),
            AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
        }
    };

    _videoInput = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                     outputSettings:videoSettings];
    _videoInput.expectsMediaDataInRealTime = YES;

    NSDictionary *pbAttrs = @{
        (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
        (id)kCVPixelBufferWidthKey: @(w),
        (id)kCVPixelBufferHeightKey: @(h),
    };
    _adaptor = [AVAssetWriterInputPixelBufferAdaptor
        assetWriterInputPixelBufferAdaptorWithAssetWriterInput:_videoInput
                                   sourcePixelBufferAttributes:pbAttrs];

    if (![_writer canAddInput:_videoInput]) return nil;
    [_writer addInput:_videoInput];

    if (![_writer startWriting]) return nil;

    _width = w;
    _height = h;
    _started = NO;
    _lastPtsMicros = -1;
    return self;
}

- (bool)appendBgra:(const uint8_t *)bgra width:(uint32_t)w height:(uint32_t)h ptsSec:(double)ptsSec {
    if (!_writer || !_videoInput || !_adaptor || !bgra) return false;
    if (w != _width || h != _height) return false;
    if (_writer.status == AVAssetWriterStatusFailed || _writer.status == AVAssetWriterStatusCompleted) {
        return false;
    }

    int64_t micros = (int64_t)(MAX(ptsSec, 0.0) * 1000000.0);
    if (micros <= _lastPtsMicros) {
        micros = _lastPtsMicros + 16667;
    }
    CMTime pts = CMTimeMake(micros, 1000000);

    if (!_started) {
        [_writer startSessionAtSourceTime:pts];
        _started = YES;
    }

    if (!_videoInput.isReadyForMoreMediaData) {
        return false;
    }

    CVPixelBufferRef pb = NULL;
    CVPixelBufferPoolRef pool = _adaptor.pixelBufferPool;
    if (pool) {
        CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pb);
    } else {
        CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, NULL, &pb);
    }
    if (!pb) return false;

    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t *dst = (uint8_t *)CVPixelBufferGetBaseAddress(pb);
    size_t bpr = CVPixelBufferGetBytesPerRow(pb);
    size_t tight = (size_t)w * 4;
    if (dst) {
        if (bpr == tight) {
            memcpy(dst, bgra, tight * h);
        } else {
            for (uint32_t y = 0; y < h; y++) {
                memcpy(dst + y * bpr, bgra + y * tight, tight);
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);

    BOOL ok = [_adaptor appendPixelBuffer:pb withPresentationTime:pts];
    CVPixelBufferRelease(pb);
    if (ok) {
        _lastPtsMicros = micros;
    }
    return ok ? true : false;
}

- (bool)finish {
    if (!_writer) return false;
    if (!_started) {
        [_writer cancelWriting];
        return false;
    }
    [_videoInput markAsFinished];
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block BOOL success = NO;
    [_writer finishWritingWithCompletionHandler:^{
        success = (self.writer.status == AVAssetWriterStatusCompleted);
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(8 * NSEC_PER_SEC)));
    return success ? true : false;
}

@end

void *presence_recorder_start(const char *output_path, uint32_t width, uint32_t height, uint32_t fps) {
    @autoreleasepool {
        if (!output_path || output_path[0] == '\0' || width == 0 || height == 0) return NULL;
        NSString *nsPath = [NSString stringWithUTF8String:output_path];
        PresenceHardwareRecorder *rec = [[PresenceHardwareRecorder alloc] initWithPath:nsPath width:width height:height fps:fps];
        return rec ? (__bridge_retained void *)rec : NULL;
    }
}

bool presence_recorder_append_bgra(void *handle, const uint8_t *bgra, uint32_t width, uint32_t height, double pts_sec) {
    @autoreleasepool {
        if (!handle || !bgra) return false;
        PresenceHardwareRecorder *rec = (__bridge PresenceHardwareRecorder *)handle;
        return [rec appendBgra:bgra width:width height:height ptsSec:pts_sec];
    }
}

bool presence_recorder_finish(void *handle) {
    @autoreleasepool {
        if (!handle) return false;
        PresenceHardwareRecorder *rec = (__bridge_transfer PresenceHardwareRecorder *)handle;
        return [rec finish];
    }
}
