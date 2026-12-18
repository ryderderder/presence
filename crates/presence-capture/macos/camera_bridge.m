#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Vision/Vision.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <mach/mach_time.h>

typedef struct {
    bool face_detected;
    float face_x;
    float face_y;
    float face_w;
    float face_h;
    float left_eye_x;
    float left_eye_y;
    float left_eye_w;
    float left_eye_h;
    float right_eye_x;
    float right_eye_y;
    float right_eye_w;
    float right_eye_h;
    float left_pupil_x;
    float left_pupil_y;
    float right_pupil_x;
    float right_pupil_y;
    float yaw_deg;
    float pitch_deg;
    float roll_deg;
    float ai_ms;
} PresenceFaceData;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint64_t frame_seq;
    float capture_ms;
    PresenceFaceData face;
    int32_t permission_status; // 0 = not determined, 1 = authorized, 2 = denied/restricted
} PresenceFrameHeader;

typedef struct {
    char id[256];
    char name[256];
    bool is_continuity;
} PresenceCameraInfo;

static double now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    uint64_t t = mach_absolute_time();
    return ((double)t * (double)tb.numer / (double)tb.denom) / 1e6;
}

@interface PresenceCaptureController : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property (nonatomic, strong) AVCaptureSession *session;
@property (nonatomic, strong) dispatch_queue_t captureQueue;
@property (nonatomic, strong) dispatch_queue_t visionQueue;
@property (nonatomic, strong) NSLock *frameLock;
@property (nonatomic, strong) NSMutableData *latestBgra;
@property (nonatomic, assign) PresenceFrameHeader latestHeader;
@property (nonatomic, assign) PresenceFaceData latestFace;
@property (nonatomic, assign) BOOL visionBusy;
@property (nonatomic, assign) double lastFrameTimeMs;
@property (nonatomic, copy) NSString *pendingDeviceId;
@end

@implementation PresenceCaptureController

- (instancetype)init {
    self = [super init];
    if (self) {
        _captureQueue = dispatch_queue_create("com.presence.capture", DISPATCH_QUEUE_SERIAL);
        _visionQueue = dispatch_queue_create("com.presence.vision", DISPATCH_QUEUE_SERIAL);
        _frameLock = [[NSLock alloc] init];
        _latestBgra = [NSMutableData data];
        memset(&_latestHeader, 0, sizeof(_latestHeader));
        memset(&_latestFace, 0, sizeof(_latestFace));
        _visionBusy = NO;
        _lastFrameTimeMs = 0.0;
    }
    return self;
}

- (NSArray<AVCaptureDevice *> *)discoverDevices {
    NSMutableArray<AVCaptureDeviceType> *types = [NSMutableArray arrayWithObject:AVCaptureDeviceTypeBuiltInWideAngleCamera];
    if (@available(macOS 14.0, *)) {
        [types addObject:AVCaptureDeviceTypeExternal];
        [types addObject:AVCaptureDeviceTypeContinuityCamera];
    } else {
        [types addObject:AVCaptureDeviceTypeExternalUnknown];
    }
    AVCaptureDeviceDiscoverySession *discovery = [AVCaptureDeviceDiscoverySession
        discoverySessionWithDeviceTypes:types
                              mediaType:AVMediaTypeVideo
                               position:AVCaptureDevicePositionUnspecified];
    return discovery.devices ?: @[];
}

- (int32_t)currentPermissionStatus {
    AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
    if (status == AVAuthorizationStatusAuthorized) return 1;
    if (status == AVAuthorizationStatusNotDetermined) return 0;
    return 2;
}

- (void)startWithDeviceId:(NSString *)deviceId {
    self.pendingDeviceId = deviceId;
    AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
    [self.frameLock lock];
    self.latestHeader = (PresenceFrameHeader){
        .width = self.latestHeader.width,
        .height = self.latestHeader.height,
        .frame_seq = self.latestHeader.frame_seq,
        .capture_ms = self.latestHeader.capture_ms,
        .face = self.latestFace,
        .permission_status = [self currentPermissionStatus]
    };
    [self.frameLock unlock];

    if (status == AVAuthorizationStatusAuthorized) {
        [self configureAndStartSession:deviceId];
    } else if (status == AVAuthorizationStatusNotDetermined) {
        __weak typeof(self) weakSelf = self;
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL granted) {
            __strong typeof(self) strongSelf = weakSelf;
            if (!strongSelf) return;
            [strongSelf.frameLock lock];
            PresenceFrameHeader h = strongSelf.latestHeader;
            h.permission_status = granted ? 1 : 2;
            strongSelf.latestHeader = h;
            [strongSelf.frameLock unlock];
            if (granted) {
                [strongSelf configureAndStartSession:strongSelf.pendingDeviceId];
            }
        }];
    }
}

- (void)configureAndStartSession:(NSString *)deviceId {
    dispatch_async(self.captureQueue, ^{
        if (self.session) {
            [self.session stopRunning];
            self.session = nil;
        }

        NSArray<AVCaptureDevice *> *devices = [self discoverDevices];
        AVCaptureDevice *chosen = nil;
        if (deviceId && deviceId.length > 0) {
            for (AVCaptureDevice *dev in devices) {
                if ([dev.uniqueID isEqualToString:deviceId]) {
                    chosen = dev;
                    break;
                }
            }
        }
        if (!chosen) {
            chosen = [AVCaptureDevice defaultDeviceWithMediaType:AVMediaTypeVideo] ?: devices.firstObject;
        }
        if (!chosen) {
            return;
        }

        NSError *error = nil;
        AVCaptureDeviceInput *input = [AVCaptureDeviceInput deviceInputWithDevice:chosen error:&error];
        if (!input || error) {
            return;
        }

        AVCaptureSession *session = [[AVCaptureSession alloc] init];
        [session beginConfiguration];
        if ([session canSetSessionPreset:AVCaptureSessionPreset1280x720]) {
            session.sessionPreset = AVCaptureSessionPreset1280x720;
        }
        if ([session canAddInput:input]) {
            [session addInput:input];
        }

        AVCaptureVideoDataOutput *output = [[AVCaptureVideoDataOutput alloc] init];
        output.alwaysDiscardsLateVideoFrames = YES;
        output.videoSettings = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)
        };
        [output setSampleBufferDelegate:self queue:self.captureQueue];
        if ([session canAddOutput:output]) {
            [session addOutput:output];
        }
        [session commitConfiguration];
        [session startRunning];
        self.session = session;
    });
}

- (void)stop {
    dispatch_async(self.captureQueue, ^{
        if (self.session) {
            [self.session stopRunning];
            self.session = nil;
        }
    });
}

static void extract_region_bounds(VNFaceLandmarkRegion2D *region,
                                  CGRect faceBox,
                                  float *outX, float *outY, float *outW, float *outH) {
    if (!region || region.pointCount == 0) {
        *outX = *outY = *outW = *outH = 0.0f;
        return;
    }
    const CGPoint *pts = region.normalizedPoints;
    CGFloat minX = 1.0, maxX = 0.0, minY = 1.0, maxY = 0.0;
    for (NSUInteger i = 0; i < region.pointCount; i++) {
        // Vision landmark points are normalized within faceBox (bottom-left origin)
        CGFloat imgX = faceBox.origin.x + pts[i].x * faceBox.size.width;
        CGFloat imgYBottom = faceBox.origin.y + pts[i].y * faceBox.size.height;
        CGFloat imgYTop = 1.0 - imgYBottom;
        if (imgX < minX) minX = imgX;
        if (imgX > maxX) maxX = imgX;
        if (imgYTop < minY) minY = imgYTop;
        if (imgYTop > maxY) maxY = imgYTop;
    }
    *outX = (float)minX;
    *outY = (float)minY;
    *outW = (float)(maxX - minX);
    *outH = (float)(maxY - minY);
}

static void extract_pupil_center(VNFaceLandmarkRegion2D *pupilRegion,
                                 CGRect faceBox,
                                 float fallbackX, float fallbackY,
                                 float *outX, float *outY) {
    if (!pupilRegion || pupilRegion.pointCount == 0) {
        *outX = fallbackX;
        *outY = fallbackY;
        return;
    }
    const CGPoint *pts = pupilRegion.normalizedPoints;
    CGFloat sumX = 0.0, sumY = 0.0;
    for (NSUInteger i = 0; i < pupilRegion.pointCount; i++) {
        sumX += faceBox.origin.x + pts[i].x * faceBox.size.width;
        sumY += 1.0 - (faceBox.origin.y + pts[i].y * faceBox.size.height);
    }
    *outX = (float)(sumX / (CGFloat)pupilRegion.pointCount);
    *outY = (float)(sumY / (CGFloat)pupilRegion.pointCount);
}

- (void)captureOutput:(AVCaptureOutput *)output
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection *)connection {
    double t0 = now_ms();
    CVImageBufferRef imageBuffer = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!imageBuffer) return;

    // Kick off non-blocking Vision face/eye landmark detection on Apple Neural Engine
    BOOL shouldRunVision = NO;
    [self.frameLock lock];
    if (!self.visionBusy) {
        self.visionBusy = YES;
        shouldRunVision = YES;
    }
    [self.frameLock unlock];

    if (shouldRunVision) {
        CVPixelBufferRetain(imageBuffer);
        dispatch_async(self.visionQueue, ^{
            double aiStart = now_ms();
            VNDetectFaceLandmarksRequest *request = [[VNDetectFaceLandmarksRequest alloc] init];
            VNImageRequestHandler *handler = [[VNImageRequestHandler alloc]
                initWithCVPixelBuffer:imageBuffer
                          orientation:kCGImagePropertyOrientationUp
                              options:@{}];
            NSError *err = nil;
            [handler performRequests:@[request] error:&err];
            CVPixelBufferRelease(imageBuffer);

            PresenceFaceData fd;
            memset(&fd, 0, sizeof(fd));
            fd.ai_ms = (float)(now_ms() - aiStart);

            if (!err && request.results.count > 0) {
                VNFaceObservation *obs = request.results.firstObject;
                CGRect bb = obs.boundingBox; // bottom-left normalized
                fd.face_detected = true;
                fd.face_x = (float)bb.origin.x;
                fd.face_y = (float)(1.0 - (bb.origin.y + bb.size.height));
                fd.face_w = (float)bb.size.width;
                fd.face_h = (float)bb.size.height;

                if (obs.yaw) fd.yaw_deg = (float)(obs.yaw.doubleValue * 180.0 / M_PI);
                if (obs.pitch) fd.pitch_deg = (float)(obs.pitch.doubleValue * 180.0 / M_PI);
                if (obs.roll) fd.roll_deg = (float)(obs.roll.doubleValue * 180.0 / M_PI);

                VNFaceLandmarks2D *lm = obs.landmarks;
                if (lm) {
                    extract_region_bounds(lm.leftEye, bb, &fd.left_eye_x, &fd.left_eye_y, &fd.left_eye_w, &fd.left_eye_h);
                    extract_region_bounds(lm.rightEye, bb, &fd.right_eye_x, &fd.right_eye_y, &fd.right_eye_w, &fd.right_eye_h);
                    extract_pupil_center(lm.leftPupil, bb,
                                         fd.left_eye_x + fd.left_eye_w * 0.5f,
                                         fd.left_eye_y + fd.left_eye_h * 0.5f,
                                         &fd.left_pupil_x, &fd.left_pupil_y);
                    extract_pupil_center(lm.rightPupil, bb,
                                         fd.right_eye_x + fd.right_eye_w * 0.5f,
                                         fd.right_eye_y + fd.right_eye_h * 0.5f,
                                         &fd.right_pupil_x, &fd.right_pupil_y);
                }
            }

            [self.frameLock lock];
            self.latestFace = fd;
            self.visionBusy = NO;
            [self.frameLock unlock];
        });
    }

    CVPixelBufferLockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);
    size_t width = CVPixelBufferGetWidth(imageBuffer);
    size_t height = CVPixelBufferGetHeight(imageBuffer);
    size_t bytesPerRow = CVPixelBufferGetBytesPerRow(imageBuffer);
    uint8_t *baseAddr = (uint8_t *)CVPixelBufferGetBaseAddress(imageBuffer);
    size_t tightRowBytes = width * 4;
    size_t totalBytes = tightRowBytes * height;

    if (baseAddr && width > 0 && height > 0) {
        [self.frameLock lock];
        if (self.latestBgra.length != totalBytes) {
            [self.latestBgra setLength:totalBytes];
        }
        uint8_t *dst = (uint8_t *)self.latestBgra.mutableBytes;
        if (bytesPerRow == tightRowBytes) {
            memcpy(dst, baseAddr, totalBytes);
        } else {
            for (size_t y = 0; y < height; y++) {
                memcpy(dst + y * tightRowBytes, baseAddr + y * bytesPerRow, tightRowBytes);
            }
        }
        PresenceFrameHeader h = self.latestHeader;
        h.width = (uint32_t)width;
        h.height = (uint32_t)height;
        h.frame_seq += 1;
        h.capture_ms = (float)(now_ms() - t0);
        h.face = self.latestFace;
        h.permission_status = 1;
        self.latestHeader = h;
        [self.frameLock unlock];
    }

    CVPixelBufferUnlockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);
}

@end

static PresenceCaptureController *gController = nil;

static PresenceCaptureController *shared_controller(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        gController = [[PresenceCaptureController alloc] init];
    });
    return gController;
}

uint32_t presence_list_cameras(PresenceCameraInfo *out_list, uint32_t max_count) {
    @autoreleasepool {
        NSArray<AVCaptureDevice *> *devices = [shared_controller() discoverDevices];
        uint32_t count = (uint32_t)MIN(devices.count, (NSUInteger)max_count);
        for (uint32_t i = 0; i < count; i++) {
            AVCaptureDevice *dev = devices[i];
            memset(&out_list[i], 0, sizeof(PresenceCameraInfo));
            strncpy(out_list[i].id, dev.uniqueID.UTF8String ?: "", sizeof(out_list[i].id) - 1);
            strncpy(out_list[i].name, dev.localizedName.UTF8String ?: "Camera", sizeof(out_list[i].name) - 1);
            if (@available(macOS 14.0, *)) {
                out_list[i].is_continuity = [dev.deviceType isEqualToString:AVCaptureDeviceTypeContinuityCamera];
            } else {
                out_list[i].is_continuity = false;
            }
        }
        return count;
    }
}

void presence_camera_start(const char *device_id) {
    @autoreleasepool {
        NSString *nsId = (device_id && device_id[0] != '\0') ? [NSString stringWithUTF8String:device_id] : nil;
        [shared_controller() startWithDeviceId:nsId];
    }
}

void presence_camera_stop(void) {
    @autoreleasepool {
        [shared_controller() stop];
    }
}

bool presence_camera_poll_frame(uint64_t last_seq,
                                PresenceFrameHeader *out_header,
                                uint8_t *out_buffer,
                                uint32_t buffer_capacity) {
    @autoreleasepool {
        PresenceCaptureController *ctrl = shared_controller();
        [ctrl.frameLock lock];
        PresenceFrameHeader h = ctrl.latestHeader;
        if (h.permission_status == 0) {
            h.permission_status = [ctrl currentPermissionStatus];
        }
        *out_header = h;
        bool has_new = (h.frame_seq > last_seq && h.width > 0 && h.height > 0);
        uint32_t needed = h.width * h.height * 4;
        if (has_new && out_buffer && buffer_capacity >= needed && ctrl.latestBgra.length >= needed) {
            memcpy(out_buffer, ctrl.latestBgra.bytes, needed);
        } else {
            has_new = false;
        }
        [ctrl.frameLock unlock];
        return has_new;
    }
}
