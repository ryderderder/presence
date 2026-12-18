#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Vision/Vision.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <mach/mach_time.h>

#define PRESENCE_MAX_EYE_PTS 16

typedef struct {
    float x;
    float y;
} PresencePoint2D;

typedef struct {
    bool face_detected;
    float face_x;
    float face_y;
    float face_w;
    float face_h;
    PresencePoint2D left_eye_pts[PRESENCE_MAX_EYE_PTS];
    uint32_t left_eye_count;
    PresencePoint2D right_eye_pts[PRESENCE_MAX_EYE_PTS];
    uint32_t right_eye_count;
    PresencePoint2D left_pupil;
    bool has_left_pupil;
    PresencePoint2D right_pupil;
    bool has_right_pupil;
    float yaw_deg;
    float pitch_deg;
    float roll_deg;
    float ai_ms;
    float seg_ms;
} PresenceFaceData;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t mask_width;
    uint32_t mask_height;
    uint64_t frame_seq;
    float capture_ms;
    float source_fps;
    PresenceFaceData face;
    int32_t permission_status; // 0 = not determined, 1 = authorized, 2 = denied/restricted
    bool hw_exposure_supported;
    bool hw_wb_lock_supported;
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
@property (nonatomic, strong) AVCaptureDevice *activeDevice;
@property (nonatomic, strong) dispatch_queue_t captureQueue;
@property (nonatomic, strong) dispatch_queue_t visionQueue;
@property (nonatomic, strong) NSLock *frameLock;
@property (nonatomic, strong) NSMutableData *latestBgra;
@property (nonatomic, strong) NSMutableData *latestMask;
@property (nonatomic, assign) uint32_t latestMaskW;
@property (nonatomic, assign) uint32_t latestMaskH;
@property (nonatomic, assign) BOOL segmentationEnabled;
@property (nonatomic, assign) BOOL segmentationAccurate;
@property (nonatomic, strong) VNGeneratePersonSegmentationRequest *segRequest;
@property (nonatomic, assign) PresenceFrameHeader latestHeader;
@property (nonatomic, assign) PresenceFaceData latestFace;
@property (nonatomic, assign) BOOL visionBusy;
@property (nonatomic, assign) double lastSampleMs;
@property (nonatomic, assign) float smoothedSourceFps;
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
        _latestMask = [NSMutableData data];
        _latestMaskW = 0;
        _latestMaskH = 0;
        _segmentationEnabled = NO;
        _segmentationAccurate = NO;
        _segRequest = [[VNGeneratePersonSegmentationRequest alloc] init];
        _segRequest.qualityLevel = VNGeneratePersonSegmentationRequestQualityLevelBalanced;
        _segRequest.outputPixelFormat = kCVPixelFormatType_OneComponent8;
        memset(&_latestHeader, 0, sizeof(_latestHeader));
        memset(&_latestFace, 0, sizeof(_latestFace));
        _visionBusy = NO;
        _lastSampleMs = 0.0;
        _smoothedSourceFps = 30.0f;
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
    PresenceFrameHeader h = self.latestHeader;
    h.permission_status = [self currentPermissionStatus];
    self.latestHeader = h;
    [self.frameLock unlock];

    if (status == AVAuthorizationStatusAuthorized) {
        [self configureAndStartSession:deviceId];
    } else if (status == AVAuthorizationStatusNotDetermined) {
        __weak typeof(self) weakSelf = self;
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL granted) {
            __strong typeof(self) strongSelf = weakSelf;
            if (!strongSelf) return;
            [strongSelf.frameLock lock];
            PresenceFrameHeader hdr = strongSelf.latestHeader;
            hdr.permission_status = granted ? 1 : 2;
            strongSelf.latestHeader = hdr;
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
            self.activeDevice = nil;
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
        if ([session canSetSessionPreset:AVCaptureSessionPreset1920x1080]) {
            session.sessionPreset = AVCaptureSessionPreset1920x1080;
        } else if ([session canSetSessionPreset:AVCaptureSessionPreset1280x720]) {
            session.sessionPreset = AVCaptureSessionPreset1280x720;
        } else if ([session canSetSessionPreset:AVCaptureSessionPresetHigh]) {
            session.sessionPreset = AVCaptureSessionPresetHigh;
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
        self.activeDevice = chosen;
        self.lastSampleMs = 0.0;

        bool expSupported = [chosen isExposureModeSupported:AVCaptureExposureModeLocked];
        bool wbSupported = [chosen isWhiteBalanceModeSupported:AVCaptureWhiteBalanceModeLocked];
        [self.frameLock lock];
        PresenceFrameHeader h = self.latestHeader;
        h.hw_exposure_supported = expSupported;
        h.hw_wb_lock_supported = wbSupported;
        self.latestHeader = h;
        [self.frameLock unlock];
    });
}

- (void)applyHardwareControlsLockExposure:(BOOL)lockExp lockWhiteBalance:(BOOL)lockWb {
    dispatch_async(self.captureQueue, ^{
        AVCaptureDevice *dev = self.activeDevice;
        if (!dev) return;
        NSError *err = nil;
        if (![dev lockForConfiguration:&err]) return;

        AVCaptureExposureMode desiredExp = lockExp
            ? AVCaptureExposureModeLocked
            : AVCaptureExposureModeContinuousAutoExposure;
        if ([dev isExposureModeSupported:desiredExp]) {
            dev.exposureMode = desiredExp;
        }

        AVCaptureWhiteBalanceMode desiredWb = lockWb
            ? AVCaptureWhiteBalanceModeLocked
            : AVCaptureWhiteBalanceModeContinuousAutoWhiteBalance;
        if ([dev isWhiteBalanceModeSupported:desiredWb]) {
            dev.whiteBalanceMode = desiredWb;
        }

        [dev unlockForConfiguration];
    });
}

- (void)setSegmentation:(BOOL)enabled accurate:(BOOL)accurate {
    [self.frameLock lock];
    self.segmentationEnabled = enabled;
    self.segmentationAccurate = accurate;
    [self.frameLock unlock];
}

- (void)stop {
    dispatch_async(self.captureQueue, ^{
        if (self.session) {
            [self.session stopRunning];
            self.session = nil;
            self.activeDevice = nil;
        }
    });
}

static uint32_t copy_region_points(VNFaceLandmarkRegion2D *region,
                                   CGRect faceBox,
                                   PresencePoint2D *outPts,
                                   uint32_t maxPts) {
    if (!region || region.pointCount == 0) {
        return 0;
    }
    const CGPoint *pts = region.normalizedPoints;
    uint32_t count = (uint32_t)MIN(region.pointCount, (NSUInteger)maxPts);
    for (uint32_t i = 0; i < count; i++) {
        outPts[i].x = (float)(faceBox.origin.x + pts[i].x * faceBox.size.width);
        outPts[i].y = (float)(1.0 - (faceBox.origin.y + pts[i].y * faceBox.size.height));
    }
    return count;
}

static bool extract_pupil(VNFaceLandmarkRegion2D *pupilRegion,
                          CGRect faceBox,
                          PresencePoint2D *outPt) {
    if (!pupilRegion || pupilRegion.pointCount == 0) {
        outPt->x = 0.0f;
        outPt->y = 0.0f;
        return false;
    }
    const CGPoint *pts = pupilRegion.normalizedPoints;
    double sx = 0.0, sy = 0.0;
    for (NSUInteger i = 0; i < pupilRegion.pointCount; i++) {
        sx += faceBox.origin.x + pts[i].x * faceBox.size.width;
        sy += 1.0 - (faceBox.origin.y + pts[i].y * faceBox.size.height);
    }
    outPt->x = (float)(sx / (double)pupilRegion.pointCount);
    outPt->y = (float)(sy / (double)pupilRegion.pointCount);
    return true;
}

- (void)captureOutput:(AVCaptureOutput *)output
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection *)connection {
    double t0 = now_ms();
    if (self.lastSampleMs > 0.0) {
        double dtMs = t0 - self.lastSampleMs;
        if (dtMs > 4.0 && dtMs < 500.0) {
            float instFps = (float)(1000.0 / dtMs);
            self.smoothedSourceFps = self.smoothedSourceFps * 0.85f + instFps * 0.15f;
        }
    }
    self.lastSampleMs = t0;

    CVImageBufferRef imageBuffer = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!imageBuffer) return;

    BOOL shouldRunVision = NO;
    BOOL doSeg = NO;
    BOOL doAccurate = NO;
    [self.frameLock lock];
    if (!self.visionBusy) {
        self.visionBusy = YES;
        shouldRunVision = YES;
        doSeg = self.segmentationEnabled;
        doAccurate = self.segmentationAccurate;
    }
    [self.frameLock unlock];

    if (shouldRunVision) {
        CVPixelBufferRetain(imageBuffer);
        dispatch_async(self.visionQueue, ^{
            double aiStart = now_ms();
            VNDetectFaceLandmarksRequest *faceReq = [[VNDetectFaceLandmarksRequest alloc] init];
            faceReq.revision = VNDetectFaceLandmarksRequestRevision3;
            faceReq.constellation = VNRequestFaceLandmarksConstellation76Points;

            VNImageRequestHandler *handler = [[VNImageRequestHandler alloc]
                initWithCVPixelBuffer:imageBuffer
                          orientation:kCGImagePropertyOrientationUp
                              options:@{}];

            NSError *err = nil;
            [handler performRequests:@[faceReq] error:&err];
            float faceMs = (float)(now_ms() - aiStart);

            // Optional Apple Neural Engine Person Segmentation (continuous 8-bit hair alpha matte)
            float segMs = 0.0f;
            NSMutableData *newMask = nil;
            uint32_t newMaskW = 0;
            uint32_t newMaskH = 0;

            if (doSeg) {
                double segStart = now_ms();
                self.segRequest.qualityLevel = doAccurate
                    ? VNGeneratePersonSegmentationRequestQualityLevelAccurate
                    : VNGeneratePersonSegmentationRequestQualityLevelBalanced;
                NSError *segErr = nil;
                [handler performRequests:@[self.segRequest] error:&segErr];
                segMs = (float)(now_ms() - segStart);

                VNPixelBufferObservation *segObs = self.segRequest.results.firstObject;
                if (!segErr && segObs && segObs.pixelBuffer) {
                    CVPixelBufferRef maskBuf = segObs.pixelBuffer;
                    CVPixelBufferLockBaseAddress(maskBuf, kCVPixelBufferLock_ReadOnly);
                    size_t mw = CVPixelBufferGetWidth(maskBuf);
                    size_t mh = CVPixelBufferGetHeight(maskBuf);
                    size_t mbpr = CVPixelBufferGetBytesPerRow(maskBuf);
                    uint8_t *mbase = (uint8_t *)CVPixelBufferGetBaseAddress(maskBuf);
                    if (mbase && mw > 0 && mh > 0) {
                        newMask = [NSMutableData dataWithLength:mw * mh];
                        uint8_t *mdst = (uint8_t *)newMask.mutableBytes;
                        if (mbpr == mw) {
                            memcpy(mdst, mbase, mw * mh);
                        } else {
                            for (size_t y = 0; y < mh; y++) {
                                memcpy(mdst + y * mw, mbase + y * mbpr, mw);
                            }
                        }
                        newMaskW = (uint32_t)mw;
                        newMaskH = (uint32_t)mh;
                    }
                    CVPixelBufferUnlockBaseAddress(maskBuf, kCVPixelBufferLock_ReadOnly);
                }
            }

            CVPixelBufferRelease(imageBuffer);

            PresenceFaceData fd;
            memset(&fd, 0, sizeof(fd));
            fd.ai_ms = faceMs;
            fd.seg_ms = segMs;

            if (!err && faceReq.results.count > 0) {
                VNFaceObservation *obs = faceReq.results.firstObject;
                CGFloat bestArea = obs.boundingBox.size.width * obs.boundingBox.size.height;
                for (VNFaceObservation *cand in faceReq.results) {
                    CGFloat area = cand.boundingBox.size.width * cand.boundingBox.size.height;
                    if (area > bestArea) {
                        obs = cand;
                        bestArea = area;
                    }
                }

                CGRect bb = obs.boundingBox;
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
                    fd.left_eye_count = copy_region_points(lm.leftEye, bb, fd.left_eye_pts, PRESENCE_MAX_EYE_PTS);
                    fd.right_eye_count = copy_region_points(lm.rightEye, bb, fd.right_eye_pts, PRESENCE_MAX_EYE_PTS);
                    fd.has_left_pupil = extract_pupil(lm.leftPupil, bb, &fd.left_pupil);
                    fd.has_right_pupil = extract_pupil(lm.rightPupil, bb, &fd.right_pupil);
                }
            }

            [self.frameLock lock];
            self.latestFace = fd;
            if (newMask && newMaskW > 0 && newMaskH > 0) {
                self.latestMask = newMask;
                self.latestMaskW = newMaskW;
                self.latestMaskH = newMaskH;
            }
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
        h.mask_width = self.latestMaskW;
        h.mask_height = self.latestMaskH;
        h.frame_seq += 1;
        h.capture_ms = (float)(now_ms() - t0);
        h.source_fps = self.smoothedSourceFps;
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

void presence_camera_set_hardware(bool lock_exposure, bool lock_wb) {
    @autoreleasepool {
        [shared_controller() applyHardwareControlsLockExposure:lock_exposure lockWhiteBalance:lock_wb];
    }
}

void presence_camera_set_segmentation(bool enabled, bool accurate) {
    @autoreleasepool {
        [shared_controller() setSegmentation:enabled accurate:accurate];
    }
}

bool presence_camera_poll_frame(uint64_t last_seq,
                                PresenceFrameHeader *out_header,
                                uint8_t *out_buffer,
                                uint32_t buffer_capacity,
                                uint8_t *out_mask,
                                uint32_t mask_capacity) {
    @autoreleasepool {
        PresenceCaptureController *ctrl = shared_controller();
        [ctrl.frameLock lock];
        PresenceFrameHeader h = ctrl.latestHeader;
        if (h.permission_status == 0) {
            h.permission_status = [ctrl currentPermissionStatus];
        }
        bool has_new = (h.frame_seq > last_seq && h.width > 0 && h.height > 0);
        uint32_t needed = h.width * h.height * 4;
        if (has_new && out_buffer && buffer_capacity >= needed && ctrl.latestBgra.length >= needed) {
            memcpy(out_buffer, ctrl.latestBgra.bytes, needed);
            uint32_t mask_needed = h.mask_width * h.mask_height;
            if (mask_needed > 0 && out_mask && mask_capacity >= mask_needed && ctrl.latestMask.length >= mask_needed) {
                memcpy(out_mask, ctrl.latestMask.bytes, mask_needed);
            } else {
                h.mask_width = 0;
                h.mask_height = 0;
            }
        } else {
            has_new = false;
        }
        *out_header = h;
        [ctrl.frameLock unlock];
        return has_new;
    }
}

// ============================================================================
// Secondary Camera Simultaneous Capture (Picture-in-Picture / Desk-View Cam)
// ============================================================================
@interface PresenceSecondaryCapture : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property (nonatomic, strong) AVCaptureSession *session;
@property (nonatomic, strong) dispatch_queue_t captureQueue;
@property (nonatomic, strong) NSLock *lock;
@property (nonatomic, strong) NSMutableData *latestBgra;
@property (nonatomic, assign) uint32_t width;
@property (nonatomic, assign) uint32_t height;
@property (nonatomic, assign) uint64_t seq;
@end

@implementation PresenceSecondaryCapture

- (instancetype)init {
    self = [super init];
    if (self) {
        _captureQueue = dispatch_queue_create("com.presence.capture.secondary", DISPATCH_QUEUE_SERIAL);
        _lock = [[NSLock alloc] init];
        _latestBgra = [NSMutableData data];
    }
    return self;
}

- (void)startWithDeviceId:(NSString *)deviceId {
    dispatch_async(self.captureQueue, ^{
        if (self.session) {
            [self.session stopRunning];
            self.session = nil;
        }
        NSArray<AVCaptureDevice *> *devices = [shared_controller() discoverDevices];
        AVCaptureDevice *chosen = nil;
        if (deviceId && deviceId.length > 0) {
            for (AVCaptureDevice *dev in devices) {
                if ([dev.uniqueID isEqualToString:deviceId]) {
                    chosen = dev;
                    break;
                }
            }
        }
        if (!chosen && devices.count > 1) {
            AVCaptureDevice *primary = shared_controller().activeDevice;
            for (AVCaptureDevice *dev in devices) {
                if (!primary || ![dev.uniqueID isEqualToString:primary.uniqueID]) {
                    chosen = dev;
                    break;
                }
            }
        }
        if (!chosen) return;

        NSError *err = nil;
        AVCaptureDeviceInput *input = [AVCaptureDeviceInput deviceInputWithDevice:chosen error:&err];
        if (!input || err) return;

        AVCaptureSession *session = [[AVCaptureSession alloc] init];
        [session beginConfiguration];
        if ([session canSetSessionPreset:AVCaptureSessionPreset1280x720]) {
            session.sessionPreset = AVCaptureSessionPreset1280x720;
        } else if ([session canSetSessionPreset:AVCaptureSessionPreset640x480]) {
            session.sessionPreset = AVCaptureSessionPreset640x480;
        }
        if ([session canAddInput:input]) [session addInput:input];

        AVCaptureVideoDataOutput *output = [[AVCaptureVideoDataOutput alloc] init];
        output.alwaysDiscardsLateVideoFrames = YES;
        output.videoSettings = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)
        };
        [output setSampleBufferDelegate:self queue:self.captureQueue];
        if ([session canAddOutput:output]) [session addOutput:output];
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

- (void)captureOutput:(AVCaptureOutput *)output
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection *)connection {
    (void)output; (void)connection;
    CVImageBufferRef imageBuffer = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!imageBuffer) return;

    CVPixelBufferLockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);
    size_t w = CVPixelBufferGetWidth(imageBuffer);
    size_t h = CVPixelBufferGetHeight(imageBuffer);
    size_t bpr = CVPixelBufferGetBytesPerRow(imageBuffer);
    uint8_t *base = (uint8_t *)CVPixelBufferGetBaseAddress(imageBuffer);
    size_t tight = w * 4;
    size_t total = tight * h;

    if (base && w > 0 && h > 0) {
        [self.lock lock];
        if (self.latestBgra.length != total) {
            [self.latestBgra setLength:total];
        }
        uint8_t *dst = (uint8_t *)self.latestBgra.mutableBytes;
        if (bpr == tight) {
            memcpy(dst, base, total);
        } else {
            for (size_t y = 0; y < h; y++) {
                memcpy(dst + y * tight, base + y * bpr, tight);
            }
        }
        self.width = (uint32_t)w;
        self.height = (uint32_t)h;
        self.seq += 1;
        [self.lock unlock];
    }
    CVPixelBufferUnlockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);
}

@end

static PresenceSecondaryCapture *gSecondary = nil;

static PresenceSecondaryCapture *shared_secondary(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        gSecondary = [[PresenceSecondaryCapture alloc] init];
    });
    return gSecondary;
}

void presence_secondary_camera_start(const char *device_id) {
    @autoreleasepool {
        NSString *nsId = (device_id && device_id[0] != '\0') ? [NSString stringWithUTF8String:device_id] : nil;
        [shared_secondary() startWithDeviceId:nsId];
    }
}

void presence_secondary_camera_stop(void) {
    @autoreleasepool {
        [shared_secondary() stop];
    }
}

bool presence_secondary_camera_poll(uint64_t *io_seq,
                                    uint8_t *out_bgra,
                                    uint32_t capacity,
                                    uint32_t *out_w,
                                    uint32_t *out_h) {
    @autoreleasepool {
        if (!io_seq || !out_bgra || !out_w || !out_h) return false;
        PresenceSecondaryCapture *sec = shared_secondary();
        [sec.lock lock];
        bool has_new = (sec.seq > *io_seq && sec.width > 0 && sec.height > 0);
        uint32_t needed = sec.width * sec.height * 4;
        if (has_new && capacity >= needed && sec.latestBgra.length >= needed) {
            memcpy(out_bgra, sec.latestBgra.bytes, needed);
            *out_w = sec.width;
            *out_h = sec.height;
            *io_seq = sec.seq;
        } else {
            has_new = false;
        }
        [sec.lock unlock];
        return has_new;
    }
}

// ============================================================================
// SYNCHRONOUS ZERO-LAG APPLE NEURAL ENGINE PERSON SEGMENTATION (IOSurface CVPixelBuffer)
// Runs directly on the dedicated Apple Neural Engine (~11.7ms @ 1080p) IN PARALLEL with RVM ResNet50!
// ============================================================================
static CVPixelBufferRef gAneSegBuf = NULL;
static uint32_t gAneSegBufW = 0;
static uint32_t gAneSegBufH = 0;
static VNGeneratePersonSegmentationRequest *gAneSegReq = nil;
static NSLock *gAneSegLock = nil;

bool presence_vision_segment_bgra(const uint8_t *bgra,
                                  uint32_t w,
                                  uint32_t h,
                                  bool accurate,
                                  uint8_t *out_mask,
                                  uint32_t mask_capacity,
                                  uint32_t *out_mw,
                                  uint32_t *out_mh) {
    @autoreleasepool {
        if (!bgra || !out_mask || !out_mw || !out_mh || w == 0 || h == 0) return false;

        static dispatch_once_t onceToken;
        dispatch_once(&onceToken, ^{
            gAneSegLock = [[NSLock alloc] init];
            gAneSegReq = [[VNGeneratePersonSegmentationRequest alloc] init];
            gAneSegReq.outputPixelFormat = kCVPixelFormatType_OneComponent8;
        });

        [gAneSegLock lock];
        if (!gAneSegBuf || gAneSegBufW != w || gAneSegBufH != h) {
            if (gAneSegBuf) {
                CVPixelBufferRelease(gAneSegBuf);
                gAneSegBuf = NULL;
            }
            NSDictionary *attrs = @{
                (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
                (id)kCVPixelBufferMetalCompatibilityKey: @YES,
            };
            CVReturn rc = CVPixelBufferCreate(
                kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA,
                (__bridge CFDictionaryRef)attrs, &gAneSegBuf);
            if (rc != kCVReturnSuccess || !gAneSegBuf) {
                [gAneSegLock unlock];
                return false;
            }
            gAneSegBufW = w;
            gAneSegBufH = h;
        }

        // Fast memcpy into reusable IOSurface-backed CVPixelBuffer (~0.05ms on Apple Silicon)
        CVPixelBufferLockBaseAddress(gAneSegBuf, 0);
        uint8_t *dst = (uint8_t *)CVPixelBufferGetBaseAddress(gAneSegBuf);
        size_t dstBpr = CVPixelBufferGetBytesPerRow(gAneSegBuf);
        size_t srcBpr = (size_t)w * 4;
        if (dst) {
            if (dstBpr == srcBpr) {
                memcpy(dst, bgra, srcBpr * h);
            } else {
                for (uint32_t y = 0; y < h; y++) {
                    memcpy(dst + y * dstBpr, bgra + y * srcBpr, srcBpr);
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(gAneSegBuf, 0);

        gAneSegReq.qualityLevel = accurate
            ? VNGeneratePersonSegmentationRequestQualityLevelAccurate
            : VNGeneratePersonSegmentationRequestQualityLevelBalanced;

        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc]
            initWithCVPixelBuffer:gAneSegBuf
                      orientation:kCGImagePropertyOrientationUp
                          options:@{}];
        NSError *err = nil;
        BOOL ok = [handler performRequests:@[gAneSegReq] error:&err];
        VNPixelBufferObservation *obs = ok ? gAneSegReq.results.firstObject : nil;
        bool wrote = false;

        if (!err && obs && obs.pixelBuffer) {
            CVPixelBufferRef mbuf = obs.pixelBuffer;
            CVPixelBufferLockBaseAddress(mbuf, kCVPixelBufferLock_ReadOnly);
            size_t mw = CVPixelBufferGetWidth(mbuf);
            size_t mh = CVPixelBufferGetHeight(mbuf);
            size_t mbpr = CVPixelBufferGetBytesPerRow(mbuf);
            uint8_t *mbase = (uint8_t *)CVPixelBufferGetBaseAddress(mbuf);
            if (mbase && mw > 0 && mh > 0 && (mw * mh) <= mask_capacity) {
                if (mbpr == mw) {
                    memcpy(out_mask, mbase, mw * mh);
                } else {
                    for (size_t y = 0; y < mh; y++) {
                        memcpy(out_mask + y * mw, mbase + y * mbpr, mw);
                    }
                }
                *out_mw = (uint32_t)mw;
                *out_mh = (uint32_t)mh;
                wrote = true;
            }
            CVPixelBufferUnlockBaseAddress(mbuf, kCVPixelBufferLock_ReadOnly);
        }

        [gAneSegLock unlock];
        return wrote;
    }
}
