#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <Vision/Vision.h>
#import <CoreVideo/CoreVideo.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mach/mach_time.h>

static double depth_now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    uint64_t t = mach_absolute_time();
    return ((double)t * (double)tb.numer / (double)tb.denom) / 1e6;
}

@interface PresenceDepthController : NSObject
@property (nonatomic, strong) MLModel *mlModel;
@property (nonatomic, strong) VNCoreMLModel *vnModel;
@property (nonatomic, strong) VNCoreMLRequest *vnRequest;
@property (nonatomic, assign) float *emaDepth;
@property (nonatomic, assign) uint32_t emaW;
@property (nonatomic, assign) uint32_t emaH;
@property (nonatomic, assign) BOOL hasEma;
@property (nonatomic, assign) float smoothLo;
@property (nonatomic, assign) float smoothHi;
@end

@implementation PresenceDepthController

- (void)dealloc {
    if (_emaDepth) {
        free(_emaDepth);
        _emaDepth = NULL;
    }
}

+ (NSURL *)compiledCacheURLForPackage:(NSURL *)pkgURL {
    NSArray<NSURL *> *caches = [[NSFileManager defaultManager] URLsForDirectory:NSCachesDirectory
                                                                      inDomains:NSUserDomainMask];
    NSURL *baseCache = caches.firstObject ?: [NSURL fileURLWithPath:NSTemporaryDirectory()];
    NSURL *dir = [baseCache URLByAppendingPathComponent:@"Presence/CoreML" isDirectory:YES];
    [[NSFileManager defaultManager] createDirectoryAtURL:dir
                             withIntermediateDirectories:YES
                                              attributes:nil
                                                   error:nil];
    NSString *stem = [[pkgURL lastPathComponent] stringByDeletingPathExtension];
    return [dir URLByAppendingPathComponent:[NSString stringWithFormat:@"%@.mlmodelc", stem]
                                isDirectory:YES];
}

- (instancetype)initWithPackagePath:(NSString *)pkgPath {
    self = [super init];
    if (!self) return nil;

    NSURL *pkgURL = [NSURL fileURLWithPath:pkgPath];
    NSFileManager *fm = [NSFileManager defaultManager];
    if (![fm fileExistsAtPath:pkgPath]) {
        return nil;
    }

    NSURL *cachedURL = [PresenceDepthController compiledCacheURLForPackage:pkgURL];
    NSError *err = nil;

    // Compile .mlpackage natively via CoreML.framework (zero Xcode required!) and cache permanently.
    if (![fm fileExistsAtPath:cachedURL.path]) {
        NSURL *tmpCompiled = [MLModel compileModelAtURL:pkgURL error:&err];
        if (!tmpCompiled || err) {
            NSLog(@"[Presence DepthAnythingV2] CoreML compile failed: %@", err.localizedDescription);
            return nil;
        }
        [fm removeItemAtURL:cachedURL error:nil];
        if (![fm moveItemAtURL:tmpCompiled toURL:cachedURL error:&err]) {
            // Fallback: load from temp compiled location if cache move raced
            cachedURL = tmpCompiled;
            err = nil;
        }
    }

    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsAll; // Executes directly on Apple Neural Engine (ANE)!
    _mlModel = [MLModel modelWithContentsOfURL:cachedURL configuration:cfg error:&err];
    if (!_mlModel || err) {
        // Cache might be stale from an older macOS SDK -> recompile once cleanly
        [fm removeItemAtURL:cachedURL error:nil];
        err = nil;
        NSURL *tmpCompiled = [MLModel compileModelAtURL:pkgURL error:&err];
        if (!tmpCompiled || err) {
            NSLog(@"[Presence DepthAnythingV2] CoreML recompile failed: %@", err.localizedDescription);
            return nil;
        }
        [fm moveItemAtURL:tmpCompiled toURL:cachedURL error:nil];
        _mlModel = [MLModel modelWithContentsOfURL:cachedURL configuration:cfg error:&err];
        if (!_mlModel || err) {
            NSLog(@"[Presence DepthAnythingV2] CoreML load failed: %@", err.localizedDescription);
            return nil;
        }
    }

    _vnModel = [VNCoreMLModel modelForMLModel:_mlModel error:&err];
    if (!_vnModel || err) {
        NSLog(@"[Presence DepthAnythingV2] VNCoreMLModel init failed: %@", err.localizedDescription);
        return nil;
    }

    _vnRequest = [[VNCoreMLRequest alloc] initWithModel:_vnModel];
    _vnRequest.imageCropAndScaleOption = VNImageCropAndScaleOptionScaleFill;
    _emaDepth = NULL;
    _emaW = 0;
    _emaH = 0;
    _hasEma = NO;
    _smoothLo = 0.0f;
    _smoothHi = 1.0f;
    return self;
}

- (void)reset {
    _hasEma = NO;
}

- (BOOL)estimateFromBgra:(const uint8_t *)bgra
                   width:(uint32_t)w
                  height:(uint32_t)h
              outDepth16:(uint16_t *)outDepth16
             maxCapacity:(uint32_t)maxCapacity
                    outW:(uint32_t *)outW
                    outH:(uint32_t *)outH
                   outMs:(float *)outMs {
    if (!bgra || w == 0 || h == 0 || !outDepth16 || !outW || !outH) return NO;
    double t0 = depth_now_ms();

    // Zero-copy CVPixelBuffer wrapping caller BGRA buffer (valid for synchronous performRequests)
    CVPixelBufferRef pb = NULL;
    CVReturn cvr = CVPixelBufferCreateWithBytes(
        kCFAllocatorDefault,
        w,
        h,
        kCVPixelFormatType_32BGRA,
        (void *)bgra,
        (size_t)w * 4,
        NULL,
        NULL,
        NULL,
        &pb
    );
    if (cvr != kCVReturnSuccess || !pb) {
        return NO;
    }

    NSError *err = nil;
    VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCVPixelBuffer:pb options:@{}];
    BOOL ok = [handler performRequests:@[self.vnRequest] error:&err];
    CVPixelBufferRelease(pb);

    if (!ok || err) {
        return NO;
    }

    VNPixelBufferObservation *obs = nil;
    for (id res in self.vnRequest.results) {
        if ([res isKindOfClass:[VNPixelBufferObservation class]]) {
            obs = (VNPixelBufferObservation *)res;
            break;
        }
    }
    if (!obs) return NO;

    CVPixelBufferRef depthPb = obs.pixelBuffer;
    CVPixelBufferLockBaseAddress(depthPb, kCVPixelBufferLock_ReadOnly);
    uint32_t dw = (uint32_t)CVPixelBufferGetWidth(depthPb);
    uint32_t dh = (uint32_t)CVPixelBufferGetHeight(depthPb);
    uint32_t count = dw * dh;
    if (count == 0 || count > maxCapacity) {
        CVPixelBufferUnlockBaseAddress(depthPb, kCVPixelBufferLock_ReadOnly);
        return NO;
    }

    size_t bpr = CVPixelBufferGetBytesPerRow(depthPb);
    OSType fmt = CVPixelBufferGetPixelFormatType(depthPb);
    const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(depthPb);

    if (_emaW != dw || _emaH != dh || !_emaDepth) {
        if (_emaDepth) free(_emaDepth);
        _emaDepth = (float *)malloc((size_t)count * sizeof(float));
        _emaW = dw;
        _emaH = dh;
        _hasEma = NO;
    }

    // Pass 1: Extract raw disparity (higher = closer to camera) + robust min/max via stride-4 sample
    float rawMin = 1e30f;
    float rawMax = -1e30f;
    float *tmpRaw = (float *)malloc((size_t)count * sizeof(float));
    if (!tmpRaw) {
        CVPixelBufferUnlockBaseAddress(depthPb, kCVPixelBufferLock_ReadOnly);
        return NO;
    }

    if (fmt == kCVPixelFormatType_OneComponent16Half) {
        for (uint32_t y = 0; y < dh; y++) {
            const __fp16 *row = (const __fp16 *)(base + (size_t)y * bpr);
            float *dst = tmpRaw + (size_t)y * dw;
            for (uint32_t x = 0; x < dw; x++) {
                float v = (float)row[x];
                if (!isfinite(v)) v = 0.0f;
                dst[x] = v;
                if (v < rawMin) rawMin = v;
                if (v > rawMax) rawMax = v;
            }
        }
    } else if (fmt == kCVPixelFormatType_OneComponent32Float) {
        for (uint32_t y = 0; y < dh; y++) {
            const float *row = (const float *)(base + (size_t)y * bpr);
            float *dst = tmpRaw + (size_t)y * dw;
            for (uint32_t x = 0; x < dw; x++) {
                float v = row[x];
                if (!isfinite(v)) v = 0.0f;
                dst[x] = v;
                if (v < rawMin) rawMin = v;
                if (v > rawMax) rawMax = v;
            }
        }
    } else {
        free(tmpRaw);
        CVPixelBufferUnlockBaseAddress(depthPb, kCVPixelBufferLock_ReadOnly);
        return NO;
    }
    CVPixelBufferUnlockBaseAddress(depthPb, kCVPixelBufferLock_ReadOnly);

    // Robust 2nd..98.5th percentile range via fast 256-bin histogram (immune to stray specular spikes!)
    float span = fmaxf(rawMax - rawMin, 1e-5f);
    float invSpan = 255.0f / span;
    uint32_t hist[256];
    memset(hist, 0, sizeof(hist));
    uint32_t sampleTotal = 0;
    for (uint32_t i = 0; i < count; i += 4) {
        int bin = (int)((tmpRaw[i] - rawMin) * invSpan);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        hist[bin]++;
        sampleTotal++;
    }
    uint32_t loTarget = (uint32_t)(sampleTotal * 0.02f);
    uint32_t hiTarget = (uint32_t)(sampleTotal * 0.985f);
    uint32_t acc = 0;
    int loBin = 0, hiBin = 255;
    for (int b = 0; b < 256; b++) {
        acc += hist[b];
        if (acc >= loTarget) { loBin = b; break; }
    }
    acc = 0;
    for (int b = 0; b < 256; b++) {
        acc += hist[b];
        if (acc >= hiTarget) { hiBin = b; break; }
    }
    float pLo = rawMin + ((float)loBin / 255.0f) * span;
    float pHi = rawMin + ((float)hiBin / 255.0f) * span;
    if (pHi - pLo < 1e-4f) {
        pLo = rawMin;
        pHi = rawMax + 1e-4f;
    }

    // Temporally stabilize depth normalization bounds so moving a hand into frame never pumps bokeh!
    if (!_hasEma) {
        _smoothLo = pLo;
        _smoothHi = pHi;
    } else {
        _smoothLo = _smoothLo * 0.82f + pLo * 0.18f;
        _smoothHi = _smoothHi * 0.82f + pHi * 0.18f;
    }
    float normDenom = fmaxf(_smoothHi - _smoothLo, 1e-4f);
    float invNorm = 1.0f / normDenom;

    // Pass 2: Normalize [0..1] (1.0 = closest, 0.0 = farthest) + motion-adaptive temporal EMA
    if (!_hasEma) {
        for (uint32_t i = 0; i < count; i++) {
            float n = (tmpRaw[i] - _smoothLo) * invNorm;
            if (n < 0.0f) n = 0.0f;
            if (n > 1.0f) n = 1.0f;
            _emaDepth[i] = n;
            outDepth16[i] = (uint16_t)(n * 65535.0f + 0.5f);
        }
        _hasEma = YES;
    } else {
        for (uint32_t i = 0; i < count; i++) {
            float n = (tmpRaw[i] - _smoothLo) * invNorm;
            if (n < 0.0f) n = 0.0f;
            if (n > 1.0f) n = 1.0f;
            float prev = _emaDepth[i];
            float diff = fabsf(n - prev);
            // Smooth static depth noise cleanly (alpha=0.35), snap instantly on real motion (alpha=0.92)!
            float alpha = 0.35f + 0.57f * fminf(diff / 0.08f, 1.0f);
            float sm = prev + (n - prev) * alpha;
            _emaDepth[i] = sm;
            outDepth16[i] = (uint16_t)(sm * 65535.0f + 0.5f);
        }
    }

    free(tmpRaw);
    *outW = dw;
    *outH = dh;
    if (outMs) {
        *outMs = (float)(depth_now_ms() - t0);
    }
    return YES;
}

@end

void *presence_depth_create(const char *mlpackage_path) {
    @autoreleasepool {
        if (!mlpackage_path) return NULL;
        NSString *path = [NSString stringWithUTF8String:mlpackage_path];
        PresenceDepthController *ctrl = [[PresenceDepthController alloc] initWithPackagePath:path];
        if (!ctrl) return NULL;
        return (__bridge_retained void *)ctrl;
    }
}

bool presence_depth_estimate(void *handle,
                             const uint8_t *bgra,
                             uint32_t w,
                             uint32_t h,
                             uint16_t *out_depth16,
                             uint32_t max_capacity,
                             uint32_t *out_w,
                             uint32_t *out_h,
                             float *out_ms) {
    @autoreleasepool {
        if (!handle) return false;
        PresenceDepthController *ctrl = (__bridge PresenceDepthController *)handle;
        return [ctrl estimateFromBgra:bgra
                                width:w
                               height:h
                           outDepth16:out_depth16
                          maxCapacity:max_capacity
                                 outW:out_w
                                 outH:out_h
                                outMs:out_ms] ? true : false;
    }
}

void presence_depth_reset(void *handle) {
    @autoreleasepool {
        if (!handle) return;
        PresenceDepthController *ctrl = (__bridge PresenceDepthController *)handle;
        [ctrl reset];
    }
}

void presence_depth_destroy(void *handle) {
    @autoreleasepool {
        if (handle) {
            PresenceDepthController *ctrl = (__bridge_transfer PresenceDepthController *)handle;
            (void)ctrl;
        }
    }
}
