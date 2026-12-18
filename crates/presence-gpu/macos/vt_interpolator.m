#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <mach/mach_time.h>

static double vt_now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1e6;
}

static NSString *const kNv12ConvertMetalSrc = @""
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void bgra_to_nv12_y(\n"
"    texture2d<float, access::read>  src_bgra [[texture(0)]],\n"
"    texture2d<float, access::write> dst_y    [[texture(1)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= dst_y.get_width() || gid.y >= dst_y.get_height()) return;\n"
"    float3 rgb = src_bgra.read(gid).rgb;\n"
"    // Rec.709 Video Range (16..235)\n"
"    float y = (16.0 / 255.0) + (219.0 / 255.0) * (0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b);\n"
"    dst_y.write(float4(clamp(y, 0.0, 1.0), 0.0, 0.0, 1.0), gid);\n"
"}\n"
"kernel void bgra_to_nv12_uv(\n"
"    texture2d<float, access::read>  src_bgra [[texture(0)]],\n"
"    texture2d<float, access::write> dst_uv   [[texture(1)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    uint cw = dst_uv.get_width();\n"
"    uint ch = dst_uv.get_height();\n"
"    if (gid.x >= cw || gid.y >= ch) return;\n"
"    uint sw = src_bgra.get_width();\n"
"    uint sh = src_bgra.get_height();\n"
"    uint x0 = min(gid.x * 2u, sw - 1u);\n"
"    uint y0 = min(gid.y * 2u, sh - 1u);\n"
"    uint x1 = min(x0 + 1u, sw - 1u);\n"
"    uint y1 = min(y0 + 1u, sh - 1u);\n"
"    float3 rgb = 0.25 * (\n"
"        src_bgra.read(uint2(x0, y0)).rgb + src_bgra.read(uint2(x1, y0)).rgb +\n"
"        src_bgra.read(uint2(x0, y1)).rgb + src_bgra.read(uint2(x1, y1)).rgb);\n"
"    // Rec.709 Video Range CbCr (16..240)\n"
"    float cb = (128.0 / 255.0) + (224.0 / 255.0) * (-0.114572 * rgb.r - 0.385428 * rgb.g + 0.500000 * rgb.b);\n"
"    float cr = (128.0 / 255.0) + (224.0 / 255.0) * ( 0.500000 * rgb.r - 0.454153 * rgb.g - 0.045847 * rgb.b);\n"
"    dst_uv.write(float4(clamp(cb, 0.0, 1.0), clamp(cr, 0.0, 1.0), 0.0, 1.0), gid);\n"
"}\n"
"kernel void nv12_to_bgra(\n"
"    texture2d<float, access::read>   src_y    [[texture(0)]],\n"
"    texture2d<float, access::sample> src_uv   [[texture(1)]],\n"
"    texture2d<float, access::write>  dst_bgra [[texture(2)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    uint w = dst_bgra.get_width();\n"
"    uint h = dst_bgra.get_height();\n"
"    if (gid.x >= w || gid.y >= h) return;\n"
"    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);\n"
"    float2 uv_coord = (float2(gid) + 0.5) / float2(w, h);\n"
"    float y_raw = src_y.read(gid).r;\n"
"    float2 cbcr = src_uv.sample(s, uv_coord).rg;\n"
"    float y  = (y_raw - (16.0 / 255.0)) * (255.0 / 219.0);\n"
"    float cb = (cbcr.x - (128.0 / 255.0)) * (255.0 / 224.0);\n"
"    float cr = (cbcr.y - (128.0 / 255.0)) * (255.0 / 224.0);\n"
"    float r = clamp(y + 1.574800 * cr, 0.0, 1.0);\n"
"    float g = clamp(y - 0.187324 * cb - 0.468124 * cr, 0.0, 1.0);\n"
"    float b = clamp(y + 1.855600 * cb, 0.0, 1.0);\n"
"    dst_bgra.write(float4(r, g, b, 1.0), gid);\n"
"}\n";

@interface PresenceVtInterpolatorContext : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLComputePipelineState> psoToY;
@property (nonatomic, strong) id<MTLComputePipelineState> psoToUV;
@property (nonatomic, strong) id<MTLComputePipelineState> psoToBgra;
@property (nonatomic, assign) CVMetalTextureCacheRef texCache;

@property (nonatomic, strong) id<MTLTexture> uploadBgraTex;
@property (nonatomic, strong) id<MTLTexture> outputBgraTex;

@property (nonatomic, strong) id vtProcessor; // VTFrameProcessor (macOS 15.4+)
@property (nonatomic, assign) CVPixelBufferRef prevNv12;
@property (nonatomic, assign) CVPixelBufferRef currNv12;
@property (nonatomic, assign) CVPixelBufferRef midNv12;
@property (nonatomic, assign) uint32_t width;
@property (nonatomic, assign) uint32_t height;
@property (nonatomic, assign) uint64_t frameIndex;
@property (nonatomic, assign) BOOL sessionActive;
@property (nonatomic, assign) BOOL hasPrevFrame;
@property (nonatomic, assign) BOOL failedForCurrentDims;
@end

@implementation PresenceVtInterpolatorContext

- (instancetype)init {
    self = [super init];
    if (!self) return nil;

    _device = MTLCreateSystemDefaultDevice();
    if (!_device) return nil;
    _queue = [_device newCommandQueue];

    NSError *err = nil;
    id<MTLLibrary> lib = [_device newLibraryWithSource:kNv12ConvertMetalSrc options:nil error:&err];
    if (!lib) return nil;

    id<MTLFunction> fnY = [lib newFunctionWithName:@"bgra_to_nv12_y"];
    id<MTLFunction> fnUV = [lib newFunctionWithName:@"bgra_to_nv12_uv"];
    id<MTLFunction> fnBgra = [lib newFunctionWithName:@"nv12_to_bgra"];
    _psoToY = [_device newComputePipelineStateWithFunction:fnY error:&err];
    _psoToUV = [_device newComputePipelineStateWithFunction:fnUV error:&err];
    _psoToBgra = [_device newComputePipelineStateWithFunction:fnBgra error:&err];
    if (!_psoToY || !_psoToUV || !_psoToBgra) return nil;

    if (CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, _device, NULL, &_texCache) != kCVReturnSuccess) {
        return nil;
    }
    return self;
}

- (void)releaseSessionResources {
    if (@available(macOS 26.0, *)) {
        if (_vtProcessor && _sessionActive) {
            [(VTFrameProcessor *)_vtProcessor endSession];
        }
    }
    _vtProcessor = nil;
    _sessionActive = NO;
    _hasPrevFrame = NO;
    if (_prevNv12) { CVPixelBufferRelease(_prevNv12); _prevNv12 = NULL; }
    if (_currNv12) { CVPixelBufferRelease(_currNv12); _currNv12 = NULL; }
    if (_midNv12)  { CVPixelBufferRelease(_midNv12);  _midNv12 = NULL; }
    if (_texCache) {
        CVMetalTextureCacheFlush(_texCache, 0);
    }
}

- (void)dealloc {
    [self releaseSessionResources];
    if (_texCache) {
        CFRelease(_texCache);
        _texCache = NULL;
    }
}

- (BOOL)ensureSessionW:(uint32_t)w h:(uint32_t)h {
    if (_width == w && _height == h) {
        if (_sessionActive) return YES;
        if (_failedForCurrentDims) return NO;
    }

    [self releaseSessionResources];
    _width = w;
    _height = h;
    _failedForCurrentDims = NO;
    _frameIndex = 0;

    if ((w & 1u) != 0 || (h & 1u) != 0 || w < 128 || h < 128) {
        _failedForCurrentDims = YES;
        return NO;
    }

    if (@available(macOS 26.0, *)) {
        if (![VTLowLatencyFrameInterpolationConfiguration isSupported]) {
            _failedForCurrentDims = YES;
            return NO;
        }
        VTLowLatencyFrameInterpolationConfiguration *cfg =
            [[VTLowLatencyFrameInterpolationConfiguration alloc]
                initWithFrameWidth:(NSInteger)w
                       frameHeight:(NSInteger)h
        numberOfInterpolatedFrames:1];
        if (!cfg) {
            _failedForCurrentDims = YES;
            return NO;
        }

        VTFrameProcessor *proc = [[VTFrameProcessor alloc] init];
        NSError *err = nil;
        if (![proc startSessionWithConfiguration:cfg error:&err]) {
            _failedForCurrentDims = YES;
            return NO;
        }

        OSType fmt = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
        if (cfg.frameSupportedPixelFormats.count > 0) {
            fmt = (OSType)[cfg.frameSupportedPixelFormats.firstObject unsignedIntValue];
            for (NSNumber *n in cfg.frameSupportedPixelFormats) {
                if ((OSType)n.unsignedIntValue == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange) {
                    fmt = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
                    break;
                }
            }
        }
        if (fmt != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange) {
            [proc endSession];
            _failedForCurrentDims = YES;
            return NO;
        }

        NSMutableDictionary *srcAttrs = [NSMutableDictionary dictionaryWithDictionary:cfg.sourcePixelBufferAttributes ?: @{}];
        srcAttrs[(id)kCVPixelBufferMetalCompatibilityKey] = @YES;
        NSMutableDictionary *dstAttrs = [NSMutableDictionary dictionaryWithDictionary:cfg.destinationPixelBufferAttributes ?: @{}];
        dstAttrs[(id)kCVPixelBufferMetalCompatibilityKey] = @YES;

        CVReturn r0 = CVPixelBufferCreate(kCFAllocatorDefault, w, h, fmt, (__bridge CFDictionaryRef)srcAttrs, &_prevNv12);
        CVReturn r1 = CVPixelBufferCreate(kCFAllocatorDefault, w, h, fmt, (__bridge CFDictionaryRef)srcAttrs, &_currNv12);
        CVReturn rm = CVPixelBufferCreate(kCFAllocatorDefault, w, h, fmt, (__bridge CFDictionaryRef)dstAttrs, &_midNv12);

        if (r0 != kCVReturnSuccess || r1 != kCVReturnSuccess || rm != kCVReturnSuccess ||
            !_prevNv12 || !_currNv12 || !_midNv12) {
            [proc endSession];
            [self releaseSessionResources];
            _failedForCurrentDims = YES;
            return NO;
        }

        // Tag BT.709 colorimetry so VideoToolbox ML preserves exact studio colors
        for (int i = 0; i < 3; i++) {
            CVPixelBufferRef pb = (i == 0) ? _prevNv12 : (i == 1 ? _currNv12 : _midNv12);
            CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
            CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
            CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
        }

        MTLTextureDescriptor *upD = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
        upD.usage = MTLTextureUsageShaderRead;
        upD.resourceOptions = MTLResourceStorageModeShared;
        _uploadBgraTex = [_device newTextureWithDescriptor:upD];

        MTLTextureDescriptor *outD = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
        outD.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
        outD.resourceOptions = MTLResourceStorageModeShared;
        _outputBgraTex = [_device newTextureWithDescriptor:outD];

        _vtProcessor = proc;
        _sessionActive = YES;
        _hasPrevFrame = NO;
        return YES;
    }

    _failedForCurrentDims = YES;
    return NO;
}

- (BOOL)convertBgra:(const uint8_t *)bgra intoNv12:(CVPixelBufferRef)nv12Buf {
    [_uploadBgraTex replaceRegion:MTLRegionMake2D(0, 0, _width, _height)
                      mipmapLevel:0
                        withBytes:bgra
                      bytesPerRow:(NSUInteger)_width * 4];

    CVMetalTextureRef cvY = NULL, cvUV = NULL;
    CVReturn ry = CVMetalTextureCacheCreateTextureFromImage(
        kCFAllocatorDefault, _texCache, nv12Buf, NULL,
        MTLPixelFormatR8Unorm, _width, _height, 0, &cvY);
    CVReturn ruv = CVMetalTextureCacheCreateTextureFromImage(
        kCFAllocatorDefault, _texCache, nv12Buf, NULL,
        MTLPixelFormatRG8Unorm, _width / 2, _height / 2, 1, &cvUV);

    if (ry != kCVReturnSuccess || ruv != kCVReturnSuccess || !cvY || !cvUV) {
        if (cvY) CFRelease(cvY);
        if (cvUV) CFRelease(cvUV);
        return NO;
    }

    id<MTLTexture> texY = CVMetalTextureGetTexture(cvY);
    id<MTLTexture> texUV = CVMetalTextureGetTexture(cvUV);

    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:_psoToY];
    [enc setTexture:_uploadBgraTex atIndex:0];
    [enc setTexture:texY atIndex:1];
    [enc dispatchThreads:MTLSizeMake(_width, _height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

    [enc setComputePipelineState:_psoToUV];
    [enc setTexture:_uploadBgraTex atIndex:0];
    [enc setTexture:texUV atIndex:1];
    [enc dispatchThreads:MTLSizeMake(_width / 2, _height / 2, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    CFRelease(cvY);
    CFRelease(cvUV);
    return YES;
}

- (BOOL)convertNv12:(CVPixelBufferRef)nv12Buf intoBgra:(uint8_t *)outBgra {
    CVMetalTextureRef cvY = NULL, cvUV = NULL;
    CVReturn ry = CVMetalTextureCacheCreateTextureFromImage(
        kCFAllocatorDefault, _texCache, nv12Buf, NULL,
        MTLPixelFormatR8Unorm, _width, _height, 0, &cvY);
    CVReturn ruv = CVMetalTextureCacheCreateTextureFromImage(
        kCFAllocatorDefault, _texCache, nv12Buf, NULL,
        MTLPixelFormatRG8Unorm, _width / 2, _height / 2, 1, &cvUV);

    if (ry != kCVReturnSuccess || ruv != kCVReturnSuccess || !cvY || !cvUV) {
        if (cvY) CFRelease(cvY);
        if (cvUV) CFRelease(cvUV);
        return NO;
    }

    id<MTLTexture> texY = CVMetalTextureGetTexture(cvY);
    id<MTLTexture> texUV = CVMetalTextureGetTexture(cvUV);

    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:_psoToBgra];
    [enc setTexture:texY atIndex:0];
    [enc setTexture:texUV atIndex:1];
    [enc setTexture:_outputBgraTex atIndex:2];
    [enc dispatchThreads:MTLSizeMake(_width, _height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    [_outputBgraTex getBytes:outBgra
                 bytesPerRow:(NSUInteger)_width * 4
                  fromRegion:MTLRegionMake2D(0, 0, _width, _height)
                 mipmapLevel:0];

    CFRelease(cvY);
    CFRelease(cvUV);
    CVMetalTextureCacheFlush(_texCache, 0);
    return YES;
}

- (float)interpolateFrame:(const uint8_t *)currBgra
                    width:(uint32_t)w
                   height:(uint32_t)h
                outMidBuf:(uint8_t *)outMid
                 capacity:(uint32_t)cap
                 produced:(bool *)outProduced {
    if (outProduced) *outProduced = false;
    if (!currBgra || !outMid || cap < w * h * 4) return 0.0f;
    if (![self ensureSessionW:w h:h]) return 0.0f;

    double t0 = vt_now_ms();

    if (_hasPrevFrame) {
        CVPixelBufferRef tmp = _prevNv12;
        _prevNv12 = _currNv12;
        _currNv12 = tmp;
    }

    if (![self convertBgra:currBgra intoNv12:_currNv12]) {
        return 0.0f;
    }

    if (!_hasPrevFrame) {
        _hasPrevFrame = YES;
        _frameIndex = 1;
        return (float)(vt_now_ms() - t0);
    }

    if (@available(macOS 26.0, *)) {
        VTFrameProcessor *proc = (VTFrameProcessor *)_vtProcessor;
        CMTime prevPts = CMTimeMake((int64_t)(_frameIndex - 1) * 2, 60);
        CMTime midPts  = CMTimeMake((int64_t)(_frameIndex - 1) * 2 + 1, 60);
        CMTime currPts = CMTimeMake((int64_t)_frameIndex * 2, 60);

        VTFrameProcessorFrame *fPrev = [[VTFrameProcessorFrame alloc] initWithBuffer:_prevNv12 presentationTimeStamp:prevPts];
        VTFrameProcessorFrame *fCurr = [[VTFrameProcessorFrame alloc] initWithBuffer:_currNv12 presentationTimeStamp:currPts];
        VTFrameProcessorFrame *fMid  = [[VTFrameProcessorFrame alloc] initWithBuffer:_midNv12  presentationTimeStamp:midPts];

        VTLowLatencyFrameInterpolationParameters *par =
            [[VTLowLatencyFrameInterpolationParameters alloc]
                initWithSourceFrame:fCurr
                      previousFrame:fPrev
                 interpolationPhase:@[@0.5f]
                  destinationFrames:@[fMid]];

        NSError *err = nil;
        BOOL ok = [proc processWithParameters:par error:&err];
        _frameIndex += 1;

        if (ok && [self convertNv12:_midNv12 intoBgra:outMid]) {
            if (outProduced) *outProduced = true;
        }
    }

    return (float)(vt_now_ms() - t0);
}

@end

void *presence_vt_create(void) {
    @autoreleasepool {
        PresenceVtInterpolatorContext *ctx = [[PresenceVtInterpolatorContext alloc] init];
        return ctx ? (__bridge_retained void *)ctx : NULL;
    }
}

void presence_vt_destroy(void *handle) {
    @autoreleasepool {
        if (handle) {
            PresenceVtInterpolatorContext *ctx = (__bridge_transfer PresenceVtInterpolatorContext *)handle;
            (void)ctx;
        }
    }
}

bool presence_vt_is_supported(void) {
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            return [VTLowLatencyFrameInterpolationConfiguration isSupported];
        }
        return false;
    }
}

void presence_vt_reset(void *handle) {
    @autoreleasepool {
        if (!handle) return;
        PresenceVtInterpolatorContext *ctx = (__bridge PresenceVtInterpolatorContext *)handle;
        ctx.hasPrevFrame = NO;
        ctx.frameIndex = 0;
    }
}

float presence_vt_interpolate(void *handle,
                              const uint8_t *curr_bgra,
                              uint32_t w,
                              uint32_t h,
                              uint8_t *out_mid_bgra,
                              uint32_t out_capacity,
                              bool *out_produced) {
    @autoreleasepool {
        if (!handle) {
            if (out_produced) *out_produced = false;
            return 0.0f;
        }
        PresenceVtInterpolatorContext *ctx = (__bridge PresenceVtInterpolatorContext *)handle;
        return [ctx interpolateFrame:curr_bgra
                               width:w
                              height:h
                           outMidBuf:out_mid_bgra
                            capacity:out_capacity
                            produced:out_produced];
    }
}
