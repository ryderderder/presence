#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

typedef struct {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t preview_w;
    uint32_t preview_h;

    float interp_alpha;
    float motion_sensitivity;
    float denoise_strength;
    uint32_t frame_gen_active;
    uint32_t has_vt_mid;

    float upscale_sharpness;
    float skin_protection;
    float micro_grain;
    float lens_vignette;

    float gimbal_cx;
    float gimbal_cy;
    float gimbal_zoom;
    float gimbal_roll_cos;
    float gimbal_roll_sin;
    uint32_t mirror_camera;
    uint32_t show_before_after;
    uint32_t loupe_4k_mode;

    float exposure_ev;
    float contrast;
    float highlights;
    float shadows;
    float temperature;
    float tint;
    float saturation;
    float vibrance;
    float clarity;
    uint32_t color_preset;
    float lut_intensity;
    uint32_t has_custom_lut;
    uint32_t frame_counter;
    float face_cx;
    float face_cy;

    uint32_t bg_mode;
    uint32_t bg_removal_style;
    float bg_blur_strength;
    float bg_edge_refine;
    float bg_light_wrap;
    uint32_t bg_has_mask;
    uint32_t bg_has_media;
    uint32_t bg_media_w;
    uint32_t bg_media_h;
} PresenceGpuParams;

typedef struct {
    uint32_t w;
    uint32_t h;
    uint32_t has_coarse;
    float max_step;
} PresenceFlowParams;

@interface PresenceMetalContext : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLComputePipelineState> psoLumaHalf;
@property (nonatomic, strong) id<MTLComputePipelineState> psoLumaDown;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFlowEst;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFlowSmooth;
@property (nonatomic, strong) id<MTLComputePipelineState> psoSynthDenoise;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBokeh;
@property (nonatomic, strong) id<MTLComputePipelineState> psoPrepareGimbal;
@property (nonatomic, strong) id<MTLComputePipelineState> psoUpscaleEasu;
@property (nonatomic, strong) id<MTLComputePipelineState> psoCasGrade;
@property (nonatomic, strong) id<MTLComputePipelineState> psoPreview;

// Source frame double-buffer, VideoToolbox ML midpoint, & raw plate
@property (nonatomic, strong) id<MTLTexture> prevTex;
@property (nonatomic, strong) id<MTLTexture> currTex;
@property (nonatomic, strong) id<MTLTexture> midTex;
@property (nonatomic, strong) id<MTLTexture> rawTex;
@property (nonatomic, assign) uint32_t srcW;
@property (nonatomic, assign) uint32_t srcH;
@property (nonatomic, assign) BOOL hasPrevFrame;
@property (nonatomic, assign) BOOL hasMidFrame;

// Person segmentation matte double-buffer (R8Unorm)
@property (nonatomic, strong) id<MTLTexture> maskPrevTex;
@property (nonatomic, strong) id<MTLTexture> maskCurrTex;
@property (nonatomic, assign) uint32_t maskW;
@property (nonatomic, assign) uint32_t maskH;
@property (nonatomic, assign) BOOL hasMask;

// Multi-media background replacement texture (BGRA8Unorm: PNG/JPG/WebP/GIF/Video)
@property (nonatomic, strong) id<MTLTexture> bgMediaTex;
@property (nonatomic, assign) uint32_t bgMediaW;
@property (nonatomic, assign) uint32_t bgMediaH;
@property (nonatomic, assign) BOOL hasBgMedia;

// Multi-scale luma & flow pyramids (for temporal sensor denoise + fallback frame gen)
@property (nonatomic, strong) id<MTLTexture> prevLuma0;
@property (nonatomic, strong) id<MTLTexture> prevLuma1;
@property (nonatomic, strong) id<MTLTexture> prevLuma2;
@property (nonatomic, strong) id<MTLTexture> currLuma0;
@property (nonatomic, strong) id<MTLTexture> currLuma1;
@property (nonatomic, strong) id<MTLTexture> currLuma2;
@property (nonatomic, strong) id<MTLTexture> flow2;
@property (nonatomic, strong) id<MTLTexture> flow1;
@property (nonatomic, strong) id<MTLTexture> flow0Raw;
@property (nonatomic, strong) id<MTLTexture> flow0Smooth;

// Intermediate, MetalFX Spatial Scaler, & output textures
@property (nonatomic, strong) id<MTLTexture> cleanTex;
@property (nonatomic, strong) id<MTLTexture> bokehTex;
@property (nonatomic, strong) id<MTLTexture> gimbalTex;
@property (nonatomic, strong) id<MTLTexture> upTex;
@property (nonatomic, strong) id<MTLTexture> outTex;
@property (nonatomic, strong) id<MTLTexture> previewTex;
@property (nonatomic, strong) id<MTLTexture> lutTex;

// Apple MetalFX Spatial Scaler (1080p -> 2K/4K native super-resolution)
@property (nonatomic, strong) id<MTLFXSpatialScaler> spatialScaler;
@property (nonatomic, assign) uint32_t scalerInW;
@property (nonatomic, assign) uint32_t scalerInH;
@property (nonatomic, assign) uint32_t scalerOutW;
@property (nonatomic, assign) uint32_t scalerOutH;
@property (nonatomic, assign) BOOL metalfxActive;

@property (nonatomic, assign) uint32_t outW;
@property (nonatomic, assign) uint32_t outH;
@property (nonatomic, assign) uint32_t previewW;
@property (nonatomic, assign) uint32_t previewH;
@property (nonatomic, assign) BOOL hasCustomLut;
@end

@implementation PresenceMetalContext

static id<MTLTexture> make_tex2d(id<MTLDevice> dev, MTLPixelFormat fmt, uint32_t w, uint32_t h,
                                 MTLTextureUsage usage, MTLResourceOptions opts) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                 width:MAX(w, 1u)
                                                                                height:MAX(h, 1u)
                                                                             mipmapped:NO];
    d.usage = usage;
    d.resourceOptions = opts;
    return [dev newTextureWithDescriptor:d];
}

static void dispatch_2d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                        uint32_t w, uint32_t h) {
    [enc setComputePipelineState:pso];
    MTLSize grid = MTLSizeMake(MAX(w, 1u), MAX(h, 1u), 1);
    MTLSize tg = MTLSizeMake(16, 16, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
}

- (instancetype)initWithShaderSource:(NSString *)source errorOut:(NSString **)errorOut {
    self = [super init];
    if (!self) return nil;

    _device = MTLCreateSystemDefaultDevice();
    if (!_device) {
        if (errorOut) *errorOut = @"No Metal GPU device available";
        return nil;
    }
    _queue = [_device newCommandQueue];

    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeFast;
    }
    id<MTLLibrary> lib = [_device newLibraryWithSource:source options:opts error:&err];
    if (!lib) {
        if (errorOut) *errorOut = err.localizedDescription ?: @"Metal shader compile failed";
        return nil;
    }

    id<MTLComputePipelineState> (^make_pso)(NSString *) = ^id<MTLComputePipelineState>(NSString *name) {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) return nil;
        NSError *e = nil;
        return [self.device newComputePipelineStateWithFunction:fn error:&e];
    };

    _psoLumaHalf      = make_pso(@"extract_luma_half");
    _psoLumaDown      = make_pso(@"downsample_luma");
    _psoFlowEst       = make_pso(@"estimate_optical_flow");
    _psoFlowSmooth    = make_pso(@"smooth_optical_flow");
    _psoSynthDenoise  = make_pso(@"synthesize_and_denoise");
    _psoBokeh         = make_pso(@"dslr_bokeh_background");
    _psoPrepareGimbal = make_pso(@"prepare_gimbal_frame");
    _psoUpscaleEasu   = make_pso(@"cinema_upscale_easu");
    _psoCasGrade      = make_pso(@"cinema_cas_and_grade");
    _psoPreview       = make_pso(@"render_preview_stage");

    if (!_psoLumaHalf || !_psoLumaDown || !_psoFlowEst || !_psoFlowSmooth ||
        !_psoSynthDenoise || !_psoBokeh || !_psoPrepareGimbal ||
        !_psoUpscaleEasu || !_psoCasGrade || !_psoPreview) {
        if (errorOut) *errorOut = @"Failed to create one or more Metal compute pipelines";
        return nil;
    }

    [self createIdentityLut];
    [self createDefaultMaskAndMedia];
    return self;
}

- (void)createDefaultMaskAndMedia {
    _maskPrevTex = make_tex2d(_device, MTLPixelFormatR8Unorm, 2, 2, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    _maskCurrTex = make_tex2d(_device, MTLPixelFormatR8Unorm, 2, 2, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    uint8_t ones[4] = {255, 255, 255, 255};
    [_maskPrevTex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:ones bytesPerRow:2];
    [_maskCurrTex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:ones bytesPerRow:2];
    _maskW = 2; _maskH = 2; _hasMask = NO;

    _bgMediaTex = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, 2, 2, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    uint8_t dark[16] = {24, 20, 18, 255, 24, 20, 18, 255, 24, 20, 18, 255, 24, 20, 18, 255};
    [_bgMediaTex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:dark bytesPerRow:8];
    _bgMediaW = 2; _bgMediaH = 2; _hasBgMedia = NO;
}

- (void)createIdentityLut {
    MTLTextureDescriptor *d = [[MTLTextureDescriptor alloc] init];
    d.textureType = MTLTextureType3D;
    d.pixelFormat = MTLPixelFormatRGBA32Float;
    d.width = 2;
    d.height = 2;
    d.depth = 2;
    d.usage = MTLTextureUsageShaderRead;
    d.resourceOptions = MTLResourceStorageModeShared;
    _lutTex = [_device newTextureWithDescriptor:d];
    float data[2 * 2 * 2 * 4];
    int idx = 0;
    for (int b = 0; b < 2; b++) {
        for (int g = 0; g < 2; g++) {
            for (int r = 0; r < 2; r++) {
                data[idx++] = (float)r;
                data[idx++] = (float)g;
                data[idx++] = (float)b;
                data[idx++] = 1.0f;
            }
        }
    }
    [_lutTex replaceRegion:MTLRegionMake3D(0, 0, 0, 2, 2, 2)
               mipmapLevel:0
                     slice:0
                 withBytes:data
               bytesPerRow:2 * 4 * sizeof(float)
             bytesPerImage:2 * 2 * 4 * sizeof(float)];
    _hasCustomLut = NO;
}

- (void)ensureSourceTexturesW:(uint32_t)w h:(uint32_t)h {
    if (_srcW == w && _srcH == h && _currTex) return;
    _srcW = w;
    _srcH = h;
    _hasPrevFrame = NO;
    _hasMidFrame = NO;
    _spatialScaler = nil;
    _scalerInW = 0;
    _scalerInH = 0;

    MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    MTLTextureUsage fxRW = rw | MTLTextureUsageRenderTarget;
    _prevTex   = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, w, h, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    _currTex   = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, w, h, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    _midTex    = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, w, h, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    _rawTex    = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, w, h, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    _cleanTex  = make_tex2d(_device, MTLPixelFormatRGBA16Float, w, h, rw, MTLResourceStorageModePrivate);
    _gimbalTex = make_tex2d(_device, MTLPixelFormatRGBA16Float, w, h, fxRW, MTLResourceStorageModePrivate);

    uint32_t w0 = MAX(w / 2, 1u), h0 = MAX(h / 2, 1u);
    uint32_t w1 = MAX(w / 4, 1u), h1 = MAX(h / 4, 1u);
    uint32_t w2 = MAX(w / 8, 1u), h2 = MAX(h / 8, 1u);

    _bokehTex    = make_tex2d(_device, MTLPixelFormatRGBA16Float, w0, h0, rw, MTLResourceStorageModePrivate);
    _prevLuma0   = make_tex2d(_device, MTLPixelFormatR16Float, w0, h0, rw, MTLResourceStorageModePrivate);
    _prevLuma1   = make_tex2d(_device, MTLPixelFormatR16Float, w1, h1, rw, MTLResourceStorageModePrivate);
    _prevLuma2   = make_tex2d(_device, MTLPixelFormatR16Float, w2, h2, rw, MTLResourceStorageModePrivate);
    _currLuma0   = make_tex2d(_device, MTLPixelFormatR16Float, w0, h0, rw, MTLResourceStorageModePrivate);
    _currLuma1   = make_tex2d(_device, MTLPixelFormatR16Float, w1, h1, rw, MTLResourceStorageModePrivate);
    _currLuma2   = make_tex2d(_device, MTLPixelFormatR16Float, w2, h2, rw, MTLResourceStorageModePrivate);

    _flow2       = make_tex2d(_device, MTLPixelFormatRG16Float, w2, h2, rw, MTLResourceStorageModePrivate);
    _flow1       = make_tex2d(_device, MTLPixelFormatRG16Float, w1, h1, rw, MTLResourceStorageModePrivate);
    _flow0Raw    = make_tex2d(_device, MTLPixelFormatRG16Float, w0, h0, rw, MTLResourceStorageModePrivate);
    _flow0Smooth = make_tex2d(_device, MTLPixelFormatRG16Float, w0, h0, rw, MTLResourceStorageModePrivate);
}

- (void)ensureMaskTexturesW:(uint32_t)w h:(uint32_t)h {
    if (_maskW == w && _maskH == h && _hasMask) return;
    _maskW = w;
    _maskH = h;
    _maskPrevTex = make_tex2d(_device, MTLPixelFormatR8Unorm, w, h, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    _maskCurrTex = make_tex2d(_device, MTLPixelFormatR8Unorm, w, h, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    _hasMask = NO;
}

- (void)ensureSpatialScalerInW:(uint32_t)inW inH:(uint32_t)inH outW:(uint32_t)outW outH:(uint32_t)outH {
    if (outW <= inW && outH <= inH) {
        _metalfxActive = NO;
        return;
    }
    if (_spatialScaler && _scalerInW == inW && _scalerInH == inH && _scalerOutW == outW && _scalerOutH == outH) {
        _metalfxActive = YES;
        return;
    }

    _spatialScaler = nil;
    _scalerInW = inW;
    _scalerInH = inH;
    _scalerOutW = outW;
    _scalerOutH = outH;
    _metalfxActive = NO;

    if (@available(macOS 13.0, *)) {
        if (![MTLFXSpatialScalerDescriptor supportsDevice:_device]) {
            return;
        }
        MTLFXSpatialScalerDescriptor *desc = [[MTLFXSpatialScalerDescriptor alloc] init];
        desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
        desc.outputTextureFormat = MTLPixelFormatRGBA16Float;
        desc.inputWidth = inW;
        desc.inputHeight = inH;
        desc.outputWidth = outW;
        desc.outputHeight = outH;
        desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;

        id<MTLFXSpatialScaler> scaler = [desc newSpatialScalerWithDevice:_device];
        if (scaler) {
            MTLTextureUsage needIn = scaler.colorTextureUsage | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            if ((_gimbalTex.usage & needIn) != needIn) {
                _gimbalTex = make_tex2d(_device, MTLPixelFormatRGBA16Float, inW, inH, needIn, MTLResourceStorageModePrivate);
            }
            MTLTextureUsage needOut = scaler.outputTextureUsage | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            if ((_upTex.usage & needOut) != needOut) {
                _upTex = make_tex2d(_device, MTLPixelFormatRGBA16Float, outW, outH, needOut, MTLResourceStorageModePrivate);
            }
            scaler.inputContentWidth = inW;
            scaler.inputContentHeight = inH;
            scaler.colorTexture = _gimbalTex;
            scaler.outputTexture = _upTex;
            _spatialScaler = scaler;
            _metalfxActive = YES;
        }
    }
}

- (void)ensureOutputTexturesOutW:(uint32_t)ow outH:(uint32_t)oh prevW:(uint32_t)pw prevH:(uint32_t)ph {
    MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    MTLTextureUsage fxRW = rw | MTLTextureUsageRenderTarget;
    if (_outW != ow || _outH != oh || !_outTex) {
        _outW = ow;
        _outH = oh;
        _upTex  = make_tex2d(_device, MTLPixelFormatRGBA16Float, ow, oh, fxRW, MTLResourceStorageModePrivate);
        _outTex = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, ow, oh, rw, MTLResourceStorageModeShared);
        _spatialScaler = nil;
    }
    if (_previewW != pw || _previewH != ph || !_previewTex) {
        _previewW = pw;
        _previewH = ph;
        _previewTex = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, pw, ph, rw, MTLResourceStorageModeShared);
    }
}

@end

void *presence_gpu_create(const char *shader_source, char *err_buf, uint32_t err_buf_len) {
    @autoreleasepool {
        NSString *src = [NSString stringWithUTF8String:shader_source];
        NSString *err = nil;
        PresenceMetalContext *ctx = [[PresenceMetalContext alloc] initWithShaderSource:src errorOut:&err];
        if (!ctx) {
            if (err_buf && err_buf_len > 0) {
                strncpy(err_buf, err.UTF8String ?: "Metal init failed", err_buf_len - 1);
                err_buf[err_buf_len - 1] = '\0';
            }
            return NULL;
        }
        return (__bridge_retained void *)ctx;
    }
}

void presence_gpu_destroy(void *handle) {
    @autoreleasepool {
        if (handle) {
            PresenceMetalContext *ctx = (__bridge_transfer PresenceMetalContext *)handle;
            (void)ctx;
        }
    }
}

void presence_gpu_device_name(void *handle, char *out_buf, uint32_t buf_len) {
    @autoreleasepool {
        if (!handle || !out_buf || buf_len == 0) return;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        strncpy(out_buf, ctx.device.name.UTF8String ?: "Apple Metal GPU", buf_len - 1);
        out_buf[buf_len - 1] = '\0';
    }
}

bool presence_gpu_metalfx_active(void *handle) {
    @autoreleasepool {
        if (!handle) return false;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        return ctx.metalfxActive ? true : false;
    }
}

bool presence_gpu_upload_lut(void *handle, const float *rgba32f, uint32_t size) {
    @autoreleasepool {
        if (!handle || !rgba32f || size < 2 || size > 65) return false;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        MTLTextureDescriptor *d = [[MTLTextureDescriptor alloc] init];
        d.textureType = MTLTextureType3D;
        d.pixelFormat = MTLPixelFormatRGBA32Float;
        d.width = size;
        d.height = size;
        d.depth = size;
        d.usage = MTLTextureUsageShaderRead;
        d.resourceOptions = MTLResourceStorageModeShared;
        id<MTLTexture> tex = [ctx.device newTextureWithDescriptor:d];
        if (!tex) return false;
        [tex replaceRegion:MTLRegionMake3D(0, 0, 0, size, size, size)
               mipmapLevel:0
                     slice:0
                 withBytes:rgba32f
               bytesPerRow:size * 4 * sizeof(float)
             bytesPerImage:size * size * 4 * sizeof(float)];
        ctx.lutTex = tex;
        ctx.hasCustomLut = YES;
        return true;
    }
}

void presence_gpu_clear_lut(void *handle) {
    @autoreleasepool {
        if (!handle) return;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        [ctx createIdentityLut];
    }
}

void presence_gpu_push_mask(void *handle, const uint8_t *mask_r8, uint32_t w, uint32_t h) {
    @autoreleasepool {
        if (!handle || !mask_r8 || w == 0 || h == 0) return;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        [ctx ensureMaskTexturesW:w h:h];

        if (ctx.hasMask) {
            id<MTLTexture> tmp = ctx.maskPrevTex;
            ctx.maskPrevTex = ctx.maskCurrTex;
            ctx.maskCurrTex = tmp;
        }
        MTLRegion reg = MTLRegionMake2D(0, 0, w, h);
        [ctx.maskCurrTex replaceRegion:reg mipmapLevel:0 withBytes:mask_r8 bytesPerRow:w];
        if (!ctx.hasMask) {
            [ctx.maskPrevTex replaceRegion:reg mipmapLevel:0 withBytes:mask_r8 bytesPerRow:w];
        }
        ctx.hasMask = YES;
    }
}

void presence_gpu_upload_bg_media(void *handle, const uint8_t *bgra, uint32_t w, uint32_t h) {
    @autoreleasepool {
        if (!handle || !bgra || w == 0 || h == 0) return;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        if (ctx.bgMediaW != w || ctx.bgMediaH != h || !ctx.bgMediaTex) {
            ctx.bgMediaW = w;
            ctx.bgMediaH = h;
            ctx.bgMediaTex = make_tex2d(ctx.device, MTLPixelFormatBGRA8Unorm, w, h,
                                        MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
        }
        [ctx.bgMediaTex replaceRegion:MTLRegionMake2D(0, 0, w, h)
                          mipmapLevel:0
                            withBytes:bgra
                          bytesPerRow:(NSUInteger)w * 4];
        ctx.hasBgMedia = YES;
    }
}

void presence_gpu_clear_bg_media(void *handle) {
    @autoreleasepool {
        if (!handle) return;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        ctx.hasBgMedia = NO;
    }
}

float presence_gpu_push_frame(void *handle,
                              const uint8_t *processed_bgra,
                              const uint8_t *mid_bgra,
                              const uint8_t *raw_bgra,
                              uint32_t w,
                              uint32_t h,
                              bool compute_flow) {
    @autoreleasepool {
        if (!handle || !processed_bgra || w == 0 || h == 0) return 0.0f;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        [ctx ensureSourceTexturesW:w h:h];

        if (ctx.hasPrevFrame) {
            id<MTLTexture> tmp = ctx.prevTex; ctx.prevTex = ctx.currTex; ctx.currTex = tmp;
            id<MTLTexture> l0 = ctx.prevLuma0; ctx.prevLuma0 = ctx.currLuma0; ctx.currLuma0 = l0;
            id<MTLTexture> l1 = ctx.prevLuma1; ctx.prevLuma1 = ctx.currLuma1; ctx.currLuma1 = l1;
            id<MTLTexture> l2 = ctx.prevLuma2; ctx.prevLuma2 = ctx.currLuma2; ctx.currLuma2 = l2;
        }

        MTLRegion region = MTLRegionMake2D(0, 0, w, h);
        NSUInteger bpr = (NSUInteger)w * 4;
        [ctx.currTex replaceRegion:region mipmapLevel:0 withBytes:processed_bgra bytesPerRow:bpr];
        [ctx.rawTex replaceRegion:region mipmapLevel:0 withBytes:(raw_bgra ?: processed_bgra) bytesPerRow:bpr];

        if (mid_bgra != NULL) {
            [ctx.midTex replaceRegion:region mipmapLevel:0 withBytes:mid_bgra bytesPerRow:bpr];
            ctx.hasMidFrame = YES;
        } else {
            ctx.hasMidFrame = NO;
        }

        if (!ctx.hasPrevFrame) {
            [ctx.prevTex replaceRegion:region mipmapLevel:0 withBytes:processed_bgra bytesPerRow:bpr];
            if (!ctx.hasMidFrame) {
                [ctx.midTex replaceRegion:region mipmapLevel:0 withBytes:processed_bgra bytesPerRow:bpr];
            }
        }

        if (!compute_flow) {
            ctx.hasPrevFrame = YES;
            return 0.0f;
        }

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        uint32_t w0 = (uint32_t)ctx.currLuma0.width, h0 = (uint32_t)ctx.currLuma0.height;
        uint32_t w1 = (uint32_t)ctx.currLuma1.width, h1 = (uint32_t)ctx.currLuma1.height;
        uint32_t w2 = (uint32_t)ctx.currLuma2.width, h2 = (uint32_t)ctx.currLuma2.height;

        [enc setTexture:ctx.currTex atIndex:0];
        [enc setTexture:ctx.currLuma0 atIndex:1];
        dispatch_2d(enc, ctx.psoLumaHalf, w0, h0);

        [enc setTexture:ctx.currLuma0 atIndex:0];
        [enc setTexture:ctx.currLuma1 atIndex:1];
        dispatch_2d(enc, ctx.psoLumaDown, w1, h1);

        [enc setTexture:ctx.currLuma1 atIndex:0];
        [enc setTexture:ctx.currLuma2 atIndex:1];
        dispatch_2d(enc, ctx.psoLumaDown, w2, h2);

        if (!ctx.hasPrevFrame) {
            [enc setTexture:ctx.prevTex atIndex:0];
            [enc setTexture:ctx.prevLuma0 atIndex:1];
            dispatch_2d(enc, ctx.psoLumaHalf, w0, h0);
            [enc setTexture:ctx.prevLuma0 atIndex:0];
            [enc setTexture:ctx.prevLuma1 atIndex:1];
            dispatch_2d(enc, ctx.psoLumaDown, w1, h1);
            [enc setTexture:ctx.prevLuma1 atIndex:0];
            [enc setTexture:ctx.prevLuma2 atIndex:1];
            dispatch_2d(enc, ctx.psoLumaDown, w2, h2);
        }

        PresenceFlowParams fp2 = { w2, h2, 0, 6.0f };
        [enc setTexture:ctx.prevLuma2 atIndex:0];
        [enc setTexture:ctx.currLuma2 atIndex:1];
        [enc setTexture:ctx.flow2 atIndex:2];
        [enc setTexture:ctx.flow2 atIndex:3];
        [enc setBytes:&fp2 length:sizeof(fp2) atIndex:0];
        dispatch_2d(enc, ctx.psoFlowEst, w2, h2);

        PresenceFlowParams fp1 = { w1, h1, 1, 4.0f };
        [enc setTexture:ctx.prevLuma1 atIndex:0];
        [enc setTexture:ctx.currLuma1 atIndex:1];
        [enc setTexture:ctx.flow2 atIndex:2];
        [enc setTexture:ctx.flow1 atIndex:3];
        [enc setBytes:&fp1 length:sizeof(fp1) atIndex:0];
        dispatch_2d(enc, ctx.psoFlowEst, w1, h1);

        PresenceFlowParams fp0 = { w0, h0, 1, 3.0f };
        [enc setTexture:ctx.prevLuma0 atIndex:0];
        [enc setTexture:ctx.currLuma0 atIndex:1];
        [enc setTexture:ctx.flow1 atIndex:2];
        [enc setTexture:ctx.flow0Raw atIndex:3];
        [enc setBytes:&fp0 length:sizeof(fp0) atIndex:0];
        dispatch_2d(enc, ctx.psoFlowEst, w0, h0);

        [enc setTexture:ctx.flow0Raw atIndex:0];
        [enc setTexture:ctx.currLuma0 atIndex:1];
        [enc setTexture:ctx.flow0Smooth atIndex:2];
        dispatch_2d(enc, ctx.psoFlowSmooth, w0, h0);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ctx.hasPrevFrame = YES;

        double gpuSec = cb.GPUEndTime - cb.GPUStartTime;
        return (gpuSec > 0.0) ? (float)(gpuSec * 1000.0) : 0.0f;
    }
}

float presence_gpu_render(void *handle,
                          const PresenceGpuParams *params,
                          uint8_t *out_preview_bgra,
                          uint32_t preview_capacity) {
    @autoreleasepool {
        if (!handle || !params || !out_preview_bgra) return 0.0f;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        if (!ctx.currTex || ctx.srcW == 0 || ctx.srcH == 0) return 0.0f;

        PresenceGpuParams p = *params;
        p.src_w = ctx.srcW;
        p.src_h = ctx.srcH;
        p.has_vt_mid = ctx.hasMidFrame ? 1u : 0u;
        p.has_custom_lut = ctx.hasCustomLut ? 1u : 0u;
        p.bg_has_mask = ctx.hasMask ? 1u : 0u;
        p.bg_has_media = ctx.hasBgMedia ? 1u : 0u;
        p.bg_media_w = ctx.bgMediaW;
        p.bg_media_h = ctx.bgMediaH;

        [ctx ensureOutputTexturesOutW:p.out_w outH:p.out_h prevW:p.preview_w prevH:p.preview_h];
        [ctx ensureSpatialScalerInW:p.src_w inH:p.src_h outW:p.out_w outH:p.out_h];

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // Pass 1: VT ML 60FPS Frame Select + Sensor Denoise + RGB-Guided RVM Hair Matte Refine
        [enc setTexture:ctx.prevTex atIndex:0];
        [enc setTexture:ctx.currTex atIndex:1];
        [enc setTexture:ctx.midTex atIndex:2];
        [enc setTexture:ctx.flow0Smooth atIndex:3];
        [enc setTexture:ctx.maskPrevTex atIndex:4];
        [enc setTexture:ctx.maskCurrTex atIndex:5];
        [enc setTexture:ctx.cleanTex atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:0];
        dispatch_2d(enc, ctx.psoSynthDenoise, p.src_w, p.src_h);

        // Pass 1B: DSLR Optical Circular Bokeh Blur (only runs when bg_mode == 1)
        if (p.bg_mode == 1u && p.bg_has_mask != 0u) {
            [enc setTexture:ctx.cleanTex atIndex:0];
            [enc setTexture:ctx.bokehTex atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:0];
            dispatch_2d(enc, ctx.psoBokeh, (uint32_t)ctx.bokehTex.width, (uint32_t)ctx.bokehTex.height);
        }

        // Pass 2A: Studio Gimbal PTZ + Mirror + Edge Despill at source resolution
        [enc setTexture:ctx.cleanTex atIndex:0];
        [enc setTexture:ctx.gimbalTex atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:0];
        dispatch_2d(enc, ctx.psoPrepareGimbal, p.src_w, p.src_h);

        // Pass 2B: Apple MetalFX Spatial Super-Resolution (1080p -> 2K/4K in ~1.06ms!)
        id<MTLTexture> resolvedUpTex = ctx.gimbalTex;
        BOOL needsUpscale = (p.out_w > p.src_w || p.out_h > p.src_h);
        if (needsUpscale) {
            if (ctx.spatialScaler) {
                [enc endEncoding];
                ctx.spatialScaler.colorTexture = ctx.gimbalTex;
                ctx.spatialScaler.outputTexture = ctx.upTex;
                [ctx.spatialScaler encodeToCommandBuffer:cb];
                enc = [cb computeCommandEncoder];
                resolvedUpTex = ctx.upTex;
            } else {
                // Automatic EASU fallback if resolution unsupported by MetalFX
                [enc setTexture:ctx.cleanTex atIndex:0];
                [enc setTexture:ctx.upTex atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:0];
                dispatch_2d(enc, ctx.psoUpscaleEasu, p.out_w, p.out_h);
                resolvedUpTex = ctx.upTex;
            }
        }

        // Pass 3: 4K Background Composite + Light Wrap + Skin-Protected CAS + 32-bit Filmic Color Grade
        [enc setTexture:resolvedUpTex atIndex:0];
        [enc setTexture:ctx.rawTex atIndex:1];
        [enc setTexture:ctx.lutTex atIndex:2];
        [enc setTexture:ctx.bokehTex atIndex:3];
        [enc setTexture:ctx.bgMediaTex atIndex:4];
        [enc setTexture:ctx.outTex atIndex:5];
        [enc setTexture:ctx.gimbalTex atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:0];
        dispatch_2d(enc, ctx.psoCasGrade, p.out_w, p.out_h);

        // Pass 4: Supersampled Preview Downsample OR 1:1 4K Pixel-Peep Loupe
        [enc setTexture:ctx.outTex atIndex:0];
        [enc setTexture:ctx.previewTex atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:0];
        dispatch_2d(enc, ctx.psoPreview, p.preview_w, p.preview_h);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        uint32_t needed = p.preview_w * p.preview_h * 4;
        if (preview_capacity >= needed) {
            [ctx.previewTex getBytes:out_preview_bgra
                         bytesPerRow:(NSUInteger)p.preview_w * 4
                          fromRegion:MTLRegionMake2D(0, 0, p.preview_w, p.preview_h)
                         mipmapLevel:0];
        }

        double gpuSec = cb.GPUEndTime - cb.GPUStartTime;
        return (gpuSec > 0.0) ? (float)(gpuSec * 1000.0) : 0.0f;
    }
}

bool presence_gpu_read_full_res(void *handle,
                                uint8_t *out_bgra,
                                uint32_t capacity,
                                uint32_t *out_w,
                                uint32_t *out_h) {
    @autoreleasepool {
        if (!handle || !out_bgra || !out_w || !out_h) return false;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        if (!ctx.outTex || ctx.outW == 0 || ctx.outH == 0) return false;
        uint32_t needed = ctx.outW * ctx.outH * 4;
        if (capacity < needed) return false;
        [ctx.outTex getBytes:out_bgra
                 bytesPerRow:(NSUInteger)ctx.outW * 4
                  fromRegion:MTLRegionMake2D(0, 0, ctx.outW, ctx.outH)
                 mipmapLevel:0];
        *out_w = ctx.outW;
        *out_h = ctx.outH;
        return true;
    }
}
