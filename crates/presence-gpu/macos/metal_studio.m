#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import "neural_sr.h"
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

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

    uint32_t face_valid;
    float face_rx;
    float face_ry;
    float nose_x;
    float nose_y;
    float chin_x;
    float chin_y;
    float mouth_l_x;
    float mouth_l_y;
    float mouth_r_x;
    float mouth_r_y;
    float mouth_open;
    float iris_r_x;
    float iris_r_y;
    float iris_r_rad;
    float iris_l_x;
    float iris_l_y;
    float iris_l_rad;
    float eye_r_open;
    float eye_l_open;
    float gaze_x;
    float gaze_y;
    float brow_lift;
    float head_yaw;
    float head_pitch;
    float head_roll;

    uint32_t relight_enabled;
    float relight_key_intensity;
    float relight_key_azimuth;
    float relight_key_warmth;
    float relight_rim_intensity;
    float relight_catchlights;
    float relight_fill_shadows;

    uint32_t grooming_enabled;
    float skin_smooth;
    float jaw_sculpt;
    float clean_shaven;
    float smile_assist;
    float teeth_eye_brighten;
    uint32_t ref_look_active;
    float ref_look_strength;
    float ref_skin_r;
    float ref_skin_g;
    float ref_skin_b;
    float ref_target_luma;
    float ref_key_azimuth;
    float ref_warmth_bias;
    float ref_sat_scale;

    uint32_t has_face_parsing;
    uint32_t hair_style;
    float hair_intensity;
    uint32_t wardrobe_style;
    float wardrobe_intensity;
    uint32_t creative_filter;

    uint32_t avatar_mode;
    uint32_t has_custom_vrm;
    uint32_t pip_enabled;
    uint32_t pip_has_frame;
    uint32_t pip_corner;
    float pip_scale;
    uint32_t pip_w;
    uint32_t pip_h;
    uint32_t lower_third_enabled;
    uint32_t has_lower_third;

    uint32_t has_depth;
    float depth_focus;

    float cinema_bloom;
    float subject_separation;
    uint32_t neural_sr_enabled;
    uint32_t neural_sr_active;
    float neural_sr_x0;
    float neural_sr_y0;
    float neural_sr_x1;
    float neural_sr_y1;
} PresenceGpuParams;

typedef struct {
    uint32_t w;
    uint32_t h;
    uint32_t has_coarse;
    float max_step;
} PresenceFlowParams;

typedef struct {
    float yaw_rad;
    float pitch_rad;
    float roll_rad;
    float aspect;
    float pan_x;
    float pan_y;
    float breath;
    float key_azimuth;
} PresenceVrmUniforms;

@interface PresenceMetalContext : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLComputePipelineState> psoLumaHalf;
@property (nonatomic, strong) id<MTLComputePipelineState> psoLumaDown;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFlowEst;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFlowSmooth;
@property (nonatomic, strong) id<MTLComputePipelineState> psoSynthDenoise;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFaceStyle;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBokeh;
@property (nonatomic, strong) id<MTLComputePipelineState> psoVtuber;
@property (nonatomic, strong) id<MTLComputePipelineState> psoPrepareGimbal;
@property (nonatomic, strong) id<MTLComputePipelineState> psoUpscaleEasu;
@property (nonatomic, strong) id<MTLComputePipelineState> psoExtractSrRoi;
@property (nonatomic, strong) id<MTLComputePipelineState> psoUnpackSrRoi;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBloomExtract;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBloomBlurH;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBloomBlurV;
@property (nonatomic, strong) id<MTLComputePipelineState> psoCasGrade;
@property (nonatomic, strong) id<MTLComputePipelineState> psoPreview;

// Native Metal MPSGraph FP16 2x Neural Portrait Super-Resolution (2xNomosUni_compact_otf_medium)
@property (nonatomic, assign) PresenceNeuralSR *neuralSr;
@property (nonatomic, strong) id<MTLTexture> neuralSrTex;
@property (nonatomic, assign) BOOL neuralSrActive;

// Quarter-res Black Pro-Mist / Halation optical bloom textures
@property (nonatomic, strong) id<MTLTexture> bloomTmpTex;
@property (nonatomic, strong) id<MTLTexture> bloomTex;

// Hardware 3D VRM Rasterizer
@property (nonatomic, strong) id<MTLRenderPipelineState> vrmRenderPso;
@property (nonatomic, strong) id<MTLDepthStencilState> vrmDepthState;
@property (nonatomic, strong) id<MTLBuffer> vrmVertBuf;
@property (nonatomic, strong) id<MTLBuffer> vrmIdxBuf;
@property (nonatomic, assign) uint32_t vrmIndexCount;
@property (nonatomic, assign) BOOL hasCustomVrm;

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

// BiSeNet 19-class semantic parsing texture (RGBA8Unorm: R=skin, G=hair, B=clothes, A=teeth/lips)
@property (nonatomic, strong) id<MTLTexture> parsingTex;
@property (nonatomic, assign) uint32_t parsingW;
@property (nonatomic, assign) uint32_t parsingH;
@property (nonatomic, assign) BOOL hasFaceParsing;

// Depth Anything V2 3D monocular depth map (R16Unorm: 1.0 = closest to lens, 0.0 = farthest wall)
@property (nonatomic, strong) id<MTLTexture> depthTex;
@property (nonatomic, assign) uint32_t depthW;
@property (nonatomic, assign) uint32_t depthH;
@property (nonatomic, assign) BOOL hasDepth;

// Multi-media background replacement texture
@property (nonatomic, strong) id<MTLTexture> bgMediaTex;
@property (nonatomic, assign) uint32_t bgMediaW;
@property (nonatomic, assign) uint32_t bgMediaH;
@property (nonatomic, assign) BOOL hasBgMedia;

// Secondary camera PiP & Retina Lower-Third textures
@property (nonatomic, strong) id<MTLTexture> pipTex;
@property (nonatomic, assign) uint32_t pipW;
@property (nonatomic, assign) uint32_t pipH;
@property (nonatomic, assign) BOOL hasPipFrame;

@property (nonatomic, strong) id<MTLTexture> lowerThirdTex;
@property (nonatomic, assign) BOOL hasLowerThird;

// VTuber 3D Avatar render target + depth
@property (nonatomic, strong) id<MTLTexture> avatarTex;
@property (nonatomic, strong) id<MTLTexture> avatarDepthTex;

// Multi-scale luma & flow pyramids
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
@property (nonatomic, strong) id<MTLTexture> styledTex;
@property (nonatomic, strong) id<MTLTexture> bokehTex;
@property (nonatomic, strong) id<MTLTexture> gimbalTex;
@property (nonatomic, strong) id<MTLTexture> upTex;
@property (nonatomic, strong) id<MTLTexture> outTex;
@property (nonatomic, strong) id<MTLTexture> previewTex;
@property (nonatomic, strong) id<MTLTexture> lutTex;

// Apple MetalFX Spatial Scaler (1080p -> 2K/4K)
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
    _psoFaceStyle     = make_pso(@"studio_face_sculpt_and_style");
    _psoBokeh         = make_pso(@"dslr_bokeh_background");
    _psoVtuber        = make_pso(@"render_vtuber_avatar");
    _psoPrepareGimbal = make_pso(@"prepare_gimbal_frame");
    _psoUpscaleEasu   = make_pso(@"cinema_upscale_easu");
    _psoExtractSrRoi  = make_pso(@"extract_neural_sr_roi");
    _psoUnpackSrRoi   = make_pso(@"unpack_neural_sr_roi");
    _psoBloomExtract  = make_pso(@"cinema_bloom_extract");
    _psoBloomBlurH    = make_pso(@"cinema_bloom_blur_h");
    _psoBloomBlurV    = make_pso(@"cinema_bloom_blur_v");
    _psoCasGrade      = make_pso(@"cinema_cas_and_grade");
    _psoPreview       = make_pso(@"render_preview_stage");

    if (!_psoLumaHalf || !_psoLumaDown || !_psoFlowEst || !_psoFlowSmooth ||
        !_psoSynthDenoise || !_psoFaceStyle || !_psoBokeh || !_psoVtuber ||
        !_psoPrepareGimbal || !_psoUpscaleEasu || !_psoExtractSrRoi || !_psoUnpackSrRoi ||
        !_psoBloomExtract || !_psoBloomBlurH || !_psoBloomBlurV ||
        !_psoCasGrade || !_psoPreview) {
        if (errorOut) *errorOut = @"Failed to create one or more Metal compute pipelines";
        return nil;
    }

    // Initialize optional native MPSGraph FP16 2x Neural Portrait SR (graceful fallback if weights absent)
    _neuralSr = presence_neural_sr_create(_device, nil);
    _neuralSrTex = make_tex2d(_device, MTLPixelFormatRGBA16Float, 768, 768,
                              MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                              MTLResourceStorageModePrivate);
    _neuralSrActive = NO;

    // Create 3D VRM hardware rasterizer pipeline
    id<MTLFunction> vrmVert = [lib newFunctionWithName:@"vrm_vertex_main"];
    id<MTLFunction> vrmFrag = [lib newFunctionWithName:@"vrm_fragment_main"];
    if (vrmVert && vrmFrag) {
        MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = vrmVert;
        rpd.fragmentFunction = vrmFrag;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        _vrmRenderPso = [_device newRenderPipelineStateWithDescriptor:rpd error:&err];

        MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];
        dsd.depthCompareFunction = MTLCompareFunctionLess;
        dsd.depthWriteEnabled = YES;
        _vrmDepthState = [_device newDepthStencilStateWithDescriptor:dsd];
    }

    // Allocate 1280x720 HD 3D VTuber avatar render target + depth buffer (upscaled to 4K by MetalFX!)
    _avatarTex = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, 1280, 720,
                            MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget,
                            MTLResourceStorageModePrivate);
    _avatarDepthTex = make_tex2d(_device, MTLPixelFormatDepth32Float, 1280, 720,
                                 MTLTextureUsageRenderTarget,
                                 MTLResourceStorageModePrivate);

    [self createIdentityLut];
    [self createDefaultAuxiliaryTextures];
    return self;
}

- (void)createDefaultAuxiliaryTextures {
    _maskPrevTex = make_tex2d(_device, MTLPixelFormatR8Unorm, 2, 2, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    _maskCurrTex = make_tex2d(_device, MTLPixelFormatR8Unorm, 2, 2, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    uint8_t ones[4] = {255, 255, 255, 255};
    [_maskPrevTex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:ones bytesPerRow:2];
    [_maskCurrTex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:ones bytesPerRow:2];
    _maskW = 2; _maskH = 2; _hasMask = NO;

    uint8_t zeros[16] = {0};
    _parsingTex = make_tex2d(_device, MTLPixelFormatRGBA8Unorm, 2, 2, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    [_parsingTex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:zeros bytesPerRow:8];
    _parsingW = 2; _parsingH = 2; _hasFaceParsing = NO;

    uint16_t midDepth[4] = {32768, 32768, 32768, 32768};
    _depthTex = make_tex2d(_device, MTLPixelFormatR16Unorm, 2, 2, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    [_depthTex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:midDepth bytesPerRow:4];
    _depthW = 2; _depthH = 2; _hasDepth = NO;

    _bgMediaTex = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, 2, 2, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    uint8_t dark[16] = {24, 20, 18, 255, 24, 20, 18, 255, 24, 20, 18, 255, 24, 20, 18, 255};
    [_bgMediaTex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:dark bytesPerRow:8];
    _bgMediaW = 2; _bgMediaH = 2; _hasBgMedia = NO;

    _pipTex = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, 2, 2, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    [_pipTex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:dark bytesPerRow:8];
    _pipW = 2; _pipH = 2; _hasPipFrame = NO;

    _lowerThirdTex = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, 2, 2, MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    [_lowerThirdTex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:zeros bytesPerRow:8];
    _hasLowerThird = NO;
}

- (void)createIdentityLut {
    MTLTextureDescriptor *d = [[MTLTextureDescriptor alloc] init];
    d.textureType = MTLTextureType3D;
    d.pixelFormat = MTLPixelFormatRGBA32Float;
    d.width = 2; d.height = 2; d.depth = 2;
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
               mipmapLevel:0 slice:0 withBytes:data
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
    _styledTex = make_tex2d(_device, MTLPixelFormatRGBA16Float, w, h, rw, MTLResourceStorageModePrivate);
    _gimbalTex = make_tex2d(_device, MTLPixelFormatRGBA16Float, w, h, fxRW, MTLResourceStorageModePrivate);

    uint32_t w0 = MAX(w / 2, 1u), h0 = MAX(h / 2, 1u);
    uint32_t w1 = MAX(w / 4, 1u), h1 = MAX(h / 4, 1u);
    uint32_t w2 = MAX(w / 8, 1u), h2 = MAX(h / 8, 1u);

    _bokehTex    = make_tex2d(_device, MTLPixelFormatRGBA16Float, w0, h0, rw, MTLResourceStorageModePrivate);
    _bloomTmpTex = make_tex2d(_device, MTLPixelFormatRGBA16Float, w1, h1, rw, MTLResourceStorageModePrivate);
    _bloomTex    = make_tex2d(_device, MTLPixelFormatRGBA16Float, w1, h1, rw, MTLResourceStorageModePrivate);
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
    _scalerInW = inW; _scalerInH = inH;
    _scalerOutW = outW; _scalerOutH = outH;
    _metalfxActive = NO;

    if (@available(macOS 13.0, *)) {
        if (![MTLFXSpatialScalerDescriptor supportsDevice:_device]) return;
        MTLFXSpatialScalerDescriptor *desc = [[MTLFXSpatialScalerDescriptor alloc] init];
        desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
        desc.outputTextureFormat = MTLPixelFormatRGBA16Float;
        desc.inputWidth = inW; desc.inputHeight = inH;
        desc.outputWidth = outW; desc.outputHeight = outH;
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
        _outW = ow; _outH = oh;
        _upTex  = make_tex2d(_device, MTLPixelFormatRGBA16Float, ow, oh, fxRW, MTLResourceStorageModePrivate);
        _outTex = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, ow, oh, rw, MTLResourceStorageModeShared);
        _spatialScaler = nil;
    }
    if (_previewW != pw || _previewH != ph || !_previewTex) {
        _previewW = pw; _previewH = ph;
        _previewTex = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, pw, ph, rw, MTLResourceStorageModeShared);
    }
}

// Renders crisp Retina Broadcast Lower-Third badge using Apple CoreGraphics / CoreText!
- (void)renderLowerThirdName:(NSString *)name title:(NSString *)title {
    const uint32_t w = 960;
    const uint32_t h = 180;
    NSMutableData *buf = [NSMutableData dataWithLength:(NSUInteger)w * h * 4];
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef cg = CGBitmapContextCreate(
        buf.mutableBytes, w, h, 8, (size_t)w * 4, cs,
        kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
    CGColorSpaceRelease(cs);
    if (!cg) return;

    CGContextClearRect(cg, CGRectMake(0, 0, w, h));

    // Frosted obsidian studio pill background with indigo accent bar
    CGRect pill = CGRectMake(8, 16, w - 16, h - 32);
    CGPathRef path = CGPathCreateWithRoundedRect(pill, 22.0, 22.0, NULL);
    CGContextAddPath(cg, path);
    CGContextSetRGBFillColor(cg, 0.055, 0.062, 0.095, 0.86);
    CGContextFillPath(cg);

    CGContextAddPath(cg, path);
    CGContextSetRGBStrokeColor(cg, 0.36, 0.42, 0.86, 0.55);
    CGContextSetLineWidth(cg, 2.5);
    CGContextStrokePath(cg);
    CGPathRelease(path);

    // Indigo vertical broadcast bar on left edge
    CGRect bar = CGRectMake(28, 42, 10, h - 84);
    CGPathRef barPath = CGPathCreateWithRoundedRect(bar, 5.0, 5.0, NULL);
    CGContextAddPath(cg, barPath);
    CGContextSetRGBFillColor(cg, 0.37, 0.42, 0.88, 1.0);
    CGContextFillPath(cg);
    CGPathRelease(barPath);

    // Draw crisp SF Pro typography via NSGraphicsContext
    NSGraphicsContext *nsCtx = [NSGraphicsContext graphicsContextWithCGContext:cg flipped:NO];
    [NSGraphicsContext saveGraphicsState];
    [NSGraphicsContext setCurrentContext:nsCtx];

    NSDictionary *nameAttrs = @{
        NSFontAttributeName: [NSFont systemFontOfSize:46 weight:NSFontWeightSemibold],
        NSForegroundColorAttributeName: [NSColor colorWithRed:0.96 green:0.97 blue:1.0 alpha:1.0],
    };
    NSDictionary *titleAttrs = @{
        NSFontAttributeName: [NSFont systemFontOfSize:28 weight:NSFontWeightMedium],
        NSForegroundColorAttributeName: [NSColor colorWithRed:0.65 green:0.70 blue:0.84 alpha:0.96],
    };
    [(name ?: @"Presence Studio") drawAtPoint:NSMakePoint(56, 86) withAttributes:nameAttrs];
    [(title ?: @"Live 4K · 60 FPS") drawAtPoint:NSMakePoint(56, 42) withAttributes:titleAttrs];

    [NSGraphicsContext restoreGraphicsState];
    CGContextRelease(cg);

    // CGBitmapContext row 0 is already the top edge in memory (y=h-1 maps to row 0),
    // so uploading buf.bytes directly renders upright in Metal UV space!
    size_t rowBytes = (size_t)w * 4;
    if (!_lowerThirdTex || _lowerThirdTex.width != w || _lowerThirdTex.height != h) {
        _lowerThirdTex = make_tex2d(_device, MTLPixelFormatBGRA8Unorm, w, h,
                                    MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
    }
    [_lowerThirdTex replaceRegion:MTLRegionMake2D(0, 0, w, h)
                      mipmapLevel:0
                        withBytes:buf.bytes
                      bytesPerRow:rowBytes];
    _hasLowerThird = YES;
}

- (void)dealloc {
    if (_neuralSr) {
        presence_neural_sr_destroy(_neuralSr);
        _neuralSr = NULL;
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

bool presence_gpu_neural_sr_active(void *handle) {
    @autoreleasepool {
        if (!handle) return false;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        return ctx.neuralSrActive ? true : false;
    }
}

bool presence_gpu_upload_lut(void *handle, const float *rgba32f, uint32_t size) {
    @autoreleasepool {
        if (!handle || !rgba32f || size < 2 || size > 65) return false;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        MTLTextureDescriptor *d = [[MTLTextureDescriptor alloc] init];
        d.textureType = MTLTextureType3D;
        d.pixelFormat = MTLPixelFormatRGBA32Float;
        d.width = size; d.height = size; d.depth = size;
        d.usage = MTLTextureUsageShaderRead;
        d.resourceOptions = MTLResourceStorageModeShared;
        id<MTLTexture> tex = [ctx.device newTextureWithDescriptor:d];
        if (!tex) return false;
        [tex replaceRegion:MTLRegionMake3D(0, 0, 0, size, size, size)
               mipmapLevel:0 slice:0 withBytes:rgba32f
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

void presence_gpu_push_face_parsing(void *handle, const uint8_t *rgba8, uint32_t w, uint32_t h) {
    @autoreleasepool {
        if (!handle || !rgba8 || w == 0 || h == 0) return;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        if (ctx.parsingW != w || ctx.parsingH != h || !ctx.parsingTex) {
            ctx.parsingW = w;
            ctx.parsingH = h;
            ctx.parsingTex = make_tex2d(ctx.device, MTLPixelFormatRGBA8Unorm, w, h,
                                        MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
        }
        [ctx.parsingTex replaceRegion:MTLRegionMake2D(0, 0, w, h)
                          mipmapLevel:0
                            withBytes:rgba8
                          bytesPerRow:(NSUInteger)w * 4];
        ctx.hasFaceParsing = YES;
    }
}

void presence_gpu_push_depth(void *handle, const uint16_t *depth_r16, uint32_t w, uint32_t h) {
    @autoreleasepool {
        if (!handle || !depth_r16 || w == 0 || h == 0) return;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        if (ctx.depthW != w || ctx.depthH != h || !ctx.depthTex) {
            ctx.depthW = w;
            ctx.depthH = h;
            ctx.depthTex = make_tex2d(ctx.device, MTLPixelFormatR16Unorm, w, h,
                                      MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
        }
        [ctx.depthTex replaceRegion:MTLRegionMake2D(0, 0, w, h)
                        mipmapLevel:0
                          withBytes:depth_r16
                        bytesPerRow:(NSUInteger)w * sizeof(uint16_t)];
        ctx.hasDepth = YES;
    }
}

void presence_gpu_upload_bg_media(void *handle, const uint8_t *bgra, uint32_t w, uint32_t h) {
    @autoreleasepool {
        if (!handle || !bgra || w == 0 || h == 0) return;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        if (ctx.bgMediaW != w || ctx.bgMediaH != h || !ctx.bgMediaTex) {
            ctx.bgMediaW = w; ctx.bgMediaH = h;
            ctx.bgMediaTex = make_tex2d(ctx.device, MTLPixelFormatBGRA8Unorm, w, h,
                                        MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
        }
        [ctx.bgMediaTex replaceRegion:MTLRegionMake2D(0, 0, w, h)
                          mipmapLevel:0 withBytes:bgra bytesPerRow:(NSUInteger)w * 4];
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

void presence_gpu_push_pip_frame(void *handle, const uint8_t *bgra, uint32_t w, uint32_t h) {
    @autoreleasepool {
        if (!handle || !bgra || w == 0 || h == 0) return;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        if (ctx.pipW != w || ctx.pipH != h || !ctx.pipTex) {
            ctx.pipW = w; ctx.pipH = h;
            ctx.pipTex = make_tex2d(ctx.device, MTLPixelFormatBGRA8Unorm, w, h,
                                    MTLTextureUsageShaderRead, MTLResourceStorageModeShared);
        }
        [ctx.pipTex replaceRegion:MTLRegionMake2D(0, 0, w, h)
                      mipmapLevel:0 withBytes:bgra bytesPerRow:(NSUInteger)w * 4];
        ctx.hasPipFrame = YES;
    }
}

bool presence_gpu_upload_vrm_mesh(void *handle,
                                  const float *verts_f32,
                                  uint32_t vert_count,
                                  const uint32_t *indices_u32,
                                  uint32_t index_count) {
    @autoreleasepool {
        if (!handle || !verts_f32 || !indices_u32 || vert_count == 0 || index_count == 0) return false;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        size_t vBytes = (size_t)vert_count * 10 * sizeof(float);
        size_t iBytes = (size_t)index_count * sizeof(uint32_t);
        id<MTLBuffer> vb = [ctx.device newBufferWithBytes:verts_f32 length:vBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib = [ctx.device newBufferWithBytes:indices_u32 length:iBytes options:MTLResourceStorageModeShared];
        if (!vb || !ib) return false;
        ctx.vrmVertBuf = vb;
        ctx.vrmIdxBuf = ib;
        ctx.vrmIndexCount = index_count;
        ctx.hasCustomVrm = YES;
        return true;
    }
}

void presence_gpu_set_lower_third(void *handle, const char *name, const char *title) {
    @autoreleasepool {
        if (!handle) return;
        PresenceMetalContext *ctx = (__bridge PresenceMetalContext *)handle;
        NSString *nsName = name ? [NSString stringWithUTF8String:name] : @"Presence Studio";
        NSString *nsTitle = title ? [NSString stringWithUTF8String:title] : @"Live 4K · 60 FPS";
        [ctx renderLowerThirdName:nsName title:nsTitle];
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
        p.has_face_parsing = ctx.hasFaceParsing ? 1u : 0u;
        p.has_custom_vrm = ctx.hasCustomVrm ? 1u : 0u;
        p.pip_has_frame = ctx.hasPipFrame ? 1u : 0u;
        p.pip_w = ctx.pipW;
        p.pip_h = ctx.pipH;
        p.has_lower_third = ctx.hasLowerThird ? 1u : 0u;
        p.has_depth = ctx.hasDepth ? 1u : 0u;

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

        // Pass 1A: 3D Relighting + Grooming/Sculpt + Reference Look + BiSeNet Hair/Wardrobe
        BOOL needsFaceStyle = (p.relight_enabled != 0u || p.grooming_enabled != 0u ||
                               p.hair_style != 0u || p.wardrobe_style != 0u);
        id<MTLTexture> activeCleanTex = ctx.cleanTex;
        if (needsFaceStyle && p.avatar_mode == 0u) {
            [enc setTexture:ctx.cleanTex atIndex:0];
            [enc setTexture:ctx.parsingTex atIndex:1];
            [enc setTexture:ctx.styledTex atIndex:2];
            [enc setTexture:ctx.depthTex atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:0];
            dispatch_2d(enc, ctx.psoFaceStyle, p.src_w, p.src_h);
            activeCleanTex = ctx.styledTex;
        }

        // Pass 1B: Physical 3D Z-Depth DSLR Optical Circular Bokeh Blur
        if (p.bg_mode == 1u && p.bg_has_mask != 0u) {
            [enc setTexture:activeCleanTex atIndex:0];
            [enc setTexture:ctx.bokehTex atIndex:1];
            [enc setTexture:ctx.depthTex atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:0];
            dispatch_2d(enc, ctx.psoBokeh, (uint32_t)ctx.bokehTex.width, (uint32_t)ctx.bokehTex.height);
        }

        // Pass 1C: Live 60 FPS VTuber 3D Avatar (SDF Raymarched Styles 1..3 OR Hardware Custom VRM Rasterizer)
        if (p.avatar_mode != 0u) {
            if (p.avatar_mode == 4u && ctx.hasCustomVrm && ctx.vrmRenderPso && ctx.vrmVertBuf && ctx.vrmIdxBuf) {
                [enc endEncoding];
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.colorAttachments[0].texture = ctx.avatarTex;
                rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                rpd.depthAttachment.texture = ctx.avatarDepthTex;
                rpd.depthAttachment.loadAction = MTLLoadActionClear;
                rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
                rpd.depthAttachment.clearDepth = 1.0;

                id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rpd];
                [renc setRenderPipelineState:ctx.vrmRenderPso];
                [renc setDepthStencilState:ctx.vrmDepthState];
                [renc setVertexBuffer:ctx.vrmVertBuf offset:0 atIndex:0];

                float mirrorSign = (p.mirror_camera != 0u) ? -1.0f : 1.0f;
                PresenceVrmUniforms vu;
                vu.yaw_rad = fminf(fmaxf(p.head_yaw, -40.0f), 40.0f) * 0.0174533f * mirrorSign;
                vu.pitch_rad = fminf(fmaxf(p.head_pitch, -28.0f), 28.0f) * 0.0174533f;
                vu.roll_rad = fminf(fmaxf(p.head_roll, -30.0f), 30.0f) * 0.0174533f * mirrorSign;
                vu.aspect = (float)ctx.avatarTex.width / (float)MAX(ctx.avatarTex.height, 1u);
                vu.pan_x = (p.face_valid != 0u) ? (((p.mirror_camera != 0u ? (1.0f - p.face_cx) : p.face_cx) - 0.5f) * 0.65f) : 0.0f;
                vu.pan_y = (p.face_valid != 0u) ? ((0.45f - p.face_cy) * 0.45f) : 0.0f;
                vu.breath = sinf((float)p.frame_counter * 0.045f) * 0.018f;
                vu.key_azimuth = p.relight_key_azimuth;

                [renc setVertexBytes:&vu length:sizeof(vu) atIndex:1];
                [renc setFragmentBytes:&vu length:sizeof(vu) atIndex:1];
                [renc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                 indexCount:ctx.vrmIndexCount
                                  indexType:MTLIndexTypeUInt32
                                indexBuffer:ctx.vrmIdxBuf
                          indexBufferOffset:0];
                [renc endEncoding];
                enc = [cb computeCommandEncoder];
            } else {
                PresenceGpuParams avP = p;
                if (avP.avatar_mode == 4u) avP.avatar_mode = 1u; // graceful fallback before VRM picked
                [enc setTexture:ctx.avatarTex atIndex:0];
                [enc setBytes:&avP length:sizeof(avP) atIndex:0];
                dispatch_2d(enc, ctx.psoVtuber, (uint32_t)ctx.avatarTex.width, (uint32_t)ctx.avatarTex.height);
            }
        }

        // Pass 1D: Quarter-res Black Pro-Mist 1/8 Highlight Bloom + Warm RED Halation
        if (p.cinema_bloom > 0.01f && p.avatar_mode == 0u) {
            uint32_t bw = (uint32_t)ctx.bloomTex.width;
            uint32_t bh = (uint32_t)ctx.bloomTex.height;
            [enc setTexture:activeCleanTex atIndex:0];
            [enc setTexture:ctx.bloomTex atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:0];
            dispatch_2d(enc, ctx.psoBloomExtract, bw, bh);

            [enc setTexture:ctx.bloomTex atIndex:0];
            [enc setTexture:ctx.bloomTmpTex atIndex:1];
            dispatch_2d(enc, ctx.psoBloomBlurH, bw, bh);

            [enc setTexture:ctx.bloomTmpTex atIndex:0];
            [enc setTexture:ctx.bloomTex atIndex:1];
            dispatch_2d(enc, ctx.psoBloomBlurV, bw, bh);
        }

        // Pass 1E: Native Metal MPSGraph FP16 2x Neural Portrait SR (2xNomosUni_compact_otf_medium)
        // Tracks hero face/eyes/glasses/hair crop (384x384 -> 768x768) in unified GPU memory!
        BOOL runNeuralSr = (p.neural_sr_enabled != 0u &&
                            (p.out_w > p.src_w || p.out_h > p.src_h) &&
                            p.avatar_mode == 0u &&
                            ctx.neuralSr != NULL &&
                            presence_neural_sr_is_ready(ctx.neuralSr));
        if (runNeuralSr) {
            float aspect = (float)p.src_w / (float)MAX(p.src_h, 1u);
            float baseH = (p.face_valid != 0u && p.face_ry > 0.05f)
                ? fminf(fmaxf(p.face_ry * 3.15f, 0.36f), 0.72f)
                : 0.56f;
            float roiH = baseH;
            float roiW = fminf(roiH / aspect, 0.90f);
            float fcx = fminf(fmaxf(p.face_cx, roiW * 0.5f), 1.0f - roiW * 0.5f);
            float fcy = fminf(fmaxf(p.face_cy, roiH * 0.5f), 1.0f - roiH * 0.5f);
            p.neural_sr_x0 = fcx - roiW * 0.5f;
            p.neural_sr_y0 = fcy - roiH * 0.5f;
            p.neural_sr_x1 = fcx + roiW * 0.5f;
            p.neural_sr_y1 = fcy + roiH * 0.5f;
            p.neural_sr_active = 1u;
            ctx.neuralSrActive = YES;

            id<MTLBuffer> srInBuf = presence_neural_sr_input_buffer(ctx.neuralSr);
            id<MTLBuffer> srOutBuf = presence_neural_sr_output_buffer(ctx.neuralSr);
            [enc setTexture:activeCleanTex atIndex:0];
            [enc setBuffer:srInBuf offset:0 atIndex:0];
            [enc setBytes:&p length:sizeof(p) atIndex:1];
            dispatch_2d(enc, ctx.psoExtractSrRoi, 384, 384);
            [enc endEncoding];

            // Commit Pass 1 without waiting, enqueue MPSGraph FP16 2x SR on the same serial GPU queue,
            // then continue directly with unpack + MetalFX 4K + cinema composite in exact order!
            [cb commit];
            presence_neural_sr_encode(ctx.neuralSr, ctx.queue);

            cb = [ctx.queue commandBuffer];
            enc = [cb computeCommandEncoder];
            [enc setBuffer:srOutBuf offset:0 atIndex:0];
            [enc setTexture:ctx.neuralSrTex atIndex:0];
            dispatch_2d(enc, ctx.psoUnpackSrRoi, 768, 768);
        } else {
            p.neural_sr_active = 0u;
            ctx.neuralSrActive = NO;
        }

        // Pass 2A: Studio Gimbal PTZ + Mirror + Edge Despill at source resolution
        [enc setTexture:activeCleanTex atIndex:0];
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
                [enc setTexture:activeCleanTex atIndex:0];
                [enc setTexture:ctx.upTex atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:0];
                dispatch_2d(enc, ctx.psoUpscaleEasu, p.out_w, p.out_h);
                resolvedUpTex = ctx.upTex;
            }
        }

        // Pass 3: 4K Background + 2x Neural Portrait SR + VTuber + Creative Filters + Cinema Bloom + RED Grade
        [enc setTexture:resolvedUpTex atIndex:0];
        [enc setTexture:ctx.rawTex atIndex:1];
        [enc setTexture:ctx.lutTex atIndex:2];
        [enc setTexture:ctx.bokehTex atIndex:3];
        [enc setTexture:ctx.bgMediaTex atIndex:4];
        [enc setTexture:ctx.outTex atIndex:5];
        [enc setTexture:ctx.gimbalTex atIndex:6];
        [enc setTexture:ctx.avatarTex atIndex:7];
        [enc setTexture:ctx.pipTex atIndex:8];
        [enc setTexture:ctx.lowerThirdTex atIndex:9];
        [enc setTexture:ctx.depthTex atIndex:10];
        [enc setTexture:ctx.neuralSrTex atIndex:11];
        [enc setTexture:ctx.bloomTex atIndex:12];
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
