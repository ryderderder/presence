#import "neural_sr.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <stdint.h>

static const uint32_t kNeuralSrInW = 384;
static const uint32_t kNeuralSrInH = 384;
static const uint32_t kNeuralSrOutW = 768;
static const uint32_t kNeuralSrOutH = 768;

struct PresenceNeuralSR {
    id<MTLDevice> device;
    MPSGraphExecutable *executable;
    id<MTLBuffer> inBuf;
    id<MTLBuffer> outBuf;
    MPSGraphTensorData *inTD;
    MPSGraphTensorData *outTD;
    BOOL ready;
};

static NSString *resolve_nomos_weights_path(NSString *explicitPath) {
    if (explicitPath.length > 0 && [[NSFileManager defaultManager] fileExistsAtPath:explicitPath]) {
        return explicitPath;
    }
    NSString *resPath = [[NSBundle mainBundle] resourcePath];
    NSMutableArray<NSString *> *candidates = [NSMutableArray array];
    if (resPath.length > 0) {
        [candidates addObject:[resPath stringByAppendingPathComponent:@"models/nomos2x_fp16.bin"]];
    }
    NSString *exeDir = [[NSBundle mainBundle] executablePath].stringByDeletingLastPathComponent;
    if (exeDir.length > 0) {
        [candidates addObject:[exeDir stringByAppendingPathComponent:@"../Resources/models/nomos2x_fp16.bin"]];
    }
    [candidates addObject:@"models/nomos2x_fp16.bin"];
    [candidates addObject:@"/Users/rywo/.gemini/antigravity/scratch/presence/models/nomos2x_fp16.bin"];

    for (NSString *p in candidates) {
        if ([[NSFileManager defaultManager] fileExistsAtPath:p]) {
            return p;
        }
    }
    return nil;
}

extern "C" PresenceNeuralSR *presence_neural_sr_create(id<MTLDevice> device, NSString *weightsPath) {
    @autoreleasepool {
        if (!device) return nullptr;
        NSString *resolved = resolve_nomos_weights_path(weightsPath);
        if (!resolved) return nullptr;

        NSData *weights = [NSData dataWithContentsOfFile:resolved];
        if (!weights || weights.length < 32) return nullptr;

        const uint8_t *ptr = (const uint8_t *)weights.bytes;
        const uint8_t *end = ptr + weights.length;
        if (memcmp(ptr, "PSR2", 4) != 0) return nullptr;
        ptr += 4;

        uint32_t numConvs = *(const uint32_t *)ptr; ptr += 4;
        uint32_t numFeat  = *(const uint32_t *)ptr; ptr += 4;
        uint32_t scale    = *(const uint32_t *)ptr; ptr += 4;
        (void)numFeat;
        if (numConvs == 0 || numConvs > 64 || scale != 2) return nullptr;

        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *x = [g placeholderWithShape:@[@1, @(kNeuralSrInH), @(kNeuralSrInW), @3]
                                           dataType:MPSDataTypeFloat16
                                               name:@"input"];
        MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat16];
        MPSGraphTensor *one  = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat16];

        MPSGraphConvolution2DOpDescriptor *desc = [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1 dilationRateInY:1 groups:1
            paddingStyle:MPSGraphPaddingStyleTF_SAME
            dataLayout:MPSGraphTensorNamedDataLayoutNHWC
            weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];

        MPSGraphTensor *h = x;
        for (uint32_t i = 0; i < numConvs; i++) {
            if (ptr + 16 > end) return nullptr;
            uint32_t oC = *(const uint32_t *)ptr; ptr += 4;
            uint32_t iC = *(const uint32_t *)ptr; ptr += 4;
            uint32_t kH = *(const uint32_t *)ptr; ptr += 4;
            uint32_t kW = *(const uint32_t *)ptr; ptr += 4;
            size_t wBytes = (size_t)oC * iC * kH * kW * 2;
            size_t bBytes = (size_t)oC * 2;
            if (ptr + wBytes + bBytes > end) return nullptr;

            NSData *wData = [NSData dataWithBytes:ptr length:wBytes]; ptr += wBytes;
            NSData *bData = [NSData dataWithBytes:ptr length:bBytes]; ptr += bBytes;

            MPSGraphTensor *wt = [g constantWithData:wData
                                               shape:@[@(oC), @(iC), @(kH), @(kW)]
                                            dataType:MPSDataTypeFloat16];
            MPSGraphTensor *bt = [g constantWithData:bData
                                               shape:@[@1, @1, @1, @(oC)]
                                            dataType:MPSDataTypeFloat16];
            h = [g convolution2DWithSourceTensor:h weightsTensor:wt descriptor:desc name:nil];
            h = [g additionWithPrimaryTensor:h secondaryTensor:bt name:nil];

            if (i + 1 < numConvs) {
                if (ptr + bBytes > end) return nullptr;
                NSData *aData = [NSData dataWithBytes:ptr length:bBytes]; ptr += bBytes;
                MPSGraphTensor *at = [g constantWithData:aData
                                                   shape:@[@1, @1, @1, @(oC)]
                                                dataType:MPSDataTypeFloat16];
                MPSGraphTensor *pos = [g maximumWithPrimaryTensor:h secondaryTensor:zero name:nil];
                MPSGraphTensor *neg = [g minimumWithPrimaryTensor:h secondaryTensor:zero name:nil];
                h = [g additionWithPrimaryTensor:pos
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:at
                                                                    secondaryTensor:neg
                                                                               name:nil]
                                            name:nil];
            }
        }

        // PyTorch PixelShuffle(2) / ONNX DepthToSpace DCR
        MPSGraphTensor *r1 = [g reshapeTensor:h withShape:@[@1, @(kNeuralSrInH), @(kNeuralSrInW), @3, @2, @2] name:nil];
        MPSGraphTensor *p1 = [g transposeTensor:r1 permutation:@[@0, @1, @4, @2, @5, @3] name:nil];
        MPSGraphTensor *hr = [g reshapeTensor:p1 withShape:@[@1, @(kNeuralSrOutH), @(kNeuralSrOutW), @3] name:nil];

        MPSGraphTensor *baseUp = [g resizeTensor:x
                                            size:@[@(kNeuralSrOutH), @(kNeuralSrOutW)]
                                            mode:MPSGraphResizeNearest
                                    centerResult:YES
                                    alignCorners:NO
                                          layout:MPSGraphTensorNamedDataLayoutNHWC
                                            name:nil];
        MPSGraphTensor *out = [g clampWithTensor:[g additionWithPrimaryTensor:hr secondaryTensor:baseUp name:nil]
                                  minValueTensor:zero
                                  maxValueTensor:one
                                            name:@"output"];

        MPSGraphExecutable *exe = [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:device]
                                                 feeds:@{x: [[MPSGraphShapedType alloc] initWithShape:x.shape
                                                                                             dataType:MPSDataTypeFloat16]}
                                         targetTensors:@[out]
                                      targetOperations:nil
                                 compilationDescriptor:nil];
        if (!exe) return nullptr;

        id<MTLBuffer> inBuf = [device newBufferWithLength:(NSUInteger)kNeuralSrInW * kNeuralSrInH * 3 * 2
                                                  options:MTLResourceStorageModePrivate];
        id<MTLBuffer> outBuf = [device newBufferWithLength:(NSUInteger)kNeuralSrOutW * kNeuralSrOutH * 3 * 2
                                                   options:MTLResourceStorageModePrivate];
        if (!inBuf || !outBuf) return nullptr;

        MPSGraphTensorData *inTD = [[MPSGraphTensorData alloc] initWithMTLBuffer:inBuf
                                                                           shape:@[@1, @(kNeuralSrInH), @(kNeuralSrInW), @3]
                                                                        dataType:MPSDataTypeFloat16];
        MPSGraphTensorData *outTD = [[MPSGraphTensorData alloc] initWithMTLBuffer:outBuf
                                                                            shape:@[@1, @(kNeuralSrOutH), @(kNeuralSrOutW), @3]
                                                                         dataType:MPSDataTypeFloat16];

        PresenceNeuralSR *sr = new PresenceNeuralSR();
        sr->device = device;
        sr->executable = exe;
        sr->inBuf = inBuf;
        sr->outBuf = outBuf;
        sr->inTD = inTD;
        sr->outTD = outTD;
        sr->ready = YES;
        return sr;
    }
}

extern "C" void presence_neural_sr_destroy(PresenceNeuralSR *sr) {
    if (!sr) return;
    delete sr;
}

extern "C" bool presence_neural_sr_is_ready(PresenceNeuralSR *sr) {
    return sr && sr->ready;
}

extern "C" id<MTLBuffer> presence_neural_sr_input_buffer(PresenceNeuralSR *sr) {
    return sr ? sr->inBuf : nil;
}

extern "C" id<MTLBuffer> presence_neural_sr_output_buffer(PresenceNeuralSR *sr) {
    return sr ? sr->outBuf : nil;
}

extern "C" bool presence_neural_sr_encode(PresenceNeuralSR *sr, id<MTLCommandQueue> queue) {
    if (!sr || !sr->ready || !queue) return false;
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
    [sr->executable encodeToCommandBuffer:mcb
                              inputsArray:@[sr->inTD]
                             resultsArray:@[sr->outTD]
                      executionDescriptor:nil];
    [mcb commit];
    return true;
}
