#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Native Apple Silicon Metal MPSGraph FP16 2x Neural Super-Resolution (2xNomosUni_compact_otf_medium).
/// Runs a 384x384 tracked portrait hero ROI -> 768x768 neural SR output buffer with zero Python/ONNX overhead.
typedef struct PresenceNeuralSR PresenceNeuralSR;

PresenceNeuralSR *presence_neural_sr_create(id<MTLDevice> device, NSString *weightsPath);
void presence_neural_sr_destroy(PresenceNeuralSR *sr);
bool presence_neural_sr_is_ready(PresenceNeuralSR *sr);
id<MTLBuffer> presence_neural_sr_input_buffer(PresenceNeuralSR *sr);
id<MTLBuffer> presence_neural_sr_output_buffer(PresenceNeuralSR *sr);
bool presence_neural_sr_encode(PresenceNeuralSR *sr, id<MTLCommandQueue> queue);

#ifdef __cplusplus
}
#endif
