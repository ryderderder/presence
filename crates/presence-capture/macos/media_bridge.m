#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

// ============================================================================
// 1. Native macOS Open File Panel for importing Background Media (Images/GIF/Video)
// ============================================================================
bool presence_pick_media_file(char *out_path, uint32_t buf_len) {
    @autoreleasepool {
        if (!out_path || buf_len == 0) return false;
        __block NSString *selected = nil;

        void (^openBlock)(void) = ^{
            NSOpenPanel *panel = [NSOpenPanel openPanel];
            panel.canChooseFiles = YES;
            panel.canChooseDirectories = NO;
            panel.allowsMultipleSelection = NO;
            panel.title = @"Import Background Media";
            panel.message = @"Choose an image (PNG, JPG, WebP), animated GIF, or video (MP4, MOV, M4V).";

            NSMutableArray<UTType *> *types = [NSMutableArray array];
            for (NSString *ext in @[@"png", @"jpg", @"jpeg", @"webp", @"gif", @"mp4", @"mov", @"m4v"]) {
                UTType *t = [UTType typeWithFilenameExtension:ext];
                if (t) [types addObject:t];
            }
            if (types.count > 0) {
                panel.allowedContentTypes = types;
            }

            if ([panel runModal] == NSModalResponseOK && panel.URL) {
                selected = panel.URL.path;
            }
        };

        if ([NSThread isMainThread]) {
            openBlock();
        } else {
            dispatch_sync(dispatch_get_main_queue(), openBlock);
        }

        if (selected && selected.length > 0) {
            strncpy(out_path, selected.UTF8String, buf_len - 1);
            out_path[buf_len - 1] = '\0';
            return true;
        }
        return false;
    }
}

static bool pick_file_with_extensions(NSString *title, NSString *msg, NSArray<NSString *> *exts, char *out_path, uint32_t buf_len) {
    @autoreleasepool {
        if (!out_path || buf_len == 0) return false;
        __block NSString *selected = nil;

        void (^openBlock)(void) = ^{
            NSOpenPanel *panel = [NSOpenPanel openPanel];
            panel.canChooseFiles = YES;
            panel.canChooseDirectories = NO;
            panel.allowsMultipleSelection = NO;
            panel.title = title;
            panel.message = msg;

            NSMutableArray<UTType *> *types = [NSMutableArray array];
            for (NSString *ext in exts) {
                UTType *t = [UTType typeWithFilenameExtension:ext];
                if (t) [types addObject:t];
            }
            if (types.count > 0) {
                panel.allowedContentTypes = types;
            }
            if ([panel runModal] == NSModalResponseOK && panel.URL) {
                selected = panel.URL.path;
            }
        };

        if ([NSThread isMainThread]) {
            openBlock();
        } else {
            dispatch_sync(dispatch_get_main_queue(), openBlock);
        }

        if (selected && selected.length > 0) {
            strncpy(out_path, selected.UTF8String, buf_len - 1);
            out_path[buf_len - 1] = '\0';
            return true;
        }
        return false;
    }
}

bool presence_pick_reference_photo(char *out_path, uint32_t buf_len) {
    return pick_file_with_extensions(
        @"Import Reference Photo (Best-Day Look)",
        @"Choose a well-lit portrait photo (PNG, JPG, WebP) to match its lighting, warmth, and skin polish.",
        @[@"png", @"jpg", @"jpeg", @"webp"],
        out_path, buf_len);
}

bool presence_pick_avatar_file(char *out_path, uint32_t buf_len) {
    return pick_file_with_extensions(
        @"Import 3D VTuber Avatar (.vrm / .glb)",
        @"Choose a VRM or binary glTF (.glb) 3D avatar file.",
        @[@"vrm", @"glb"],
        out_path, buf_len);
}

bool presence_pick_lut_file(char *out_path, uint32_t buf_len) {
    return pick_file_with_extensions(
        @"Import Cinema 3D LUT (.cube)",
        @"Choose an Adobe / DaVinci Resolve .cube 3D LUT file.",
        @[@"cube"],
        out_path, buf_len);
}

// ============================================================================
// 2. Hardware-Accelerated Seamless Looping Video Background Player (AVFoundation)
// ============================================================================
@interface PresenceVideoLoopPlayer : NSObject
@property (nonatomic, strong) AVPlayer *player;
@property (nonatomic, strong) AVPlayerItem *item;
@property (nonatomic, strong) AVPlayerItemVideoOutput *videoOutput;
@property (nonatomic, strong) id endObserver;
@end

@implementation PresenceVideoLoopPlayer

- (instancetype)initWithFilePath:(NSString *)path {
    self = [super init];
    if (!self) return nil;

    NSURL *url = [NSURL fileURLWithPath:path];
    AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:nil];
    _item = [AVPlayerItem playerItemWithAsset:asset];

    NSDictionary *attrs = @{
        (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)
    };
    _videoOutput = [[AVPlayerItemVideoOutput alloc] initWithPixelBufferAttributes:attrs];
    [_item addOutput:_videoOutput];

    _player = [AVPlayer playerWithPlayerItem:_item];
    _player.muted = YES;
    _player.actionAtItemEnd = AVPlayerActionAtItemEndNone;

    __weak typeof(self) weakSelf = self;
    _endObserver = [[NSNotificationCenter defaultCenter]
        addObserverForName:AVPlayerItemDidPlayToEndTimeNotification
                    object:_item
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(NSNotification *note) {
                    (void)note;
                    __strong typeof(self) strongSelf = weakSelf;
                    if (strongSelf) {
                        [strongSelf.player seekToTime:kCMTimeZero
                                      toleranceBefore:kCMTimeZero
                                       toleranceAfter:kCMTimeZero];
                        [strongSelf.player play];
                    }
                }];

    [_player play];
    return self;
}

- (void)dealloc {
    if (_endObserver) {
        [[NSNotificationCenter defaultCenter] removeObserver:_endObserver];
    }
    [_player pause];
}

- (bool)copyLatestBgra:(uint8_t *)outBuf
              capacity:(uint32_t)cap
                  outW:(uint32_t *)outW
                  outH:(uint32_t *)outH {
    if (!_videoOutput || !_player) return false;
    CMTime itemTime = [_videoOutput itemTimeForHostTime:CACurrentMediaTime()];
    if (![_videoOutput hasNewPixelBufferForItemTime:itemTime]) {
        return false;
    }

    CVPixelBufferRef pb = [_videoOutput copyPixelBufferForItemTime:itemTime itemTimeForDisplay:NULL];
    if (!pb) return false;

    CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    size_t w = CVPixelBufferGetWidth(pb);
    size_t h = CVPixelBufferGetHeight(pb);
    size_t bpr = CVPixelBufferGetBytesPerRow(pb);
    uint8_t *base = (uint8_t *)CVPixelBufferGetBaseAddress(pb);
    size_t tight = w * 4;
    size_t total = tight * h;

    bool copied = false;
    if (base && w > 0 && h > 0 && cap >= total) {
        if (bpr == tight) {
            memcpy(outBuf, base, total);
        } else {
            for (size_t y = 0; y < h; y++) {
                memcpy(outBuf + y * tight, base + y * bpr, tight);
            }
        }
        *outW = (uint32_t)w;
        *outH = (uint32_t)h;
        copied = true;
    }

    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferRelease(pb);
    return copied;
}

@end

void *presence_video_open(const char *path) {
    @autoreleasepool {
        if (!path || path[0] == '\0') return NULL;
        NSString *nsPath = [NSString stringWithUTF8String:path];
        PresenceVideoLoopPlayer *player = [[PresenceVideoLoopPlayer alloc] initWithFilePath:nsPath];
        return player ? (__bridge_retained void *)player : NULL;
    }
}

bool presence_video_poll_frame(void *handle,
                               uint8_t *out_bgra,
                               uint32_t capacity,
                               uint32_t *out_w,
                               uint32_t *out_h) {
    @autoreleasepool {
        if (!handle || !out_bgra || !out_w || !out_h) return false;
        PresenceVideoLoopPlayer *player = (__bridge PresenceVideoLoopPlayer *)handle;
        return [player copyLatestBgra:out_bgra capacity:capacity outW:out_w outH:out_h];
    }
}

void presence_video_close(void *handle) {
    @autoreleasepool {
        if (handle) {
            PresenceVideoLoopPlayer *player = (__bridge_transfer PresenceVideoLoopPlayer *)handle;
            (void)player;
        }
    }
}
