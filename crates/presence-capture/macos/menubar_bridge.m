#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>

// Bitflags returned by presence_menubar_poll_actions()
#define PRESENCE_MB_TOGGLE_EYE_CONTACT (1u << 0)
#define PRESENCE_MB_TOGGLE_BACKGROUND  (1u << 1)
#define PRESENCE_MB_TOGGLE_STEP_AWAY   (1u << 2)
#define PRESENCE_MB_TOGGLE_RECORDING   (1u << 3)
#define PRESENCE_MB_TOGGLE_BROADCAST   (1u << 4)

static _Atomic uint32_t gMenuBarActions = 0;

@interface PresenceMenuBarController : NSObject
@property (nonatomic, strong) NSStatusItem *statusItem;
@property (nonatomic, strong) NSMenuItem *statusLineItem;
@end

@implementation PresenceMenuBarController

- (void)setup {
    if (_statusItem) return;

    // Ensure Dock, Cmd+Tab, and system dialogs always show the Presence app icon
    NSImage *appIcon = [[NSBundle mainBundle] imageForResource:@"AppIcon"];
    if (!appIcon) {
        NSString *resPath = [[NSBundle mainBundle] pathForResource:@"AppIcon" ofType:@"icns"];
        if (resPath) {
            appIcon = [[NSImage alloc] initWithContentsOfFile:resPath];
        }
    }
    if (!appIcon) {
        NSString *cwdIcon = [[[NSFileManager defaultManager] currentDirectoryPath]
            stringByAppendingPathComponent:@"assets/AppIcon.icns"];
        if ([[NSFileManager defaultManager] fileExistsAtPath:cwdIcon]) {
            appIcon = [[NSImage alloc] initWithContentsOfFile:cwdIcon];
        }
    }
    if (appIcon) {
        [NSApp setApplicationIconImage:appIcon];
    }

    _statusItem = [[NSStatusBar systemStatusBar] statusItemWithLength:NSVariableStatusItemLength];
    if (_statusItem.button) {
        if (@available(macOS 11.0, *)) {
            NSImage *sym = [NSImage imageWithSystemSymbolName:@"camera.aperture"
                                     accessibilityDescription:@"Presence Studio"];
            if (sym) {
                sym.template = YES;
                _statusItem.button.image = sym;
            } else {
                _statusItem.button.title = @"◉";
            }
        } else {
            _statusItem.button.title = @"◉";
        }
        _statusItem.button.toolTip = @"Presence Studio — Running Locally";
    }

    NSMenu *menu = [[NSMenu alloc] initWithTitle:@"Presence"];
    _statusLineItem = [[NSMenuItem alloc] initWithTitle:@"Presence Studio · Ready" action:nil keyEquivalent:@""];
    _statusLineItem.enabled = NO;
    [menu addItem:_statusLineItem];
    [menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem *showItem = [[NSMenuItem alloc] initWithTitle:@"Show Presence Studio"
                                                      action:@selector(onShowWindow:)
                                               keyEquivalent:@""];
    showItem.target = self;
    [menu addItem:showItem];

    NSMenuItem *hideItem = [[NSMenuItem alloc] initWithTitle:@"Quiet Background Mode (Hide Window)"
                                                      action:@selector(onHideWindow:)
                                               keyEquivalent:@""];
    hideItem.target = self;
    [menu addItem:hideItem];

    [menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem *eyeItem = [[NSMenuItem alloc] initWithTitle:@"Toggle Eye Contact"
                                                     action:@selector(onToggleEye:)
                                              keyEquivalent:@""];
    eyeItem.target = self;
    [menu addItem:eyeItem];

    NSMenuItem *bgItem = [[NSMenuItem alloc] initWithTitle:@"Toggle Background Studio"
                                                    action:@selector(onToggleBg:)
                                             keyEquivalent:@""];
    bgItem.target = self;
    [menu addItem:bgItem];

    NSMenuItem *stepItem = [[NSMenuItem alloc] initWithTitle:@"Toggle Step-Away Loop"
                                                      action:@selector(onToggleStepAway:)
                                               keyEquivalent:@""];
    stepItem.target = self;
    [menu addItem:stepItem];

    NSMenuItem *recItem = [[NSMenuItem alloc] initWithTitle:@"Start / Stop Video Recording"
                                                     action:@selector(onToggleRec:)
                                              keyEquivalent:@""];
    recItem.target = self;
    [menu addItem:recItem];

    NSMenuItem *bcastItem = [[NSMenuItem alloc] initWithTitle:@"Open / Close Clean Broadcast Feed"
                                                       action:@selector(onToggleBroadcast:)
                                                keyEquivalent:@""];
    bcastItem.target = self;
    [menu addItem:bcastItem];

    [menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem *quitItem = [[NSMenuItem alloc] initWithTitle:@"Quit Presence"
                                                      action:@selector(onQuit:)
                                               keyEquivalent:@"q"];
    quitItem.target = self;
    [menu addItem:quitItem];

    _statusItem.menu = menu;
}

- (void)onShowWindow:(id)sender {
    (void)sender;
    [NSApp unhide:nil];
    [NSApp activateIgnoringOtherApps:YES];
    for (NSWindow *w in [NSApp windows]) {
        if (![w isKindOfClass:[NSPanel class]]) {
            [w makeKeyAndOrderFront:nil];
        }
    }
}

- (void)onHideWindow:(id)sender {
    (void)sender;
    [NSApp hide:nil];
}

- (void)onToggleEye:(id)sender {
    (void)sender;
    atomic_fetch_or(&gMenuBarActions, PRESENCE_MB_TOGGLE_EYE_CONTACT);
}

- (void)onToggleBg:(id)sender {
    (void)sender;
    atomic_fetch_or(&gMenuBarActions, PRESENCE_MB_TOGGLE_BACKGROUND);
}

- (void)onToggleStepAway:(id)sender {
    (void)sender;
    atomic_fetch_or(&gMenuBarActions, PRESENCE_MB_TOGGLE_STEP_AWAY);
}

- (void)onToggleRec:(id)sender {
    (void)sender;
    atomic_fetch_or(&gMenuBarActions, PRESENCE_MB_TOGGLE_RECORDING);
}

- (void)onToggleBroadcast:(id)sender {
    (void)sender;
    atomic_fetch_or(&gMenuBarActions, PRESENCE_MB_TOGGLE_BROADCAST);
}

- (void)onQuit:(id)sender {
    (void)sender;
    [NSApp terminate:nil];
}

- (void)setStatusText:(NSString *)text {
    if (_statusLineItem && text) {
        _statusLineItem.title = text;
    }
}

@end

static PresenceMenuBarController *gMenuBar = nil;

void presence_menubar_init(void) {
    void (^initBlock)(void) = ^{
        if (!gMenuBar) {
            gMenuBar = [[PresenceMenuBarController alloc] init];
            [gMenuBar setup];
        }
    };
    if ([NSThread isMainThread]) {
        initBlock();
    } else {
        dispatch_async(dispatch_get_main_queue(), initBlock);
    }
}

void presence_menubar_set_status(const char *text) {
    if (!text) return;
    NSString *nsText = [NSString stringWithUTF8String:text];
    dispatch_async(dispatch_get_main_queue(), ^{
        if (gMenuBar) {
            [gMenuBar setStatusText:nsText];
        }
    });
}

void presence_window_hide_quiet_mode(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        [NSApp hide:nil];
    });
}

uint32_t presence_menubar_poll_actions(void) {
    return atomic_exchange(&gMenuBarActions, 0);
}
