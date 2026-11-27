// Menu-bar dictation for macOS, built on whisper.cpp.
//
// Hold Fn to talk, release to transcribe and paste.
// Release before 500ms and press Fn again within 1s for hands-free;
// press Fn once more (or the stop control) to finish. A third press inside
// the original half-second cancels. Escape cancels. Another key in the
// first second cancels.
//
//   cmake -B build -DGGML_METAL=ON
//   cmake --build build --target whisper-dictate -j
//   ./models/download-ggml-model.sh base.en
//   open build/bin/Dictate.app
//
// Pass a ggml model path as the first argument, or set DICTATE_MODEL.
// --self-test checks the Fn gesture state machine, the offline formatter, and
// the smart-rewrite request builder, then exits.
//
// The local model supplies the words. A remote instruct model then rewrites
// them: tone stays, a self-correction replaces the phrase it fixes, and a list
// is used only when the speaker is enumerating. Paste is still due within a
// second of release. A transcription model is the wrong call for that edit,
// and uploading the audio would spend the second. The rewrite is a short text
// request on whatever budget local transcription has not used. If it misses
// the deadline, or no key is set, DictationFormat is the fallback.
//
// Put a Groq key (gsk_...) in ~/Library/Application Support/Dictate/api_key,
// or set GROQ_API_KEY. That path uses qwen/qwen3.8-27b with reasoning off.
// OPENAI_API_KEY uses gpt-6-luna with reasoning off. DICTATE_SMART_MODEL and
// DICTATE_SMART_URL override the endpoint.

#import "DictationFormat.h"
#import "SmartRewrite.h"
#import "WhisperEngine.h"

#include "whisper.h"

#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>

#import <atomic>
#import <cmath>
#import <cstdint>
#import <cstdio>
#import <cstdlib>
#import <cstring>
#import <mutex>
#import <vector>

static const CGKeyCode kKeyFn = 63;
static const CGKeyCode kKeyEscape = 53;
static const CGKeyCode kKeyV = 9;

static const CGEventFlags kChordModifiers =
    kCGEventFlagMaskShift | kCGEventFlagMaskControl | kCGEventFlagMaskAlternate | kCGEventFlagMaskCommand;

enum class DictatePhase {
    Idle,
    Listening,
    TapWindow,
    HandsFree,
    Processing,
};

enum class DictateEventType {
    FnDown,
    FnUp,
    Escape,
    ForeignKey,
    TapTimeout,
    Stop,
    CaptureFailed,
    TranscriptFinished,
};

struct DictateEvent {
    DictateEventType type;
    double time = 0;
    uint64_t epoch = 0;
};

struct DictateActions {
    bool beginCapture = false;
    bool endCaptureSubmit = false;
    bool endCaptureDiscard = false;
    bool armTapTimer = false;
    bool disarmTapTimer = false;
    bool paste = false;
    uint64_t epoch = 0;
};

// Timings match the Flow bar: a short tap is not a paste, a second tap latches
// hands-free, and a third tap inside the original half-second cancels.
// The second press has a full second after the first release.
struct DictateMachine {
    static constexpr double kHoldSeconds = 0.5;
    static constexpr double kTapWindowSeconds = 1.0;
    static constexpr double kForeignKeySeconds = 1.0;
    // The Globe/Fn key emits an extra key-down in the same millisecond as the
    // flag change. That key is part of the Fn press, not a cancel.
    static constexpr double kFnCompanionSeconds = 0.04;

    DictatePhase phase = DictatePhase::Idle;
    double sessionStart = 0;
    double fnDownTime = 0;
    int fnPresses = 0;
    uint64_t epoch = 0;

    DictateActions handle(const DictateEvent &event) {
        switch (event.type) {
            case DictateEventType::FnDown:
                return onFnDown(event.time);
            case DictateEventType::FnUp:
                return onFnUp(event.time);
            case DictateEventType::Escape:
                if (phase == DictatePhase::Idle) {
                    return {};
                }
                return cancel();
            case DictateEventType::ForeignKey:
            case DictateEventType::CaptureFailed:
                if (phase == DictatePhase::Idle || phase == DictatePhase::Processing) {
                    return {};
                }
                if (event.type == DictateEventType::CaptureFailed ||
                    (event.time - sessionStart) < kForeignKeySeconds) {
                    return cancel();
                }
                return {};
            case DictateEventType::TapTimeout:
                if (phase != DictatePhase::TapWindow) {
                    return {};
                }
                return cancel();
            case DictateEventType::Stop:
                if (phase != DictatePhase::HandsFree) {
                    return {};
                }
                return submit();
            case DictateEventType::TranscriptFinished:
                if (phase != DictatePhase::Processing || event.epoch != epoch) {
                    return {};
                }
                phase = DictatePhase::Idle;
                {
                    DictateActions actions;
                    actions.paste = true;
                    return actions;
                }
        }
        return {};
    }

private:
    DictateActions onFnDown(double time) {
        if (phase == DictatePhase::Processing || phase == DictatePhase::Listening) {
            return {};
        }
        if (phase == DictatePhase::Idle) {
            phase = DictatePhase::Listening;
            sessionStart = time;
            fnDownTime = time;
            fnPresses = 1;
            epoch += 1;
            DictateActions actions;
            actions.beginCapture = true;
            actions.epoch = epoch;
            return actions;
        }

        fnPresses += 1;
        if (fnPresses >= 3 && (time - sessionStart) < kHoldSeconds) {
            return cancel();
        }
        if (phase == DictatePhase::TapWindow) {
            phase = DictatePhase::HandsFree;
            DictateActions actions;
            actions.disarmTapTimer = true;
            return actions;
        }
        return submit();
    }

    DictateActions onFnUp(double time) {
        if (phase != DictatePhase::Listening) {
            return {};
        }
        if ((time - fnDownTime) >= kHoldSeconds) {
            return submit();
        }
        phase = DictatePhase::TapWindow;
        DictateActions actions;
        actions.armTapTimer = true;
        return actions;
    }

    DictateActions submit() {
        phase = DictatePhase::Processing;
        DictateActions actions;
        actions.endCaptureSubmit = true;
        actions.disarmTapTimer = true;
        actions.epoch = epoch;
        return actions;
    }

    DictateActions cancel() {
        const bool capturing = phase == DictatePhase::Listening || phase == DictatePhase::TapWindow ||
                               phase == DictatePhase::HandsFree;
        phase = DictatePhase::Idle;
        epoch += 1;
        DictateActions actions;
        actions.endCaptureDiscard = capturing;
        actions.disarmTapTimer = true;
        return actions;
    }
};

static DictateEvent MakeEvent(DictateEventType type, double time, uint64_t epoch = 0) {
    DictateEvent event;
    event.type = type;
    event.time = time;
    event.epoch = epoch;
    return event;
}

static int DictateMachineSelfTest(void) {
    int failures = 0;
    auto expect = [&](bool cond, const char *message) {
        if (!cond) {
            std::fprintf(stderr, "FAIL %s\n", message);
            failures += 1;
        }
    };

    expect(DictateMachine::kHoldSeconds == 0.5, "hold threshold");
    expect(DictateMachine::kTapWindowSeconds == 1.0, "tap window is 1s");
    expect(DictateMachine::kFnCompanionSeconds < DictateMachine::kTapWindowSeconds, "fn companion key is inside the double-tap window");
    expect(DictateMachine::kForeignKeySeconds == 1.0, "foreign key window");

    {
        DictateMachine machine;
        DictateActions actions = machine.handle({DictateEventType::FnDown, 0.0});
        expect(actions.beginCapture && machine.phase == DictatePhase::Listening, "hold: start");
        actions = machine.handle({DictateEventType::FnUp, 0.8});
        expect(actions.endCaptureSubmit && !actions.paste && machine.phase == DictatePhase::Processing, "hold: submit");
        const uint64_t epoch = actions.epoch;
        actions = machine.handle({DictateEventType::FnDown, 0.9});
        expect(!actions.beginCapture && machine.phase == DictatePhase::Processing, "hold: ignore fn while processing");
        actions = machine.handle({DictateEventType::TranscriptFinished, 1.2, epoch});
        expect(actions.paste && machine.phase == DictatePhase::Idle, "hold: paste");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 10.0});
        DictateActions actions = machine.handle({DictateEventType::FnUp, 10.2});
        expect(actions.armTapTimer && machine.phase == DictatePhase::TapWindow, "tap: window");
        actions = machine.handle({DictateEventType::TapTimeout, 10.7});
        expect(actions.endCaptureDiscard && machine.phase == DictatePhase::Idle, "tap: lone tap cancels");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 20.0});
        machine.handle({DictateEventType::FnUp, 20.1});
        DictateActions actions = machine.handle({DictateEventType::FnDown, 20.3});
        expect(machine.phase == DictatePhase::HandsFree && actions.disarmTapTimer && !actions.endCaptureSubmit,
               "hands-free: second press latches");
        actions = machine.handle({DictateEventType::FnUp, 20.35});
        expect(machine.phase == DictatePhase::HandsFree && !actions.endCaptureSubmit, "hands-free: release stays");
        actions = machine.handle({DictateEventType::Stop, 22.0});
        expect(actions.endCaptureSubmit && machine.phase == DictatePhase::Processing, "hands-free: stop submits");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 30.0});
        machine.handle({DictateEventType::FnUp, 30.05});
        machine.handle({DictateEventType::FnDown, 30.12});
        expect(machine.phase == DictatePhase::HandsFree, "triple: latched");
        machine.handle({DictateEventType::FnUp, 30.16});
        DictateActions actions = machine.handle({DictateEventType::FnDown, 30.22});
        expect(actions.endCaptureDiscard && machine.phase == DictatePhase::Idle, "triple: third press cancels");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 90.0});
        machine.handle({DictateEventType::FnUp, 90.1});
        machine.handle({DictateEventType::FnDown, 90.3});
        machine.handle({DictateEventType::FnUp, 90.35});
        DictateActions actions = machine.handle({DictateEventType::FnDown, 90.8});
        expect(actions.endCaptureSubmit && machine.phase == DictatePhase::Processing,
               "third press after half a second submits");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 40.0});
        DictateActions actions = machine.handle({DictateEventType::Escape, 40.4});
        expect(actions.endCaptureDiscard && machine.phase == DictatePhase::Idle, "escape cancels listening");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 50.0});
        DictateActions actions = machine.handle({DictateEventType::ForeignKey, 50.4});
        expect(actions.endCaptureDiscard && machine.phase == DictatePhase::Idle, "early foreign key cancels");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 60.0});
        DictateActions actions = machine.handle({DictateEventType::ForeignKey, 61.2});
        expect(machine.phase == DictatePhase::Listening && !actions.endCaptureDiscard, "late foreign key keeps recording");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 70.0});
        machine.handle({DictateEventType::FnUp, 70.1});
        machine.handle({DictateEventType::TapTimeout, 70.7});
        DictateActions actions = machine.handle({DictateEventType::FnDown, 70.8});
        expect(actions.beginCapture && machine.phase == DictatePhase::Listening, "tap after cancel starts a new hold");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 80.0});
        DictateActions submitted = machine.handle({DictateEventType::FnUp, 81.0});
        const uint64_t epoch = submitted.epoch;
        DictateActions actions = machine.handle({DictateEventType::Escape, 81.2});
        expect(machine.phase == DictatePhase::Idle && !actions.paste && !actions.endCaptureDiscard,
               "escape during processing dismisses");
        actions = machine.handle({DictateEventType::TranscriptFinished, 82.0, epoch});
        expect(!actions.paste && machine.phase == DictatePhase::Idle, "stale transcript does not paste");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 100.0});
        DictateActions actions = machine.handle({DictateEventType::FnUp, 100.5});
        expect(actions.endCaptureSubmit && machine.phase == DictatePhase::Processing, "release at 500ms submits");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 110.0});
        DictateActions actions = machine.handle({DictateEventType::FnUp, 110.49});
        expect(actions.armTapTimer && machine.phase == DictatePhase::TapWindow, "release before 500ms waits");
    }

    {
        DictateMachine machine;
        machine.handle({DictateEventType::FnDown, 120.0});
        machine.handle({DictateEventType::FnUp, 120.12});
        DictateActions actions = machine.handle({DictateEventType::FnDown, 121.05});
        expect(machine.phase == DictatePhase::HandsFree && actions.disarmTapTimer && !actions.endCaptureDiscard,
               "second press within 1s latches");
    }

    if (failures != 0) {
        std::fprintf(stderr, "dictate self-test: %d failed\n", failures);
        return 1;
    }
    std::printf("dictate self-test ok\n");
    return 0;
}

static NSString *ResolveModelPath(int argc, const char *argv[]) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i][0] != '\0' && argv[i][0] != '-') {
            return [NSString stringWithUTF8String:argv[i]];
        }
    }
    const char *env = std::getenv("DICTATE_MODEL");
    if (env != nullptr && env[0] != '\0') {
        return [NSString stringWithUTF8String:env];
    }

    NSFileManager *files = [NSFileManager defaultManager];
    NSMutableArray<NSString *> *roots = [NSMutableArray array];
    NSString *cwd = files.currentDirectoryPath;
    if (cwd != nil) {
        [roots addObject:cwd];
    }
    NSString *exe = [NSBundle mainBundle].executablePath;
    if (exe != nil) {
        [roots addObject:exe.stringByDeletingLastPathComponent];
    }

    for (NSString *root in roots) {
        NSString *dir = root;
        for (int depth = 0; depth < 8; ++depth) {
            NSString *candidate = [dir stringByAppendingPathComponent:@"models/ggml-base.en.bin"];
            if ([files fileExistsAtPath:candidate]) {
                return candidate;
            }
            NSString *parent = dir.stringByDeletingLastPathComponent;
            if (parent.length == 0 || [parent isEqualToString:dir]) {
                break;
            }
            dir = parent;
        }
    }
    return [cwd stringByAppendingPathComponent:@"models/ggml-base.en.bin"];
}

static std::vector<float> ResampleMono16k(const float *source, size_t count, double sourceRate) {
    if (source == nullptr || count == 0 || sourceRate <= 0) {
        return {};
    }
    if (std::fabs(sourceRate - (double)WHISPER_SAMPLE_RATE) < 1.0) {
        return std::vector<float>(source, source + count);
    }

    AVAudioFormat *srcFormat = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32
                                                                 sampleRate:sourceRate
                                                                   channels:1
                                                                interleaved:NO];
    AVAudioFormat *dstFormat = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32
                                                                 sampleRate:WHISPER_SAMPLE_RATE
                                                                   channels:1
                                                                interleaved:NO];
    if (srcFormat == nil || dstFormat == nil) {
        return {};
    }

    AVAudioFrameCount srcFrames = (AVAudioFrameCount)std::min(count, (size_t)UINT32_MAX);
    AVAudioPCMBuffer *srcBuffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:srcFormat frameCapacity:srcFrames];
    if (srcBuffer == nil || srcBuffer.floatChannelData == nullptr) {
        return {};
    }
    srcBuffer.frameLength = srcFrames;
    std::memcpy(srcBuffer.floatChannelData[0], source, (size_t)srcFrames * sizeof(float));

    const double ratio = (double)WHISPER_SAMPLE_RATE / sourceRate;
    AVAudioFrameCount dstCapacity = (AVAudioFrameCount)std::min((size_t)UINT32_MAX, (size_t)((double)srcFrames * ratio) + 64);
    AVAudioPCMBuffer *dstBuffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:dstFormat frameCapacity:dstCapacity];
    AVAudioConverter *converter = [[AVAudioConverter alloc] initFromFormat:srcFormat toFormat:dstFormat];
    if (dstBuffer == nil || converter == nil) {
        return {};
    }

    __block BOOL provided = NO;
    NSError *error = nil;
    AVAudioConverterOutputStatus status = [converter convertToBuffer:dstBuffer
                                                                error:&error
                                                   withInputFromBlock:^AVAudioBuffer *(AVAudioPacketCount, AVAudioConverterInputStatus *outStatus) {
                                                       if (provided) {
                                                           *outStatus = AVAudioConverterInputStatus_EndOfStream;
                                                           return nil;
                                                       }
                                                       provided = YES;
                                                       *outStatus = AVAudioConverterInputStatus_HaveData;
                                                       return srcBuffer;
                                                   }];
    if (status == AVAudioConverterOutputStatus_Error || dstBuffer.frameLength == 0 || dstBuffer.floatChannelData == nullptr) {
        if (error != nil) {
            NSLog(@"Resample failed: %@", error);
        }
        return {};
    }
    const float *dst = dstBuffer.floatChannelData[0];
    return std::vector<float>(dst, dst + dstBuffer.frameLength);
}

@interface DictatePillView : NSView
@property (nonatomic, assign) BOOL processing;
@property (nonatomic, assign) BOOL showStop;
@property (nonatomic, copy) void (^onStop)(void);
- (void)pushLevel:(float)level;
@end

@implementation DictatePillView {
    float _display[5];
    float _spin;
    NSRect _stopRect;
}

- (instancetype)initWithFrame:(NSRect)frame {
    self = [super initWithFrame:frame];
    if (self == nil) {
        return nil;
    }
    for (float &value : _display) {
        value = 0.2f;
    }
    return self;
}

- (BOOL)acceptsFirstMouse:(NSEvent *)event {
    (void)event;
    return YES;
}

- (NSRect)stopRectForBounds:(NSRect)bounds {
    return NSMakeRect(NSMaxX(bounds) - 30.0, NSMidY(bounds) - 8.0, 16.0, 16.0);
}

- (void)pushLevel:(float)level {
    _spin = std::fmod(_spin + 9.0f, 360.0f);
    const float scaled = std::fmin(1.0f, level * 14.0f);
    const double now = CACurrentMediaTime();
    for (int i = 0; i < 5; ++i) {
        const float wobble = 0.45f + 0.55f * (float)std::fabs(std::sin(now * (2.6 + i * 0.55) + i * 0.9));
        float target = 0.16f + 0.08f * wobble;
        if (!_processing) {
            target = std::fmax(target, scaled * wobble);
        } else {
            target = 0.12f;
        }
        _display[i] += (target - _display[i]) * 0.4f;
    }
    [self setNeedsDisplay:YES];
}

- (void)mouseDown:(NSEvent *)event {
    if (!_showStop || _onStop == nil) {
        return;
    }
    const NSPoint point = [self convertPoint:event.locationInWindow fromView:nil];
    if (NSPointInRect(point, _stopRect)) {
        _onStop();
    }
}

- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    NSRect bounds = self.bounds;
    NSBezierPath *pill = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(bounds, 0.5, 0.5)
                                                          xRadius:NSHeight(bounds) / 2.0
                                                          yRadius:NSHeight(bounds) / 2.0];
    [[NSColor colorWithCalibratedRed:0.10 green:0.10 blue:0.11 alpha:0.94] setFill];
    [pill fill];

    if (_processing) {
        NSPoint center = NSMakePoint(NSMidX(bounds), NSMidY(bounds));
        NSBezierPath *arc = [NSBezierPath bezierPath];
        [arc appendBezierPathWithArcWithCenter:center radius:7.0 startAngle:_spin endAngle:_spin + 270.0];
        arc.lineWidth = 2.0;
        [[NSColor colorWithCalibratedWhite:1.0 alpha:0.92] setStroke];
        [arc stroke];
        return;
    }

    const CGFloat rightInset = _showStop ? 34.0 : 0.0;
    const CGFloat barWidth = 3.0;
    const CGFloat gap = 5.0;
    const int count = 5;
    const CGFloat total = count * barWidth + (count - 1) * gap;
    const CGFloat areaWidth = NSWidth(bounds) - rightInset;
    CGFloat x = (areaWidth - total) / 2.0;
    const CGFloat maxH = 16.0;
    const CGFloat minH = 3.0;
    [[NSColor colorWithCalibratedWhite:1.0 alpha:0.94] setFill];
    for (int i = 0; i < count; ++i) {
        const CGFloat h = minH + (maxH - minH) * std::fmin(1.0f, std::fmax(0.0f, _display[i]));
        NSRect bar = NSMakeRect(x, NSMidY(bounds) - h / 2.0, barWidth, h);
        [[NSBezierPath bezierPathWithRoundedRect:bar xRadius:1.5 yRadius:1.5] fill];
        x += barWidth + gap;
    }

    _stopRect = NSZeroRect;
    if (_showStop) {
        _stopRect = [self stopRectForBounds:bounds];
        [[NSColor colorWithCalibratedWhite:1.0 alpha:0.16] setFill];
        [[NSBezierPath bezierPathWithOvalInRect:_stopRect] fill];
        NSRect square = NSInsetRect(_stopRect, 5.0, 5.0);
        [[NSColor whiteColor] setFill];
        [[NSBezierPath bezierPathWithRoundedRect:square xRadius:1.2 yRadius:1.2] fill];
    }
}

@end

@interface AppController : NSObject <NSApplicationDelegate, NSMenuDelegate>
@end

@implementation AppController {
    NSStatusItem *_status;
    NSPanel *_panel;
    DictatePillView *_pill;
    NSTimer *_uiTimer;
    NSTimer *_tapArm;
    NSTimer *_tapRetry;
    WhisperEngine *_engine;
    NSString *_modelPath;
    AVAudioEngine *_audio;
    CFMachPortRef _eventTap;
    DictateMachine _machine;
    std::mutex _sampleMu;
    std::vector<float> _samples;
    double _captureRate;
    bool _capturing;
    bool _fnDown;
    bool _swallowEscapeUp;
    double _lastFnEdgeTime;
    CGEventFlags _lastMods;
    std::atomic<float> _level;
}

- (instancetype)initWithModelPath:(NSString *)path {
    self = [super init];
    if (self == nil) {
        return nil;
    }
    _modelPath = [path copy];
    _level.store(0.0f);
    return self;
}

- (void)dealloc {
    if (_eventTap != nullptr) {
        CFMachPortInvalidate(_eventTap);
        CFRelease(_eventTap);
        _eventTap = nullptr;
    }
}

- (void)applicationWillFinishLaunching:(NSNotification *)notification {
    (void)notification;
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    (void)notification;
    [self makeStatusItem];
    [self makePanel];
    _engine = [[WhisperEngine alloc] initWithModelPath:_modelPath];
    [SmartRewrite warm];
    [self promptForPermissions];
    [self installEventTap];
    if (_eventTap == nullptr) {
        _tapRetry = [NSTimer timerWithTimeInterval:1.5 repeats:YES block:^(NSTimer *timer) {
            (void)timer;
            [self installEventTap];
            if (self->_eventTap != nullptr) {
                [self->_tapRetry invalidate];
                self->_tapRetry = nil;
            }
        }];
        [[NSRunLoop mainRunLoop] addTimer:_tapRetry forMode:NSRunLoopCommonModes];
    }
}

- (void)makeStatusItem {
    _status = [[NSStatusBar systemStatusBar] statusItemWithLength:NSVariableStatusItemLength];
    NSImage *image = nil;
    if (@available(macOS 11.0, *)) {
        image = [NSImage imageWithSystemSymbolName:@"waveform" accessibilityDescription:@"Dictate"];
        [image setTemplate:YES];
    }
    if (image != nil) {
        _status.button.image = image;
    } else {
        _status.button.title = @"Fn";
    }
    NSMenu *menu = [[NSMenu alloc] init];
    menu.delegate = self;
    _status.menu = menu;
}

- (void)makePanel {
    _panel = [[NSPanel alloc] initWithContentRect:NSMakeRect(0, 0, 200, 40)
                                        styleMask:NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
                                          backing:NSBackingStoreBuffered
                                            defer:NO];
    _panel.level = NSPopUpMenuWindowLevel;
    _panel.opaque = NO;
    _panel.backgroundColor = [NSColor clearColor];
    _panel.hasShadow = YES;
    _panel.ignoresMouseEvents = YES;
    _panel.hidesOnDeactivate = NO;
    _panel.releasedWhenClosed = NO;
    _panel.movable = NO;
    _panel.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces |
                                NSWindowCollectionBehaviorFullScreenAuxiliary |
                                NSWindowCollectionBehaviorStationary |
                                NSWindowCollectionBehaviorIgnoresCycle;
    _pill = [[DictatePillView alloc] initWithFrame:_panel.contentView.bounds];
    _pill.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    __weak AppController *weakSelf = self;
    _pill.onStop = ^{
        AppController *strong = weakSelf;
        if (strong != nil) {
            [strong dispatchEvent:MakeEvent(DictateEventType::Stop, CACurrentMediaTime())];
        }
    };
    _panel.contentView = _pill;
}

- (void)promptForPermissions {
    NSDictionary *options = @{(__bridge NSString *)kAXTrustedCheckOptionPrompt : @YES};
    AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)options);
    if (!CGPreflightListenEventAccess()) {
        CGRequestListenEventAccess();
    }
    AVAuthorizationStatus mic = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
    if (mic == AVAuthorizationStatusNotDetermined) {
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL granted) {
            (void)granted;
        }];
    }
}

- (void)installEventTap {
    if (_eventTap != nullptr) {
        return;
    }
    CGEventMask mask = CGEventMaskBit(kCGEventKeyDown) | CGEventMaskBit(kCGEventKeyUp) | CGEventMaskBit(kCGEventFlagsChanged);
    _eventTap = CGEventTapCreate(kCGHIDEventTap, kCGHeadInsertEventTap, kCGEventTapOptionDefault, mask, DictateTapCallback,
                                 (__bridge void *)self);
    if (_eventTap == nullptr) {
        _eventTap = CGEventTapCreate(kCGSessionEventTap, kCGHeadInsertEventTap, kCGEventTapOptionDefault, mask, DictateTapCallback,
                                     (__bridge void *)self);
    }
    if (_eventTap == nullptr) {
        return;
    }
    CFRunLoopSourceRef source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, _eventTap, 0);
    CFRunLoopAddSource(CFRunLoopGetMain(), source, kCFRunLoopCommonModes);
    CFRelease(source);
    CGEventTapEnable(_eventTap, true);
}

static CGEventRef DictateTapCallback(CGEventTapProxy proxy, CGEventType type, CGEventRef event, void *userInfo) {
    (void)proxy;
    AppController *app = (__bridge AppController *)userInfo;
    if (type == kCGEventTapDisabledByTimeout || type == kCGEventTapDisabledByUserInput) {
        if (app != nil) {
            [app reenableEventTap];
        }
        return event;
    }
    if (app == nil) {
        return event;
    }
    return [app handleTapEvent:event type:type];
}

- (void)reenableEventTap {
    if (_eventTap != nullptr) {
        CGEventTapEnable(_eventTap, true);
    }
}

- (CGEventRef)handleTapEvent:(CGEventRef)event type:(CGEventType)type {
    const CGEventFlags flags = CGEventGetFlags(event);
    const CGKeyCode keycode = (CGKeyCode)CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode);
    const BOOL chord = (flags & kChordModifiers) != 0;
    const BOOL fnFlag = (flags & kCGEventFlagMaskSecondaryFn) != 0;
    const double now = CACurrentMediaTime();

    if (type == kCGEventFlagsChanged) {
        [self noteFnPressed:fnFlag bare:!chord time:now];
        [self noteModifierFlags:flags time:now];
        return event;
    }

    if (type != kCGEventKeyDown && type != kCGEventKeyUp) {
        return event;
    }

    const BOOL repeat = CGEventGetIntegerValueField(event, kCGKeyboardEventAutorepeat) != 0;
    if (keycode == kKeyFn) {
        if (type == kCGEventKeyDown) {
            [self noteFnPressed:YES bare:!chord time:now];
        } else if (!fnFlag) {
            [self noteFnPressed:NO bare:YES time:now];
        }
        if (!chord) {
            return nullptr;
        }
        return event;
    }

    if (keycode == kKeyEscape) {
        if (type == kCGEventKeyDown && !repeat) {
            _swallowEscapeUp = [self handleEscapeAtTime:now];
            if (_swallowEscapeUp) {
                return nullptr;
            }
        } else if (type == kCGEventKeyUp && _swallowEscapeUp) {
            _swallowEscapeUp = false;
            return nullptr;
        }
        return event;
    }

    if (type == kCGEventKeyDown && !repeat) {
        const double sinceFn = _lastFnEdgeTime > 0 ? now - _lastFnEdgeTime : -1.0;
        if (sinceFn >= 0 && sinceFn < DictateMachine::kFnCompanionSeconds) {
            return nullptr;
        }
        [self dispatchEvent:MakeEvent(DictateEventType::ForeignKey, now)];
    }
    return event;
}

- (void)noteFnPressed:(BOOL)down bare:(BOOL)bare time:(double)time {
    if (down == _fnDown) {
        if (down && !bare) {
            [self dispatchEvent:MakeEvent(DictateEventType::ForeignKey, time)];
        }
        return;
    }
    _fnDown = down;
    _lastFnEdgeTime = time;
    if (down) {
        if (!bare) {
            [self dispatchEvent:MakeEvent(DictateEventType::ForeignKey, time)];
            return;
        }
        [self dispatchEvent:MakeEvent(DictateEventType::FnDown, time)];
        return;
    }
    [self dispatchEvent:MakeEvent(DictateEventType::FnUp, time)];
}

- (void)noteModifierFlags:(CGEventFlags)flags time:(double)time {
    const CGEventFlags down = flags & kChordModifiers;
    const CGEventFlags newly = down & ~_lastMods;
    _lastMods = down;
    if (newly != 0) {
        [self dispatchEvent:MakeEvent(DictateEventType::ForeignKey, time)];
    }
}

- (BOOL)handleEscapeAtTime:(double)time {
    if (_machine.phase == DictatePhase::Idle) {
        return NO;
    }
    [self dispatchEvent:MakeEvent(DictateEventType::Escape, time)];
    return YES;
}

- (void)dispatchEvent:(DictateEvent)event {
    DictateActions actions = _machine.handle(event);
    if (actions.beginCapture) {
        // The handshake finishes while they are still talking, so it is not part of the paste budget.
        [SmartRewrite warm];
        NSString *failure = nil;
        if (![self startCapture:&failure]) {
            NSLog(@"Dictate did not start: %@", failure ?: @"microphone unavailable");
            NSBeep();
            actions = _machine.handle(MakeEvent(DictateEventType::CaptureFailed, event.time));
        }
    }
    [self applyActions:actions];
}

- (void)applyActions:(DictateActions)actions {
    if (actions.disarmTapTimer) {
        [self disarmTapTimer];
    }
    if (actions.armTapTimer) {
        [self armTapTimer];
    }
    if (actions.endCaptureDiscard) {
        [self stopCaptureDiscard];
    }
    if (actions.endCaptureSubmit) {
        NSData *raw = nil;
        double rate = 0;
        {
            std::lock_guard<std::mutex> lock(_sampleMu);
            _capturing = false;
            if (!_samples.empty()) {
                raw = [NSData dataWithBytes:_samples.data() length:_samples.size() * sizeof(float)];
            }
            _samples.clear();
            rate = _captureRate;
        }
        _level.store(0.0f);
        [self stopAudioEngine];
        const uint64_t epoch = actions.epoch;
        const double submittedAt = CACurrentMediaTime();
        // Resample after the event tap returns so a long recording cannot disable the tap.
        dispatch_async(dispatch_get_main_queue(), ^{
            const float *samples = raw.length > 0 ? (const float *)raw.bytes : nullptr;
            const size_t count = raw.length / sizeof(float);
            std::vector<float> pcm = ResampleMono16k(samples, count, rate);
            NSData *encoded = pcm.empty() ? [NSData data]
                                          : [NSData dataWithBytes:pcm.data() length:pcm.size() * sizeof(float)];
            [self->_engine transcribePCM:encoded completion:^(NSString *text) {
                [self deliverTranscript:text epoch:epoch submittedAt:submittedAt];
            }];
        });
    }
    [self syncUI];
}

- (void)deliverTranscript:(NSString *)text epoch:(uint64_t)epoch submittedAt:(double)submittedAt {
    if (text.length == 0) {
        [self finishTranscript:nil epoch:epoch];
        return;
    }
    const NSTimeInterval budget = kSmartRewriteBudgetSeconds - (CACurrentMediaTime() - submittedAt);
    if (![SmartRewrite isConfigured] || budget < kSmartRewriteMinimumAttemptSeconds) {
        if ([SmartRewrite isConfigured]) {
            NSLog(@"Dictate skipped smart format, %.0f ms left", budget * 1000.0);
        }
        [self finishTranscript:FormatDictation(text) epoch:epoch];
        return;
    }
    [SmartRewrite rewriteText:text
                       budget:budget
                   completion:^(NSString *rewritten) {
                       const double totalMs = (CACurrentMediaTime() - submittedAt) * 1000.0;
                       if (rewritten.length > 0) {
                           NSLog(@"Dictate paste via smart format in %.0f ms", totalMs);
                           [self finishTranscript:rewritten epoch:epoch];
                       } else {
                           NSLog(@"Dictate paste via local format in %.0f ms", totalMs);
                           [self finishTranscript:FormatDictation(text) epoch:epoch];
                       }
                   }];
}

- (void)finishTranscript:(NSString *)text epoch:(uint64_t)epoch {
    DictateActions actions = _machine.handle(MakeEvent(DictateEventType::TranscriptFinished, CACurrentMediaTime(), epoch));
    [self syncUI];
    if (actions.paste && text.length > 0) {
        [self pasteText:text];
    }
}

- (void)armTapTimer {
    [self disarmTapTimer];
    _tapArm = [NSTimer timerWithTimeInterval:DictateMachine::kTapWindowSeconds
                                      repeats:NO
                                        block:^(NSTimer *timer) {
                                            (void)timer;
                                            [self dispatchEvent:MakeEvent(DictateEventType::TapTimeout, CACurrentMediaTime())];
                                        }];
    [[NSRunLoop mainRunLoop] addTimer:_tapArm forMode:NSRunLoopCommonModes];
}

- (void)disarmTapTimer {
    [_tapArm invalidate];
    _tapArm = nil;
}

- (BOOL)startCapture:(NSString **)failure {
    AVAuthorizationStatus mic = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
    if (mic == AVAuthorizationStatusNotDetermined) {
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL granted) {
            (void)granted;
        }];
        if (failure != nullptr) {
            *failure = @"waiting for microphone permission";
        }
        return NO;
    }
    if (mic != AVAuthorizationStatusAuthorized) {
        if (failure != nullptr) {
            *failure = @"microphone permission is not granted";
        }
        return NO;
    }

    if (_audio == nil) {
        _audio = [[AVAudioEngine alloc] init];
    }
    AVAudioInputNode *input = _audio.inputNode;
    AVAudioFormat *hardware = [input outputFormatForBus:0];
    if (hardware.sampleRate <= 0 || hardware.channelCount == 0) {
        if (failure != nullptr) {
            *failure = @"no input device";
        }
        return NO;
    }

    AVAudioFormat *tapFormat = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32
                                                                 sampleRate:hardware.sampleRate
                                                                   channels:hardware.channelCount
                                                                interleaved:NO];
    if (tapFormat == nil) {
        if (failure != nullptr) {
            *failure = @"unsupported input format";
        }
        return NO;
    }

    {
        std::lock_guard<std::mutex> lock(_sampleMu);
        _samples.clear();
        _samples.reserve((size_t)hardware.sampleRate * 60);
        _captureRate = hardware.sampleRate;
        _capturing = true;
    }
    _level.store(0.0f);

    @try {
        [input removeTapOnBus:0];
    } @catch (NSException *exception) {
        (void)exception;
    }
    __weak AppController *weakSelf = self;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    [input installTapOnBus:0 bufferSize:1024 format:tapFormat block:^(AVAudioPCMBuffer *buffer, AVAudioTime *when) {
        (void)when;
        AppController *strong = weakSelf;
        if (strong != nil) {
            [strong appendBuffer:buffer];
        }
    }];
#pragma clang diagnostic pop

    [_audio prepare];
    NSError *error = nil;
    if (![_audio startAndReturnError:&error]) {
        {
            std::lock_guard<std::mutex> lock(_sampleMu);
            _capturing = false;
            _samples.clear();
        }
        [input removeTapOnBus:0];
        if (failure != nullptr) {
            *failure = error.localizedDescription ?: @"could not start audio";
        }
        return NO;
    }
    return YES;
}

- (void)appendBuffer:(AVAudioPCMBuffer *)buffer {
    if (buffer.floatChannelData == nullptr || buffer.frameLength == 0 || buffer.format.channelCount == 0) {
        return;
    }
    const AVAudioFrameCount frames = buffer.frameLength;
    const AVAudioChannelCount channels = buffer.format.channelCount;
    const float * const *data = buffer.floatChannelData;

    double sum = 0;
    {
        std::lock_guard<std::mutex> lock(_sampleMu);
        if (!_capturing) {
            return;
        }
        const size_t base = _samples.size();
        _samples.resize(base + frames);
        float *dst = _samples.data() + base;
        if (channels == 1) {
            std::memcpy(dst, data[0], (size_t)frames * sizeof(float));
        } else {
            for (AVAudioFrameCount i = 0; i < frames; ++i) {
                float mixed = 0;
                for (AVAudioChannelCount c = 0; c < channels; ++c) {
                    mixed += data[c][i];
                }
                dst[i] = mixed / (float)channels;
            }
        }
        for (AVAudioFrameCount i = 0; i < frames; ++i) {
            sum += (double)dst[i] * (double)dst[i];
        }
    }
    const float rms = (float)std::sqrt(sum / (double)frames);
    _level.store(rms);
}

- (void)stopAudioEngine {
    if (_audio == nil) {
        return;
    }
    AVAudioInputNode *input = _audio.inputNode;
    [_audio stop];
    @try {
        [input removeTapOnBus:0];
    } @catch (NSException *exception) {
        (void)exception;
    }
}

- (void)stopCaptureDiscard {
    {
        std::lock_guard<std::mutex> lock(_sampleMu);
        _capturing = false;
        _samples.clear();
    }
    _level.store(0.0f);
    [self stopAudioEngine];
}

- (void)pasteText:(NSString *)text {
    if (text.length == 0) {
        return;
    }
    NSPasteboard *pasteboard = [NSPasteboard generalPasteboard];
    NSMutableArray<NSPasteboardItem *> *saved = [NSMutableArray array];
    for (NSPasteboardItem *item in pasteboard.pasteboardItems) {
        NSPasteboardItem *copy = [[NSPasteboardItem alloc] init];
        BOOL any = NO;
        for (NSPasteboardType type in item.types) {
            NSData *data = [item dataForType:type];
            if (data == nil) {
                continue;
            }
            [copy setData:data forType:type];
            any = YES;
        }
        if (any) {
            [saved addObject:copy];
        }
    }

    const NSInteger changeCount = pasteboard.changeCount;
    [pasteboard clearContents];
    [pasteboard setString:text forType:NSPasteboardTypeString];

    CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
    CGEventRef down = CGEventCreateKeyboardEvent(source, kKeyV, true);
    CGEventRef up = CGEventCreateKeyboardEvent(source, kKeyV, false);
    CGEventSetFlags(down, kCGEventFlagMaskCommand);
    CGEventSetFlags(up, kCGEventFlagMaskCommand);
    CGEventPost(kCGHIDEventTap, down);
    CGEventPost(kCGHIDEventTap, up);
    CFRelease(down);
    CFRelease(up);
    if (source != nullptr) {
        CFRelease(source);
    }

    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(0.4 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
        if (pasteboard.changeCount != changeCount + 1) {
            return;
        }
        [pasteboard clearContents];
        if (saved.count > 0) {
            [pasteboard writeObjects:saved];
        }
    });
}

- (void)syncUI {
    const DictatePhase phase = _machine.phase;
    const BOOL visible = phase != DictatePhase::Idle;
    _pill.processing = phase == DictatePhase::Processing;
    _pill.showStop = phase == DictatePhase::HandsFree;
    _panel.ignoresMouseEvents = phase != DictatePhase::HandsFree;

    if (!visible) {
        if (_panel.isVisible) {
            [_panel orderOut:nil];
        }
        [self stopUITimer];
        return;
    }
    if (!_panel.isVisible) {
        [self positionPanel];
        [_panel orderFrontRegardless];
    }
    [self startUITimer];
    [_pill pushLevel:_level.load()];
}

- (void)positionPanel {
    const NSPoint mouse = [NSEvent mouseLocation];
    NSScreen *screen = [NSScreen mainScreen];
    for (NSScreen *candidate in [NSScreen screens]) {
        if (NSPointInRect(mouse, candidate.frame)) {
            screen = candidate;
            break;
        }
    }
    if (screen == nil) {
        return;
    }
    const NSRect visible = screen.visibleFrame;
    NSRect frame = _panel.frame;
    frame.origin.x = NSMidX(visible) - NSWidth(frame) / 2.0;
    frame.origin.y = NSMinY(visible) + 24.0;
    [_panel setFrame:frame display:YES];
}

- (void)startUITimer {
    if (_uiTimer != nil) {
        return;
    }
    _uiTimer = [NSTimer timerWithTimeInterval:1.0 / 30.0
                                       repeats:YES
                                         block:^(NSTimer *timer) {
                                             (void)timer;
                                             [self->_pill pushLevel:self->_level.load()];
                                         }];
    [[NSRunLoop mainRunLoop] addTimer:_uiTimer forMode:NSRunLoopCommonModes];
}

- (void)stopUITimer {
    [_uiTimer invalidate];
    _uiTimer = nil;
}

- (void)menuWillOpen:(NSMenu *)menu {
    [SmartRewrite warm];
    [self rebuildMenu:menu];
}

- (void)rebuildMenu:(NSMenu *)menu {
    [menu removeAllItems];

    NSMenuItem *hold = [[NSMenuItem alloc] initWithTitle:@"Hold Fn to dictate" action:nil keyEquivalent:@""];
    hold.enabled = NO;
    [menu addItem:hold];
    NSMenuItem *hands = [[NSMenuItem alloc] initWithTitle:@"Double-tap Fn for hands-free" action:nil keyEquivalent:@""];
    hands.enabled = NO;
    [menu addItem:hands];
    NSMenuItem *esc = [[NSMenuItem alloc] initWithTitle:@"Esc cancels" action:nil keyEquivalent:@""];
    esc.enabled = NO;
    [menu addItem:esc];
    [menu addItem:[NSMenuItem separatorItem]];

    NSString *modelTitle = @"Model: loading";
    if (_engine.loadError.length > 0) {
        modelTitle = _engine.loadError;
    } else if (_engine.ready) {
        modelTitle = @"Model: ggml-base.en";
    }
    NSMenuItem *modelItem = [[NSMenuItem alloc] initWithTitle:modelTitle action:nil keyEquivalent:@""];
    modelItem.enabled = NO;
    [menu addItem:modelItem];
    NSMenuItem *smartItem = [[NSMenuItem alloc] initWithTitle:[SmartRewrite statusTitle] action:nil keyEquivalent:@""];
    smartItem.enabled = NO;
    [menu addItem:smartItem];
    if (![SmartRewrite isConfigured]) {
        NSString *keyTitle = [NSString stringWithFormat:@"Key: %@", [SmartRewrite keyFileDisplay]];
        NSMenuItem *keyItem = [[NSMenuItem alloc] initWithTitle:keyTitle action:nil keyEquivalent:@""];
        keyItem.enabled = NO;
        [menu addItem:keyItem];
    }

    [self addPermissionItemToMenu:menu title:[self microphoneTitle] settings:@"Privacy_Microphone" granted:[self microphoneGranted]];
    [self addPermissionItemToMenu:menu
                            title:[self inputMonitoringTitle]
                         settings:@"Privacy_ListenEvent"
                          granted:CGPreflightListenEventAccess()];
    [self addPermissionItemToMenu:menu title:[self accessibilityTitle] settings:@"Privacy_Accessibility" granted:AXIsProcessTrusted()];

    [menu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *quit = [[NSMenuItem alloc] initWithTitle:@"Quit" action:@selector(terminate:) keyEquivalent:@"q"];
    quit.target = NSApp;
    [menu addItem:quit];
}

- (void)addPermissionItemToMenu:(NSMenu *)menu title:(NSString *)title settings:(NSString *)anchor granted:(BOOL)granted {
    NSMenuItem *item = [[NSMenuItem alloc] initWithTitle:title action:(granted ? nil : @selector(openPrivacy:)) keyEquivalent:@""];
    item.target = granted ? nil : self;
    item.representedObject = anchor;
    item.enabled = !granted;
    [menu addItem:item];
}

- (BOOL)microphoneGranted {
    return [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio] == AVAuthorizationStatusAuthorized;
}

- (NSString *)microphoneTitle {
    switch ([AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio]) {
        case AVAuthorizationStatusAuthorized:
            return @"Microphone: granted";
        case AVAuthorizationStatusDenied:
            return @"Microphone: missing";
        case AVAuthorizationStatusRestricted:
            return @"Microphone: restricted";
        default:
            return @"Microphone: missing";
    }
}

- (NSString *)inputMonitoringTitle {
    return CGPreflightListenEventAccess() ? @"Input Monitoring: granted" : @"Input Monitoring: missing";
}

- (NSString *)accessibilityTitle {
    return AXIsProcessTrusted() ? @"Accessibility: granted" : @"Accessibility: missing";
}

- (void)openPrivacy:(NSMenuItem *)item {
    NSString *anchor = item.representedObject;
    if (![anchor isKindOfClass:[NSString class]]) {
        return;
    }
    NSString *urlString = [NSString stringWithFormat:@"x-apple.systempreferences:com.apple.preference.security?%@", anchor];
    NSURL *url = [NSURL URLWithString:urlString];
    if (url != nil) {
        [[NSWorkspace sharedWorkspace] openURL:url];
    }
}

@end

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--self-test") == 0) {
                const int machine = DictateMachineSelfTest();
                const int format = DictationFormatSelfTest();
                const int smart = SmartRewriteSelfTest();
                return (machine != 0 || format != 0 || smart != 0) ? 1 : 0;
            }
        }

        NSApplication *app = [NSApplication sharedApplication];
        // NSApplication.delegate is not retained.
        static AppController *controller = nil;
        controller = [[AppController alloc] initWithModelPath:ResolveModelPath(argc, argv)];
        app.delegate = controller;
        [app run];
    }
    return 0;
}
