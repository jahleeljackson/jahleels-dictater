#import "WhisperEngine.h"

#include "whisper.h"

#include <algorithm>
#include <string>
#include <thread>

@implementation WhisperEngine {
    dispatch_queue_t _queue;
    NSString *_modelPath;
    whisper_context *_ctx;
    BOOL _ready;
    NSString *_loadError;
}

- (instancetype)initWithModelPath:(NSString *)path {
    self = [super init];
    if (self == nil) {
        return nil;
    }
    _modelPath = [path copy];
    _queue = dispatch_queue_create("org.ggml.whisper.dictate", DISPATCH_QUEUE_SERIAL);
    dispatch_async(_queue, ^{
        [self loadModel];
    });
    return self;
}

- (void)dealloc {
    if (_queue == nullptr) {
        return;
    }
    dispatch_sync(_queue, ^{
        if (self->_ctx != nullptr) {
            whisper_free(self->_ctx);
            self->_ctx = nullptr;
        }
    });
}

- (BOOL)isReady {
    return _ready;
}

- (NSString *)loadError {
    return _loadError;
}

- (void)loadModel {
    if (![[NSFileManager defaultManager] fileExistsAtPath:_modelPath]) {
        NSString *message = [NSString stringWithFormat:@"Model not found: %@", _modelPath];
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_loadError = message;
        });
        NSLog(@"%@", message);
        return;
    }

    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = true;
    whisper_context *ctx = whisper_init_from_file_with_params(_modelPath.UTF8String, cparams);
    if (ctx == nullptr) {
        NSString *message = [NSString stringWithFormat:@"Failed to load model: %@", _modelPath];
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_loadError = message;
        });
        NSLog(@"%@", message);
        return;
    }

    _ctx = ctx;
    dispatch_async(dispatch_get_main_queue(), ^{
        self->_ready = YES;
        self->_loadError = nil;
        NSLog(@"Dictate loaded %@", self->_modelPath);
    });
}

- (void)transcribePCM:(NSData *)pcm completion:(void (^)(NSString *_Nullable))completion {
    if (completion == nil) {
        return;
    }
    NSData *data = [pcm copy] ?: [NSData data];
    dispatch_async(_queue, ^{
        NSString *text = [self transcribeSync:data];
        dispatch_async(dispatch_get_main_queue(), ^{
            completion(text);
        });
    });
}

- (NSString *)transcribeSync:(NSData *)pcm {
    if (_ctx == nullptr) {
        return nil;
    }
    if (pcm.length < sizeof(float) || (pcm.length % sizeof(float)) != 0) {
        return nil;
    }

    const int nSamples = (int)(pcm.length / sizeof(float));
    // A tap that never captured a real phrase should not run the model.
    if (nSamples < WHISPER_SAMPLE_RATE / 10) {
        return nil;
    }

    unsigned cores = std::thread::hardware_concurrency();
    if (cores == 0) {
        cores = 4;
    }
    const int threads = (int)std::min(8u, cores);

    whisper_full_params params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    params.n_threads = threads;
    params.language = "en";
    params.translate = false;
    params.no_context = true;
    params.no_timestamps = true;
    params.single_segment = false;
    params.print_special = false;
    params.print_progress = false;
    params.print_realtime = false;
    params.print_timestamps = false;
    params.suppress_blank = true;
    params.suppress_nst = true;

    const float *samples = (const float *)pcm.bytes;
    if (whisper_full(_ctx, params, samples, nSamples) != 0) {
        NSLog(@"whisper_full failed");
        return nil;
    }

    std::string joined;
    const int nSegments = whisper_full_n_segments(_ctx);
    for (int i = 0; i < nSegments; ++i) {
        const char *segment = whisper_full_get_segment_text(_ctx, i);
        if (segment != nullptr) {
            joined += segment;
        }
    }

    NSString *raw = [NSString stringWithUTF8String:joined.c_str()];
    if (raw == nil) {
        return nil;
    }
    NSString *trimmed = [raw stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (trimmed.length == 0) {
        return nil;
    }
    // Bracketed non-speech markers such as [BLANK_AUDIO] are not dictation.
    if ([trimmed hasPrefix:@"["] && [trimmed hasSuffix:@"]"]) {
        return nil;
    }
    return trimmed;
}

@end
