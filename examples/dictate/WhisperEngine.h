#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Loads one whisper.cpp model and transcribes 16 kHz mono float PCM on a serial queue.
@interface WhisperEngine : NSObject

@property (nonatomic, readonly, getter=isReady) BOOL ready;
@property (nonatomic, readonly, copy, nullable) NSString *loadError;

- (instancetype)initWithModelPath:(NSString *)path;

/// `pcm` is little-endian float samples at WHISPER_SAMPLE_RATE. Completion is on the main queue.
/// The text is nil when the model is unavailable, inference fails, or the transcript is blank.
- (void)transcribePCM:(NSData *)pcm completion:(void (^)(NSString *_Nullable text))completion;

@end

NS_ASSUME_NONNULL_END
