#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Paste is due this many seconds after the user stops speaking. Local
/// transcription spends part of it; the remote rewrite gets the rest.
extern const NSTimeInterval kSmartRewriteBudgetSeconds;

/// Skip the network when less than this much of the budget remains.
extern const NSTimeInterval kSmartRewriteMinimumAttemptSeconds;

/// Rewrites a raw transcript with a remote instruct model. Whisper-style
/// transcription models only write down the words, so the editor is a short
/// text call instead of another audio upload.
@interface SmartRewrite : NSObject

+ (BOOL)isConfigured;
+ (NSString *)statusTitle;
+ (NSString *)keyFilePath;
+ (NSString *)keyFileDisplay;

/// Opens the TLS connection and checks the key. Safe to call more than once.
+ (void)warm;

/// Completion is on the main queue. The string is nil when smart formatting is
/// not configured, the deadline passes, or the reply is not usable paste text.
+ (void)rewriteText:(NSString *)text
             budget:(NSTimeInterval)budget
         completion:(void (^)(NSString *_Nullable rewritten))completion;

@end

/// 0 when the request builder and response parser pass.
int SmartRewriteSelfTest(void);

NS_ASSUME_NONNULL_END
