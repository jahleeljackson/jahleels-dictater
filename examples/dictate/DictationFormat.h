#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Turns a raw transcript into the text that should be pasted.
/// Spoken lists become bullets or a numbered list, and a self-correction
/// ("I mean", "that's a mistake", "scratch that") keeps the revised phrase.
NSString *FormatDictation(NSString *text);

/// 0 when the formatter examples pass.
int DictationFormatSelfTest(void);

NS_ASSUME_NONNULL_END
