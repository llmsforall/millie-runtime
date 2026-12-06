#import <Foundation/Foundation.h>

@interface MillieFlashSession : NSObject
- (instancetype)initWithPath:(NSString *)firstShard profile:(NSURL *)profile cache:(NSURL *)cache;
- (instancetype)initWithPath:(NSString *)firstShard profile:(NSURL *)profile cache:(NSURL *)cache hyperconnectionPrecision:(NSString *)precision;
- (NSString *)hyperconnectionPrecision;
- (NSArray<NSNumber *> *)tokenize:(NSString *)text;
- (NSUInteger)promptLength:(NSDictionary *)request;
- (NSDictionary *)reply:(NSDictionary *)request delta:(void (^)(NSString *))emit;
- (NSDictionary *)prepareSystemPrompt:(NSDictionary *)request;
- (NSDictionary *)prepareConversation:(NSDictionary *)request;
- (BOOL)hasConversation:(NSString *)conversation;
- (void)discardConversation:(NSString *)conversation;
- (void)discardSystemPrompt;
- (void)cancel;
@end
