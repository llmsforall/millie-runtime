#import <Foundation/Foundation.h>
#import <TargetConditionals.h>

@interface MillieFlashSession : NSObject
- (instancetype)initWithPath:(NSString *)firstShard profile:(NSURL *)profile cache:(NSURL *)cache;
- (instancetype)initWithPath:(NSString *)firstShard profile:(NSURL *)profile cache:(NSURL *)cache hyperconnectionPrecision:(NSString *)precision;
- (instancetype)initWithPath:(NSString *)firstShard profile:(NSURL *)profile cache:(NSURL *)cache
    hyperconnectionPrecision:(NSString *)precision draftModel:(NSURL *)draftModel;
- (NSString *)hyperconnectionPrecision;
- (NSArray<NSNumber *> *)tokenize:(NSString *)text;
- (NSUInteger)promptLength:(NSDictionary *)request;
#if defined(MILLIE_FLASH_VISION)
- (void)loadVisionProjector:(NSString *)path;
- (void)setVisionProjectorPath:(NSString *)path;
- (NSDictionary *)prepareVisionInput:(NSDictionary *)request;
#endif
- (NSDictionary *)reply:(NSDictionary *)request delta:(void (^)(NSString *))emit;
- (NSDictionary *)prepareSystemPrompt:(NSDictionary *)request;
- (NSDictionary *)prepareConversation:(NSDictionary *)request;
- (BOOL)hasConversation:(NSString *)conversation;
- (void)discardConversation:(NSString *)conversation;
- (void)discardSystemPrompt;
- (void)cancel;
@end
