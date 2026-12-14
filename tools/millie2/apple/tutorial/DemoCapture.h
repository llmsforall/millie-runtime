#import <UIKit/UIKit.h>

@interface DemoCapture : NSObject
- (instancetype)initWithView:(UIView *)view output:(NSURL *)output;
- (void)finish:(void (^)(NSError *))completion;
@end
