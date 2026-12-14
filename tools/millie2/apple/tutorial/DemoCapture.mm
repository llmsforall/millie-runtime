#import "DemoCapture.h"
#import <AVFoundation/AVFoundation.h>

@implementation DemoCapture {
    __weak UIView *_view;
    AVAssetWriter *_writer;
    AVAssetWriterInput *_input;
    AVAssetWriterInputPixelBufferAdaptor *_frames;
    UIGraphicsImageRenderer *_renderer;
    NSTimer *_timer;
    NSTimeInterval _start;
    size_t _width, _height;
}

- (instancetype)initWithView:(UIView *)view output:(NSURL *)output {
    if (!(self = [super init])) return nil;
    _view = view;
    _width = (size_t)view.bounds.size.width & ~size_t(1);
    _height = (size_t)view.bounds.size.height & ~size_t(1);
    if (!_width || !_height) return nil;
    auto format = [UIGraphicsImageRendererFormat defaultFormat];
    format.scale = 1;
    format.opaque = YES;
    _renderer = [[UIGraphicsImageRenderer alloc] initWithSize:CGSizeMake(_width,_height) format:format];
    _writer = [[AVAssetWriter alloc] initWithURL:output fileType:AVFileTypeMPEG4 error:nil];
    _input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:@{
        AVVideoCodecKey:AVVideoCodecTypeH264, AVVideoWidthKey:@(_width), AVVideoHeightKey:@(_height)}];
    _input.expectsMediaDataInRealTime = YES;
    _frames = [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:_input
        sourcePixelBufferAttributes:@{(__bridge NSString *)kCVPixelBufferPixelFormatTypeKey:@(kCVPixelFormatType_32BGRA),
            (__bridge NSString *)kCVPixelBufferWidthKey:@(_width),(__bridge NSString *)kCVPixelBufferHeightKey:@(_height)}];
    if (!_writer || ![_writer canAddInput:_input]) return nil;
    [_writer addInput:_input];
    if (![_writer startWriting]) return nil;
    [_writer startSessionAtSourceTime:kCMTimeZero];
    _start = NSProcessInfo.processInfo.systemUptime;
    __weak DemoCapture *weakSelf = self;
    _timer = [NSTimer scheduledTimerWithTimeInterval:0.15 repeats:YES block:^(__unused NSTimer *timer) {
        [weakSelf capture];
    }];
    [self capture];
    return self;
}

- (void)capture {
    UIView *view = _view;
    CVPixelBufferPoolRef pool = _frames.pixelBufferPool;
    if (!view.window || !_input.readyForMoreMediaData || !pool) return;
    @autoreleasepool {
        UIImage *image = [_renderer imageWithActions:^(__unused UIGraphicsImageRendererContext *context) {
            [view drawViewHierarchyInRect:CGRectMake(0,0,_width,_height) afterScreenUpdates:NO];
        }];
        CVPixelBufferRef buffer = nullptr;
        if (CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault,pool,&buffer) != kCVReturnSuccess) return;
        CVPixelBufferLockBaseAddress(buffer,0);
        CGColorSpaceRef space = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(CVPixelBufferGetBaseAddress(buffer),_width,_height,8,
            CVPixelBufferGetBytesPerRow(buffer),space,kCGImageAlphaPremultipliedFirst|kCGBitmapByteOrder32Little);
        CGColorSpaceRelease(space);
        if (ctx) {
            CGContextDrawImage(ctx,CGRectMake(0,0,_width,_height),image.CGImage);
            CGContextRelease(ctx);
        }
        CVPixelBufferUnlockBaseAddress(buffer,0);
        if (ctx) [_frames appendPixelBuffer:buffer withPresentationTime:CMTimeMakeWithSeconds(
            NSProcessInfo.processInfo.systemUptime-_start,600)];
        CVPixelBufferRelease(buffer);
    }
}

- (void)finish:(void (^)(NSError *))completion {
    [_timer invalidate];
    [_input markAsFinished];
    [_writer finishWritingWithCompletionHandler:^{ completion(self->_writer.error); }];
}
@end
