#import <UIKit/UIKit.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include <cstring>
#include "Generate.hpp"

static std::filesystem::path documentsPath() {
    return std::filesystem::path(NSHomeDirectory().UTF8String) / "Documents";
}

static nm::J smokeRequest() {
    const auto path = documentsPath() / "millie-request.json";
    return std::filesystem::exists(path) ? nm::json(path.string()) : nm::J::object();
}

static NSString *modelBookmarkKey(const nm::J &request) {
    const auto quant = request.value("quant", std::string("q3"));
    return [@"millie.model-bookmark." stringByAppendingString:@(quant.c_str())];
}

@interface MillieSmokeApp : UIResponder <UIApplicationDelegate>
@end

@implementation MillieSmokeApp

- (void)applicationDidReceiveMemoryWarning:(UIApplication *)application {
    nm::memoryPressure = true;
}

@end

@interface MillieSmokeScene : UIResponder <UIWindowSceneDelegate, UIDocumentPickerDelegate>
@property(nonatomic, strong) UIWindow *window;
@property(nonatomic, strong) UITextView *output;
@property(nonatomic, strong) UIButton *selectModelButton;
@property(nonatomic, strong) UIButton *runSavedModelButton;
- (void)runModelAtURL:(NSURL *)modelURL external:(BOOL)external;
- (void)runSavedModel;
@end

@implementation MillieSmokeScene

- (void)scene:(UIScene *)scene
    willConnectToSession:(UISceneSession *)session
    options:(UISceneConnectionOptions *)options {
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    UIViewController *controller = [UIViewController new];
    controller.view.backgroundColor = UIColor.systemBackgroundColor;
    self.output = [UITextView new];
    self.output.editable = NO;
    self.output.text = @"Select a Millie 2 GGUF to run the smoke test.";
    self.selectModelButton = [UIButton buttonWithType:UIButtonTypeSystem];
    [self.selectModelButton setTitle:@"Choose GGUF…" forState:UIControlStateNormal];
    [self.selectModelButton addTarget:self action:@selector(selectModel) forControlEvents:UIControlEventTouchUpInside];
    self.runSavedModelButton = [UIButton buttonWithType:UIButtonTypeSystem];
    [self.runSavedModelButton setTitle:@"Run saved model" forState:UIControlStateNormal];
    [self.runSavedModelButton addTarget:self action:@selector(runSavedModel)
                        forControlEvents:UIControlEventTouchUpInside];

    UIStackView *stack = [[UIStackView alloc]
        initWithArrangedSubviews:@[self.runSavedModelButton, self.selectModelButton, self.output]];
    stack.axis = UILayoutConstraintAxisVertical;
    stack.translatesAutoresizingMaskIntoConstraints = NO;
    [controller.view addSubview:stack];
    UILayoutGuide *area = controller.view.safeAreaLayoutGuide;
    [NSLayoutConstraint activateConstraints:@[
        [stack.leadingAnchor constraintEqualToAnchor:area.leadingAnchor constant:16],
        [stack.trailingAnchor constraintEqualToAnchor:area.trailingAnchor constant:-16],
        [stack.topAnchor constraintEqualToAnchor:area.topAnchor],
        [stack.bottomAnchor constraintEqualToAnchor:area.bottomAnchor],
    ]];
    self.window.rootViewController = controller;
    [self.window makeKeyAndVisible];

    NSString *modelPath = [NSHomeDirectory() stringByAppendingPathComponent:@"Documents/model.gguf"];
    if ([NSFileManager.defaultManager fileExistsAtPath:modelPath]) {
        [self runModelAtURL:[NSURL fileURLWithPath:modelPath] external:NO];
        return;
    }
    try {
        if (smokeRequest().value("run_saved_model", false)) {
            [self runSavedModel];
        }
    } catch (const std::exception &error) {
        self.output.text = @(error.what());
    }
}

- (void)selectModel {
    UTType *gguf = [UTType typeWithFilenameExtension:@"gguf"];
    UIDocumentPickerViewController *picker =
        [[UIDocumentPickerViewController alloc] initForOpeningContentTypes:@[gguf ?: UTTypeData] asCopy:NO];
    picker.delegate = self;
    [self.window.rootViewController presentViewController:picker animated:YES completion:nil];
}

- (void)documentPicker:(UIDocumentPickerViewController *)controller didPickDocumentsAtURLs:(NSArray<NSURL *> *)urls {
    if (urls.firstObject) {
        [self runModelAtURL:urls.firstObject external:YES];
    }
}

- (void)runSavedModel {
    try {
        NSData *bookmark = [NSUserDefaults.standardUserDefaults dataForKey:modelBookmarkKey(smokeRequest())];
        NSURL *url = bookmark
            ? [NSURL URLByResolvingBookmarkData:bookmark
                                        options:NSURLBookmarkResolutionWithoutUI
                                  relativeToURL:nil
                            bookmarkDataIsStale:nullptr
                                          error:nil]
            : nil;
        if (url) {
            [self runModelAtURL:url external:YES];
        } else {
            self.output.text = @"Choose the GGUF once to save access for future runs.";
        }
    } catch (const std::exception &error) {
        self.output.text = @(error.what());
    }
}

- (void)runModelAtURL:(NSURL *)modelURL external:(BOOL)external {
    self.selectModelButton.enabled = NO;
    self.runSavedModelButton.enabled = NO;
    self.output.text = @"Running Millie 2";
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            const auto documents = documentsPath();
            std::filesystem::path resources = NSBundle.mainBundle.resourcePath.UTF8String;
            const BOOL accessing = external && [modelURL startAccessingSecurityScopedResource];
            __block nm::J result;
            try {
                std::filesystem::create_directories(documents);
                if (external && !accessing) {
                    throw std::runtime_error("File access expired. Choose the GGUF again.");
                }
                auto request = smokeRequest();
#if !MILLIE_IOS_INCREASED_MEMORY
                if (!request.contains("resident_experts") && !request.value("stream_attention", false)) {
                    request["resident_experts"] = 16;
                }
#endif
                NSString *progressPath = [NSString stringWithUTF8String:(documents / "millie-smoke.json").c_str()];
                void (^generate)(NSURL *) = ^(NSURL *readURL) {
                    bool saved = false;
                    try {
                        result = millie_apple::generate(readURL.fileSystemRepresentation, resources,
                            documents / "streaming", request, [&](const char *phase) {
                                NSString *status = [NSString stringWithFormat:
                                    @"{\"complete\":false,\"phase\":\"%s\"}", phase];
                                [status writeToFile:progressPath atomically:YES encoding:NSUTF8StringEncoding error:nil];
                                // The header has passed validation before the model is allocated.
                                if (accessing && std::strcmp(phase, "allocating_model") == 0) {
                                    NSData *bookmark = [modelURL bookmarkDataWithOptions:NSURLBookmarkCreationMinimalBookmark
                                        includingResourceValuesForKeys:nil relativeToURL:nil error:nil];
                                    if (bookmark) {
                                        [NSUserDefaults.standardUserDefaults setObject:bookmark forKey:modelBookmarkKey(request)];
                                        saved = true;
                                    }
                                }
                            });
                    } catch (const std::exception &error) {
                        result = {{"complete", false}, {"error", error.what()}};
                    }
                    if (accessing) {
                        result["file_access_saved"] = saved;
                    }
                };
                if (accessing) {
                    NSError *coordinationError = nil;
                    NSFileCoordinator *coordinator = [[NSFileCoordinator alloc] initWithFilePresenter:nil];
                    [coordinator coordinateReadingItemAtURL:modelURL options:NSFileCoordinatorReadingWithoutChanges
                                                      error:&coordinationError byAccessor:generate];
                    if (coordinationError) {
                        throw std::runtime_error(coordinationError.localizedDescription.UTF8String);
                    }
                } else {
                    generate(modelURL);
                }
            } catch (const std::exception &error) {
                result = {{"complete", false}, {"error", error.what()}};
            }
            if (accessing) {
                [modelURL stopAccessingSecurityScopedResource];
            }
            const auto text = result.dump(2);
            NSString *display = [NSString stringWithUTF8String:text.c_str()];
            NSString *reportPath = [NSString stringWithUTF8String:
                (documents / "millie-smoke.json").c_str()];
            [display writeToFile:reportPath atomically:YES encoding:NSUTF8StringEncoding error:nil];
            dispatch_async(dispatch_get_main_queue(), ^{
                self.output.text = display;
                self.selectModelButton.enabled = YES;
                self.runSavedModelButton.enabled = YES;
            });
        }
    });
}
@end

int main(int argc, char **argv) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass(MillieSmokeApp.class));
    }
}
