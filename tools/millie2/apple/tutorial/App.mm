#import <UIKit/UIKit.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <CommonCrypto/CommonDigest.h>
#include "Host.hpp"
#include "../flash/ModelStorage.hpp"
#include <chrono>
#include <regex>
#include <set>
#include <sys/stat.h>
#if defined(MILLIE_IOS_TUTORIAL_SMOKE)
#import "DemoCapture.h"
#include <sys/clonefile.h>
#endif

using tutorial::Json;
namespace fs = std::filesystem;

static NSString *text(const std::string &s) { return @(s.c_str()); }
static UIButton *button(NSString *title, id target, SEL action) {
    auto item = [UIButton buttonWithType:UIButtonTypeSystem];
    [item setTitle:title forState:UIControlStateNormal];
    [item addTarget:target action:action forControlEvents:UIControlEventTouchUpInside];
    return item;
}

static NSAttributedString *transcriptText(NSString *value, UIFont *font) {
    return [[NSAttributedString alloc] initWithString:value ?: @"" attributes:
        @{NSFontAttributeName:font, NSForegroundColorAttributeName:UIColor.labelColor}];
}

static NSAttributedString *formatReply(NSString *reply) {
    auto output=[NSMutableAttributedString new];
    UIFont *body=[UIFont preferredFontForTextStyle:UIFontTextStyleBody];
    UIFont *mono=[UIFont monospacedSystemFontOfSize:body.pointSize*0.91 weight:UIFontWeightRegular];
    auto options=[NSAttributedStringMarkdownParsingOptions new];
    options.interpretedSyntax=NSAttributedStringMarkdownInterpretedSyntaxInlineOnlyPreservingWhitespace;
    BOOL inCode=NO;
    NSArray<NSString *> *lines=[reply componentsSeparatedByString:@"\n"];
    for(NSUInteger index=0;index<lines.count;++index){
        NSString *line=lines[index];
        if([line hasPrefix:@"```"]){
            inCode=!inCode;
            continue;
        }
        UIFont *font=inCode ? mono : body;
        if(!inCode){
            NSUInteger heading=[line rangeOfString:@" "].location;
            if(heading>0 && heading<=6 &&
               [[line substringToIndex:heading] stringByTrimmingCharactersInSet:[NSCharacterSet characterSetWithCharactersInString:@"#"]].length==0){
                line=[line substringFromIndex:heading+1];
                font=[UIFont preferredFontForTextStyle:heading==1 ? UIFontTextStyleTitle3 : UIFontTextStyleHeadline];
            }
        }
        if(inCode){
            [output appendAttributedString:transcriptText(line,mono)];
        }else{
            auto parsed=[[NSAttributedString alloc] initWithMarkdownString:line options:options baseURL:nil error:nil];
            if(!parsed)parsed=transcriptText(line,font);
            auto styled=[parsed mutableCopy];
            [parsed enumerateAttribute:NSInlinePresentationIntentAttributeName inRange:NSMakeRange(0,parsed.length)
                options:0 usingBlock:^(id value,NSRange range,BOOL *stop){
                    const auto intent=(NSInlinePresentationIntent)[value unsignedIntegerValue];
                    UIFontDescriptorSymbolicTraits traits=font.fontDescriptor.symbolicTraits;
                    if(intent&NSInlinePresentationIntentStronglyEmphasized)traits|=UIFontDescriptorTraitBold;
                    if(intent&NSInlinePresentationIntentEmphasized)traits|=UIFontDescriptorTraitItalic;
                    auto descriptor=[font.fontDescriptor fontDescriptorWithSymbolicTraits:traits];
                    UIFont *style=intent&NSInlinePresentationIntentCode ? mono :
                        (descriptor ? [UIFont fontWithDescriptor:descriptor size:font.pointSize] : font);
                    [styled addAttributes:@{NSFontAttributeName:style,
                        NSForegroundColorAttributeName:UIColor.labelColor} range:range];
                }];
            [output appendAttributedString:styled];
        }
        if(index+1<lines.count)[output appendAttributedString:transcriptText(@"\n",font)];
    }
    return output;
}

static tutorial::Host &host() {
    static tutorial::Host instance;
    return instance;
}

using millie2::flash::hexDigest;
using millie2::flash::fileSha256;

static Json receipt(const fs::path &file, const std::string &digest) {
    struct stat st{};
    if (lstat(file.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return nullptr;
    return {{"sha256",digest},{"bytes",st.st_size},{"device",st.st_dev},{"inode",st.st_ino},
            {"mtime",st.st_mtimespec.tv_sec},{"mtime_ns",st.st_mtimespec.tv_nsec},
            {"ctime",st.st_ctimespec.tv_sec},{"ctime_ns",st.st_ctimespec.tv_nsec}};
}

static void validate(const Json &model) {
    static const std::regex repo("[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*");
    static const std::regex rev("[a-f0-9]{40}"), hash("[a-f0-9]{64}"), filename("[A-Za-z0-9][A-Za-z0-9_.-]*");
    if (!std::regex_match(model.at("repo").get<std::string>(), repo) ||
        !std::regex_match(model.at("revision").get<std::string>(), rev))
        throw std::invalid_argument("Expected an owner/model repo and a pinned Hugging Face revision");
    for (const auto &previous : model.value("previous_revisions", Json::array())) {
        if (!std::regex_match(previous.get<std::string>(), rev))
            throw std::invalid_argument("Invalid previous model revision");
    }
    const auto backend = model.at("backend").get<std::string>();
    if (backend != "q3" && backend != "ternary" && backend != "flash")
        throw std::invalid_argument("Unsupported iPhone runtime");
    std::set<std::string> names;
    for (const auto &file : model.at("files")) {
        const auto name = file.at("name").get<std::string>();
        if (!std::regex_match(name, filename) || !names.insert(name).second ||
            !file.at("bytes").is_number_unsigned() || file.at("bytes") == 0 ||
            !std::regex_match(file.at("sha256").get<std::string>(), hash))
            throw std::invalid_argument("Invalid model file manifest");
    }
    const auto entry = model.at("entry").get<std::string>();
    if (!names.count(entry)) throw std::invalid_argument("The model entry is missing");
    if (backend == "flash" && !millie2::flash::completeFlashShards(entry,names))
        throw std::invalid_argument("Incomplete Flash shard or router manifest");
    if (model.contains("draft") && (backend != "flash" ||
        model.at("draft") == model.at("entry") || !names.count(model.at("draft").get<std::string>())))
        throw std::invalid_argument("The Flash draft must be a pinned model file");
    if (model.contains("hyperconnections")) {
        const auto mode = model.at("hyperconnections").get<std::string>();
        if (backend != "flash" || (mode != "bf16" && mode != "q8"))
            throw std::invalid_argument("Unsupported Flash hyperconnection precision");
    }
}

static bool modelFilesPresent(const fs::path &directory, const Json &model) {
    for(const auto &file:model.at("files")){
        std::error_code error;
        if(fs::file_size(directory/file.at("name").get<std::string>(),error)!=file.at("bytes").get<uint64_t>() || error)
            return false;
    }
    return true;
}

static fs::path modelDirectory(const fs::path &models, const Json &model) {
    const auto repo = models / model.at("repo").get<std::string>();
    const auto current = repo / model.at("revision").get<std::string>();
    if (modelFilesPresent(current, model)) return current;
    for (const auto &revision : model.value("previous_revisions", Json::array())) {
        const auto previous = repo / revision.get<std::string>();
        if (modelFilesPresent(previous, model)) return previous;
    }
    return current;
}

static void prepareModelFiles(const Json &model, const fs::path &directory, const fs::path &receiptPath,
                              bool allowDownload, const std::function<void(NSString *)> &status) {
    fs::create_directories(receiptPath.parent_path());
    std::ifstream previous(receiptPath);
    Json verified = previous ? Json::parse(previous, nullptr, false) : Json::object();
    if (!verified.is_object()) verified = Json::object();
    const auto saveReceipt = [&](const std::string &name, const Json &state) {
        verified[name] = state;
        const auto serialized = verified.dump();
        auto data = [NSData dataWithBytes:serialized.data() length:serialized.size()];
        if (![data writeToURL:[NSURL fileURLWithPath:text(receiptPath.string())] options:NSDataWritingAtomic error:nil])
            throw std::runtime_error("Could not save model verification metadata");
    };
    for (const auto &file : model.at("files")) {
        const auto name = file.at("name").get<std::string>();
        const auto target = directory / name;
        const auto expected = file.at("bytes").get<uint64_t>();
        const auto digest = file.at("sha256").get<std::string>();
        if (fs::is_regular_file(target) && fs::file_size(target) == expected) {
            const auto state = receipt(target, digest);
            if (!state.is_null() && verified.contains(name) && verified[name] == state) continue;
            status(text("Verifying " + name));
            if (!state.is_null() && fileSha256(target) == digest && receipt(target, digest) == state) {
                saveReceipt(name,state);
                continue;
            }
        }
        if(!allowDownload)throw std::runtime_error("Could not verify existing model file " + name);
        if (fs::space(directory).available < expected) throw std::runtime_error("Not enough free storage for " + name);
        status(text("Downloading " + name));
        const auto url = "https://huggingface.co/" + model.at("repo").get<std::string>() + "/resolve/" +
            model.at("revision").get<std::string>() + "/" + name;
        const auto staged = directory / (name + "." + NSUUID.UUID.UUIDString.UTF8String + ".partial");
        NSString *destination = text(staged.string());
        __block NSError *failure = nil;
        auto done = dispatch_semaphore_create(0);
        auto task = [NSURLSession.sharedSession downloadTaskWithURL:[NSURL URLWithString:text(url)]
            completionHandler:^(NSURL *location, NSURLResponse *response, NSError *error) {
                if (error) failure = error;
                else if ([(NSHTTPURLResponse *)response statusCode] != 200 || !location)
                    failure = [NSError errorWithDomain:@"ModelDownload" code:1
                        userInfo:@{NSLocalizedDescriptionKey:@"Hugging Face did not return the model file."}];
                else [NSFileManager.defaultManager moveItemAtURL:location toURL:[NSURL fileURLWithPath:destination] error:&failure];
                dispatch_semaphore_signal(done);
            }];
        [task resume];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        try {
            if (failure) throw std::runtime_error(failure.localizedDescription.UTF8String);
            status(text("Verifying " + name));
            if (fs::file_size(staged) != expected || fileSha256(staged) != digest)
                throw std::runtime_error("File checksum or size mismatch: " + name);
            fs::rename(staged, target);
            saveReceipt(name,receipt(target,digest));
        } catch (...) {
            std::error_code error;
            fs::remove(staged, error);
            throw;
        }
    }
}

@interface TutorialView : UIViewController <UIDocumentPickerDelegate, UITextFieldDelegate>
@end

@implementation TutorialView {
    UILabel *_status, *_cacheInfo;
    UITextView *_transcript;
    UITextField *_prompt;
    UIButton *_modelButton, *_download, *_startExample, *_sendButton, *_more;
    UIStackView *_setup, *_composer;
    NSInteger _cachePolicy;
    dispatch_queue_t _worker;
    Json _models, _selected, _messages;
    fs::path _root, _sharedModels, _chatFile;
    NSString *_chat;
#if defined(MILLIE_IOS_TUTORIAL_SMOKE)
    NSString *_smokeRun, *_smokeReplyStatus;
    DemoCapture *_video;
    size_t _smokeCachedTokens;
    bool _smokeRecording, _smokeFDA, _smokeFinished, _smokeFollowup;
#endif
    std::atomic_bool _indexStop;
    bool _busy, _loaded, _generating, _indexing, _importingDocument;
}

- (void)viewDidLoad {
    [super viewDidLoad];
    self.view.backgroundColor = UIColor.systemGroupedBackgroundColor;
    self.view.tintColor = [UIColor colorWithDynamicProvider:^UIColor *(UITraitCollection *traits) {
        return traits.userInterfaceStyle == UIUserInterfaceStyleDark ?
            [UIColor colorWithRed:0.46 green:0.86 blue:0.77 alpha:1] :
            [UIColor colorWithRed:0.04 green:0.42 blue:0.34 alpha:1];
    }];
    _worker = dispatch_queue_create("org.llmsforall.millie.example", DISPATCH_QUEUE_SERIAL);
    auto docs = [NSFileManager.defaultManager URLsForDirectory:NSDocumentDirectory inDomains:NSUserDomainMask].firstObject;
    _root = fs::path(docs.fileSystemRepresentation);
    if(NSURL *shared=millie2::flash::sharedModelsRoot())_sharedModels=fs::path(shared.fileSystemRepresentation);
    _chat = NSUUID.UUID.UUIDString;
    _messages = Json::array();
    _models = Json::parse(millie2::readText([NSBundle.mainBundle pathForResource:@"models" ofType:@"json"].fileSystemRepresentation));
    if (NSURL *release = [NSBundle.mainBundle URLForResource:@"flash-portable-model" withExtension:@"json"]) {
        auto model = Json::parse(millie2::readText(release.fileSystemRepresentation));
        validate(model);
        _models.insert(_models.begin(), std::move(model));
    }
    std::error_code catalogError;
    for (fs::directory_iterator it(_root / "Catalog", catalogError), end; !catalogError && it != end; it.increment(catalogError)) {
        try {
            auto model = Json::parse(millie2::readText(it->path()));
            validate(model);
            _models.push_back(std::move(model));
        } catch (const std::exception &) { }
    }

    auto title = [UILabel new];
    title.text = @"Millie";
    title.font = [UIFont preferredFontForTextStyle:UIFontTextStyleTitle1];
    title.adjustsFontForContentSizeCategory = YES;
    title.accessibilityTraits |= UIAccessibilityTraitHeader;
    _more = [UIButton buttonWithType:UIButtonTypeSystem];
    [_more setImage:[UIImage systemImageNamed:@"ellipsis.circle"] forState:UIControlStateNormal];
    _more.accessibilityLabel = @"More";
    _more.showsMenuAsPrimaryAction = YES;
    [_more.widthAnchor constraintEqualToConstant:44].active = YES;
    [_more.heightAnchor constraintGreaterThanOrEqualToConstant:44].active = YES;
    auto header = [[UIStackView alloc] initWithArrangedSubviews:@[title,_more]];
    header.alignment = UIStackViewAlignmentCenter;

    _modelButton = button(@"Choose model", self, @selector(choose));
    auto modelStyle = [UIButtonConfiguration tintedButtonConfiguration];
    modelStyle.image = [UIImage systemImageNamed:@"chevron.down"];
    modelStyle.imagePlacement = NSDirectionalRectEdgeTrailing;
    modelStyle.imagePadding = 8;
    modelStyle.cornerStyle = UIButtonConfigurationCornerStyleCapsule;
    _modelButton.configuration = modelStyle;
    _modelButton.contentHorizontalAlignment = UIControlContentHorizontalAlignmentLeading;

    _status = [UILabel new];
    _cacheInfo = [UILabel new];
    for (UILabel *label in @[_status,_cacheInfo]) {
        label.numberOfLines = 0;
        label.font = [UIFont preferredFontForTextStyle:UIFontTextStyleFootnote];
        label.adjustsFontForContentSizeCategory = YES;
        label.textColor = UIColor.secondaryLabelColor;
    }
    _cacheInfo.hidden = YES;

    auto setupTitle = [UILabel new];
    setupTitle.text = @"Chat on your iPhone";
    setupTitle.font = [UIFont preferredFontForTextStyle:UIFontTextStyleTitle2];
    setupTitle.adjustsFontForContentSizeCategory = YES;
    setupTitle.numberOfLines = 0;
    setupTitle.accessibilityTraits |= UIAccessibilityTraitHeader;
    auto setupCopy = [UILabel new];
    setupCopy.text = @"Install a model once, then chat on your device.";
    setupCopy.font = [UIFont preferredFontForTextStyle:UIFontTextStyleBody];
    setupCopy.adjustsFontForContentSizeCategory = YES;
    setupCopy.textColor = UIColor.secondaryLabelColor;
    setupCopy.numberOfLines = 0;
    _download = button(@"Download and load", self, @selector(install));
    auto downloadStyle = [UIButtonConfiguration filledButtonConfiguration];
    downloadStyle.title = @"Download and load";
    downloadStyle.image = [UIImage systemImageNamed:@"arrow.down.circle"];
    downloadStyle.imagePadding = 8;
    downloadStyle.cornerStyle = UIButtonConfigurationCornerStyleLarge;
    _download.configuration = downloadStyle;
    [_download.heightAnchor constraintGreaterThanOrEqualToConstant:48].active = YES;
    auto setupCard = [[UIStackView alloc] initWithArrangedSubviews:@[setupTitle,setupCopy,_download]];
    setupCard.axis = UILayoutConstraintAxisVertical;
    setupCard.spacing = 12;
    setupCard.backgroundColor = UIColor.secondarySystemGroupedBackgroundColor;
    setupCard.layer.cornerRadius = 20;
    setupCard.layoutMarginsRelativeArrangement = YES;
    setupCard.directionalLayoutMargins = NSDirectionalEdgeInsetsMake(20,20,20,20);
    _setup = [[UIStackView alloc] initWithArrangedSubviews:@[setupCard,[UIView new]]];
    _setup.axis = UILayoutConstraintAxisVertical;
    [_setup setContentHuggingPriority:UILayoutPriorityDefaultLow forAxis:UILayoutConstraintAxisVertical];

    _transcript = [UITextView new];
    _transcript.editable = NO;
    _transcript.font = [UIFont preferredFontForTextStyle:UIFontTextStyleBody];
    _transcript.adjustsFontForContentSizeCategory = YES;
    _transcript.textContainerInset = UIEdgeInsetsMake(16,14,16,14);
    _transcript.backgroundColor = UIColor.secondarySystemGroupedBackgroundColor;
    _transcript.layer.cornerRadius = 20;
    _transcript.accessibilityLabel = @"Conversation";
    [_transcript setContentHuggingPriority:UILayoutPriorityDefaultLow forAxis:UILayoutConstraintAxisVertical];
    [_transcript setContentCompressionResistancePriority:UILayoutPriorityDefaultLow forAxis:UILayoutConstraintAxisVertical];

    _startExample = button(@"Try an example prompt", self, @selector(examplePrompt));
    auto exampleStyle = [UIButtonConfiguration plainButtonConfiguration];
    exampleStyle.title = @"Try an example prompt";
    exampleStyle.image = [UIImage systemImageNamed:@"chevron.right"];
    exampleStyle.imagePlacement = NSDirectionalRectEdgeTrailing;
    exampleStyle.imagePadding = 8;
    _startExample.configuration = exampleStyle;
    _startExample.contentHorizontalAlignment = UIControlContentHorizontalAlignmentLeading;

    _prompt = [UITextField new];
    _prompt.placeholder = @"Ask Millie";
    _prompt.clearButtonMode = UITextFieldViewModeWhileEditing;
    _prompt.font = [UIFont preferredFontForTextStyle:UIFontTextStyleBody];
    _prompt.adjustsFontForContentSizeCategory = YES;
    _prompt.returnKeyType = UIReturnKeySend;
    _prompt.delegate = self;
    [_prompt addTarget:self action:@selector(updateComposer) forControlEvents:UIControlEventEditingChanged];
    _sendButton = [UIButton buttonWithType:UIButtonTypeSystem];
    [_sendButton addTarget:self action:@selector(performComposerAction) forControlEvents:UIControlEventTouchUpInside];
    [_sendButton.widthAnchor constraintEqualToConstant:44].active = YES;
    _composer = [[UIStackView alloc] initWithArrangedSubviews:@[_prompt,_sendButton]];
    _composer.alignment = UIStackViewAlignmentCenter;
    _composer.spacing = 10;
    _composer.backgroundColor = UIColor.secondarySystemGroupedBackgroundColor;
    _composer.layer.cornerRadius = 19;
    _composer.layoutMarginsRelativeArrangement = YES;
    _composer.directionalLayoutMargins = NSDirectionalEdgeInsetsMake(4,14,4,6);
    [_composer.heightAnchor constraintGreaterThanOrEqualToConstant:52].active = YES;

    auto stack = [[UIStackView alloc] initWithArrangedSubviews:@[
        header,_modelButton,_status,_setup,_startExample,_cacheInfo,_transcript,_composer]];
    stack.axis = UILayoutConstraintAxisVertical;
    stack.spacing = 10;
    stack.translatesAutoresizingMaskIntoConstraints = NO;
    [self.view addSubview:stack];
    auto safe = self.view.safeAreaLayoutGuide;
    [NSLayoutConstraint activateConstraints:@[
        [stack.leadingAnchor constraintEqualToAnchor:safe.leadingAnchor constant:16],
        [stack.trailingAnchor constraintEqualToAnchor:safe.trailingAnchor constant:-16],
        [stack.topAnchor constraintEqualToAnchor:safe.topAnchor constant:8],
        [stack.bottomAnchor constraintEqualToAnchor:self.view.keyboardLayoutGuide.topAnchor constant:-8]
    ]];
    self.view.keyboardLayoutGuide.followsUndockedKeyboard = NO;
    NSString *savedModel = [NSUserDefaults.standardUserDefaults stringForKey:@"tutorial.selectedModel"];
    const Json *initial = &_models.front();
    for (const auto &model : _models) {
        if ([savedModel isEqualToString:text(model.at("repo"))]) { initial = &model; break; }
        if (!savedModel && (modelFilesPresent(modelDirectory(_root/"Models",model),model) ||
            (!_sharedModels.empty() && modelFilesPresent(modelDirectory(_sharedModels,model),model)))) {
            initial = &model;
            break;
        }
    }
    [self showModel:*initial];
}

#if defined(MILLIE_IOS_TUTORIAL_SMOKE)
- (void)viewDidAppear:(BOOL)animated {
    [super viewDidAppear:animated];
    NSString *tag=NSProcessInfo.processInfo.environment[@"MILLIE_TUTORIAL_SMOKE_RUN"];
    if(!tag.length || _smokeRun)return;
    _smokeRun=[tag copy];
    _smokeRecording=[NSProcessInfo.processInfo.environment[@"MILLIE_TUTORIAL_SMOKE_VIDEO"] boolValue];
    _smokeFDA=[NSProcessInfo.processInfo.environment[@"MILLIE_TUTORIAL_SMOKE_FDA"] boolValue];
    for(const auto &model:_models){
        if(model.at("repo")!="llmsforall/Millie-Qwen4-35B-A3B-Q4")continue;
        [self showModel:model];
        [self saveSmokeScreen:@"setup"];
        if(_sharedModels.empty() || !modelFilesPresent(modelDirectory(_sharedModels,model),model)){
            [self saveSmokeResult:@"The shared Flash Q4 model was not available"];
            return;
        }
        [self install];
        return;
    }
    [self saveSmokeResult:@"The pinned Flash Q4 catalog entry was not available"];
}

- (NSURL *)smokeOutput:(NSString *)suffix {
    NSURL *documents= [NSURL fileURLWithPath:text(_root.string()) isDirectory:YES];
    return [documents URLByAppendingPathComponent:[NSString stringWithFormat:@"%@-%@",_smokeRun,suffix]];
}

- (void)saveSmokeScreen:(NSString *)name {
    [self.view layoutIfNeeded];
    auto *renderer=[[UIGraphicsImageRenderer alloc] initWithBounds:self.view.bounds];
    UIImage *screen = [renderer imageWithActions:^(__unused UIGraphicsImageRendererContext *context) {
        [self.view drawViewHierarchyInRect:self.view.bounds afterScreenUpdates:YES];
    }];
    [UIImagePNGRepresentation(screen) writeToURL:[self smokeOutput:[name stringByAppendingPathExtension:@"png"]] atomically:YES];
}

- (void)saveSmokeResult:(NSString *)error {
    if (_smokeFinished) return;
    _smokeFinished = true;
    NSDictionary *result=@{@"error":error ?: @"", @"status":_status.text ?: @"",
        @"replyStatus":_smokeReplyStatus ?: @"", @"transcript":_transcript.text ?: @"", @"reusedTokens":@(_smokeCachedTokens)};
    auto write = ^(NSError *videoError) {
        NSMutableDictionary *report = [result mutableCopy];
        if (videoError && !error) report[@"error"] = videoError.localizedDescription;
        NSData *data=[NSJSONSerialization dataWithJSONObject:report options:0 error:nil];
        [data writeToURL:[self smokeOutput:@"result.json"] atomically:YES];
    };
    if (_video) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW,error?0:2*NSEC_PER_SEC), dispatch_get_main_queue(), ^{
            [self->_video finish:write];
            self->_video = nil;
        });
    } else write(nil);
}

- (void)didReceiveMemoryWarning {
    [super didReceiveMemoryWarning];
    if (_smokeRun && !_smokeFinished) {
        [self stopReply];
        [self saveSmokeResult:@"iOS reported a memory warning"];
    }
}
#endif

- (void)refreshControls {
    _setup.hidden = _loaded;
    _startExample.hidden = !_loaded || _busy || !_messages.empty();
    _transcript.hidden = !_loaded;
    _composer.hidden = !_loaded;
    _modelButton.enabled = !_busy;
    _download.enabled = !_busy;
    [self updateComposer];
    _prompt.enabled = !_busy;
    NSString *sendIcon = _generating ? @"stop.circle.fill" : @"arrow.up.circle.fill";
    [_sendButton setImage:[UIImage systemImageNamed:sendIcon
        withConfiguration:[UIImageSymbolConfiguration configurationWithPointSize:28]] forState:UIControlStateNormal];
    _sendButton.accessibilityLabel = _indexing ? @"Stop indexing" : (_generating ? @"Stop reply" : @"Send");

    __weak TutorialView *weakSelf = self;
    auto action = ^UIAction *(NSString *title, NSString *icon, BOOL enabled, SEL selector) {
        UIAction *item = [UIAction actionWithTitle:title image:[UIImage systemImageNamed:icon] identifier:nil
            handler:^(__unused UIAction *selected) {
                TutorialView *strongSelf = weakSelf;
                if(strongSelf)[strongSelf sendActionsForMenu:selector];
            }];
        if(!enabled)item.attributes = UIMenuElementAttributesDisabled;
        return item;
    };
    auto modes = [NSMutableArray array];
    NSArray<NSString *> *modeNames = @[@"Reuse cache",@"Refresh cache",@"Cache off"];
    for(NSInteger index=0;index<NSInteger(modeNames.count);++index) {
        UIAction *mode = [UIAction actionWithTitle:modeNames[index] image:nil identifier:nil
            handler:^(__unused UIAction *selected) {
                TutorialView *strongSelf = weakSelf;
                [strongSelf selectCachePolicy:index];
            }];
        mode.state = _cachePolicy==index ? UIMenuElementStateOn : UIMenuElementStateOff;
        [modes addObject:mode];
    }
    auto cache = [UIMenu menuWithTitle:@"Conversation cache" children:@[
        [UIMenu menuWithTitle:@"" image:nil identifier:nil options:UIMenuOptionsDisplayInline children:modes],
        action(@"Clear cache",@"trash",_loaded && !_busy,@selector(clearChat))]];
    _more.menu = [UIMenu menuWithChildren:@[
        action(@"Model card",@"doc.text",YES,@selector(modelCard)),
        action(@"Index a text document",@"doc.text.magnifyingglass",
            _loaded && !_busy && _selected.at("backend")=="flash",@selector(addDocument)),
        action(@"Add model manifest",@"square.and.arrow.down",!_busy,@selector(addManifest)),
        cache]];
}

- (void)sendActionsForMenu:(SEL)action {
    [UIApplication.sharedApplication sendAction:action to:self from:_more forEvent:nil];
}

- (void)selectCachePolicy:(NSInteger)policy {
    _cachePolicy=policy;
    [self refreshControls];
}

- (void)updateComposer {
    _sendButton.enabled = _generating || (!_busy && _prompt.text.length);
}

- (void)examplePrompt {
    if (!_loaded || _busy) return;
    _prompt.text = @"Write a Python function that merges overlapping intervals. Return only the code.";
    [self updateComposer];
    [_prompt becomeFirstResponder];
}

- (void)performComposerAction {
    if (_generating) [self stopReply];
    else [self send];
}

- (BOOL)textFieldShouldReturn:(UITextField *)textField {
    [self send];
    return NO;
}

- (void)showModel:(const Json &)model {
    _selected = model;
    _loaded = false;
    UIButtonConfiguration *configuration = _modelButton.configuration;
    NSString *name=text(model.at("repo")).lastPathComponent;
    configuration.title = name;
    _modelButton.configuration = configuration;
    [_modelButton setTitle:name forState:UIControlStateNormal];
    [_modelButton setTitle:name forState:UIControlStateDisabled];
    UIButtonConfiguration *load = _download.configuration;
    const bool shared = !_sharedModels.empty() && modelFilesPresent(modelDirectory(_sharedModels,model),model);
    const bool installed = shared || modelFilesPresent(modelDirectory(_root/"Models",model),model);
    load.title = installed ? @"Load model" : @"Download and load";
    load.image = [UIImage systemImageNamed:installed ? @"bolt.circle" : @"arrow.down.circle"];
    _download.configuration = load;
    _status.text = shared ? @"Shared model available on this iPhone" : nil;
    _cacheInfo.hidden = YES;
    [self refreshControls];
}

- (void)choose {
    if (_busy) return;
    auto sheet = [UIAlertController alertControllerWithTitle:@"Models" message:nil preferredStyle:UIAlertControllerStyleActionSheet];
    for (const auto &model : _models) {
        Json entry = model;
        [sheet addAction:[UIAlertAction actionWithTitle:text(entry.at("repo")) style:UIAlertActionStyleDefault
            handler:^(__unused UIAlertAction *action) {
                [NSUserDefaults.standardUserDefaults setObject:text(entry.at("repo")) forKey:@"tutorial.selectedModel"];
                [self showModel:entry];
            }]];
    }
    [sheet addAction:[UIAlertAction actionWithTitle:@"Cancel" style:UIAlertActionStyleCancel handler:nil]];
    sheet.popoverPresentationController.sourceView = _modelButton;
    [self presentViewController:sheet animated:YES completion:nil];
}

- (void)modelCard {
    const auto url = "https://huggingface.co/" + _selected.at("repo").get<std::string>();
    [UIApplication.sharedApplication openURL:[NSURL URLWithString:text(url)] options:@{} completionHandler:nil];
}

- (void)addManifest {
    if (_busy) return;
    _importingDocument=false;
    auto picker = [[UIDocumentPickerViewController alloc] initForOpeningContentTypes:@[UTTypeJSON] asCopy:YES];
    picker.delegate = self;
    [self presentViewController:picker animated:YES completion:nil];
}

- (void)addDocument {
    if(!_loaded || _busy)return;
    _importingDocument=true;
    auto picker=[[UIDocumentPickerViewController alloc] initForOpeningContentTypes:@[UTTypePlainText] asCopy:YES];
    picker.delegate=self;
    [self presentViewController:picker animated:YES completion:nil];
}

- (void)documentPicker:(UIDocumentPickerViewController *)controller didPickDocumentsAtURLs:(NSArray<NSURL *> *)urls {
    if(_importingDocument){
        _importingDocument=false;
        if(urls.firstObject)[self indexDocument:urls.firstObject];
        return;
    }
    try {
        auto newModel = Json::parse(millie2::readText(urls.firstObject.fileSystemRepresentation));
        validate(newModel);
        auto catalog = _root / "Catalog";
        fs::create_directories(catalog);
        auto path = catalog / (newModel.at("revision").get<std::string>() + ".json");
        auto data = [NSData dataWithContentsOfURL:urls.firstObject];
        if (![data writeToURL:[NSURL fileURLWithPath:text(path.string())] options:NSDataWritingAtomic error:nil])
            throw std::runtime_error("Could not save the model manifest");
        _models.push_back(newModel);
        [self showModel:newModel];
    } catch (const std::exception &e) { _status.text = @(e.what()); }
}

- (void)install {
    if (_busy) return;
    _busy = true;
    _loaded = false;
    _status.text = @"Checking model files…";
    [self refreshControls];
    const auto model = _selected;
    dispatch_async(_worker, ^{ @autoreleasepool {
        NSString *error = nil;
        fs::path chatFile;
        Json saved;
        try {
            validate(model);
            const auto revision = model.at("revision").get<std::string>();
            auto support = [NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask].firstObject;
            auto cacheIdentity = Json::array({model.at("backend"),model.at("entry"),model.at("files")});
            if(model.contains("draft") || model.contains("hyperconnections")) {
                cacheIdentity.push_back(model.value("draft",std::string()));
                cacheIdentity.push_back(model.value("hyperconnections",std::string()));
            }
            const auto identity = cacheIdentity.dump();
            unsigned char hash[CC_SHA256_DIGEST_LENGTH];
            CC_SHA256(identity.data(),static_cast<CC_LONG>(identity.size()),hash);
            auto base=fs::path(support.fileSystemRepresentation);
#if defined(MILLIE_IOS_TUTORIAL_SMOKE)
            if(_smokeRun)base/="TutorialSmoke/"+std::string(_smokeRun.UTF8String);
#endif
            const auto repo=model.at("repo").get<std::string>();
            auto target=modelDirectory(_root/"Models", model);
            bool shared=false;
            if(!_sharedModels.empty()){
                auto group=modelDirectory(_sharedModels,model);
                if(modelFilesPresent(group,model)){
                    target=std::move(group);
                    shared=true;
                }
            }
            const auto receipt=shared ? base/"ModelReceipts"/repo/revision/(hexDigest(hash)+".json") :
                target/".verified.json";
            const bool allowDownload = !shared && target.filename() == revision;
            prepareModelFiles(model,target,receipt,allowDownload,[&](NSString *message){
                dispatch_async(dispatch_get_main_queue(), ^{ self->_status.text = message; });
            });
            const auto cache=base/"Prefixes"/repo/revision/hexDigest(hash);
#if defined(MILLIE_IOS_TUTORIAL_SMOKE)
            if (_smokeFDA) {
                const auto source=fs::path(support.fileSystemRepresentation)/"MillieAutoFDA/cold-million-43d33aee/qsa-mask-v2";
                const auto destination=cache/"qsa-mask-v2";
                fs::create_directories(destination);
                for (const auto &entry:fs::recursive_directory_iterator(source)) {
                    const auto mapped=destination/entry.path().lexically_relative(source);
                    if (entry.is_directory()) fs::create_directories(mapped);
                    else if (entry.is_regular_file() && clonefile(entry.path().c_str(),mapped.c_str(),0)!=0)
                        throw std::runtime_error("Could not clone the saved FDA tutorial fixture");
                }
            }
#endif
            host().load(model,target,cache);
#if defined(MILLIE_IOS_TUTORIAL_SMOKE)
            if (_smokeFDA && !host().has("fda")) throw std::runtime_error("Could not reopen the saved FDA tutorial fixture");
#endif
            chatFile = cache / "example-chat.json";
            std::ifstream previous(chatFile);
            if (previous) saved = Json::parse(previous, nullptr, false);
        } catch (const std::exception &e) { error = @(e.what()); }
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_busy = false;
            self->_loaded = !error;
            if (!error) {
                self->_messages = Json::array();
                self->_chat = NSUUID.UUID.UUIDString;
                self->_transcript.text = @"";
                self->_cacheInfo.text = @"Cached tokens: 0";
                self->_chatFile = chatFile;
                if (saved.is_object() && saved.contains("id") && saved["id"].is_string() &&
                    saved.contains("messages") && saved["messages"].is_array()) {
                    self->_messages = saved["messages"];
                    self->_chat = text(saved["id"]);
                    auto transcript = [NSMutableAttributedString new];
                    for (const auto &turn : self->_messages) {
                        const bool user=turn.at("role")=="user";
                        NSString *content=text(turn.value("display",turn.at("content").get<std::string>()));
                        [transcript appendAttributedString:transcriptText(user ? @"You\n" : @"Millie\n",
                            [UIFont preferredFontForTextStyle:UIFontTextStyleHeadline])];
                        [transcript appendAttributedString:user ? transcriptText(content,self->_transcript.font) : formatReply(content)];
                        [transcript appendAttributedString:transcriptText(@"\n\n",self->_transcript.font)];
                    }
                    self->_transcript.attributedText = transcript;
                }
            }
            self->_status.text = error ?: @"Ready on this iPhone";
            self->_cacheInfo.hidden = YES;
            [self refreshControls];
#if defined(MILLIE_IOS_TUTORIAL_SMOKE)
            if(self->_smokeRun && !self->_smokeFinished) {
                if(error)[self saveSmokeResult:error];
                else {
                    if (self->_smokeFDA) {
                        NSURL *file = [NSBundle.mainBundle URLForResource:@"fda-prefilled-text" withExtension:@"txt"];
                        NSString *document = file ? [NSString stringWithContentsOfURL:file encoding:NSUTF8StringEncoding error:nil] : nil;
                        if(!document.length) { [self saveSmokeResult:@"Missing FDA tutorial input"]; return; }
                        self->_chat = @"fda";
                        self->_messages = Json::array({
                            {{"role","system"},{"content","Answer using the provided FDA reference text, a frozen 2025 edition of Title 21 of the Code of Federal Regulations. Give a concise answer and the relevant section number. If the text does not support an answer, say so."}},
                            {{"role","user"},{"content",document.UTF8String}}
                        });
                        self->_transcript.text = @"FDA reference\nSaved on this iPhone";
                        self->_cacheInfo.text = @"Saved prefix: 1,000,215 tokens";
                        self->_cacheInfo.hidden = NO;
                        [self refreshControls];
                    }
                    [self saveSmokeScreen:@"ready"];
                    if (self->_smokeRecording) self->_video = [[DemoCapture alloc] initWithView:self.view output:[self smokeOutput:@"demo.mp4"]];
                    dispatch_after(dispatch_time(DISPATCH_TIME_NOW,2*NSEC_PER_SEC), dispatch_get_main_queue(), ^{
                        if(self->_smokeFinished)return;
                        self->_prompt.text=self->_smokeFDA ? @"In one sentence, state the minimum quantity and excluded tests for finished drug product reserve samples. Cite the FDA section." :
                            @"Write a Python function that merges overlapping intervals. Return only the code.";
                        [self send];
                    });
                }
            }
#endif
        });
    }});
}

- (void)saveChat {
    auto saved = Json{{"id",_chat.UTF8String},{"messages",_messages}}.dump();
    auto payload = [NSData dataWithBytes:saved.data() length:saved.size()];
    [payload writeToURL:[NSURL fileURLWithPath:text(_chatFile.string())] options:NSDataWritingAtomic error:nil];
}

- (void)indexDocument:(NSURL *)url {
    _busy=true;
    _generating=true;
    _indexing=true;
    _indexStop.store(false);
    _status.text=@"Reading text…";
    [self refreshControls];
    NSString *chat=[_chat copy];
    NSString *name=url.lastPathComponent;
    auto prior=_messages;
    dispatch_async(_worker, ^{ @autoreleasepool {
        NSString *error=nil;
        Json pending=prior;
        size_t indexed=0;
        try {
            NSError *readError=nil;
            NSString *document=[NSString stringWithContentsOfURL:url encoding:NSUTF8StringEncoding error:&readError];
            if(!document.length)throw std::runtime_error(readError.localizedDescription.UTF8String ?: "The text document is empty");
            NSData *utf8=[document dataUsingEncoding:NSUTF8StringEncoding];
            pending.push_back({{"role","user"},{"content",std::string(static_cast<const char *>(utf8.bytes),utf8.length)},
                {"display",name.UTF8String}});
            const Json body={{"messages",pending},{"stream",true},{"max_tokens",1u},{"conversation_id",chat.UTF8String}};
            using Clock=std::chrono::steady_clock;
            Clock::time_point last;
            indexed=host().prepare(body,{[&](size_t done,size_t total){
                const auto now=Clock::now();
                if(now-last<std::chrono::milliseconds(250) && done<total)return;
                last=now;
                dispatch_async(dispatch_get_main_queue(), ^{
                    self->_status.text=[NSString stringWithFormat:@"Indexing %zu of %zu tokens",done,total];
                });
            },{}},[&]{return self->_indexStop.load();});
        } catch(const std::exception &problem) { error=@(problem.what()); }
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_indexing=false;
            self->_generating=false;
            self->_busy=false;
            if(!error){
                self->_messages=pending;
                [self saveChat];
                auto updated=[self->_transcript.attributedText mutableCopy] ?: [NSMutableAttributedString new];
                [updated appendAttributedString:transcriptText([NSString stringWithFormat:@"\nIndexed %@\n",name],
                    [UIFont preferredFontForTextStyle:UIFontTextStyleHeadline])];
                self->_transcript.attributedText=updated;
                self->_cacheInfo.text=[NSString stringWithFormat:@"Cached tokens: %zu",indexed];
                self->_cacheInfo.hidden=NO;
            }
            self->_status.text=error ?: @"Ask a question about the document";
            [self refreshControls];
#if defined(MILLIE_IOS_TUTORIAL_SMOKE)
            if (self->_smokeRun && !self->_smokeFinished) {
                if (error) {
                    [self saveSmokeResult:error];
                } else {
                    [self saveSmokeScreen:@"indexed"];
                    self->_smokeFollowup = true;
                    self->_prompt.text = @"Which room is the Saturday book club in? Answer in one sentence.";
                    [self send];
                }
            }
#endif
        });
    }});
}

- (void)send {
    if (_busy || !_loaded || !_prompt.text.length) return;
    _busy = true;
    _generating = true;
    _status.text = @"Preparing prompt…";
    [self refreshControls];
    NSString *userText = [_prompt.text copy];
    _prompt.text = nil;
    [_prompt resignFirstResponder];
    UIFont *displayFont=[UIFont preferredFontForTextStyle:UIFontTextStyleBody];
    UIFont *heading=[UIFont preferredFontForTextStyle:UIFontTextStyleHeadline];
    NSMutableAttributedString *prefix=[_transcript.attributedText mutableCopy] ?: [NSMutableAttributedString new];
    [prefix appendAttributedString:transcriptText(prefix.length?@"\n\nYou\n":@"You\n",heading)];
    [prefix appendAttributedString:transcriptText(userText,displayFont)];
    [prefix appendAttributedString:transcriptText(@"\n\nMillie\n",heading)];
    _transcript.attributedText=prefix;
    NSAttributedString *beforeReply=[prefix copy];
    auto pending = _messages;
    pending.push_back({{"role","user"},{"content",userText.UTF8String}});
    static const char *modes[] = {"reuse","refresh","off"};
    Json body = {{"messages",pending},{"stream",true},{"max_tokens",512u},
        {"conversation_id",_chat.UTF8String},{"cache_control",modes[_cachePolicy]}};
#if defined(MILLIE_IOS_TUTORIAL_SMOKE)
    if (_smokeFDA) {
        body["max_tokens"]=192u;
        body["temperature"]=0;
    }
#endif
    using Clock=std::chrono::steady_clock;
    const auto submitted=Clock::now();
    dispatch_async(_worker, ^{ @autoreleasepool {
        std::string rendered;
        NSString *error = nil;
        size_t cached = 0;
        tutorial::ReplyTiming timing;
        double firstVisibleSeconds=0;
        Clock::time_point lastProgress;
        const tutorial::ReplyObservers observers{
            [&](size_t done,size_t total) {
                const auto now=Clock::now();
                if(now-lastProgress<std::chrono::milliseconds(250) && done<total)return;
                lastProgress=now;
                dispatch_async(dispatch_get_main_queue(), ^{
                    self->_status.text = [NSString stringWithFormat:@"Prefilling %zu of %zu tokens",done,total];
                });
            },
            [&](const tutorial::ReplyTiming &measured) { timing=measured; }
        };
        try {
            auto usage = host().reply(body,[&](const std::string &part) {
                if(firstVisibleSeconds==0 && !part.empty())
                    firstVisibleSeconds=std::chrono::duration<double>(Clock::now()-submitted).count();
                rendered += part;
                if (auto chunk = [[NSString alloc] initWithBytes:rendered.data() length:rendered.size() encoding:NSUTF8StringEncoding]) {
                    dispatch_async(dispatch_get_main_queue(), ^{
                        const CGFloat bottom = self->_transcript.contentOffset.y + self->_transcript.bounds.size.height;
                        const bool follow = bottom + 80 >= self->_transcript.contentSize.height;
                        auto updated=[beforeReply mutableCopy];
                        [updated appendAttributedString:transcriptText(chunk,displayFont)];
                        self->_transcript.attributedText=updated;
                        self->_status.text = @"Generating…";
                        if(follow)[self->_transcript scrollRangeToVisible:NSMakeRange(self->_transcript.text.length,0)];
                    });
                }
            }, {}, observers);
            cached = usage.cached;
        } catch (const std::exception &e) { error = @(e.what()); }
        NSString *response = [[NSString alloc] initWithBytes:rendered.data() length:rendered.size() encoding:NSUTF8StringEncoding] ?: @"";
        dispatch_async(dispatch_get_main_queue(), ^{
            auto updated=[beforeReply mutableCopy];
            [updated appendAttributedString:formatReply(response)];
            self->_transcript.attributedText=updated;
            if (!error) {
                self->_messages = pending;
                self->_messages.push_back({{"role","assistant"},{"content",response.UTF8String}});
                [self saveChat];
            }
            self->_cacheInfo.text = [NSString stringWithFormat:@"Cached tokens: %zu",cached];
            self->_cacheInfo.hidden = cached == 0;
            if(error)self->_status.text = error;
            else if(timing.visibleTokens>1 && timing.decodeMillis>0)
                self->_status.text = [NSString stringWithFormat:@"%.1f tokens/s · First token %.2f s",
                    1000.0*(timing.visibleTokens-1)/timing.decodeMillis,firstVisibleSeconds];
            else self->_status.text = @"Ready on this iPhone";
            self->_busy = false;
            self->_generating = false;
            [self refreshControls];
#if defined(MILLIE_IOS_TUTORIAL_SMOKE)
            if(self->_smokeRun && !self->_smokeFinished) {
                self->_smokeReplyStatus=[self->_status.text copy];
                self->_smokeCachedTokens=cached;
                [self saveSmokeScreen:@"reply"];
                if(error)[self saveSmokeResult:error];
                else if(self->_smokeFDA) {
                    NSString *failure = cached!=1'000'215 ? @"FDA tutorial did not reopen the full prefix" :
                        timing.visibleTokens>=192 ? @"FDA demo answer reached its output cap" : nil;
                    [self saveSmokeResult:failure];
                }
                else if (self->_smokeFollowup) {
                    NSString *answer = response.lowercaseString;
                    NSString *failure = cached == 0 ? @"The document follow-up did not reuse its saved prefix" :
                        ![answer containsString:@"room 2"] ? @"The document follow-up gave the wrong room" : nil;
                    [self saveSmokeResult:failure];
                }
                else {
                    NSURL *fixture=[self smokeOutput:@"sample.txt"];
                    NSString *content=@"The small coastal library opens at 9 a.m. on weekdays. The Saturday book club meets at noon in Room 2.";
                    if([content writeToURL:fixture atomically:YES encoding:NSUTF8StringEncoding error:nil])
                        [self indexDocument:fixture];
                    else [self saveSmokeResult:@"Could not prepare the test document"];
                }
            }
#endif
        });
    }});
}

- (void)stopReply {
    if(_indexing)_indexStop.store(true);
    host().stopReply();
}
- (void)clearChat {
    if (!_loaded || _busy) return;
    std::string id = _chat.UTF8String;
    _busy = true;
    [self refreshControls];
    dispatch_async(_worker, ^{ @autoreleasepool {
        NSString *error = nil;
        try { host().clear(id); } catch (const std::exception &e) { error = @(e.what()); }
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_busy = false;
            self->_cacheInfo.text = error ?: @"Conversation cache cleared";
            self->_cacheInfo.hidden = NO;
            [self refreshControls];
        });
    }});
}

@end

@interface TutorialScene : UIResponder <UIWindowSceneDelegate>
@property(nonatomic,strong) UIWindow *window;
@end
@implementation TutorialScene
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)options {
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    self.window.rootViewController = [TutorialView new];
    [self.window makeKeyAndVisible];
}
@end

@interface TutorialApp : UIResponder <UIApplicationDelegate>
@end
@implementation TutorialApp
@end

int main(int argc, char **argv) {
    @autoreleasepool { return UIApplicationMain(argc, argv, nil, NSStringFromClass(TutorialApp.class)); }
}
