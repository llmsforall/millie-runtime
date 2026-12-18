#import "Session.h"
#import <TargetConditionals.h>
#import <CommonCrypto/CommonDigest.h>
#import <sys/clonefile.h>
#if defined(MILLIE_FLASH_VISION)
#import <ImageIO/ImageIO.h>
#include "mtmd.h"
#include "mtmd-helper.h"
#endif
#if TARGET_OS_IOS
#import <Metal/Metal.h>
#include <sys/utsname.h>
#include <os/proc.h>
#endif
#include "Model.hpp"
#include "backend/src/models/flash-residency.h"
#include "../../flash/Sampler.hpp"
#include "ggml-cpu.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#include <map>
#include <sys/stat.h>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>
#include <dispatch/dispatch.h>

extern "C" void millie_flash_release_banks();
extern "C" void millie_flash_finish_request();
extern "C" void millie_flash_prepare_bank_upgrade();
extern "C" void millie_flash_close_weight_sources();
#if defined(MILLIE_FLASH_VISION)
extern "C" void millie_flash_vision_positions(const llama_pos *positions,size_t rows,int shift);
#endif
#if TARGET_OS_IOS
extern "C" bool millie_flash_file_backed_bf16(const llama_model *);
#endif
extern "C" bool millie_flash_has_retained_slot_plan(const char *);
extern "C" size_t millie_flash_drop_retained_expert_banks();
extern "C" void millie_flash_reset_router();
extern "C" void millie_flash_release_router_weights();
extern "C" bool millie_flash_prefix_matches_length(const char *,size_t);
extern "C" int millie_flash_open_prefix(llama_context *,const char *,const llama_token *,int);
extern "C" bool millie_flash_save_prefix(llama_context *,const llama_token *,int);
extern "C" int millie_flash_prefix_live_rows(const char *,size_t);
extern "C" int millie_flash_archived_tokens();
extern "C" bool millie_flash_rebind_working_dir(const char *,int,int);
extern "C" void phone_history_reset();
extern "C" void phone_release_prompt_workspace(llama_context *);
extern "C" void millie_flash_trim_prefill_reads();
extern "C" void phone_reset_context_graphs(llama_context *);
extern "C" uint64_t phone_release_prefill_layer_archive();
extern "C" void phone_finish_seed_copies();
extern "C" bool phone_history_enable_buffered_reads();
extern "C" bool phone_history_set_buffered_reads(bool);
extern "C" void phone_verify_file_mode(int);
extern "C" void phone_history_advance(llama_context *,int);
extern "C" void phone_flash_verify_begin(int);
extern "C" void phone_flash_verify_commit(int,int);
extern "C" void phone_history_commit_rba_batch(int);
extern "C" void phone_flash_prompt_seeds(uint8_t *,int);
extern "C" void phone_begin_seeded_prompt(const llama_model *,const uint8_t *,size_t,bool);
extern "C" void ggml_metal_env_reset(void);
extern "C" uint64_t phone_pread_bytes();
extern "C" void millie_flash_prefetch_ple(const llama_model *,const int32_t *,int,int);
extern "C" void millie_flash_wait_ple(int);
extern "C" void millie_flash_cancel_ple();
extern "C" void phone_routing_cost(uint64_t *,uint64_t *,uint64_t *);
extern "C" void phone_pipeline_times(uint64_t *,uint64_t *,uint64_t *);
extern "C" void phone_fill_reset();
extern "C" void phone_graph_times(uint64_t *,uint64_t *,uint64_t *);
extern "C" void phone_decode_times(uint64_t *,uint64_t *,uint64_t *);
extern "C" void phone_dispatch_counts(unsigned long long *,unsigned long long *);
extern "C" void phone_fill_dump();

namespace {
namespace fs = std::filesystem;
using Tokens = std::vector<llama_token>;
constexpr int limit = 1048576;
constexpr size_t defaultHistoryWindow = 16384;
constexpr size_t widePrefillMinTokens = 512;
constexpr size_t minLayerPrefix = 4096;
constexpr size_t maxBootstrapPrefix = 65536;
constexpr size_t bootstrapPrefillStep = 4096;
constexpr size_t minLayerPrefillTokens = 2048;

size_t configuredHistoryWindow() {
    const char *setting = getenv("PHONE_HISTORY_WINDOW");
    const int parsed = setting ? atoi(setting) : 0;
    return parsed >= 2048 ? size_t(parsed) : defaultHistoryWindow;
}

// A tuning switch read as an integer, clamped to [low, high]. Unset or empty keeps the default.
int switchValue(const char *name, int fallback, int low, int high) {
    const char *setting = getenv(name);
    return setting && *setting ? std::clamp(atoi(setting), low, high) : fallback;
}

// Macs with 24 GB or more keep the profile's expert slots on long prompts and
// prefill the streamed archive in wider batches. iPhones, iPads and smaller
// Macs keep the bounded defaults.
bool highMemoryMac() {
#if TARGET_OS_IOS
    return false;
#else
    static const bool value=NSProcessInfo.processInfo.physicalMemory>=(24ULL<<30);
    return value;
#endif
}
std::atomic_bool modelInUse{false};

std::string digest(const void *data,size_t bytes) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data,static_cast<CC_LONG>(bytes),hash);
    char result[65];
    for(size_t i=0;i<sizeof(hash);++i)snprintf(result+2*i,3,"%02x",hash[i]);
    return result;
}

using TextTokens = NSCache<NSData *, NSData *>;

void append(Tokens &tokens,const llama_vocab *vocab,NSString *text,bool special,TextTokens *cache=nil) {
    NSData *data=[text dataUsingEncoding:NSUTF8StringEncoding];
    if(!data.length)return;
    if(data.length>INT32_MAX)throw std::runtime_error("Message is too large");
    const size_t start=tokens.size(),available=limit-start;
    if(!available)throw std::runtime_error("Flash chat exceeds its 1,048,576-token context");
    // Key by exact UTF-8 bytes so edited and differently normalized text tokenize independently.
    const bool cacheable=cache && !special && data.length>=128 && data.length<=16*1024*1024;
    if(cacheable){
        NSData *saved=[cache objectForKey:data];
        if(saved){
            const size_t count=saved.length/sizeof(llama_token);
            if(count>available)throw std::runtime_error("Flash chat exceeds its 1,048,576-token context");
            tokens.resize(start+count);
            memcpy(tokens.data()+start,saved.bytes,saved.length);
            return;
        }
    }
    const int capacity=int(std::min<size_t>(data.length,available));
    tokens.resize(start+capacity);
    int count=llama_tokenize(vocab,(const char *)data.bytes,(int)data.length,tokens.data()+start,capacity,false,special);
    if(count<0 && count!=INT32_MIN && size_t(-count)<=available){
        const int required=-count;
        tokens.resize(start+required);
        count=llama_tokenize(vocab,(const char *)data.bytes,(int)data.length,tokens.data()+start,required,false,special);
        if(count!=required)throw std::runtime_error("Could not tokenize Flash message");
    }
    if(count<=0)throw std::runtime_error("Flash chat exceeds its 1,048,576-token context");
    tokens.resize(start+count);
    if(cacheable){
        NSData *saved=[NSData dataWithBytes:tokens.data()+start length:size_t(count)*sizeof(llama_token)];
        [cache setObject:saved forKey:data cost:saved.length+data.length];
    }
}

struct VisionBlock {
    int start;
    int count;
    int extent;
    int width;
    __strong NSData *embedding;
    __strong NSData *positions;
};
#if defined(MILLIE_FLASH_VISION)
struct FreeVision {
    void operator()(mtmd_context *vision) const {mtmd_free(vision);}
};
#endif

void appendMessage(Tokens &ids,const llama_vocab *vocab,NSDictionary *message,TextTokens *cache=nil,
                   std::vector<VisionBlock> *images=nullptr) {
    auto control=[&](NSString *s){append(ids,vocab,s,true);};
    auto content=[&](NSString *s){append(ids,vocab,s,false,cache);};
    NSString *role=message[@"role"], *text=message[@"text"] ?: @"";
    if([role isEqual:@"assistant"]){
        control(@"<|im_start|>assistant\n<think>");
        content(message[@"reasoning"] ?: @"");
        control(@"</think>");
        content([text stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet]);
        for(NSString *call in message[@"callBodies"]){
            control(@"<tool_call>\n");content(call);control(@"</tool_call>");
        }
    }else if([role isEqual:@"tool"]){
        control(@"<|im_start|>tool\n");content(text);control(@"\n");
    }else if([role isEqual:@"system"]){
        control(@"<|im_start|>system\n");content(text);
    }else if([role isEqual:@"user"]){
        control(@"<|im_start|>user\n");
        NSArray *parts=message[@"visionParts"];
        if(!parts){
            content(text);
        }else for(NSDictionary *part in parts){
            if(NSString *literal=part[@"text"]){
                content(literal);
            }else if(NSData *tokens=part[@"tokens"]){
                const auto *begin=static_cast<const llama_token *>(tokens.bytes);
                ids.insert(ids.end(),begin,begin+tokens.length/sizeof(llama_token));
            }else{
                const int count=[part[@"count"] intValue];
                if(images)images->push_back({int(ids.size()),count,[part[@"extent"] intValue],
                    [part[@"width"] intValue],part[@"embedding"],part[@"positions"]});
                ids.insert(ids.end(),count,llama_vocab_bos(vocab));
            }
            if(ids.size()>=limit)throw std::runtime_error("Flash chat exceeds its 1,048,576-token context");
        }
    }else throw std::runtime_error("Unsupported chat message role");
    control(@"<|im_end|>\n");
}

Tokens format(const llama_vocab *vocab,NSDictionary *request,bool generate,bool systemOnly,size_t *turnEnd=nullptr,TextTokens *cache=nil,
              std::vector<VisionBlock> *images=nullptr) {
    Tokens ids;
    auto control=[&](NSString *s){append(ids,vocab,s,true);};
    auto content=[&](NSString *s){append(ids,vocab,s,false,cache);};
    control(@"<|im_start|>system\n");
    const int thinkingBudget=[request[@"promptTemplate"][@"thinkingBudgetTokens"] intValue];
    NSString *effort=request[@"promptTemplate"][@"reasoningEffort"] ?: (thinkingBudget<=0 ? @"off" : thinkingBudget<=128 ? @"low" : thinkingBudget<=512 ? @"high" : @"xhigh");
    content([NSString stringWithFormat:@"Reasoning effort is set to %@.",effort]);
    if([request[@"toolSchemas"] count]){
        control(@"\n\n");
        control(@"# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for(NSString *schema in request[@"toolSchemas"]){content(schema);control(@"\n");}
        control(@"</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        control(@"<tool_call>\n");
        content(@"<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        control(@"</tool_call>");
    }
    control(@"<|im_end|>\n");
    NSString *base=request[@"promptTemplate"][@"systemPrompt"] ?: @"";
    NSString *system=systemOnly?base:[base stringByAppendingString:request[@"promptTemplate"][@"personalization"] ?: @""];
    if(system.length){
        control(@"<|im_start|>system\n");
        const size_t systemStart=ids.size();
        content(system);
        if(systemOnly){
            Tokens extended(ids.begin(),ids.begin()+systemStart);
            append(extended,vocab,[system stringByAppendingString:@"\n\n# User personalization\n"],false);
            ids.resize(std::mismatch(ids.begin(),ids.end(),extended.begin(),extended.end()).first-ids.begin());
            return ids;
        }
        control(@"<|im_end|>\n");
    }
    if(systemOnly)return ids;
    for(NSDictionary *message in request[@"messages"])appendMessage(ids,vocab,message,cache,images);
    if(turnEnd)*turnEnd=ids.size();
    if(generate)control(thinkingBudget>0 ? @"<|im_start|>assistant\n<think>" : @"<|im_start|>assistant\n<think></think>");
    return ids;
}

size_t match(const fs::path &dir,const Tokens &ids) {
    std::ifstream file(dir/"tokens",std::ios::binary|std::ios::ate);
    if(!file)return 0;
    auto bytes=file.tellg();
    if(bytes<=0 || size_t(bytes)%sizeof(llama_token) || size_t(bytes)>ids.size()*sizeof(llama_token))return 0;
    auto count=size_t(bytes)/sizeof(llama_token);
    if(!millie_flash_prefix_matches_length(dir.c_str(),count))return 0;
    Tokens saved(count);
    file.seekg(0);
    if(!file.read((char *)saved.data(),bytes) || !std::equal(saved.begin(),saved.end(),ids.begin()))return 0;
    return count;
}

// The legacy slot already contains its token key. Rename it in place on upgrade.
void migrateSystemPrefix(const fs::path &cache) {
    const auto legacy=cache/"system";
    if(!fs::exists(legacy))return;
    if(!fs::exists(legacy/"tokens")){fs::remove_all(legacy);return;}
    const auto bytes=fs::file_size(legacy/"tokens");
    if(bytes && bytes<=limit*sizeof(llama_token) && bytes%sizeof(llama_token)==0){
        Tokens ids(bytes/sizeof(llama_token));
        std::ifstream input(legacy/"tokens",std::ios::binary);
        if(!input.read(reinterpret_cast<char *>(ids.data()),bytes))
            throw std::runtime_error("Could not read the legacy Flash system prefix");
        if(millie_flash_prefix_matches_length(legacy.c_str(),ids.size())){
            const auto dest=cache/("system-"+digest(ids.data(),bytes));
            if(!fs::exists(dest)){fs::rename(legacy,dest);return;}
            if(match(dest,ids)!=ids.size()){
                if(renameatx_np(AT_FDCWD,legacy.c_str(),AT_FDCWD,dest.c_str(),RENAME_SWAP))
                    throw std::runtime_error("Could not migrate the legacy Flash system prefix");
            }
        }
    }
    fs::remove_all(legacy);
}

// Allocated bytes, not apparent size: archive files are sparse.
uint64_t allocatedBytes(const fs::path &dir) {
    uint64_t total=0;
    std::error_code error;
    for(fs::recursive_directory_iterator it(dir,error),end;!error && it!=end;it.increment(error)){
        struct stat info;
        if(!lstat(it->path().c_str(),&info) && S_ISREG(info.st_mode))total+=uint64_t(info.st_blocks)*512;
    }
    return total;
}

void touch(const fs::path &dir) {
    std::error_code ignored;
    fs::last_write_time(dir,fs::file_time_type::clock::now(),ignored);
}

bool evictable(const fs::path &entry) {
    const auto name=entry.filename().string();
    return name.rfind("system-",0)==0 || name.rfind("chat-",0)==0;
}

// Default 32 GiB. MILLIE_FLASH_CACHE_GIB=0 disables eviction.
uint64_t cacheBudget() {
    const char *value=getenv("MILLIE_FLASH_CACHE_GIB");
    if(!value || !*value)return 32ULL<<30;
    char *end=nullptr;
    const double gib=strtod(value,&end);
    if(end==value || *end || !(gib>=0) || gib>1e6)throw std::invalid_argument("MILLIE_FLASH_CACHE_GIB must be a number of GiB");
    return uint64_t(gib*double(1ULL<<30));
}

struct InvalidSavedPrefix : std::runtime_error {using std::runtime_error::runtime_error;};

struct WorkingDirectory {
    fs::path path;
    explicit WorkingDirectory(const fs::path &parent):path(parent/(std::string("work-")+NSUUID.UUID.UUIDString.UTF8String)){
        fs::create_directory(path);
    }
    ~WorkingDirectory(){std::error_code ignored;fs::remove_all(path,ignored);}
    void branch(const fs::path &source){
        for(const auto &entry:fs::directory_iterator(source)){
            if(!entry.is_regular_file() || clonefile(entry.path().c_str(),(path/entry.path().filename()).c_str(),0))
                throw std::runtime_error("Could not clone the Flash prefix");
        }
    }
    void writeTokens(const Tokens &tokens){
        std::ofstream out(path/"tokens",std::ios::binary|std::ios::trunc);
        out.write((const char *)tokens.data(),tokens.size()*sizeof(llama_token));out.close();
        if(!out)throw std::runtime_error("Could not write Flash prefix tokens");
    }
    void publish(const fs::path &destination,const Tokens &tokens){
        writeTokens(tokens);
        if(fs::exists(destination)){
            if(renameatx_np(AT_FDCWD,path.c_str(),AT_FDCWD,destination.c_str(),RENAME_SWAP))
                throw std::runtime_error("Could not replace Flash prefix");
        }else fs::rename(path,destination);
    }
};

struct PrefillStage {
    const Tokens &tokens;
    const fs::path &destination;
    size_t end;
    size_t turnEnd;
    bool capture;
};

// Only one Flash model can be active. Restore the model profile when this
// request finishes so a later short conversation can use its extra I/O slots.
struct FlashRequestProfile {
    std::map<std::string,std::optional<std::string>> previous;
    void set(const char *key,const char *value) {
        const char *old=getenv(key);
        previous.try_emplace(key,old?std::optional<std::string>(old):std::nullopt);
        setenv(key,value,1);
    }
    void clear(const char *key) {
        const char *old=getenv(key);
        previous.try_emplace(key,old?std::optional<std::string>(old):std::nullopt);
        unsetenv(key);
    }
    explicit FlashRequestProfile(bool active,bool wideArchive,bool compactArchive,bool clampPrefillSlots=true){
        if(!active && !wideArchive)return;
        const char *eligible=getenv("PHONE_FLASH_RESIDENTS") ?: "64";
        const char *slots=getenv("PHONE_PHYSICAL_SLOTS");
        // Drop extra prefetch slots for streaming, preserving a smaller phone's
        // existing memory budget when its logical resident set is larger.
        int capacity=atoi(eligible);
        if (slots && atoi(slots)>0)capacity=std::min(capacity,atoi(slots));
        // Large non-layer archive batches stage a tile of the logical expert set when memory-bounded.
        if (wideArchive && clampPrefillSlots)capacity=std::min(capacity,TARGET_OS_IOS?40:32);
        const auto slotCount=std::to_string(capacity);
        // Interleaved archive prefill reads through Metal I/O.
        const bool metalIO=getenv("PHONE_HISTORY_METAL_IO")!=nullptr;
        for(const auto &[key,value]:std::initializer_list<std::pair<const char *,const char *>>{
                {"PHONE_PHYSICAL_SLOTS",slotCount.c_str()},{"PHONE_INTERLEAVED_ARCHIVE_PREFILL","1"},
                {"PHONE_RBA_TILE_ADMIT","1"},{"PHONE_WIDE_ARCHIVE_PREFILL","1"},{"PHONE_HISTORY_WINDOW","2048"}}){
            if(!metalIO && !strcmp(key,"PHONE_INTERLEAVED_ARCHIVE_PREFILL"))continue;
            // Fewer slots cost a high-memory Mac about half its long-prompt
            // prefill rate and two thirds of its decode rate.
            if(highMemoryMac() && !strcmp(key,"PHONE_PHYSICAL_SLOTS"))continue;
            if (!strcmp(key,"PHONE_HISTORY_WINDOW") ? !compactArchive :
                    !strcmp(key,"PHONE_WIDE_ARCHIVE_PREFILL") ? !wideArchive : !active)continue;
            set(key,value);
        }
    }
    ~FlashRequestProfile(){
        for(const auto &[key,value]:previous){
            if(value)setenv(key.c_str(),value->c_str(),1);
            else unsetenv(key.c_str());
        }
        if(!previous.empty())ggml_metal_env_reset();
    }
};

#include "DFlash.inc"

constexpr size_t draftCheckpointLimit = 24U << 20;
constexpr char draftCheckpoint[] = "dflash-prefix-v1";
constexpr char recurrentLayout[] = "recurrent-layout";

std::string draftFileIdentity(const char *path) {
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    if (const char *hash=getenv("MILLIE_FDA_DRAFT_SHA"))
        return std::string("fda-draft-sha256/")+hash;
#endif
    struct stat file{};
    if (stat(path,&file) || !S_ISREG(file.st_mode) || file.st_size<=0)
        throw std::invalid_argument("Invalid DFlash head path");
    std::ifstream input(path,std::ios::binary);
    if (!input) throw std::invalid_argument("Could not open DFlash head");
    constexpr size_t sampleBytes=64U<<10;
    const size_t totalBytes=size_t(file.st_size);
    const size_t headBytes=std::min(totalBytes,sampleBytes);
    const size_t tailOffset=totalBytes>headBytes ? std::max(headBytes,totalBytes-sampleBytes) : totalBytes;
    const size_t tailBytes=totalBytes-tailOffset;
    std::vector<char> sample(headBytes+tailBytes);
    if (!input.read(sample.data(),std::streamsize(headBytes)))
        throw std::invalid_argument("Could not read DFlash head header");
    if (tailBytes) {
        input.seekg(std::streamoff(tailOffset));
        if (!input.read(sample.data()+headBytes,std::streamsize(tailBytes)))
            throw std::invalid_argument("Could not read DFlash head trailer");
    }
    return std::string("dflash-content-v1/")+std::to_string(totalBytes)+"/"+digest(sample.data(),sample.size());
}

std::string draftKey(const std::string &model, const Tokens &tokens, size_t count) {
    const auto value=model+"/dflash/attention-input/"+digest(tokens.data(),count*sizeof(llama_token));
    return digest(value.data(),value.size());
}

bool hasValidDraftPrefix(const fs::path &prefix, const std::string &key) {
    std::ifstream input(prefix/draftCheckpoint,std::ios::binary|std::ios::ate);
    const size_t headerSize=2*key.size();
    if (!input || input.tellg()<=std::streamoff(headerSize) ||
        input.tellg()>std::streamoff(headerSize+draftCheckpointLimit)) return false;
    std::string savedKey(key.size(),'\0');
    input.seekg(0);
    return bool(input.read(savedKey.data(),savedKey.size())) && savedKey==key;
}

std::vector<uint8_t> readDraftPrefix(const fs::path &prefix, const std::string &key) {
    std::ifstream input(prefix/draftCheckpoint,std::ios::binary|std::ios::ate);
    const size_t headerSize=2*key.size();
    if (!input || input.tellg()<=std::streamoff(headerSize) ||
        input.tellg()>std::streamoff(headerSize+draftCheckpointLimit)) return {};
    std::vector<uint8_t> state(size_t(input.tellg())-headerSize);
    std::string savedKey(key.size(),'\0'),checksum(key.size(),'\0');
    input.seekg(0);
    if (!input.read(savedKey.data(),savedKey.size()) || savedKey!=key ||
        !input.read(checksum.data(),checksum.size()) ||
        !input.read(reinterpret_cast<char *>(state.data()),state.size()) ||
        digest(state.data(),state.size())!=checksum) return {};
    return state;
}

void saveDraftPrefix(const fs::path &path, const std::string &key, DFlash &draft) {
    const size_t bytes=llama_state_seq_get_size(draft.ctx,0);
    if (!bytes || bytes>draftCheckpointLimit) return;
    std::vector<uint8_t> state(bytes);
    if (llama_state_seq_get_data(draft.ctx,state.data(),state.size(),0)!=state.size()) return;
    const auto checksum=digest(state.data(),state.size());
    const auto staged=path/"dflash-prefix.tmp";
    std::ofstream output(staged,std::ios::binary|std::ios::trunc);
    output.write(key.data(),key.size());
    output.write(checksum.data(),checksum.size());
    output.write(reinterpret_cast<const char *>(state.data()),state.size());
    output.close();
    if (!output) {
        std::error_code ignored;
        fs::remove(staged,ignored);
        return;
    }
    fs::rename(staged,path/draftCheckpoint);
}

struct Sequence {
    DFlash *draft=nullptr;
    llama_context *ctx=nullptr;
    llama_batch_ext *batch=nullptr;
    bool complete=false;
    bool active=false;
    ~Sequence(){
        if(ctx)llama_synchronize(ctx);
        if(active){
            if(complete)millie_flash_finish_request();else millie_flash_release_banks();
            phone_history_reset();
        }
        if(batch)llama_batch_ext_free(batch);
        if(ctx)llama_free(ctx);
    }
    void step(const llama_token *ids,int position,int count,bool logits){
        llama_batch_ext_clear(batch);
        for(int i=0;i<count;++i){
            auto row=llama_batch_ext_add_token(batch,0,ids[i]);
            int pos=position+i;
            llama_batch_ext_set_pos(batch,row,&pos);
            llama_batch_ext_set_output_logits(batch,row,logits && i+1==count);
        }
        if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch))throw std::runtime_error("Flash inference failed");
        if(draft)draft->inject(position,count);
        phone_history_advance(ctx,position+count);
    }
    void stepImage(const VisionBlock &image,int position,int count){
        llama_batch_ext_clear(batch);
        const auto *data=static_cast<const float *>(image.embedding.bytes);
        for(int i=0;i<count;++i){
            const llama_pos physical=position+i;
            const llama_pos pos[]={physical,physical,physical,0};
            const auto row=llama_batch_ext_add_embd(batch,0,{data+size_t(physical-image.start)*image.width,1,size_t(image.width)});
            if(row<0 || !llama_batch_ext_set_pos(batch,row,pos))throw std::runtime_error("Invalid Flash image embedding");
        }
        if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch))throw std::runtime_error("Flash image inference failed");
        phone_history_advance(ctx,position+count);
    }
};

struct HotTurn {
    DFlash draft;
    Sequence sequence;
    fs::path chat;
    Tokens tokens;
    size_t archivedTokens=0;
    uint32_t nCtx=0;
    uint32_t ubatch=0;
    uint32_t draftNCtx=0;
    int physicalSlots=0;
    int stableArchiveRecords=0;
    std::string slotPlan;
    std::string balancedPlan;
    bool retainShortBanks=false;
    bool useDraft=false;
    bool replayLayout=false;
};
}

@implementation MillieFlashSession {
#if defined(MILLIE_FLASH_VISION)
    std::unique_ptr<mtmd_context,FreeVision> _vision;
    NSString *_visionProjectorPath;
#endif
    TextTokens *_textTokens;
    llama_model *_model;
    std::shared_ptr<llama_model> _draftModel;
    std::string _draftPath;
    std::string _draftIdentity;
    int _draftDepth;
    bool _customDraftDepth;
    fs::path _cache;
    fs::path _pendingChat;
    std::unique_ptr<WorkingDirectory> _pendingPrefix;
    std::unique_ptr<WorkingDirectory> _completedTurn;
    fs::path _completedChat;
    std::unique_ptr<WorkingDirectory> _previousTurn;
    fs::path _previousChat;
    std::mutex _hotTurnMutex;
    std::unique_ptr<HotTurn> _hotTurn;
    dispatch_source_t _memoryPressureSource;
    bool _bf16Prefill;
    NSString *_defaultQ8PrefillMode;
    NSDictionary *_wideQ8PrefillOptions;
    bool _customPhysicalSlots;
    bool _automaticShortBankReuse;
    bool _allowLargeShortBanks;
#if TARGET_OS_IOS
    bool _ipadWidePrefill;
#endif
    bool _compactExpertBanks;
    int _liveBatchLimit;
    int _prefillThreads;
    NSString *_hyperconnectionPrecision;
    int _cacheLock;
    BOOL _ownsModel;
    bool _hasCompletedReply;
    std::map<std::string,std::optional<std::string>> _environment;
    std::atomic_bool _cancelled;
    BOOL (^_shouldStop)(void);
    uint64_t _cacheBudget;
}
- (instancetype)initWithPath:(NSString *)path profile:(NSURL *)profile cache:(NSURL *)cache {
    return [self initWithPath:path profile:profile cache:cache hyperconnectionPrecision:nil];
}
- (instancetype)initWithPath:(NSString *)path profile:(NSURL *)profile cache:(NSURL *)cache hyperconnectionPrecision:(NSString *)precision {
    return [self initWithPath:path profile:profile cache:cache hyperconnectionPrecision:precision draftModel:nil];
}
- (instancetype)initWithPath:(NSString *)path profile:(NSURL *)profile cache:(NSURL *)cache
    hyperconnectionPrecision:(NSString *)precision draftModel:(NSURL *)draftModel {
    if(!(self=[super init]))return nil;
    _cacheLock=-1;
    if(draftModel && !draftModel.isFileURL)throw std::invalid_argument("Flash draft model must be a local file");
    const char *configuredDraft=draftModel ? draftModel.fileSystemRepresentation : getenv("DF_MODEL");
    const std::string draftPathStorage=configuredDraft ?: "";
    const char *draftPath=draftPathStorage.c_str();
    if(modelInUse.exchange(true))throw std::runtime_error("A Flash model is already active");
    _ownsModel=YES;
    _textTokens=[NSCache new];
    _textTokens.totalCostLimit=20*1024*1024;
    _textTokens.countLimit=256;
    NSData *data=profile?[NSData dataWithContentsOfURL:profile]:nil;
    NSDictionary *settings=data?[NSJSONSerialization JSONObjectWithData:data options:0 error:nil]:nil;
    if(!settings)throw std::runtime_error("Missing Flash Metal profile");
    NSMutableDictionary *env=[settings mutableCopy];
    // Benchmark and tuning hosts can replace the device-tier defaults below.
    // An NSNull value removes the key.
    NSDictionary *profileOverrides=[env[@"MILLIE_OVERRIDES"] isKindOfClass:NSDictionary.class]?env[@"MILLIE_OVERRIDES"]:nil;
    [env removeObjectForKey:@"MILLIE_OVERRIDES"];
    env[@"PHONE_FLASH_ROUTER"]=[[path stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"flash-router.bin"];
    if(precision){
        if(![precision isEqualToString:@"bf16"] && ![precision isEqualToString:@"q8"])
            throw std::invalid_argument("Flash hyperconnection precision must be q8 or bf16");
        env[@"PHONE_FLASH_HC"]=precision;
    }
    _hyperconnectionPrecision=[env[@"PHONE_FLASH_HC"] copy] ?: @"source";
    _bf16Prefill=[_hyperconnectionPrecision isEqualToString:@"bf16"];
    const char *wide=getenv("MILLIE_FLASH_WIDE_PREFILL");
    _defaultQ8PrefillMode=wide ? (strcmp(wide,"1")==0 ? @"wide" : @"narrow") : @"auto";
    _customPhysicalSlots=profileOverrides[@"PHONE_PHYSICAL_SLOTS"]!=nil;
    _liveBatchLimit=1024;
#if TARGET_OS_IOS
    struct utsname device{};
    id<MTLDevice> mtlDevice=MTLCreateSystemDefaultDevice();
    NSString *gpuName=mtlDevice ? mtlDevice.name : @"";
    const bool mSeriesAppleSilicon=[gpuName hasPrefix:@"Apple M"] ||
        NSProcessInfo.processInfo.activeProcessorCount>=8 ||
        NSProcessInfo.processInfo.isiOSAppOnMac;
    // iPhone-targeted TestFlight builds (TARGETED_DEVICE_FAMILY = 1) running on iPadOS
    // spoof uname().machine to "iPhone*", so also check M-series GPU / >= 8 CPU cores.
    _ipadWidePrefill=((uname(&device)==0 && strncmp(device.machine,"iPad",4)==0) || mSeriesAppleSilicon) &&
        NSProcessInfo.processInfo.physicalMemory>=(11ULL<<30);
#endif
    _prefillThreads=4;
#if TARGET_OS_IOS
    if(profile.isFileURL){
        env[@"PHONE_METAL_RESOURCE_DIR"]=profile.URLByDeletingLastPathComponent.path;
    }
    const uint64_t ram = NSProcessInfo.processInfo.physicalMemory;
    if (ram >= 9000000000ULL) {
        env[@"PHONE_SHORT_PREFILL_EXPERTS"]=@"1";
        _prefillThreads=int(std::min<NSUInteger>(_ipadWidePrefill ? 8 : 6, NSProcessInfo.processInfo.activeProcessorCount));
        if (!_ipadWidePrefill) {
            env[@"PHONE_RBA_NARROW_GPU"]=@"1";
        } else {
            // These defaults were measured on the 12 GB iPad Pro M5 only. The same branch also covers
            // 16 GB M-series iPads and the iOS app on Macs, which have more memory but have not been
            // measured with them. Like every key in `env`, they replace a process environment value of
            // the same name; set MILLIE_OVERRIDES in the profile to change them.
            // With decode banks deferred, 4096-row live batches read each layer's experts half as often:
            // 9-11% faster 8K-16K prefill on a 12 GB iPad Pro M5 for under 0.1 GB more peak memory.
            env[@"PHONE_LIVE_PREFILL_ROWS"]=@"4096";
            // Keep up to 32K tokens live: exact attention, no on-disk history and the full expert
            // bank for decode. At 32K this cut decode rounds from 78 to 58 ms and prefill by 5%,
            // for 0.45 to 0.6 GB more peak memory with 6.4 GB still available.
            env[@"PHONE_HISTORY_WINDOW"]=@"32768";
            // Resume follow-ups under 200 new tokens on the warm path. At 150 tokens the turn was
            // 18-25% faster; at 300 and above the warm path's slower prefill cost more than its
            // decode gain.
            env[@"PHONE_HOT_TURN_MAX_TOKENS"]=@"200";
        }
    }
    if (_bf16Prefill && ram >= 9000000000ULL) {
        env[@"PHONE_RETAIN_WEIGHTS"]=@"1";
        env[@"PHONE_BF16_HC_PROJECT"]=@"1";
    }
    if (ram < 9000000000ULL) {
        const bool compactTier=ram < 7000000000ULL;
        [env removeObjectForKey:@"PHONE_RESIDENT64"];
        env[@"PHONE_FLASH_RESIDENTS"] = compactTier ? @"24" : @"32";
        env[@"PHONE_PHYSICAL_SLOTS"] = compactTier ? @"24" : @"40";
        env[@"PHONE_BIAS"]=@"1.5";
        env[@"PHONE_FLASH_ONE_EXEMPT"]=@"1";
        env[@"PHONE_RBA_BLOCKS"]=@"4096";
        env[@"PHONE_RBA_BIAS"]=@"1.0";
        [env removeObjectForKey:@"PHONE_NO_EXCEPTION"];
        if (compactTier) {
            _liveBatchLimit=384;
            _compactExpertBanks=_bf16Prefill;
            if (_compactExpertBanks) {
                // Only the selected first-layer weights need physical slots.
                [env removeObjectForKey:@"PHONE_DIRECT_FIRST"];
                env[@"PHONE_FIRST_BANK"]=@"24";
                env[@"PHONE_PHYSICAL_SLOTS"]=@"18";
                env[@"PHONE_FLASH_READ_RANK"]=@"8";
                [env removeObjectForKey:@"PHONE_BUFFERED_IO"];
            }
        }
    }
#else
    const uint64_t ram=NSProcessInfo.processInfo.physicalMemory;
    env[@"PHONE_SHORT_PREFILL_EXPERTS"]=@"1";
    if (ram >= (16ULL << 30)) {
        _prefillThreads=int(std::min<NSUInteger>(8, NSProcessInfo.processInfo.activeProcessorCount));
    }
    if (ram<(24ULL<<30) && draftPath && *draftPath &&
            [env[@"PHONE_PHYSICAL_SLOTS"] intValue]>48) {
        env[@"PHONE_PHYSICAL_SLOTS"]=@"48";
    }
    if (_bf16Prefill && ram >= (24ULL << 30)) {
        env[@"PHONE_RETAIN_WEIGHTS"]=@"1";
        env[@"PHONE_BF16_HC_PROJECT"]=@"1";
    }
    if (ram >= (24ULL << 30)) {
        // Copy archived K/V from the page cache on the CPU. Uncached Metal I/O
        // waits on the SSD for every batch after the first 8,192 tokens.
        [env removeObjectForKey:@"PHONE_HISTORY_UNCACHED_RECORDS"];
        [env removeObjectForKey:@"PHONE_HISTORY_METAL_IO"];
        [env removeObjectForKey:@"PHONE_HISTORY_METAL_PREFILL_ONLY"];
    }
#endif
    NSMutableDictionary *wideOptions=[@{
        @"PHONE_PREFILL_READ":(ram>=(24ULL<<30)?@"8":(ram>=(11ULL<<30)?@"6":@"4")),
        @"PHONE_PREFILL_REUSE_BANKS":@"1", @"PHONE_PREFILL_READ_AHEAD":@"1",
        @"PHONE_WIDE_BF16_ROUTER":@"1", @"PHONE_WIDE_SIMD_FORECAST":@"1", @"PHONE_WIDE_VISIBLE_QSA":@"1",
        @"PHONE_WIDE_FP32_INPUT":@"1", @"PHONE_OVERLAP_SEED":@"1", @"PHONE_TRIM_PROMPT":@"1",
        @"PHONE_CACHE_SHORT_ARCHIVE":@"1", @"PHONE_HISTORY_Q8_PREFIX":@"1", @"PHONE_HISTORY_SELECTED_LIMIT":@"2048"
    } mutableCopy];
    if (!_compactExpertBanks)wideOptions[@"PHONE_PREFILL_REFRESH_BANKS"]=@"1";
    if (_bf16Prefill) {
        wideOptions[@"PHONE_BF16_HC_MIX"]=@"1";
        [env addEntriesFromDictionary:wideOptions];
    } else if ([_hyperconnectionPrecision isEqualToString:@"q8"]) {
        wideOptions[@"PHONE_WIDE_EXPERT_F16"]=@"1";
#if TARGET_OS_IOS
        const bool densePrefill=ram>=(11ULL<<30);
#else
        const bool densePrefill=ram>=(24ULL<<30);
#endif
        if (densePrefill) {
            wideOptions[@"PHONE_WIDE_DENSE_F16"]=@"1";
            wideOptions[@"PHONE_WIDE_DENSE_ATTN"]=@"1";
            wideOptions[@"PHONE_WIDE_PLE_PREFETCH"]=@"1";
        }
        for (NSString *key in profileOverrides)[wideOptions removeObjectForKey:key];
        _wideQ8PrefillOptions=[wideOptions copy];
    }
    if (draftPath && *draftPath) {
        env[@"PHONE_DFLASH_SKIP_ANCHOR"]=@"1";
        env[@"PHONE_DFLASH_FIVE_ROWS"]=@"1";
        const char *overlap=getenv("MILLIE_FLASH_DFLASH_OVERLAP");
        bool useOverlap=overlap ? !strcmp(overlap,"1") : (ram>=(11ULL<<30));
#if TARGET_OS_IOS
        _allowLargeShortBanks=useOverlap;
#else
        _allowLargeShortBanks=useOverlap && ram>=(24ULL<<30);
#endif
        if (useOverlap && env[@"PHONE_DIRECT_FIRST"] &&
                env[@"PHONE_COMPLETE_MAP"] && env[@"PHONE_FLASH_PARTIAL_PREFETCH"] &&
                env[@"PHONE_ROUTE_GROUP_MAP"] && !env[@"PHONE_INDIRECT_GROUPS"]) {
            env[@"PHONE_LATE_GATE_WAIT"]=@"1";
            env[@"PHONE_LATE_GATE_FIVE_ONLY"]=@"1";
            env[@"PHONE_SPLIT_HOT_GATE"]=@"1";
            env[@"PHONE_COMPACT_HOT_GATE"]=@"1";
            env[@"PHONE_SPLIT_HOT_DOWN"]=@"1";
            env[@"PHONE_DFLASH_REPLAY_CONV"]=@"1";
            if ([env[@"PHONE_PHYSICAL_SLOTS"] intValue]>64)env[@"PHONE_PHYSICAL_SLOTS"]=@"64";
            _automaticShortBankReuse=_allowLargeShortBanks && _wideQ8PrefillOptions &&
                profileOverrides[@"PHONE_RETAIN_WEIGHTS"]==nil;
#if TARGET_OS_IOS
            if (ram<(15ULL<<30) && profileOverrides[@"PHONE_FLASH_DFLASH_SLOT_PLAN"]==nil) {
                // Keep >= 66 slots in every layer with profiled extra capacity on hot MoE layers,
                // avoiding 5-token verify flash thrashing while keeping ~1 GiB available headroom
                // on both 12 GB iPhones and 12 GB M-series iPads.
                env[@"PHONE_FLASH_DFLASH_SLOT_PLAN"]=@"46444444474242434443424244444a4242434b424243444443434342434443424344434544444949";
            }
#endif
        }
    }
    const auto saveEnvironment=[&](const char *name){
        const char *old=getenv(name);
        _environment.try_emplace(name,old?std::optional<std::string>(old):std::nullopt);
    };
    for(NSString *key in profileOverrides){
        // null and false remove a switch: most PHONE_* switches only test whether the variable exists.
        id value=profileOverrides[key];
        const bool off=[value isKindOfClass:NSNull.class] ||
            ([value isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)value)==CFBooleanGetTypeID() && ![value boolValue]);
        if(off){
            [env removeObjectForKey:key];
            saveEnvironment(key.UTF8String);
            unsetenv(key.UTF8String);
        }else{
            env[key]=[NSString stringWithFormat:@"%@",value];
        }
    }
    for(NSString *key in env){
        const char *name=key.UTF8String;
        saveEnvironment(name);
        setenv(name,[env[key] UTF8String],1);
    }
    // Report an invalid profile before loading weights or opening a prefix.
    flash_preview::resident_count(64);
    ggml_metal_env_reset();
    fs::path first(path.fileSystemRepresentation);
    _cache=cache.fileSystemRepresentation;
    if(env[@"PHONE_FLASH_ONE_EXEMPT"])_cache/="bias1.5-one-exempt";
    if(_bf16Prefill)_cache/="bf16-wide-v1";
    // Automatic batching extends the ordinary Q8 cache. Keep the legacy
    // wide-only namespace for installations that explicitly selected it.
    if(_wideQ8PrefillOptions && [_defaultQ8PrefillMode isEqualToString:@"wide"])_cache/="q8-wide-v1";
#if !TARGET_OS_IOS
    if(env[@"PHONE_BF16_HC_PROJECT"])_cache/="bf16-project-v1";
#endif
    if(env[@"PHONE_VISIBLE_QSA"])_cache/="qsa-mask-v2";
    if (NSString *residents = env[@"PHONE_FLASH_RESIDENTS"])
        _cache /= std::string("resident") + residents.UTF8String;
    fs::create_directories(_cache);
    _cacheLock=open((_cache/"session.lock").c_str(),O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW,0600);
    if(_cacheLock<0 || flock(_cacheLock,LOCK_EX|LOCK_NB))
        throw std::runtime_error("Flash cache is already in use or unavailable");
    for(const auto &entry:fs::directory_iterator(_cache)){
        auto name=entry.path().filename().string();
        if(name.rfind("work-",0)==0 && entry.is_directory())fs::remove_all(entry.path());
    }
    [[NSURL fileURLWithFileSystemRepresentation:_cache.c_str() isDirectory:YES relativeToURL:nil] setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
    // Earlier versions kept one shared system prefix. Prefixes are now keyed by content.
    migrateSystemPrefix(_cache);
    _cacheBudget=cacheBudget();
    [self trimCacheKeeping:std::vector<fs::path>()];
    llama_backend_init();
    auto params=llama_model_default_params();
    const auto cpu=ggml_backend_cpu_buffer_type();
    llama_model_tensor_buft_override overrides[]={
        {".*_exps[.]weight",cpu},{"per_layer_token_embd[.]weight",cpu},
        {"^(token_embd|blk[.][0-9]+[.]ffn_gate_inp)[.]weight$",cpu},{nullptr,nullptr}};
    params.tensor_buft_overrides=overrides;
    params.use_extra_bufts=false;params.n_gpu_layers=99;
    params.load_mode=LLAMA_LOAD_MODE_MMAP;params.lazy_mode=LLAMA_LAZY_MODE_ON;
    _model=millie2::flash::loadTarget(first,params);
    if (draftPath && *draftPath) {
        _draftPath=draftPath;
        _draftIdentity=draftFileIdentity(draftPath);
        _draftDepth=4;
        if (const char *setting=getenv("MILLIE_FLASH_DFLASH_DRAFT_TOKENS")) {
            _customDraftDepth=true;
            char *end=nullptr;
            const long depth=strtol(setting,&end,10);
            if (end==setting || *end || depth<1 || depth>4)
                throw std::invalid_argument("MILLIE_FLASH_DFLASH_DRAFT_TOKENS must be between 1 and 4");
            _draftDepth=int(depth);
        }
        _draftModel=DFlash::load(draftPath);
    }

#if TARGET_OS_IOS
    if (_compactExpertBanks && millie_flash_file_backed_bf16(_model)) {
        setenv("PHONE_PHYSICAL_SLOTS","20",1);
    }
#endif
    _memoryPressureSource=dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,0,
        DISPATCH_MEMORYPRESSURE_WARN|DISPATCH_MEMORYPRESSURE_CRITICAL,
        dispatch_get_global_queue(QOS_CLASS_UTILITY,0));
    if(_memoryPressureSource){
        __weak MillieFlashSession *weakSelf=self;
        dispatch_source_set_event_handler(_memoryPressureSource,^{
            MillieFlashSession *strongSelf=weakSelf;
            if(!strongSelf)return;
            std::unique_ptr<HotTurn> evicted;
            {
                std::lock_guard<std::mutex> lock(strongSelf->_hotTurnMutex);
                evicted=std::move(strongSelf->_hotTurn);
            }
            evicted.reset();
        });
        dispatch_resume(_memoryPressureSource);
    }
    return self;
}
- (NSString *)hyperconnectionPrecision {return _hyperconnectionPrecision;}
- (NSArray<NSNumber *> *)tokenize:(NSString *)text {
    Tokens ids;append(ids,llama_model_get_vocab(_model),text,false);
    NSMutableArray *result=[NSMutableArray arrayWithCapacity:ids.size()];
    for(auto id:ids)[result addObject:@(id)];
    return result;
}
- (NSUInteger)promptLength:(NSDictionary *)request {
    return format(llama_model_get_vocab(_model),request,true,false,nullptr,_textTokens).size();
}
#if defined(MILLIE_FLASH_VISION)
- (void)setVisionProjectorPath:(NSString *)path {
    _visionProjectorPath=[path copy];
    _vision.reset();
}
- (void)loadVisionProjector:(NSString *)path {
    auto params=mtmd_context_params_default();
    params.print_timings=false;
    params.warmup=false;
    _vision.reset(mtmd_init_from_file(path.fileSystemRepresentation,_model,params));
    if(!_vision || !mtmd_support_vision(_vision.get()) || !mtmd_decode_use_mrope(_vision.get()))
        throw std::runtime_error("Could not load a compatible Flash vision projector");
}
- (NSDictionary *)prepareVisionInput:(NSDictionary *)request {
    NSMutableArray *messages=nil;
    const int width=llama_model_n_embd_inp(_model);
    for(NSDictionary *message in request[@"messages"]){
        NSArray *parts=message[@"parts"];
        if(NSString *path=[message[@"image"] isKindOfClass:NSDictionary.class]?message[@"image"][@"localPath"]:nil;path.length){
            parts=@[@{@"localImage":path},@{@"text":message[@"text"] ?: @""}];
        }
        if(!parts){
            [messages addObject:message];
            continue;
        }
        if(!messages){
            if(!_vision && !_visionProjectorPath.length)throw std::invalid_argument("Install the vision projector for this model");
            if(!_vision)[self loadVisionProjector:_visionProjectorPath];
            NSArray *original=request[@"messages"];
            messages=[[original subarrayWithRange:NSMakeRange(0,[original indexOfObjectIdenticalTo:message])] mutableCopy];
        }
        NSMutableArray *prepared=[NSMutableArray new];
        for(NSDictionary *part in parts){
            if(part[@"text"]){
                [prepared addObject:part];
                continue;
            }
            NSData *data=nil;
            if(NSString *path=part[@"localImage"]){
                data=[NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
                if(!data.length)throw std::invalid_argument("Could not open the photo");
            }else{
                NSString *url=part[@"image"];
                NSRange separator=[url rangeOfString:@";base64,"];
                if(![url hasPrefix:@"data:image/"] || separator.location==NSNotFound)
                    throw std::invalid_argument("Flash expects image_url as a base64 image data URL");
                data=[[NSData alloc] initWithBase64EncodedString:[url substringFromIndex:NSMaxRange(separator)] options:0];
                if(!data.length)throw std::invalid_argument("Invalid base64 image");
            }
            CGImageSourceRef source=CGImageSourceCreateWithData((__bridge CFDataRef)data,nullptr);
            NSDictionary *properties=source?CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source,0,nullptr)):nil;
            if(source)CFRelease(source);
            if(!properties)throw std::invalid_argument("Invalid image data");
            const double pixels=[properties[(__bridge NSString *)kCGImagePropertyPixelWidth] doubleValue]*
                                [properties[(__bridge NSString *)kCGImagePropertyPixelHeight] doubleValue];
            if(pixels<=0 || pixels>64e6)throw std::invalid_argument("Expected an image with at most 64 megapixels");
            std::unique_ptr<mtmd_bitmap,decltype(&mtmd_bitmap_free)> bitmap(
                mtmd_helper_bitmap_init_from_buf(_vision.get(),static_cast<const unsigned char *>(data.bytes),data.length),mtmd_bitmap_free);
            if(!bitmap || mtmd_bitmap_is_audio(bitmap.get()))throw std::invalid_argument("Could not decode image data");
            const mtmd_input_text placeholder{mtmd_default_marker(),false,true};
            const mtmd_bitmap *input=bitmap.get();
            std::unique_ptr<mtmd_input_chunks,decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(),mtmd_input_chunks_free);
            if(mtmd_tokenize(_vision.get(),chunks.get(),&placeholder,&input,1))throw std::invalid_argument("Could not preprocess image");
            for(size_t i=0;i<mtmd_input_chunks_size(chunks.get());++i){
                const auto *chunk=mtmd_input_chunks_get(chunks.get(),i);
                const size_t count=mtmd_input_chunk_get_n_tokens(chunk);
                if(mtmd_input_chunk_get_type(chunk)==MTMD_INPUT_CHUNK_TYPE_TEXT){
                    size_t tokenCount=0;
                    const auto *tokens=mtmd_input_chunk_get_tokens_text(chunk,&tokenCount);
                    if(tokenCount)[prepared addObject:@{@"tokens":[NSData dataWithBytes:tokens length:tokenCount*sizeof(llama_token)]}];
                    continue;
                }
                if(!count || count>=limit || mtmd_decode_use_non_causal(_vision.get(),chunk) || mtmd_encode_chunk(_vision.get(),chunk))
                    throw std::runtime_error("Could not encode image for Flash");
                const auto *tokens=mtmd_input_chunk_get_tokens_image(chunk);
                NSMutableData *positions=[NSMutableData dataWithLength:count*4*sizeof(llama_pos)];
                auto *rows=static_cast<llama_pos *>(positions.mutableBytes);
                for(size_t t=0;t<count;++t){
                    const auto p=mtmd_image_tokens_get_decoder_pos(tokens,0,t);
                    rows[4*t]=p.t;rows[4*t+1]=p.y;rows[4*t+2]=p.x;rows[4*t+3]=p.z;
                }
                [prepared addObject:@{@"embedding":[NSData dataWithBytes:mtmd_get_output_embd(_vision.get()) length:count*width*sizeof(float)],
                    @"count":@(count),@"width":@(width),@"extent":@(mtmd_input_chunk_get_n_pos(chunk)),@"positions":positions}];
            }
        }
        NSMutableDictionary *turn=[message mutableCopy];
        [turn removeObjectForKey:@"parts"];
        [turn removeObjectForKey:@"image"];
        turn[@"visionParts"]=prepared;
        [messages addObject:turn];
    }
    if(!messages)return request;
    NSMutableDictionary *result=[request mutableCopy];
    result[@"messages"]=messages;
    return result;
}
#endif
- (void)dealloc {
    if(_memoryPressureSource){
        dispatch_source_cancel(_memoryPressureSource);
        _memoryPressureSource=nil;
    }
    {
        std::unique_ptr<HotTurn> evicted;
        {
            std::lock_guard<std::mutex> lock(_hotTurnMutex);
            evicted=std::move(_hotTurn);
        }
        evicted.reset();
    }
#if defined(MILLIE_FLASH_VISION)
    _vision.reset();
#endif
    _pendingPrefix.reset();
    _draftModel.reset();
    if(_ownsModel)millie_flash_drop_retained_expert_banks();
    if(_model){
        millie_flash_cancel_ple();
        llama_model_free(_model);
    }
    if(_ownsModel){
        millie_flash_release_router_weights();
        millie_flash_close_weight_sources();
    }
    if(_cacheLock>=0)close(_cacheLock);
    for(auto &[key,old]:_environment){
        if(old)setenv(key.c_str(),old->c_str(),1);else unsetenv(key.c_str());
    }
    ggml_metal_env_reset();
    if(_ownsModel)modelInUse.store(false);
}
- (fs::path)chatPath:(NSString *)chat {
    NSData *bytes=[chat dataUsingEncoding:NSUTF8StringEncoding];
    if(!bytes.length)throw std::runtime_error("Missing conversation ID");
    return _cache/("chat-"+digest(bytes.bytes,bytes.length));
}
- (BOOL)hasConversation:(NSString *)chat {
    if(!chat.length)return NO;
    auto path=[self chatPath:chat];
    if((_completedTurn && path==_completedChat) || (_pendingPrefix && path==_pendingChat) || (_previousTurn && path==_previousChat))
        return YES;
    std::error_code error;
    const auto bytes=fs::file_size(path/"tokens",error);
    return !error && bytes && bytes%sizeof(llama_token)==0 &&
        millie_flash_prefix_matches_length(path.c_str(),bytes/sizeof(llama_token));
}
- (void)discardConversation:(NSString *)chat {
    if(!chat.length)return;
    const auto path=[self chatPath:chat];
    {
        std::unique_ptr<HotTurn> evicted;
        {
            std::lock_guard<std::mutex> lock(_hotTurnMutex);
            if(_hotTurn && path==_hotTurn->chat)evicted=std::move(_hotTurn);
        }
        evicted.reset();
    }
    if(path==_pendingChat)_pendingPrefix.reset();
    if(path==_completedChat)_completedTurn.reset();
    if(path==_previousChat)_previousTurn.reset();
    fs::remove_all(path);
}
- (void)discardSystemPrompt {
    {
        std::unique_ptr<HotTurn> evicted;
        {
            std::lock_guard<std::mutex> lock(_hotTurnMutex);
            evicted=std::move(_hotTurn);
        }
        evicted.reset();
    }
    _pendingPrefix.reset();
    _completedTurn.reset();
    _previousTurn.reset();
    std::vector<fs::path> prefixes;
    for(const auto &entry:fs::directory_iterator(_cache)){
        const auto name=entry.path().filename().string();
        if(name.rfind("system-",0)==0)prefixes.push_back(entry.path());
    }
    for(const auto &path:prefixes)fs::remove_all(path);
}
// Remove the least recently used prefixes until the cache fits its budget.
// Directories this request reads or writes are kept.
- (void)trimCacheKeeping:(const std::vector<fs::path> &)keep {
    if(!_cacheBudget)return;
    struct Entry {fs::file_time_type used;uint64_t bytes;fs::path path;};
    std::vector<Entry> entries;
    uint64_t total=0;
    std::error_code error;
    for(fs::directory_iterator it(_cache,error),end;!error && it!=end;it.increment(error)){
        if(!it->is_directory() || !evictable(it->path()))continue;
        const uint64_t bytes=allocatedBytes(it->path());
        total+=bytes;
        std::error_code timeError;
        auto used=fs::last_write_time(it->path(),timeError);
        if(std::find(keep.begin(),keep.end(),it->path())==keep.end())
            entries.push_back({timeError?fs::file_time_type::min():used,bytes,it->path()});
    }
    if(total<=_cacheBudget)return;
    std::sort(entries.begin(),entries.end(),[](const Entry &a,const Entry &b){return a.used<b.used;});
    for(const auto &entry:entries){
        if(total<=_cacheBudget)break;
        if(entry.path==_pendingChat)_pendingPrefix.reset();
        if(entry.path==_completedChat)_completedTurn.reset();
        if(entry.path==_previousChat)_previousTurn.reset();
        {
            std::unique_ptr<HotTurn> evicted;
            {
                std::lock_guard<std::mutex> lock(_hotTurnMutex);
                if(_hotTurn && entry.path==_hotTurn->chat)evicted=std::move(_hotTurn);
            }
            evicted.reset();
        }
        std::error_code removeError;
        fs::remove_all(entry.path,removeError);
        if(removeError){NSLog(@"Could not evict Flash prefix: %s",removeError.message().c_str());continue;}
        total-=std::min(total,entry.bytes);
    }
}
- (void)cancel {_cancelled.store(true);}
- (NSDictionary *)prepareSystemPrompt:(NSDictionary *)request {
    return [self process:request saveSystem:YES generate:NO delta:nil];
}
- (NSDictionary *)prepareConversation:(NSDictionary *)request {
    if(![request[@"messages"] count])return [self prepareSystemPrompt:request];
#if defined(MILLIE_FLASH_VISION)
    for(NSDictionary *message in request[@"messages"]){
        if([message[@"image"] isKindOfClass:NSDictionary.class])return @{@"status":@"incompatible",@"promptTokens":@0,
            @"promptTokensReused":@0,@"promptTokensDecoded":@0,@"promptEvalMillis":@0};
    }
#endif
    return [self process:request saveSystem:NO generate:NO delta:nil];
}
- (NSDictionary *)reply:(NSDictionary *)request delta:(void (^)(NSString *))emit {
#if defined(MILLIE_FLASH_VISION)
    request=[self prepareVisionInput:request];
#endif
    return [self process:request saveSystem:NO generate:YES delta:emit];
}
- (BOOL)stopRequested {
    if(!_cancelled && _shouldStop && _shouldStop())_cancelled=true;
    return _cancelled;
}
- (NSDictionary *)process:(NSDictionary *)request saveSystem:(BOOL)system generate:(BOOL)generate delta:(void (^)(NSString *))emit {
    _cancelled=false;
    _shouldStop=request[@"shouldStop"];
    NSString *cacheMode=request[@"cacheMode"];
    const bool cold=[cacheMode isEqualToString:@"refresh"] || [cacheMode isEqualToString:@"off"];
    NSDictionary *result=nil;
    try {
        try {
            result=[self run:request saveSystem:system generate:generate delta:emit cold:cold stage:nullptr];
        } catch(const InvalidSavedPrefix &) {
            result=[self run:request saveSystem:system generate:generate delta:emit cold:YES stage:nullptr];
        }
    } catch(...) {
        _shouldStop=nil;
        throw;
    }
    _shouldStop=nil;
    if(generate && [result[@"completed"] boolValue])_hasCompletedReply=true;
    return result;
}
- (NSDictionary *)run:(NSDictionary *)request saveSystem:(BOOL)system generate:(BOOL)generate delta:(void (^)(NSString *))emit cold:(BOOL)cold stage:(const PrefillStage *)stage {
    const auto *vocab=llama_model_get_vocab(_model);
    size_t turnEnd=stage?stage->turnEnd:0;
    std::vector<VisionBlock> images;
    Tokens ids=stage ? Tokens(stage->tokens.begin(),stage->tokens.begin()+stage->end) :
        format(vocab,request,generate,system,&turnEnd,_textTokens,&images);
    const bool hasVision=!images.empty();
#if defined(MILLIE_FLASH_VISION)
    struct VisionPositions {
        std::vector<llama_pos> rows;
        ~VisionPositions(){if(!rows.empty())millie_flash_vision_positions(nullptr,0,0);}
    } visionPositions;
    if(hasVision){
        int position=0,shift=0;
        auto &rows=visionPositions.rows;
        rows.reserve(4*ids.size());
        auto fillText=[&](int end){
            for(;position<end;++position){
                const int p=position-shift;
                rows.insert(rows.end(),{p,p,p,0});
            }
        };
        for(const auto &image:images){
            fillText(image.start);
            const auto *coords=static_cast<const llama_pos *>(image.positions.bytes);
            const int begin=position-shift;
            for(int i=0;i<image.count;++i,++position)
                rows.insert(rows.end(),{begin+coords[4*i],begin+coords[4*i+1],begin+coords[4*i+2],coords[4*i+3]});
            shift+=image.count-image.extent;
        }
        fillText(int(ids.size()));
        millie_flash_vision_positions(rows.data(),rows.size()/4,shift);
    }
#endif
    int benchmarkArchiveWidth=0;
    bool prefillOnly=false, forcePlainDecode=false, forceDraftSeed=false, forceReplay=false;
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    prefillOnly=[request[@"benchPrefillOnly"] boolValue];
    forcePlainDecode=[request[@"benchDisableDraft"] boolValue];
    forceDraftSeed=[request[@"benchSeedDraft"] boolValue];
    forceReplay=[request[@"benchReplayPrefix"] boolValue];
    if (NSNumber *checkpoint=request[@"benchCheckpointTokens"]) {
        const size_t end=checkpoint.unsignedLongLongValue;
        if((generate && !prefillOnly) || system || end==0 || end>ids.size())
            throw std::invalid_argument("Invalid benchmark checkpoint length");
        ids.resize(end);
        turnEnd=end;
    }
    benchmarkArchiveWidth=[request[@"benchArchiveRows"] intValue];
    if (benchmarkArchiveWidth && (system || benchmarkArchiveWidth<64 ||
            benchmarkArchiveWidth>2048 || benchmarkArchiveWidth%64))
        throw std::invalid_argument("Invalid benchmark archive width");
#endif
    if(ids.empty() || (generate && ids.size()>=limit))throw std::runtime_error("Flash context is full");
    NSNumber *requested=request[@"max_tokens"] ?: request[@"maxTokens"];
    if(generate && requested && (![requested isKindOfClass:NSNumber.class] ||
       [requested doubleValue]!=[requested longLongValue] || [requested longLongValue]<1 ||
       [requested longLongValue]>limit-int(ids.size())))
        throw std::runtime_error("Requested output exceeds the available Flash context or is invalid");
    const int budget=generate?(requested?requested.intValue:limit-int(ids.size())):0;
    const size_t expectedReplyTokens=generate?(requested?size_t(budget):size_t(4096)):0;
    const size_t expectedTotalTokens=std::min<size_t>(limit,ids.size()+expectedReplyTokens);
    id prefillMode=request[@"flashPrefill"] ?: _defaultQ8PrefillMode;
    if (![prefillMode isKindOfClass:NSString.class] ||
        !([prefillMode isEqualToString:@"auto"] || [prefillMode isEqualToString:@"narrow"] || [prefillMode isEqualToString:@"wide"]))
        throw std::invalid_argument("flash_prefill must be auto, narrow, or wide");
    if (request[@"flashPrefill"] && !_wideQ8PrefillOptions && ![prefillMode isEqualToString:@"auto"])
        throw std::invalid_argument("flash_prefill overrides require Q8 hyperconnections");
    if (hasVision && [request[@"flashPrefill"] isEqual:@"wide"])
        throw std::invalid_argument("Use auto or narrow prefill with an image");
    const auto start=std::chrono::steady_clock::now();
    const uint64_t readStart=phone_pread_bytes();
    using Clock=std::chrono::steady_clock;
    const auto since=[](Clock::time_point from,Clock::time_point to){return std::chrono::duration<double,std::milli>(to-from).count();};
    size_t trajectorySize=0;
    bool verifying=false;
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    Tokens trajectory;
    int verifyWidth=0;
    const bool benchmarkNoCapture=[request[@"benchNoCapture"] boolValue];
    if (id rawTrajectory=request[@"verifyTrajectory"]; rawTrajectory) {
        id rawWidth=request[@"verifyWidth"];
        if(!generate || ![rawTrajectory isKindOfClass:NSArray.class] ||
           ![rawWidth isKindOfClass:NSNumber.class])
            throw std::invalid_argument("Invalid verification replay");
        NSArray *tokens=rawTrajectory;
        const double width=[rawWidth doubleValue];
        if(width<1 || width>5 || width!=std::floor(width) ||
           tokens.count<NSUInteger(width) || tokens.count>size_t(budget))
            throw std::invalid_argument("Invalid verification replay size");
        verifyWidth=int(width);
        const int vocabSize=llama_vocab_n_tokens(vocab);
        trajectory.reserve(tokens.count);
        for(id token in tokens){
            if(![token isKindOfClass:NSNumber.class])
                throw std::invalid_argument("Invalid verification token");
            const double value=[token doubleValue];
            if(!std::isfinite(value) || value<0 || value>=vocabSize || value!=std::floor(value))
                throw std::invalid_argument("Invalid verification token");
            trajectory.push_back(int(value));
        }
        trajectorySize=trajectory.size();
        verifying=true;
    }
#else
    const bool benchmarkNoCapture=false;
#endif
    const bool cacheOff=[request[@"cacheMode"] isEqualToString:@"off"];
    const bool noCapture=hasVision || cacheOff || benchmarkNoCapture;
    // Token-only cache keys cannot identify an image. Keep existing text prefixes intact.
    NSString *chat=hasVision?nil:request[@"conversationId"];
    cold=cold || hasVision;
    forcePlainDecode=forcePlainDecode || hasVision;
    // Each distinct system prompt and tool list keeps its own prefix, so
    // conversations with different instructions do not evict each other.
    const Tokens systemTokens=system?ids:format(vocab,request,false,true,nullptr,_textTokens);
    const fs::path systemPath=_cache/("system-"+digest(systemTokens.data(),systemTokens.size()*sizeof(llama_token)));
    fs::path source=systemPath,dest=system || !chat.length?systemPath:[self chatPath:chat];
    const size_t systemMatch=cold?0:match(systemPath,ids);
    const size_t chatMatch=!cold && !system && chat.length?match(dest,ids):0;
    size_t reused=std::max(systemMatch,chatMatch);
    if(chatMatch>systemMatch)source=dest;
    if (_previousTurn && !cold && !system && dest==_previousChat) {
        const size_t previous=match(_previousTurn->path,ids);
        if(previous>reused && (!generate || previous<ids.size())){
            reused=previous;
            source=_previousTurn->path;
        }
    }
    if(_pendingPrefix && !cold && !system && dest==_pendingChat){
        const size_t pending=match(_pendingPrefix->path,ids);
        if(pending>reused && (!generate || pending<ids.size())){
            reused=pending;
            source=_pendingPrefix->path;
        }
    }
    if (_completedTurn && !cold && !system && dest==_completedChat) {
        const size_t completed=match(_completedTurn->path,ids);
        if (completed==ids.size() && !generate && !stage) {
            // Swapping puts the preceding committed turn into the working directory.
            // Keep a single earlier turn during this session for edits and retries.
            _completedTurn->publish(dest,ids);
            std::error_code spaceError;
            const auto available=fs::space(_cache,spaceError).available;
            const bool room=!spaceError && available>(512ULL<<20);
            if(!room || dest!=_previousChat)_previousTurn.reset();
            const size_t prior=room && !cold ? match(_completedTurn->path,ids) : 0;
            if(prior && prior<ids.size()){
                _previousChat=dest;
                _previousTurn=std::move(_completedTurn);
            } else _completedTurn.reset();
            if (dest==_pendingChat) _pendingPrefix.reset();
            return @{@"status":@"saved",@"promptTokens":@(completed),@"promptTokensDecoded":@0,
                     @"promptTokensReused":@(completed),@"promptEvalMillis":@0};
        }
        if (completed>reused && (completed<ids.size() || stage)) {
            source=_completedTurn->path;
            reused=completed;
        }
    }
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    if (NSNumber *required=request[@"benchRequiredPrefix"]; required && !stage && required.unsignedLongLongValue!=reused)
        throw std::runtime_error("Required Flash prefix did not match");
#endif
    if(stage){
        const size_t staged=match(stage->destination,ids);
        if(staged>reused){
            source=stage->destination;
            reused=staged;
        }
        dest=stage->destination;
    }
    if(reused)touch(source);
    if(!stage && !cacheOff)[self trimCacheKeeping:std::vector<fs::path>{systemPath,dest,source}];
    if(!generate && reused==ids.size() && source==dest)
        return @{@"status":@"loaded",@"promptTokens":@(reused),@"promptTokensDecoded":@0,@"promptTokensReused":@(reused),@"promptEvalMillis":@0};
    if(generate && reused==ids.size())reused=0;
    // Short prefixes saved before DFlash was enabled (or with a different draft
    // head identity) have no usable draft state. Replay and re-save them once so
    // a prewarmed or existing chat can begin speculating immediately.
    const bool hasDraft=!_draftPath.empty();
    size_t effectiveSystemMatch=systemMatch;
    size_t effectiveChatMatch=chatMatch;
    if ((generate || (stage && stage->capture)) && !prefillOnly && !verifying && !forcePlainDecode && hasDraft &&
        [request[@"promptTemplate"][@"thinkingBudgetTokens"] intValue] == 0 &&
        reused && reused < widePrefillMinTokens &&
        !hasValidDraftPrefix(source, draftKey(_draftIdentity, ids, reused))) {
        if (source == systemPath) effectiveSystemMatch = 0;
        if (source == dest) effectiveChatMatch = 0;
        reused = 0;
    }
    const size_t initialReuse=reused;
    const size_t baseLiveWindow=configuredHistoryWindow();
    const size_t hotTurnMaxTokens=size_t(switchValue("PHONE_HOT_TURN_MAX_TOKENS",128,128,2048));
    std::unique_ptr<HotTurn> hotCandidate;
    {
        std::lock_guard<std::mutex> lock(_hotTurnMutex);
        hotCandidate=std::move(_hotTurn);
    }
    if(hotCandidate && (stage || !generate || prefillOnly || verifying || cold || system || hasVision ||
       !chat.length || dest!=hotCandidate->chat || reused==0 || reused!=hotCandidate->tokens.size() ||
       ids.size()<=reused || ids.size()-reused>=hotTurnMaxTokens ||
       benchmarkArchiveWidth || forceReplay ||
       !std::equal(hotCandidate->tokens.begin(),hotCandidate->tokens.end(),ids.begin()))){
        hotCandidate.reset();
    }
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    if(hotCandidate && (request[@"benchPhysicalSlots"] || request[@"benchDraftDepth"] ||
       request[@"benchCheckpointTokens"] || request[@"benchLivePrefillRows"])){
        hotCandidate.reset();
    }
#endif
    bool highMemoryArchiveProfile=false, highMemoryIPhone=false;
#if TARGET_OS_IOS
    highMemoryArchiveProfile=_wideQ8PrefillOptions &&
        NSProcessInfo.processInfo.physicalMemory>=(11ULL<<30) && getenv("PHONE_RESIDENT64") &&
        !getenv("PHONE_FLASH_RESIDENTS");
    highMemoryIPhone=highMemoryArchiveProfile && !_ipadWidePrefill;
#else
    highMemoryArchiveProfile=_wideQ8PrefillOptions && highMemoryMac() &&
        getenv("PHONE_RESIDENT64") && !getenv("PHONE_FLASH_RESIDENTS");
#endif
    const bool explicitWide=[prefillMode isEqualToString:@"wide"];
    const bool autoPrefill=[prefillMode isEqualToString:@"auto"];
    std::unique_ptr<WorkingDirectory> bootstrap;
    double bootstrapMillis=0;
    size_t bootstrapStages=0;
    const auto layerPrefixRows=[&]{
        return highMemoryArchiveProfile && reused>=minLayerPrefix ?
            millie_flash_prefix_live_rows(source.c_str(),reused) : -1;
    };
    int earlyArchiveRows=layerPrefixRows();
    const auto needsIntermediateCheckpoint=[&](size_t prefix) {
        return generate && !noCapture && (systemTokens.size()>prefix ||
            ([request[@"cacheTurn"] boolValue] && chat.length && turnEnd>prefix && turnEnd<ids.size()));
    };
    const bool compactSavedTail=reused>=minLayerPrefix && earlyArchiveRows>=2048 && earlyArchiveRows<=int(baseLiveWindow)-4 &&
        !needsIntermediateCheckpoint(reused);
    if(!stage && highMemoryArchiveProfile && (autoPrefill || explicitWide) &&
       (reused<maxBootstrapPrefix || compactSavedTail) && ids.size()>=baseLiveWindow+minLayerPrefillTokens &&
       ids.size()-reused>=minLayerPrefillTokens+4 &&
       (earlyArchiveRows<0 || earlyArchiveRows>=2048) && getenv("PHONE_HISTORY_ROW_LIST") &&
       !benchmarkArchiveWidth && !verifying && !prefillOnly
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
       && !request[@"benchCheckpointTokens"] && !request[@"benchPhysicalSlots"] && !request[@"benchLivePrefillRows"]
#endif
       ){
        // Use a single bounded pass to establish a compact archive that can be
        // reopened by the whole-layer prefill graph. Keep temporary state off the
        // conversation's published prefix until the request has succeeded.
        const auto bootstrapStart=Clock::now();
        // Advance a larger saved live tail to the next archive boundary before
        // reopening it with the compact whole-layer graph.
        const size_t bootstrapEnd=compactSavedTail ? reused+4-reused%4 :
            std::min(maxBootstrapPrefix,(ids.size()-minLayerPrefillTokens)/4*4);
        bootstrap=std::make_unique<WorkingDirectory>(_cache);
        do {
            @autoreleasepool {
                const size_t end=compactSavedTail ? bootstrapEnd :
                    std::min(bootstrapEnd,(reused/bootstrapPrefillStep+1)*bootstrapPrefillStep);
                const PrefillStage phase{ids,bootstrap->path,end,turnEnd,generate && !noCapture};
                FlashRequestProfile compactProfile(false,false,false);
                compactProfile.set("PHONE_HISTORY_WINDOW",compactSavedTail ? "2048" : "4096");
                NSDictionary *result=[self run:request saveSystem:system generate:NO delta:nil cold:cold stage:&phase];
                if([result[@"completed"] isEqual:@NO])return result;
                if([result[@"promptTokens"] unsignedLongLongValue]!=end)
                    throw std::runtime_error("Flash prefill stage did not save its prefix");
                source=bootstrap->path;
                reused=end;
                earlyArchiveRows=layerPrefixRows();
                ++bootstrapStages;
            }
        } while(reused<bootstrapEnd && (earlyArchiveRows<0 || earlyArchiveRows>=2048));
        bootstrapMillis=since(bootstrapStart,Clock::now());
    }
    auto workingCopy=std::make_unique<WorkingDirectory>(_cache);
    WorkingDirectory &work=*workingCopy;
    if(reused)work.branch(source);
    const size_t uncachedTokens=ids.size()-reused;
    size_t wideThreshold=widePrefillMinTokens;
#if TARGET_OS_IOS
    if (_ipadWidePrefill)wideThreshold=128;
#else
    if (highMemoryMac())wideThreshold=128;
#endif
    const bool savedDraft=reused && hasDraft && hasValidDraftPrefix(source,draftKey(_draftIdentity,ids,reused));
    bool savedReplay=false;
    if (reused) {
        std::ifstream layout(source/recurrentLayout);
        if (layout) {
            std::string encoding;
            layout>>encoding;
            savedReplay=encoding=="replay";
        } else savedReplay=savedDraft && !getenv("PHONE_STATE_SNAPSHOTS");
    }
    const bool tunedLongDecode=highMemoryArchiveProfile && reused>=1'000'000;
#if TARGET_OS_IOS
    const bool is12GiBIos=NSProcessInfo.processInfo.physicalMemory<(15ULL<<30);
#else
    const bool is12GiBIos=false;
#endif
    bool useLongRaw=highMemoryArchiveProfile && is12GiBIos && tunedLongDecode && !_customDraftDepth;
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    useLongRaw &= !request[@"benchDraftDepth"] && !request[@"benchDisableDraft"];
#endif
    // Release the unused draft before allocating the million-token raw context.
    if (useLongRaw) _draftModel.reset();
    bool relativeArchive=tunedLongDecode && reused%4==0 && uncachedTokens>=129 && !benchmarkArchiveWidth;
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    relativeArchive |= [request[@"benchRelativeArchiveBatches"] boolValue] ||
        (highMemoryArchiveProfile && reused>=65536 && reused%4==0 && earlyArchiveRows>=0 &&
         earlyArchiveRows<2048 && uncachedTokens>=129 && !benchmarkArchiveWidth &&
         [request[@"benchUseRelativeArchive"] boolValue]);
#endif
    // Preserve the narrow suffix for longer speculative replies. A wider suffix
    // gets the first token out sooner on short replies but can lower draft acceptance.
    const bool shortReply=!hasDraft || !savedDraft || forcePlainDecode || useLongRaw || prefillOnly || budget<=64;
    const int liveRowsInPrefix=earlyArchiveRows>=0 ? earlyArchiveRows :
        (reused>=minLayerPrefix ? millie_flash_prefix_live_rows(source.c_str(),reused) : -1);
    const bool prefixHasArchive=reused>0 && liveRowsInPrefix>=0 && size_t(liveRowsInPrefix)<reused;
    const size_t maxTurnPos=size_t(std::min<int>(limit,int(ids.size())+budget));
    // Whether the kept turn can take this request, apart from the prefill width and the rebind.
    auto hotTurnFits=[&](const HotTurn &turn,size_t liveWindow,bool archiveWillBeUsed){
        const bool thinkingOff=[request[@"promptTemplate"][@"thinkingBudgetTokens"] intValue]==0;
        const bool wantsDraftHere=!prefillOnly && !verifying && !forcePlainDecode && !useLongRaw && hasDraft && thinkingOff;
        const bool fitsSeqCtx=turn.nCtx>=liveWindow+16 ||
            (maxTurnPos>=turn.archivedTokens && maxTurnPos-turn.archivedTokens+16<=turn.nCtx);
        const bool fitsDraftCtx=!turn.useDraft || maxTurnPos<=turn.draftNCtx || turn.draftNCtx>=2048;
        const char *rbaBlocksEnv=getenv("PHONE_RBA_BLOCKS");
        const int rbaCapBlocks=rbaBlocksEnv && atoi(rbaBlocksEnv)>0 ? std::clamp(atoi(rbaBlocksEnv),512,65536) : 16384;
        const int minBankRecords=int(std::min<size_t>(rbaCapBlocks,std::max<size_t>(2048,(expectedTotalTokens+255)/4))+640);
        const bool fitsArchiveBank=turn.stableArchiveRecords==0 || minBankRecords<=turn.stableArchiveRecords;
        // A kept turn with the full bank cannot spill into the archive: at the window edge the
        // archive buffers on top of that bank ran the GPU out of memory. The cold path takes 56 slots.
        const bool bankFitsSpill=!archiveWillBeUsed || prefixHasArchive ||
            (turn.slotPlan.empty() && turn.physicalSlots<=56);
#if TARGET_OS_IOS
        const bool enoughHeadroom=os_proc_available_memory()>=500'000'000ULL;
#else
        const bool enoughHeadroom=true;
#endif
        return !useLongRaw && wantsDraftHere==turn.useDraft && fitsSeqCtx && fitsDraftCtx &&
            fitsArchiveBank && bankFitsSpill && enoughHeadroom;
    };
    // Drop a kept turn the warm path would refuse before choosing the prefill width, so the
    // request keeps the wide prefill instead of stepping its new tokens through the decode graphs.
    if(hotCandidate && !hotTurnFits(*hotCandidate,baseLiveWindow,prefixHasArchive || expectedTotalTokens>baseLiveWindow))
        hotCandidate.reset();
    // A turn the warm path can take steps its new tokens through the live decode graphs.
    const bool warmCandidate=hotCandidate && autoPrefill && uncachedTokens<hotTurnMaxTokens;
    const bool wideQ8Prefill=!hasVision && _wideQ8PrefillOptions && (explicitWide ||
        (autoPrefill && !warmCandidate && (relativeArchive ? shortReply : uncachedTokens>=wideThreshold)));
    const bool compactArchive=wideQ8Prefill && liveRowsInPrefix>=0 && liveRowsInPrefix<2048 &&
        (prefixHasArchive || reused>=2048);
    // The forward loop ends a window at each cache checkpoint.
    const bool layerArchive=highMemoryArchiveProfile && reused>=minLayerPrefix &&
        !benchmarkArchiveWidth && wideQ8Prefill && compactArchive && !_compactExpertBanks &&
        getenv("PHONE_HISTORY_ROW_LIST") && uncachedTokens>=minLayerPrefillTokens &&
        !verifying;
    relativeArchive |= layerArchive;
    int layerWindowRows=4096;
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    if(NSNumber *width=request[@"benchLayerWindowRows"]; layerArchive && width){
        const int rows=width.intValue;
        if(rows!=4096 && rows!=6144)throw std::invalid_argument("Unsupported benchmark layer window");
        layerWindowRows=rows;
    }
#endif
    bool widerDeviceArchive=false;
#if TARGET_OS_IOS
    widerDeviceArchive=highMemoryArchiveProfile && uncachedTokens>=64;
#endif
    const int archivePrefillWidth=layerArchive ? layerWindowRows : benchmarkArchiveWidth ? benchmarkArchiveWidth : relativeArchive ?
        (uncachedTokens<=192 ? 192 : uncachedTokens<512 ? 256 : uncachedTokens<1024 ? 512 : 1024) :
        compactArchive ? (TARGET_OS_IOS?1024:512) : highMemoryMac() ? 512 : (prefixHasArchive || reused>=baseLiveWindow || widerDeviceArchive) ? 256 : 64;
    // High-memory devices still take the wide path for a 64-row suffix and
    // submit the rest of a larger one in batches of up to 256-512 rows.
    const int minArchiveRows=layerArchive ? 2048 : relativeArchive ? std::max(64,archivePrefillWidth-63) :
        (highMemoryMac() || highMemoryArchiveProfile) && !compactArchive && !benchmarkArchiveWidth ? 64 : archivePrefillWidth;
    const size_t archiveStart=prefixHasArchive ? reused : baseLiveWindow;
    const bool wideArchive=wideQ8Prefill && !_compactExpertBanks && ids.size()>=archiveStart+minArchiveRows &&
        ids.size()-std::max(reused,archiveStart)>=minArchiveRows;
    const bool tunedArchive=benchmarkArchiveWidth && wideArchive && compactArchive;
    const bool clampPrefillSlots=!layerArchive && (!generate || prefillOnly);
    FlashRequestProfile profile((_bf16Prefill || wideArchive) && (prefixHasArchive || ids.size()>baseLiveWindow || tunedArchive),
        wideArchive,wideArchive && compactArchive,clampPrefillSlots);
    if(!layerArchive && (prefixHasArchive || wideArchive))
        profile.set("PHONE_ASYNC_ARCHIVE_PREFILL","1");
    if(tunedArchive && benchmarkArchiveWidth>=512)profile.set("PHONE_PHYSICAL_SLOTS","32");
    if (wideQ8Prefill) {
        for (NSString *key in _wideQ8PrefillOptions) {
            profile.set(key.UTF8String,[_wideQ8PrefillOptions[key] UTF8String]);
        }
        if (!_customPhysicalSlots) {
            const char *slots=getenv("PHONE_PHYSICAL_SLOTS");
#if TARGET_OS_IOS
            if (slots && atoi(slots)>64)profile.set("PHONE_PHYSICAL_SLOTS","64");
#else
            if (slots && atoi(slots)>48 && NSProcessInfo.processInfo.physicalMemory<(24ULL<<30))
                profile.set("PHONE_PHYSICAL_SLOTS","48");
#endif
        }
    }
    const size_t activeLiveWindow=configuredHistoryWindow();
    const bool archiveWillBeUsed=prefixHasArchive || (expectedTotalTokens>activeLiveWindow);
    bool resumeHot=false;
    if(hotCandidate){
        if(!wideQ8Prefill && !wideArchive && !layerArchive &&
           hotTurnFits(*hotCandidate,activeLiveWindow,archiveWillBeUsed) &&
           millie_flash_rebind_working_dir(work.path.c_str(),int(reused),int(maxTurnPos))){
            resumeHot=true;
        }else{
            hotCandidate.reset();
        }
    }
    const bool canDeferDecodeBanks=layerArchive ||
        (!resumeHot && !verifying && !_compactExpertBanks && wideQ8Prefill &&
         !prefixHasArchive && uncachedTokens>=size_t(switchValue("PHONE_DEFER_BANKS_MIN_TOKENS",2048,128,2048)));
    const bool boundedLivePrefill=!canDeferDecodeBanks && !resumeHot && highMemoryArchiveProfile && is12GiBIos && wideQ8Prefill &&
        !prefixHasArchive && reused<activeLiveWindow && (stage || (autoPrefill && uncachedTokens>=2048));
    bool shortDraft=false;
    uint64_t effectiveIosAvailMem=0;
#if TARGET_OS_IOS
    effectiveIosAvailMem=os_proc_available_memory();
    bool highMemIPad=false;
    if(!resumeHot){
        constexpr uint64_t highBankHeadroom=5'500'000'000ULL;
        const uint64_t fullBankHeadroom=(canDeferDecodeBanks || layerArchive) ? 6'600'000'000ULL : 7'200'000'000ULL;
        const uint64_t iosRam=NSProcessInfo.processInfo.physicalMemory;
        const bool draftBankCandidate=_allowLargeShortBanks && generate && !prefillOnly && !verifying &&
            hasDraft && !forcePlainDecode && !useLongRaw && !stage && !boundedLivePrefill &&
            !benchmarkArchiveWidth && !_customPhysicalSlots &&
            [request[@"promptTemplate"][@"thinkingBudgetTokens"] intValue]==0;
        const bool highMemIPadCandidate=_ipadWidePrefill && iosRam>=(15ULL<<30);
        const bool wantsSlotPlan=draftBankCandidate && (highMemIPadCandidate
            ? (!archiveWillBeUsed || canDeferDecodeBanks || layerArchive)
            : (!archiveWillBeUsed && (!wideQ8Prefill || canDeferDecodeBanks)));
        const uint64_t preDropAvail=os_proc_available_memory();
        size_t droppedBankBytes=0;
        if (_automaticShortBankReuse && (!wantsSlotPlan || canDeferDecodeBanks))
            droppedBankBytes=millie_flash_drop_retained_expert_banks();
        const uint64_t availMem=droppedBankBytes ?
            std::max<uint64_t>(os_proc_available_memory(),preDropAvail+(droppedBankBytes*15)/16) : preDropAvail;
        const char *configuredSlotPlan=getenv("PHONE_FLASH_DFLASH_SLOT_PLAN");
        const bool hasRetainedPlan=_automaticShortBankReuse && configuredSlotPlan &&
            millie_flash_has_retained_slot_plan(configuredSlotPlan);
        highMemIPad=highMemIPadCandidate && (availMem>=fullBankHeadroom || (hasRetainedPlan && availMem>=1'500'000'000ULL));
        if((stage || boundedLivePrefill) && !_customPhysicalSlots && !highMemIPad){
            const int capacity=(stage && !generate) || (!layerArchive && wideArchive && !generate) ? 40 :
                (availMem>=highBankHeadroom && !archiveWillBeUsed ? 56 : 48);
            const char *slots=getenv("PHONE_PHYSICAL_SLOTS");
            if(!slots || atoi(slots)>capacity)
                profile.set("PHONE_PHYSICAL_SLOTS",std::to_string(capacity).c_str());
        }
        const uint64_t slotPlanHeadroom=canDeferDecodeBanks
            ? (highMemIPadCandidate ? 6'600'000'000ULL : 5'150'000'000ULL)
            : (highMemIPadCandidate ? 7'200'000'000ULL : 5'750'000'000ULL);
        shortDraft=wantsSlotPlan && (highMemIPad || availMem>=slotPlanHeadroom || (hasRetainedPlan && availMem>=1'000'000'000ULL));
        if (!shortDraft && hasRetainedPlan) {
            droppedBankBytes+=millie_flash_drop_retained_expert_banks();
        }
        const uint64_t effectiveAvailMem=droppedBankBytes ?
            std::max<uint64_t>(os_proc_available_memory(),preDropAvail+(droppedBankBytes*15)/16) : availMem;
        effectiveIosAvailMem=effectiveAvailMem;
        if((highMemoryArchiveProfile || tunedLongDecode) && !highMemIPad && !_customPhysicalSlots &&
           !stage && !boundedLivePrefill && !benchmarkArchiveWidth && !shortDraft) {
            // Keep 64 slots on 16 GB iPads with >= 6.0 GB available, or 56 physical expert slots on
            // 12 GB iPhones / 12 GB iPads whenever iOS reports >= 5.5 GB available headroom,
            // stepping down to 48 automatically under higher system memory pressure.
            const bool canUseHighSlots=!wideArchive || layerArchive || canDeferDecodeBanks || archivePrefillWidth<=256;
            const int targetSlots=(highMemIPadCandidate && canUseHighSlots && effectiveAvailMem>=6'000'000'000ULL) ? 64 :
                ((effectiveAvailMem>=highBankHeadroom && canUseHighSlots) ? 56 : 48);
            profile.set("PHONE_PHYSICAL_SLOTS",std::to_string(targetSlots).c_str());
        }
    }
#else
    if(!resumeHot){
        shortDraft=_allowLargeShortBanks && generate && !prefillOnly && !verifying &&
            hasDraft && !forcePlainDecode && !useLongRaw && !stage && !benchmarkArchiveWidth &&
            !_customPhysicalSlots &&
            [request[@"promptTemplate"][@"thinkingBudgetTokens"] intValue]==0;
        if (_automaticShortBankReuse && !shortDraft) (void)millie_flash_drop_retained_expert_banks();
    }
#endif
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    if (NSNumber *slots=request[@"benchPhysicalSlots"]) {
        const int count=slots.intValue;
        if(count<32 || count>64 || count%8)throw std::invalid_argument("Invalid benchmark physical slot count");
        profile.set("PHONE_PHYSICAL_SLOTS",std::to_string(count).c_str());
    }
#endif
    static constexpr const char *kBalanced56Banks=
        "38403838403830383838303838384038383840303038383838383830383838303838383838384040";
    // For <=40K medium-archive DFlash decode on 12 GB iPhone when >=5.8 GB was available upfront
    // (where 56-slot banks leave ~1.10 GB unused headroom), eliminate all 48-slot thrashing layers
    // and upgrade the 18 hottest MoE layers to 64 slots (+243 MiB, keeping ~850 MB minAvail).
    static constexpr const char *kBalanced60Banks=
        "38404040403838384038383840404038383840383838404038383838384038383840384040404040";
    static_assert(__builtin_strlen(kBalanced60Banks)==80,"kBalanced60Banks must cover 40 layers");
    if(!resumeHot && TARGET_OS_IOS && highMemoryArchiveProfile && generate && (!wideArchive || layerArchive || canDeferDecodeBanks) && !verifying &&
       !_customPhysicalSlots && llama_model_n_layer(_model)==40 &&
       getenv("PHONE_PHYSICAL_SLOTS") && atoi(getenv("PHONE_PHYSICAL_SLOTS"))==56 &&
       !getenv("PHONE_FLASH_SLOT_PLAN") && !getenv("PHONE_FLASH_BALANCED_DECODE_BANKS")) {
        const bool useMid60Banks=hasDraft && !forcePlainDecode && !useLongRaw &&
            expectedTotalTokens<=40960 && effectiveIosAvailMem>=5'500'000'000ULL;
        profile.set("PHONE_FLASH_BALANCED_DECODE_BANKS",
            tunedLongDecode && (!hasDraft || forcePlainDecode || useLongRaw)
                ? "38404040383840383838383838384038383838383838383838383830383830383838383838383840"
                : (useMid60Banks ? kBalanced60Banks : kBalanced56Banks));
    }
    std::unique_ptr<HotTurn> turnHolder=resumeHot ? std::move(hotCandidate) : std::make_unique<HotTurn>();
    DFlash &draft=turnHolder->draft;
    Sequence &sequence=turnHolder->sequence;
    bool upgradeHotBanks=false;
    if(resumeHot){
#if TARGET_OS_IOS
        const char *dflashPlan=getenv("PHONE_FLASH_DFLASH_SLOT_PLAN");
        const uint64_t hotAvail=os_proc_available_memory();
        if(turnHolder->slotPlan.empty() && !archiveWillBeUsed && _allowLargeShortBanks &&
           !_customPhysicalSlots && turnHolder->useDraft && dflashPlan &&
           [_hyperconnectionPrecision isEqualToString:@"q8"] &&
           getenv("PHONE_RESIDENT64") && !getenv("PHONE_FLASH_RESIDENTS") &&
           getenv("PHONE_DFLASH_REPLAY_CONV") &&
           hotAvail>=1'500'000'000ULL){
            phone_reset_context_graphs(sequence.ctx);
            millie_flash_prepare_bank_upgrade();
            turnHolder->slotPlan=dflashPlan;
            turnHolder->balancedPlan.clear();
            turnHolder->physicalSlots=64;
            turnHolder->retainShortBanks=_automaticShortBankReuse;
            upgradeHotBanks=true;
        }else if(turnHolder->slotPlan.empty() && archiveWillBeUsed && highMemoryArchiveProfile &&
                 !_customPhysicalSlots && turnHolder->physicalSlots>0 && turnHolder->physicalSlots<56 &&
                 hotAvail>=1'500'000'000ULL){
            phone_reset_context_graphs(sequence.ctx);
            millie_flash_prepare_bank_upgrade();
            turnHolder->physicalSlots=56;
            if(highMemoryArchiveProfile && llama_model_n_layer(_model)==40)
                turnHolder->balancedPlan=kBalanced56Banks;
            upgradeHotBanks=true;
        }
#endif
        if(!turnHolder->slotPlan.empty()){
            profile.set("PHONE_FLASH_SLOT_PLAN",turnHolder->slotPlan.c_str());
            profile.set("PHONE_SPLIT_HOT_DOWN","1");
            if(turnHolder->retainShortBanks)profile.set("PHONE_RETAIN_WEIGHTS","1");
        }else if(!turnHolder->balancedPlan.empty()){
            profile.set("PHONE_FLASH_BALANCED_DECODE_BANKS",turnHolder->balancedPlan.c_str());
        }
        if(turnHolder->physicalSlots>0){
            profile.set("PHONE_PHYSICAL_SLOTS",std::to_string(turnHolder->physicalSlots).c_str());
        }
    }
    const char *physicalSlots=getenv("PHONE_PHYSICAL_SLOTS");
    int requestedDepth=tunedLongDecode && !_customDraftDepth ? 3 : _draftDepth;
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    if(NSNumber *benchmarkDepth=request[@"benchDraftDepth"]){
        const int depth=benchmarkDepth.intValue;
        if(depth<1 || depth>4)throw std::invalid_argument("Invalid benchmark draft depth");
        requestedDepth=depth;
    }
#endif
    const int depth=std::min(requestedDepth,physicalSlots?atoi(physicalSlots)/8-1:requestedDepth);
    // On the million-token iPhone archive, draft wins vary by question and
    // batched verification can alter greedy output. Use scalar decode by default.
    bool useDraft=resumeHot ? turnHolder->useDraft :
        (!prefillOnly && !verifying && !forcePlainDecode && !useLongRaw && hasDraft && depth>0 &&
        [request[@"promptTemplate"][@"thinkingBudgetTokens"] intValue]==0);
    // A streaming suffix can rebuild the sliding draft state without reading
    // the entire restored target prefix through the draft head.
    std::vector<uint8_t> draftState;
    if (!resumeHot && useDraft && reused) {
        draftState=readDraftPrefix(source,draftKey(_draftIdentity,ids,reused));
        const bool seed=uncachedTokens>=2048;
        useDraft=!draftState.empty() || seed;
    }
    if (useDraft && !_draftModel) _draftModel=DFlash::load(_draftPath.c_str());
    const bool rollback=useDraft || verifying || savedReplay || forceReplay;
    const bool replayLayout=resumeHot ? turnHolder->replayLayout : (rollback && !getenv("PHONE_STATE_SNAPSHOTS"));
    if(!resumeHot && replayLayout && reused && !savedReplay)
        profile.set("PHONE_FLASH_IMPORT_PLAIN_RECURRENT","1");
    bool retainShortBanks=resumeHot ? turnHolder->retainShortBanks : false;
    // Reuse immutable expert weights on eligible DFlash requests. The next
    // request still restores its own routing history from its prefix.
    if (!resumeHot && shortDraft && useDraft &&
            [_hyperconnectionPrecision isEqualToString:@"q8"] &&
            physicalSlots && atoi(physicalSlots)==64 &&
            getenv("PHONE_RESIDENT64") && !getenv("PHONE_FLASH_RESIDENTS") &&
            getenv("PHONE_DFLASH_REPLAY_CONV") && !getenv("PHONE_FLASH_SLOT_PLAN")) {
        const char *slots=getenv("PHONE_FLASH_DFLASH_SLOT_PLAN");
#if TARGET_OS_IOS
        const auto available=std::max<uint64_t>(os_proc_available_memory(),effectiveIosAvailMem);
        const uint64_t minFitHeadroom=highMemIPad
            ? (canDeferDecodeBanks ? 6'600'000'000ULL : 7'200'000'000ULL)
            : (canDeferDecodeBanks ? 5'150'000'000ULL : 5'750'000'000ULL);
        const bool fits=available>=minFitHeadroom ||
            (_automaticShortBankReuse && available>=1'000'000'000ULL && millie_flash_has_retained_slot_plan(slots));
#else
        const bool fits=NSProcessInfo.processInfo.physicalMemory>=(24ULL<<30);
#endif
        if (slots && fits) {
            profile.set("PHONE_FLASH_SLOT_PLAN",slots);
            profile.set("PHONE_SPLIT_HOT_DOWN","1");
            if (_automaticShortBankReuse) {
                profile.set("PHONE_RETAIN_WEIGHTS","1");
                retainShortBanks=true;
            }
        }
    }
    bool deferDecodeBanks=layerArchive || (canDeferDecodeBanks && !retainShortBanks);
#if TARGET_OS_IOS
    if (canDeferDecodeBanks) {
        deferDecodeBanks=true;
    }
#endif
    if (!resumeHot && _automaticShortBankReuse && (!retainShortBanks || deferDecodeBanks)) {
        millie_flash_drop_retained_expert_banks();
    }
    std::optional<FlashRequestProfile> prefillWithoutBanks;
    if(deferDecodeBanks){
        prefillWithoutBanks.emplace(false,false,false);
        prefillWithoutBanks->clear("PHONE_GPU_BANK");
        prefillWithoutBanks->clear("PHONE_MILLIE_ADMISSION");
        // A checkpoint can leave a short tail. Keep routing active in every
        // layer until prefill finishes and the decode expert banks are seeded.
        prefillWithoutBanks->clear("PHONE_FLASH_PIPE");
    }
    if(!profile.previous.empty() || prefillWithoutBanks)ggml_metal_env_reset();
    const auto contextStart=Clock::now();
    auto cp=llama_context_default_params();
    // Size the graph for the largest batch this suffix can actually submit.
    // Reserve less live-prefill workspace when this request also needs the
    // archive gather buffers and decode banks simultaneously.
    int liveBatchLimit=((wideArchive && !highMemoryMac() && !deferDecodeBanks) || boundedLivePrefill)
        ? std::min(_liveBatchLimit,512)
        : _liveBatchLimit;
#if TARGET_OS_IOS
    // Avoid splitting a live suffix that fits in one larger batch. When decode
    // expert banks are deferred until after prompt workspace release, 2048-row
    // live batches save 3.4 GB of concurrent bank memory during prefill.
    const uint64_t liveHeadroom=std::max<uint64_t>(os_proc_available_memory(),effectiveIosAvailMem);
    if (wideQ8Prefill && !boundedLivePrefill && !prefixHasArchive &&
            (ids.size()<=activeLiveWindow || deferDecodeBanks) &&
            uncachedTokens>size_t(liveBatchLimit) &&
            (deferDecodeBanks || uncachedTokens<=2048 || (_ipadWidePrefill && (ids.size()<=8192 || highMemIPad))) &&
            NSProcessInfo.processInfo.physicalMemory>=(11ULL<<30) &&
            liveHeadroom>=(deferDecodeBanks ? 4'800'000'000ULL : 5'500'000'000ULL)) {
        liveBatchLimit=2048;
        // Wider batches read each layer's experts fewer times; only while decode banks are deferred.
        if (deferDecodeBanks)liveBatchLimit=switchValue("PHONE_LIVE_PREFILL_ROWS",2048,2048,4096);
    }
#else
    if (highMemoryMac() && wideQ8Prefill && !prefixHasArchive && uncachedTokens>size_t(liveBatchLimit)) {
        // On 24 GB Macs, keeping multi-batch live prefill with resident decode banks at 1024 rows
        // keeps the full 15.2 GB MoE GGUF ring resident in unified page cache (450+ tok/s at 8K).
        // When decode banks are deferred (such as the 4096-token bootstrap stage before layerArchive),
        // submit up to 4096 rows in a single pass.
        if (deferDecodeBanks) {
            liveBatchLimit=NSProcessInfo.processInfo.physicalMemory>=(32ULL<<30) ? 4096 : 2048;
        } else if (NSProcessInfo.processInfo.physicalMemory>=(32ULL<<30)) {
            liveBatchLimit=2048;
        } else if (uncachedTokens<=1536) {
            liveBatchLimit=1536;
        }
    }
#endif
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY) && TARGET_OS_IOS
    if (NSNumber *rows=request[@"benchLivePrefillRows"]; rows && wideQ8Prefill && !wideArchive &&
            NSProcessInfo.processInfo.physicalMemory>=(11ULL<<30)) {
        liveBatchLimit=std::clamp(rows.intValue,512,4096);
    }
#endif
    const size_t requiredLive=liveRowsInPrefix>0 ? size_t(liveRowsInPrefix)+64 : 0;
    const size_t liveContextCap=std::max(prefixHasArchive ? activeLiveWindow : baseLiveWindow, requiredLive);
    const size_t liveRows=!prefixHasArchive && reused<liveContextCap?std::min<size_t>(liveContextCap-reused,liveBatchLimit):0;
    const size_t archiveRows=wideArchive?archivePrefillWidth:(prefixHasArchive || ids.size()>activeLiveWindow)?32:4;
    const bool widePrefill=_bf16Prefill || wideQ8Prefill;
    const auto prefillWidth=uint32_t(std::clamp<size_t>(ids.size()-reused,5,std::max({size_t(5),liveRows,archiveRows})));
    cp.n_ctx=uint32_t(liveContextCap+96);cp.n_batch=widePrefill?prefillWidth:64;cp.n_ubatch=widePrefill?prefillWidth:5;cp.n_threads=4;cp.n_threads_batch=_prefillThreads;
    if (wideArchive)cp.n_ctx=uint32_t((compactArchive?std::max<int>(2048,liveRowsInPrefix):int(liveContextCap))+archivePrefillWidth+64);
    // The iPad tier keeps a 32K live window, so turns without the draft are sized to fit as well
    // instead of allocating the whole window up front (0.25-0.38 GB at 1k).
    if((_compactExpertBanks || rollback || _ipadWidePrefill) && !prefixHasArchive){
        // The archive takes over at liveContextCap. A shorter bounded request needs only
        // its live tokens and one batch of padding in the KV allocation, plus headroom
        // so consecutive follow-up turns can reuse the hot live sequence in place.
        const size_t hotHeadroom=chat.length && generate && !noCapture ? 512 : 0;
        const size_t liveTokens=std::max<size_t>(requiredLive,ids.size()+std::max(size_t(budget),trajectorySize)+hotHeadroom+cp.n_ubatch+(rollback?8:0));
        if(liveTokens<liveContextCap)cp.n_ctx=uint32_t((liveTokens+255)/256*256);
    }
    cp.n_rs_seq=rollback?5:0;
    cp.n_outputs_max=cp.n_outputs_max_per_seq=rollback?5:1;
    if (rollback) {
        cp.n_ubatch=std::max(cp.n_ubatch,7u);
        cp.n_batch=std::max(cp.n_batch,cp.n_ubatch);
    }
    cp.type_k=cp.type_v=GGML_TYPE_Q8_0;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if(resumeHot){
        cp.n_ctx=turnHolder->nCtx;
        cp.n_ubatch=turnHolder->ubatch;
    }else{
        millie_flash_reset_router();
        sequence.active=true;
        sequence.ctx=llama_init_from_model(_model,cp);
        if(!sequence.ctx)throw std::runtime_error("Could not open Flash sequence");
    }
    const auto draftStart=Clock::now();
    if (!resumeHot && useDraft) {
        draft.open(sequence.ctx,_draftModel,ids.size(),budget,cp.n_ubatch);
        if (!draftState.empty() &&
            llama_state_seq_set_data(draft.ctx,draftState.data(),draftState.size(),0)!=draftState.size()) {
            useDraft=false;
        }
        if(useDraft)sequence.draft=&draft;
    }
    const bool speculative=generate && useDraft;
    const auto prefixStart=Clock::now();
    const auto snapshotDraft=[&](const fs::path &path,const Tokens &tokens) {
        std::ofstream layout(path/recurrentLayout,std::ios::trunc);
        layout<<(replayLayout?"replay":"plain")<<'\n';
        layout.close();
        if(!layout)throw std::runtime_error("Could not save Flash recurrent layout");
        if (useDraft) saveDraftPrefix(path,draftKey(_draftIdentity,tokens,tokens.size()),draft);
    };
    int pos=0;
    if(resumeHot){
        pos=int(reused);
    }else{
        sequence.batch=llama_batch_ext_init(sequence.ctx);
        if(!sequence.batch)throw std::runtime_error("Could not allocate Flash input batch");
        try {
            pos=millie_flash_open_prefix(sequence.ctx,work.path.c_str(),ids.data(),(int)ids.size());
        } catch(const std::runtime_error &error){
            if(reused)throw InvalidSavedPrefix(error.what());
            throw;
        }
        if(size_t(pos)!=reused)throw InvalidSavedPrefix("Inconsistent Flash prefix");
    }
    std::optional<FlashRequestProfile> layerArchiveProfile;
    if(layerArchive){
        layerArchiveProfile.emplace(false,false,false);
        layerArchiveProfile->set("PHONE_PREFILL_LAYER_ARCHIVE","1");
    }
    std::optional<FlashRequestProfile> bufferedArchivePrefill;
    if(!resumeHot && !layerArchive && tunedLongDecode && wideArchive && getenv("PHONE_HISTORY_METAL_IO") &&
       getenv("PHONE_HISTORY_UNCACHED_RECORDS") && getenv("PHONE_RBA_COALESCED_READS")){
        if(phone_history_enable_buffered_reads()){
            bufferedArchivePrefill.emplace(false,false,false);
            bufferedArchivePrefill->set("PHONE_BUFFERED_ARCHIVE_PREFILL","1");
            if(!getenv("PHONE_RBA_READ_WORKERS"))bufferedArchivePrefill->set("PHONE_RBA_READ_WORKERS","8");
        }else if(!phone_history_set_buffered_reads(false)){
            throw std::runtime_error("Could not restore uncached archive reads");
        }
    }
    const int seedCount=std::max(flash_preview::trained_seed_count,flash_preview::resident_count(64));
    const auto seedStart=Clock::now();
    std::vector<uint8_t> seeds(39*seedCount);
    // A restored prefix supplies expert IDs. The new sequence still needs their weights.
    if((!resumeHot || upgradeHotBanks) && !deferDecodeBanks)phone_flash_prompt_seeds(seeds.data(),seedCount);
    struct PLEPrefetch {
        bool active=false;
        void finish() { if(active){millie_flash_cancel_ple();active=false;} }
        ~PLEPrefetch(){finish();}
    } plePrefetch;
    struct PrefillReadTrim {
        void finish() { millie_flash_trim_prefill_reads(); }
        ~PrefillReadTrim(){finish();}
    } prefillReadTrim;
    const int pleEnd=int(ids.size());
    if(!resumeHot && wideQ8Prefill && getenv("PHONE_WIDE_PLE_PREFETCH") && pleEnd-pos>8){
        plePrefetch.active=true;
        millie_flash_prefetch_ple(_model,ids.data(),pleEnd,pos);
        if(!deferDecodeBanks){
            millie_flash_wait_ple(std::min(liveBatchLimit,pleEnd-pos));
        }
    }
    if(resumeHot && !upgradeHotBanks){
        phone_finish_seed_copies();
    }else if(!deferDecodeBanks){
        phone_begin_seeded_prompt(_model,seeds.data(),seeds.size(),true);
    }
    const auto forwardStart=Clock::now();
    // Save stable boundaries during this forward pass. Cloned snapshots keep
    // their own archive extents when a later turn advances the working copy.
    std::map<int,std::vector<fs::path>> captures;
    auto capture=[&](size_t length,const fs::path &path,size_t saved){
        if(length>size_t(pos) && (length<ids.size() || (stage && length==ids.size())) && length!=saved)
            captures[int(length)].push_back(path);
    };
    // Benchmarks measure the whole prompt without writing prefix checkpoints.
    if((generate && !noCapture) || (stage && stage->capture)){
        if(systemTokens.size()<=ids.size() && std::equal(systemTokens.begin(),systemTokens.end(),ids.begin()))
            capture(systemTokens.size(),systemPath,effectiveSystemMatch);
        if([request[@"cacheTurn"] boolValue] && chat.length)capture(turnEnd,dest,effectiveChatMatch);
    }
    void (^prefillProgress)(NSUInteger,NSUInteger)=request[@"prefillProgress"];
    const size_t wholePromptSize=stage?stage->tokens.size():ids.size();
    const bool retainInputBlock=generate && !noCapture && chat.length && ![request[@"cacheTurn"] boolValue];
    std::unique_ptr<WorkingDirectory> inputBlock;
    uint64_t archiveLayerLoads=0;
    size_t archiveWindows=0;
    auto nextImage=images.begin();
    // Optional pauses between prefill batches, so a long prompt runs below the GPU's sustained clock limit.
    const int pauseMillis=switchValue("PHONE_PREFILL_PAUSE_MS",0,0,5000);
    const int pauseEveryMillis=switchValue("PHONE_PREFILL_PAUSE_EVERY_MS",0,0,120000);
    auto lastPause=Clock::now();
    double pausedMillis=0;
    while(pos<int(ids.size()) && ![self stopRequested]){
        // Bound the archived query union and leave room for the four live tail rows.
        const bool wideBatch=wideArchive && int(ids.size())-pos>=minArchiveRows;
        const int archiveWidth=wideBatch ? archivePrefillWidth : widePrefill && (prefixHasArchive || pos>=int(activeLiveWindow)) ? 32 : 4;
        const int archiveCount=relativeArchive && wideBatch ? archiveWidth-pos%4 : archiveWidth-pos%archiveWidth;
        const int count=widePrefill && !prefixHasArchive && pos<int(activeLiveWindow)?std::min(liveBatchLimit,int(activeLiveWindow)-pos):archiveCount;
        const auto next=captures.upper_bound(pos);
        const int boundary=next==captures.end() ? int(ids.size()) : next->first;
        int end=std::min(pos+count,boundary);
        if(layerArchive){
            const int left=boundary-pos;
            // Split the last two windows evenly when a full-width window
            // would leave a small batch before the next cache checkpoint.
            if(left>archivePrefillWidth && left<archivePrefillWidth+minArchiveRows)
                end=((pos+left/2)/4)*4;
        }
        if(end-pos>4 && end-pos<=8)end=pos+4;
        // A short suffix can otherwise need four rows of winners in the smaller bank.
        if (_compactExpertBanks && end-pos<=8) end=pos+1;
        bool requestLogits=false;
        if(nextImage!=images.end() && pos>=nextImage->start){
            const int imageEnd=nextImage->start+nextImage->count;
            end=std::min(end,imageEnd);
            sequence.stepImage(*nextImage,pos,end-pos);
            if(end==imageEnd)++nextImage;
        }else{
            if(nextImage!=images.end())end=std::min(end,nextImage->start);
            requestLogits=generate && !prefillOnly && end==int(ids.size());
            sequence.step(ids.data()+pos,pos,end-pos,requestLogits);
        }
        const bool archivedBoundary=(prefixHasArchive || end>=int(activeLiveWindow)) && (layerArchive || end%archiveWidth==0);
        const bool completeBlock=(prefixHasArchive || turnEnd>=activeLiveWindow) ? archivedBoundary : (end-pos==count && count>8);
        pos=end;
        // Cache the last complete input batch. The next turn can resume at the
        // same batch boundary, including when its assistant text was edited.
        if(retainInputBlock && !inputBlock && completeBlock && size_t(pos)>systemMatch &&
           size_t(pos)<=turnEnd && size_t(pos)<ids.size() && turnEnd-size_t(pos)<size_t(archivedBoundary?archiveWidth:count) &&
           (next==captures.end() || pos!=next->first)){
            try{
                if(millie_flash_save_prefix(sequence.ctx,ids.data(),pos)){
                    auto snapshot=std::make_unique<WorkingDirectory>(_cache);
                    snapshot->branch(work.path);
                    Tokens prefix(ids.begin(),ids.begin()+pos);
                    snapshot->writeTokens(prefix);
                    snapshotDraft(snapshot->path,prefix);
                    inputBlock=std::move(snapshot);
                }
            }catch(const std::exception &error){
                NSLog(@"Could not retain Flash prompt batch: %s",error.what());
            }
        }
        if(next!=captures.end() && pos==next->first){
            if(!millie_flash_save_prefix(sequence.ctx,ids.data(),pos))
                throw std::runtime_error("Could not checkpoint Flash prompt");
            Tokens prefix(ids.begin(),ids.begin()+pos);
            for(const auto &path:next->second){
                WorkingDirectory snapshot(_cache);
                snapshot.branch(work.path);
                snapshotDraft(snapshot.path,prefix);
                snapshot.publish(path,prefix);
            }
        }
        if(layerArchive){
            // Draft injection can still read the target's captured rows.
            if(sequence.draft)llama_synchronize(draft.ctx);
            llama_synchronize(sequence.ctx);
            if(requestLogits)(void)llama_get_logits_ith(sequence.ctx,-1);
            archiveLayerLoads+=phone_release_prefill_layer_archive();
            const auto nextAfter=captures.upper_bound(pos);
            const int nextBoundary=nextAfter==captures.end()?int(ids.size()):nextAfter->first;
            const bool moreLayerWindows=pos<int(ids.size()) && nextBoundary-pos>=minArchiveRows &&
                (nextImage==images.end() || pos<nextImage->start);
#if TARGET_OS_IOS
            if(!moreLayerWindows || os_proc_available_memory()<550'000'000ULL)
                phone_release_prompt_workspace(sequence.ctx);
#else
            if(!moreLayerWindows)
                phone_release_prompt_workspace(sequence.ctx);
#endif
            ++archiveWindows;
        }
        if(prefillProgress)prefillProgress(pos,wholePromptSize);
        if(pauseMillis>0 && pos<int(ids.size()) && since(lastPause,Clock::now())>=pauseEveryMillis){
            if(sequence.draft)llama_synchronize(draft.ctx);
            llama_synchronize(sequence.ctx);
            const auto pauseStart=Clock::now();
            while(since(pauseStart,Clock::now())<pauseMillis && ![self stopRequested])
                std::this_thread::sleep_for(std::chrono::milliseconds(std::min(50,pauseMillis)));
            pausedMillis+=since(pauseStart,Clock::now());
            lastPause=Clock::now();
        }
    }
    if(sequence.draft)llama_synchronize(draft.ctx);
    llama_synchronize(sequence.ctx);
    plePrefetch.finish();
    prefillReadTrim.finish();
    if(bufferedArchivePrefill){
        if(!phone_history_set_buffered_reads(false))throw std::runtime_error("Could not restore uncached archive reads");
        bufferedArchivePrefill.reset();
    }
    if([self stopRequested])return @{@"completed":@NO,@"estimatedTokens":@0};
    if(deferDecodeBanks){
        if(generate && !prefillOnly)(void)llama_get_logits_ith(sequence.ctx,-1);
        phone_release_prompt_workspace(sequence.ctx);
        layerArchiveProfile.reset();
        prefillWithoutBanks.reset();
        phone_reset_context_graphs(sequence.ctx);
        if(generate && !prefillOnly){
#if TARGET_OS_IOS
            const uint64_t postPrefillAvail=os_proc_available_memory();
            const uint64_t minPostSlotPlan=highMemIPad ? 4'750'000'000ULL : 5'100'000'000ULL;
            if(getenv("PHONE_FLASH_SLOT_PLAN") && postPrefillAvail<minPostSlotPlan){
                profile.clear("PHONE_FLASH_SLOT_PLAN");
                profile.clear("PHONE_RETAIN_WEIGHTS");
                retainShortBanks=false;
                if(highMemIPad && postPrefillAvail>=4'150'000'000ULL){
                    profile.set("PHONE_PHYSICAL_SLOTS","64");
                }else{
                    profile.set("PHONE_PHYSICAL_SLOTS","56");
                    if(highMemoryArchiveProfile && llama_model_n_layer(_model)==40)
                        profile.set("PHONE_FLASH_BALANCED_DECODE_BANKS",
                            (expectedTotalTokens<=40960 && postPrefillAvail>=4'550'000'000ULL) ? kBalanced60Banks : kBalanced56Banks);
                }
                ggml_metal_env_reset();
            }else if(!highMemIPad && highMemoryArchiveProfile && getenv("PHONE_FLASH_BALANCED_DECODE_BANKS") &&
                     strcmp(getenv("PHONE_FLASH_BALANCED_DECODE_BANKS"),kBalanced60Banks)==0 &&
                     postPrefillAvail<4'550'000'000ULL){
                profile.set("PHONE_FLASH_BALANCED_DECODE_BANKS",kBalanced56Banks);
                ggml_metal_env_reset();
            }
#endif
            phone_flash_prompt_seeds(seeds.data(),seedCount);
            phone_begin_seeded_prompt(_model,seeds.data(),seeds.size(),true);
            phone_finish_seed_copies();
        }
    }
    const auto prefillDone=Clock::now();
    NSDictionary *prefillPhases=@{
        @"requestSetup":@(since(start,contextStart)-bootstrapMillis), @"bootstrap":@(bootstrapMillis),
        @"bootstrapStages":@(bootstrapStages), @"bootstrapTokens":@(bootstrap?reused-initialReuse:0),
        @"targetContext":@(since(contextStart,draftStart)),
        @"draftContext":@(since(draftStart,prefixStart)), @"openPrefix":@(since(prefixStart,seedStart)),
        @"startExpertSeeding":@(since(seedStart,forwardStart)), @"promptForward":@(since(forwardStart,prefillDone)),
        @"archiveWindows":@(archiveWindows), @"archiveLayerLoads":@(archiveLayerLoads),
        @"pausedMillis":@(pausedMillis)
    };
    NSString *resolvedPrefill=widePrefill ? @"wide" : @"narrow";
    const uint64_t prefillRead=phone_pread_bytes()-readStart;
    uint64_t waitStart=0,routeStart=0,trafficStart=0;
    phone_routing_cost(&waitStart,&routeStart,&trafficStart);
    uint64_t encodeStart=0,gpuStart=0,execStart=0;
    phone_pipeline_times(&encodeStart,&gpuStart,&execStart);
    auto millis=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    if(prefillOnly){
        sequence.complete=true;
        return @{@"completed":@YES,@"promptTokens":@(pos),@"promptTokensDecoded":@(pos-reused),
                 @"promptTokensReused":@(reused),@"promptEvalMillis":@(millis),@"prefillMode":resolvedPrefill,
                 @"prefillPhases":prefillPhases,@"prefillBatchRows":@(cp.n_ubatch),@"prefillReadBytes":@(prefillRead)};
    }
    if(!generate){
        if(stage || !cacheOff){
            if(pos!=int(reused) && !captures.count(pos) && !millie_flash_save_prefix(sequence.ctx,ids.data(),pos))
                throw std::runtime_error("Could not save Flash prefix");
            snapshotDraft(work.path,ids);
            work.publish(dest,ids);
            if(dest==_pendingChat)_pendingPrefix.reset();
            if(dest==_completedChat)_completedTurn.reset();
        }
        sequence.complete=true;
        return @{@"status":stage || !cacheOff ? @"saved" : @"prepared",@"promptTokens":@(pos),@"promptTokensDecoded":@(pos-initialReuse),
                 @"promptTokensReused":@(initialReuse),@"promptEvalMillis":@(millis),
                 @"prefillPhases":prefillPhases,@"prefillBatchRows":@(cp.n_ubatch),@"prefillReadBytes":@(prefillRead)};
    }
    std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()),llama_sampler_free);
    if(![request[@"toolSchemas"] count]){
        // Without tool definitions a generated <tool_call> has no valid target.
        Tokens marker;
        append(marker,vocab,@"<tool_call>",true);
        if(marker.size()==1){
            const llama_logit_bias ban{marker[0],-INFINITY};
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab),1,&ban));
        }
    }
    millie2::flash::Sampling sampling;
    NSDictionary *settingsDict=[request[@"settings"] isKindOfClass:NSDictionary.class]?request[@"settings"]:nil;
    auto pickSetting=[&](NSString *snake,NSString *camel)->id{
        return request[snake] ?: (camel ? request[camel] : nil) ?: settingsDict[snake] ?: (camel ? settingsDict[camel] : nil);
    };
    if(id value=pickSetting(@"temperature",nil); [value isKindOfClass:NSNumber.class])sampling.temperature=[value floatValue];
    if(id value=pickSetting(@"top_k",@"topK")){
        if([value isKindOfClass:NSString.class] && [value isEqualToString:@"off"])sampling.topK=0;
        else if([value isKindOfClass:NSNumber.class])sampling.topK=[value intValue];
    }
    if(id value=pickSetting(@"top_p",@"topP")){
        if([value isKindOfClass:NSString.class] && [value isEqualToString:@"off"])sampling.topP=1.0f;
        else if([value isKindOfClass:NSNumber.class])sampling.topP=[value floatValue];
    }
    if(id value=pickSetting(@"min_p",@"minP"); [value isKindOfClass:NSNumber.class])sampling.minP=[value floatValue];
    if(id value=pickSetting(@"presence_penalty",@"presencePenalty"); [value isKindOfClass:NSNumber.class])sampling.presencePenalty=[value floatValue];
    if(id value=pickSetting(@"seed",nil); [value isKindOfClass:NSNumber.class])sampling.seed=[value unsignedIntValue];
    millie2::flash::addSampling(sampler.get(),vocab,sampling);
    struct DecodePhase {
        std::optional<std::string> previousRank;
        DecodePhase(){
            if (const char *rank=getenv("PHONE_FLASH_ACTIVE_RANK")) previousRank=rank;
            setenv("PHONE_GENERATING_RBA","1",1);
            phone_verify_file_mode(3);
        }
        ~DecodePhase(){
            unsetenv("PHONE_GENERATING_RBA");
            if (previousRank) setenv("PHONE_FLASH_ACTIVE_RANK",previousRank->c_str(),1);
            else unsetenv("PHONE_FLASH_ACTIVE_RANK");
        }
    } decodePhase;
    FlashRequestProfile decodeProfile(false,false,false);
    const bool archiveDecode=archiveWillBeUsed;
    bool batchRba=archiveDecode && speculative && getenv("PHONE_PAPER_RBA")!=nullptr;
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    if(NSNumber *requested=request[@"benchBatchRBA"])batchRba=[requested boolValue] && (verifying || speculative);
    if([request[@"benchTiledRBA"] boolValue])decodeProfile.set("PHONE_RBA_TILE_ADMIT","1");
#endif
    bool rawArchiveDecode=archiveDecode;
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    rawArchiveDecode |= highMemoryArchiveProfile && reused>=65536 &&
        [request[@"benchUseArchiveDecode"] boolValue];
#endif
    if(rawArchiveDecode){
        decodeProfile.set("PHONE_RBA_TILE_ADMIT","1");
        decodeProfile.set("PHONE_HISTORY_ASYNC","1");
        decodeProfile.set("PHONE_HISTORY_SERIAL_SERVICE","1");
        if(!getenv("PHONE_RBA_READ_WORKERS"))
            decodeProfile.set("PHONE_RBA_READ_WORKERS",highMemoryMac() ? "10" : "8");
        if(!speculative && !verifying && getenv("PHONE_PAPER_RBA") &&
           getenv("PHONE_RBA_DEVICE_RERANK") && getenv("PHONE_RBA_RECORD_BANK") &&
           getenv("PHONE_HISTORY_ROW_LIST") && !getenv("PHONE_STABLE_ARCHIVE_BANK")){
            decodeProfile.set("PHONE_RBA_DIRECT_VIEW","1");
            decodeProfile.set("PHONE_RBA_FLAT_ROWS","1");
            decodeProfile.set("PHONE_RBA_LIST_MASK","1");
        }
    }
    const bool prefetchExperts=!speculative && !verifying && physicalSlots &&
        atoi(physicalSlots)<64 && !getenv("PHONE_FLASH_ACTIVE_RANK");
    if(prefetchExperts){
        // Keep the full logical expert set and bias slot eviction toward recent forecasts.
        decodeProfile.set("PHONE_FLASH_ACTIVE_RANK","16");
        if(!getenv("PHONE_FLASH_RETAIN"))decodeProfile.set("PHONE_FLASH_RETAIN","3");
        if(rawArchiveDecode && !getenv("PHONE_NATIVE_SELECTOR_ROUND"))decodeProfile.set("PHONE_NATIVE_SELECTOR_ROUND","1");
    }

    int activeStableArchiveRecords=resumeHot ? turnHolder->stableArchiveRecords : 0;
    const bool groupedVerification=batchRba && !getenv("PHONE_HISTORY_SELECTED_CACHE");
    if(groupedVerification){
        decodeProfile.set("PHONE_BATCH_RBA_GROUPED_KV","1");
        int width=depth+1;
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
        if(verifying)width=verifyWidth;
#endif
        if(width>=5)decodeProfile.set("PHONE_BATCH_RBA_WIDTH_FIVE","1");
        if(resumeHot && turnHolder->stableArchiveRecords>0){
            activeStableArchiveRecords=turnHolder->stableArchiveRecords;
            decodeProfile.set("PHONE_STABLE_ARCHIVE_RECORDS",std::to_string(activeStableArchiveRecords).c_str());
        }else if(!getenv("PHONE_STABLE_ARCHIVE_RECORDS")){
            const char *rbaBlocksEnv=getenv("PHONE_RBA_BLOCKS");
            const int rbaCapBlocks=rbaBlocksEnv && atoi(rbaBlocksEnv)>0 ? std::clamp(atoi(rbaBlocksEnv),512,65536) : 16384;
            const size_t paddedTokens=expectedTotalTokens+(chat.length && generate && !noCapture ? 1024 : 0);
            const size_t maxReqBlocks=((paddedTokens+1023)/1024)*256;
            const int bankRecords=int(std::min<size_t>(rbaCapBlocks,std::max<size_t>(2048,maxReqBlocks))+640);
            activeStableArchiveRecords=bankRecords;
            decodeProfile.set("PHONE_STABLE_ARCHIVE_RECORDS",std::to_string(bankRecords).c_str());
        }else{
            activeStableArchiveRecords=atoi(getenv("PHONE_STABLE_ARCHIVE_RECORDS"));
        }
    }
    if(((rawArchiveDecode && prefetchExperts) || groupedVerification) && getenv("PHONE_RBA_COALESCED_READS") &&
        getenv("PHONE_HISTORY_UNCACHED_RECORDS")){
        if(phone_history_enable_buffered_reads()){
            if(!getenv("PHONE_RBA_READ_WORKERS"))decodeProfile.set("PHONE_RBA_READ_WORKERS","8");
            if(prefetchExperts && !getenv("PHONE_STABLE_ARCHIVE_BANK") && !getenv("PHONE_HISTORY_SELECTED_CACHE")){
                decodeProfile.set("PHONE_STABLE_ARCHIVE_BANK","1");
                if(!getenv("PHONE_STABLE_ARCHIVE_RECORDS"))decodeProfile.set("PHONE_STABLE_ARCHIVE_RECORDS","1024");
                if(getenv("PHONE_RBA_DEVICE_RERANK") && !getenv("PHONE_RBA_DIRECT_VIEW"))
                    decodeProfile.set("PHONE_RBA_PRIORITY_READS","1");
            }
        }else NSLog(@"Could not enable buffered Flash archive reads");
    }
    if(batchRba) {
        decodeProfile.set("PHONE_BATCH_RBA","1");
        decodeProfile.set("MILLIE_MTP_BATCH_RBA_GPU_MOMENTS","1");
        decodeProfile.set("PHONE_INTERLEAVED_ARCHIVE_PREFILL","1");
        decodeProfile.clear("PHONE_PARTIAL_ARCHIVE_GPU_COPY");
    } else if(wideQ8Prefill && speculative && !archiveDecode && getenv("PHONE_DFLASH_REPLAY_CONV")) {
        decodeProfile.set("PHONE_PARTIAL_ARCHIVE_GPU_COPY","1");
    }
    if(!decodeProfile.previous.empty())ggml_metal_env_reset();
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    if (verifying) {
        // Each block is evaluated and fully committed, so the next block sees
        // the same KV, recurrent state and expert residency as real decoding.
        std::vector<double> blockMillis;
        const uint64_t before=phone_pread_bytes();
        uint64_t w0=0,r0=0,t0bytes=0;phone_routing_cost(&w0,&r0,&t0bytes);
        const int width=verifyWidth;
        size_t at=0;
        double total=0;
        // Teacher-forced quality: -log p(next trajectory token) under this
        // routing configuration, scored outside the timed region.
        const int vocabSize=llama_vocab_n_tokens(vocab);
        double nll=0;int scored=0,top1=0;
        NSMutableArray *verifyTopTokens=[NSMutableArray array];
        const auto score=[&](const float *logits,llama_token next){
            float peak=logits[0];int best=0;
            for(int v=1;v<vocabSize;++v)if(logits[v]>peak){peak=logits[v];best=v;}
            double sum=0;for(int v=0;v<vocabSize;++v)sum+=std::exp(double(logits[v]-peak));
            nll+=std::log(sum)-double(logits[next]-peak);++scored;top1+=(best==next);
            [verifyTopTokens addObject:@(best)];
        };
        phone_fill_reset();
        std::vector<int64_t> blockStarts;
        double beginMs=0,processMs=0,syncMs=0,commitMs=0;
        uint64_t enc0=0,gpu0=0,exec0=0;phone_pipeline_times(&enc0,&gpu0,&exec0);
        uint64_t build0=0,inputs0=0,reused0=0;phone_graph_times(&build0,&inputs0,&reused0);
        uint64_t dtot0=0,dpre0=0,dub0=0;phone_decode_times(&dtot0,&dpre0,&dub0);
        unsigned long long disp0=0,bar0=0;phone_dispatch_counts(&disp0,&bar0);
        while (at+width<=trajectory.size() && ![self stopRequested]) {
            llama_batch_ext_clear(sequence.batch);
            for (int j=0;j<width;++j) {
                const int row=llama_batch_ext_add_token(sequence.batch,0,trajectory[at+j]);
                const int p=pos+j;
                llama_batch_ext_set_pos(sequence.batch,row,&p);
                llama_batch_ext_set_output_logits(sequence.batch,row,true);
            }
            const auto t0=Clock::now();
            blockStarts.push_back(ggml_time_us());
            phone_flash_verify_begin(pos);
            const auto t1=Clock::now();
            if (llama_process(sequence.ctx,LLAMA_PROCESS_TYPE_DECODE,sequence.batch))
                throw std::runtime_error("Verification replay failed");
            const auto t2=Clock::now();
            llama_synchronize(sequence.ctx);
            (void)llama_get_logits_ith(sequence.ctx,width-1);
            const auto t3=Clock::now();
            phone_flash_verify_commit(width,width);
            if(batchRba)phone_history_commit_rba_batch(width);
            beginMs+=since(t0,t1);processMs+=since(t1,t2);syncMs+=since(t2,t3);commitMs+=since(t3,Clock::now());
            const double ms=since(t0,Clock::now());
            blockMillis.push_back(ms);total+=ms;
            for (int j=0;j<width && at+j+1<trajectory.size();++j)
                score(llama_get_logits_ith(sequence.ctx,j),trajectory[at+j+1]);
            pos+=width;at+=width;
            phone_history_advance(sequence.ctx,pos);
        }
        if(getenv("PHONE_FILL_ACTIVE")){
            printf("verify_block_starts=");
            for(auto t:blockStarts)printf("%lld,",(long long)t);
            printf("\nverify_blocks_us=");
            for(double ms:blockMillis)printf("%.0f,",ms*1000);
            printf("\n");
            phone_fill_dump();
        }
        NSMutableArray *blocks=[NSMutableArray arrayWithCapacity:blockMillis.size()];
        for(double ms:blockMillis)[blocks addObject:@(ms)];
        uint64_t enc1=0,gpu1=0,exec1=0;phone_pipeline_times(&enc1,&gpu1,&exec1);
        uint64_t build1=0,inputs1=0,reused1=0;phone_graph_times(&build1,&inputs1,&reused1);
        uint64_t dtot1=0,dpre1=0,dub1=0;phone_decode_times(&dtot1,&dpre1,&dub1);
        unsigned long long disp1=0,bar1=0;phone_dispatch_counts(&disp1,&bar1);
        const double nblk=std::max<size_t>(1,blockMillis.size());
        NSDictionary *phases=@{@"begin":@(beginMs/nblk),@"process":@(processMs/nblk),@"sync":@(syncMs/nblk),@"commit":@(commitMs/nblk),
                               @"encode":@((enc1-enc0)/1000.0/nblk),@"gpu":@((gpu1-gpu0)/1000.0/nblk),@"exec":@((exec1-exec0)/1000.0/nblk),
                               @"build":@((build1-build0)/1000.0/nblk),@"inputs":@((inputs1-inputs0)/1000.0/nblk),@"reused":@(reused1-reused0),
                               @"decode":@((dtot1-dtot0)/1000.0/nblk),@"pre":@((dpre1-dpre0)/1000.0/nblk),@"ubatch":@((dub1-dub0)/1000.0/nblk),
                               @"dispatches":@((disp1-disp0)/nblk),@"barriers":@((bar1-bar0)/nblk)};
        sequence.complete=!_cancelled;
        return @{@"completed":@(!_cancelled),@"mode":@"verify",@"verifyWidth":@(width),
                 @"verifyPositions":@(at),@"verifyMillis":@(total),@"verifyBlockMillis":blocks,@"verifyPhases":phases,
                 @"verifyNLL":@(scored?nll/scored:0),@"verifyScored":@(scored),@"verifyTop1":@(top1),
                 @"verifyTopTokens":verifyTopTokens,
                 @"verifyReadBytes":@(phone_pread_bytes()-before),
                 @"verifyExpertBytes":@([&]{uint64_t w=0,r=0,t=0;phone_routing_cost(&w,&r,&t);return t-t0bytes;}()),
                 @"verifyIOWaitMillis":@([&]{uint64_t w=0,r=0,t=0;phone_routing_cost(&w,&r,&t);return (w-w0)/1000.0;}()),
                 @"promptEvalMillis":@(millis),@"promptTokens":@(ids.size()),
                 @"promptTokensDecoded":@(ids.size()-reused),@"promptTokensReused":@(reused),
                 @"prefillMode":resolvedPrefill,@"prefillPhases":prefillPhases,@"prefillBatchRows":@(cp.n_ubatch),
                 @"prefillReadBytes":@(prefillRead)};
    }
#endif
    int count=0,thinkingTokens=0,visibleTokens=0;
    const int thinkingBudget=[request[@"promptTemplate"][@"thinkingBudgetTokens"] intValue];
    bool thinking=thinkingBudget>0,forcedClose=false;
    Tokens close;
    if(thinking){
        append(close,vocab,@"</think>",true);
        if(close.size()!=1)throw std::runtime_error("Invalid thinking delimiter");
    }
    void (^progress)(int,int,BOOL)=request[@"reasoningProgress"];
    // The server keeps its input checkpoint for retries. A follow-up can also
    // resume the completed assistant turn held by this session.
    const bool retainReply=!noCapture && chat.length && thinkingBudget<=0;
    NSMutableString *replyText=retainReply ? [NSMutableString string] : nil;
    Tokens evaluatedReply;
    std::string pending;
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    Tokens generated;
#endif
    std::optional<Clock::time_point> firstToken;
    int rounds=0,proposed=0,accepted=0;
    DFlashDepth depthPolicy(depth);
    double verifyMillis=0,draftMillis=0;
    const auto emitToken=[&](llama_token id) {
        if(!firstToken)firstToken=Clock::now();
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
        generated.push_back(id);
#endif
        const bool wasThinking=thinking;
        if(thinking){
            if(id==close[0])thinking=false;
            else ++thinkingTokens;
            if(progress)progress(count+1,thinkingTokens,!thinking);
        }
        if(!wasThinking || [request[@"streamThinking"] boolValue]){
            if(!wasThinking)++visibleTokens;
            char small[512];int n=llama_token_to_piece(vocab,id,small,sizeof(small),0,true);
            if(n<0){
                std::vector<char> piece(-n);
                n=llama_token_to_piece(vocab,id,piece.data(),piece.size(),0,true);
                if(n<0)throw std::runtime_error("Could not decode Flash output");
                pending.append(piece.data(),n);
            }else pending.append(small,n);
            NSString *text=[[NSString alloc] initWithBytes:pending.data() length:pending.size() encoding:NSUTF8StringEncoding];
            if(text){if(emit)emit(text);[replyText appendString:text];pending.clear();}
        }
        ++count;
    };
    if (speculative) {
        // Each target draw uses the request sampler. A matching proposal lets
        // the next row supply the following draw with the same sampler state.
        double phaseSample=0,phaseCommit=0,phaseInject=0;
        llama_token anchor=llama_sampler_sample(sampler.get(),sequence.ctx,-1);
        if (!llama_vocab_is_eog(vocab,anchor))emitToken(anchor);
        while (![self stopRequested] && count<budget && !llama_vocab_is_eog(vocab,anchor)) {
            const int propose=std::min(depthPolicy.choose(),budget-count-1);
            const auto draftStart=Clock::now();
            const Tokens proposal=draft.propose(pos,anchor,propose);
            draftMillis+=since(draftStart,Clock::now());
            const int width=int(proposal.size());
            llama_batch_ext_clear(sequence.batch);
            for (int j=0;j<width;++j) {
                const int row=llama_batch_ext_add_token(sequence.batch,0,proposal[j]);
                const int at=pos+j;
                llama_batch_ext_set_pos(sequence.batch,row,&at);
                llama_batch_ext_set_output_logits(sequence.batch,row,true);
            }
            const auto verifyStart=Clock::now();
            phone_flash_verify_begin(pos);
            if (llama_process(sequence.ctx,LLAMA_PROCESS_TYPE_DECODE,sequence.batch))
                throw std::runtime_error("DFlash verification failed");
            llama_synchronize(sequence.ctx);
            verifyMillis+=since(verifyStart,Clock::now());
            const auto sampleStart=Clock::now();
            int used=0,matched=0;
            for (int j=0;j<width;++j) {
                anchor=llama_sampler_sample(sampler.get(),sequence.ctx,j);
                ++used;
                if (llama_vocab_is_eog(vocab,anchor))break;
                const bool match=j+1<width && anchor==proposal[j+1];
                accepted+=match;matched+=match;
                emitToken(anchor);
                if (!match || [self stopRequested])break;
            }
            depthPolicy.observe(width-1,matched);
            const auto commitStart=Clock::now();
            phaseSample+=since(sampleStart,commitStart);
            phone_flash_verify_commit(used,width);
            if(batchRba)phone_history_commit_rba_batch(used);
            if (used<width && !llama_memory_seq_rm(llama_get_memory(sequence.ctx),0,pos+used,-1))
                throw std::runtime_error("Could not roll back DFlash verification");
            if (!llama_memory_seq_rm(llama_get_memory(draft.ctx),0,pos,-1))
                throw std::runtime_error("Could not roll back the DFlash head");
            const auto injectStart=Clock::now();
            phaseCommit+=since(commitStart,injectStart);
            if (!_cancelled)draft.inject(pos,used);
            phaseInject+=since(injectStart,Clock::now());
            if (retainReply)evaluatedReply.insert(evaluatedReply.end(),proposal.begin(),proposal.begin()+used);
            pos+=used;
            phone_history_advance(sequence.ctx,pos);
            ++rounds;
            proposed+=width-1;
        }
        fprintf(stderr,"flash_dflash rounds=%d proposed=%d accepted=%d reused=%zu draft_reused=%d inject_ms=%.1f propose_ms=%.1f\n",
                rounds,proposed,accepted,reused,int(!draftState.empty() || resumeHot),draft.injectMillis,draft.proposeMillis);
        fprintf(stderr,"flash_round_phases sample_ms=%.1f commit_ms=%.1f inject_wall_ms=%.1f rounds=%d\n",phaseSample,phaseCommit,phaseInject,rounds);
    } else {
        while(![self stopRequested] && pos<limit && count<budget){
            forcedClose |= thinking && thinkingTokens>=thinkingBudget;
            auto id=thinking && forcedClose ? close[0] : llama_sampler_sample(sampler.get(),sequence.ctx,-1);
            if(llama_vocab_is_eog(vocab,id)){
                if(!thinking)break;
                id=close[0];forcedClose=true;
            }
            emitToken(id);
            if(pos+1>=limit || count==budget)break;
            sequence.step(&id,pos++,1,true);
            if (retainReply) evaluatedReply.push_back(id);
        }
    }
    const auto decodeDone=Clock::now();
    const uint64_t decodeRead=phone_pread_bytes()-readStart-prefillRead;
    uint64_t waitEnd=0,routeEnd=0,trafficEnd=0;
    phone_routing_cost(&waitEnd,&routeEnd,&trafficEnd);
    uint64_t encodeEnd=0,gpuEnd=0,execEnd=0;
    phone_pipeline_times(&encodeEnd,&gpuEnd,&execEnd);
    bool cleanSequence=true;
    if (!hasVision && replyText && count>0 && pending.empty() && !_cancelled) {
        // The UI serializes the assistant message again before saving. Use the
        // live sequence only when those tokens agree with what it evaluated.
        try {
            Tokens canonical(ids.begin(),ids.begin()+turnEnd);
            appendMessage(canonical,vocab,@{@"role":@"assistant",@"text":replyText});
            const size_t evaluated=ids.size()+evaluatedReply.size();
            if (evaluated==size_t(pos) && canonical.size()>=evaluated && canonical.size()-evaluated<=5 &&
                canonical.size()<=size_t(limit) && std::equal(ids.begin()+turnEnd,ids.end(),canonical.begin()+turnEnd) &&
                std::equal(evaluatedReply.begin(),evaluatedReply.end(),canonical.begin()+ids.size())) {
                // Finish the last sampled token and the chat-template delimiter.
                while (size_t(pos)<canonical.size() && !_cancelled) {
                    sequence.step(&canonical[pos],pos,1,false);
                    ++pos;
                }
                if (!_cancelled && millie_flash_save_prefix(sequence.ctx,canonical.data(),pos)) {
                    work.writeTokens(canonical);
                    snapshotDraft(work.path,canonical);
                    _completedChat=dest;
                    _completedTurn=std::move(workingCopy);
                    if(cleanSequence){
                        turnHolder->chat=dest;
                        turnHolder->tokens=std::move(canonical);
                        turnHolder->archivedTokens=size_t(millie_flash_archived_tokens());
                        turnHolder->nCtx=cp.n_ctx;
                        turnHolder->ubatch=cp.n_ubatch;
                        turnHolder->draftNCtx=useDraft ? draft.allocatedCtx : 0;
                        turnHolder->physicalSlots=physicalSlots ? atoi(physicalSlots) : 0;
                        turnHolder->stableArchiveRecords=millie_flash_archived_tokens()>0 ? activeStableArchiveRecords : 0;
                        turnHolder->slotPlan=getenv("PHONE_FLASH_SLOT_PLAN") ?: "";
                        turnHolder->balancedPlan=getenv("PHONE_FLASH_BALANCED_DECODE_BANKS") ?: "";
                        turnHolder->retainShortBanks=retainShortBanks;
                        turnHolder->useDraft=useDraft;
                        turnHolder->replayLayout=replayLayout;
                    }
                }
            }
        } catch(const std::exception &error) {
            cleanSequence=false;
            NSLog(@"Could not retain the completed Flash turn: %s",error.what());
        }
    }
    // Stop returns the user's input to the composer. A matching retry can
    // reuse this completed prompt batch even when the reply was interrupted.
    if(inputBlock){
        _pendingPrefix=std::move(inputBlock);
        _pendingChat=dest;
    }
    sequence.complete=cleanSequence && !_cancelled;
    if(sequence.complete && !turnHolder->tokens.empty() && turnHolder->tokens.size()==size_t(pos)){
        std::lock_guard<std::mutex> lock(_hotTurnMutex);
        _hotTurn=std::move(turnHolder);
    }
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
    NSMutableArray *generatedIds=[NSMutableArray arrayWithCapacity:generated.size()];
    for(auto id:generated)[generatedIds addObject:@(id)];
#endif
    return @{@"completed":@(!_cancelled),@"estimatedTokens":@(count),
#if defined(MILLIE_FLASH_BENCHMARK_REPLAY)
             @"generatedTokens":generatedIds,
             @"physicalSlots":@(physicalSlots?atoi(physicalSlots):0),
             @"balancedDecodeBanks":@(getenv("PHONE_FLASH_BALANCED_DECODE_BANKS")!=nullptr),
             @"resumedHot":@(resumeHot),@"deferredDecodeBanks":@(deferDecodeBanks),
             @"liveBatchRows":@(liveBatchLimit),@"slotPlan":@(getenv("PHONE_FLASH_SLOT_PLAN")!=nullptr),
#endif
             @"firstTokenMillis":@(firstToken?since(start,*firstToken):-1.0),
             @"decodeMillis":@(since(prefillDone,decodeDone)),
             @"prefillReadBytes":@(prefillRead),@"decodeReadBytes":@(decodeRead),
             @"decodeExpertBytes":@(trafficEnd-trafficStart),@"decodeIOWaitMillis":@((waitEnd-waitStart)/1000.0),
             @"decodeRoutingMillis":@((routeEnd-routeStart)/1000.0),
             @"decodeGPUMillis":@((gpuEnd-gpuStart)/1000.0),@"decodeEncodeMillis":@((encodeEnd-encodeStart)/1000.0),
             @"decodeExecMillis":@((execEnd-execStart)/1000.0),@"prefillGPUMillis":@(gpuStart/1000.0),
             @"speculative":@(speculative),@"rounds":@(rounds),@"proposed":@(proposed),@"accepted":@(accepted),
             @"verifyMillis":@(verifyMillis),@"draftMillis":@(draftMillis),@"draftDepth":@(speculative?depth:0),@"depthCounts":@[@(depthPolicy.counts[0]),@(depthPolicy.counts[1]),@(depthPolicy.counts[2]),@(depthPolicy.counts[3]),@(depthPolicy.counts[4])],@"visibleTokens":@(visibleTokens), @"thinkingTokens":@(thinkingTokens), @"thinkingStarted":@(thinkingBudget>0),
             @"thinkingForcedClosed":@(forcedClose), @"thinkingClosedNaturally":@(thinkingBudget>0 && !thinking && !forcedClose),
             @"prefillMode":resolvedPrefill,@"prefillPhases":prefillPhases,@"prefillBatchRows":@(cp.n_ubatch),
             @"modelLoadMillis":@0,@"promptEvalMillis":@(millis),@"promptTokens":@(ids.size()),
             @"promptTokensDecoded":@(ids.size()-initialReuse),@"promptTokensReused":@(initialReuse)};
}
@end
