set(tutorial_tokenizer_assets "" CACHE PATH "Directory containing the Millie 2 chat template and exported tokenizer")
set(tutorial_bundle_id "org.llmsforall.millie.example" CACHE STRING "iPhone tutorial bundle identifier")
set(tutorial_data "${tutorial_tokenizer_assets}/chat_template.jinja"
  "${tutorial_tokenizer_assets}/demo-tokenizer.json" "${tutorial_tokenizer_assets}/vocab-bytes.json")
foreach(asset IN LISTS tutorial_data)
  if(NOT EXISTS "${asset}")
    message(FATAL_ERROR "Set tutorial_tokenizer_assets to the published Millie 2 template and exported tokenizer")
  endif()
endforeach()
get_filename_component(millie2 "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
list(TRANSFORM ios_assets PREPEND "${millie2}/")
list(TRANSFORM ios_ternary_assets PREPEND "${millie2}/")
list(TRANSFORM apple_streaming_engine PREPEND "${millie2}/")
set(tutorial_profiles "${millie2}/apple/phone-validated-profile.json"
  "${millie2}/apple/release-sampling-policy.json" "${millie2}/apple/ternary-sampling-policy.json")
set(tutorial_flash_release_framework "" CACHE PATH "iPhone release asset directory or Millie2FlashChat.framework")
if(tutorial_flash_release_framework)
  set(flash_manifest "${tutorial_flash_release_framework}/flash-portable-model.json")
  file(READ "${flash_manifest}" flash_release)
  string(JSON draft_name GET "${flash_release}" bundled_draft name)
  string(JSON draft_size GET "${flash_release}" bundled_draft bytes)
  string(JSON draft_hash GET "${flash_release}" bundled_draft sha256)
  string(JSON flash_backend GET "${flash_release}" backend)
  if(NOT flash_backend STREQUAL "flash" OR NOT draft_name MATCHES "^[A-Za-z0-9][A-Za-z0-9_.-]*[.]gguf$")
    message(FATAL_ERROR "The supplied framework has an invalid Flash release manifest")
  endif()
  set(flash_draft "${tutorial_flash_release_framework}/${draft_name}")
  file(SIZE "${flash_draft}" actual_size)
  file(SHA256 "${flash_draft}" actual_hash)
  if(NOT actual_size EQUAL draft_size OR NOT actual_hash STREQUAL draft_hash)
    message(FATAL_ERROR "The tutorial draft does not match the pinned Flash release")
  endif()
  file(SHA256 "${tutorial_flash_release_framework}/metal-profile.json" release_profile)
  file(SHA256 "${millie2}/apple/flash/metal-profile.json" example_profile)
  if(NOT release_profile STREQUAL example_profile)
    message(FATAL_ERROR "Build the example from the runtime source used by the iPhone release")
  endif()
  configure_file("${flash_manifest}" "${CMAKE_CURRENT_BINARY_DIR}/flash-portable-model.json" COPYONLY)
  configure_file("${flash_draft}" "${CMAKE_CURRENT_BINARY_DIR}/${draft_name}" COPYONLY)
  set(tutorial_flash_licenses "${tutorial_flash_release_framework}/LICENSE" "${tutorial_flash_release_framework}/NOTICE")
  set_source_files_properties(${tutorial_flash_licenses} PROPERTIES XCODE_EXPLICIT_FILE_TYPE text)
  set(tutorial_flash_resources "${CMAKE_CURRENT_BINARY_DIR}/flash-portable-model.json"
    "${CMAKE_CURRENT_BINARY_DIR}/${draft_name}" ${tutorial_flash_licenses})
  foreach(kernel IN ITEMS flash-base.metallib flash-tensor.metallib)
    set(library "${tutorial_flash_release_framework}/${kernel}")
    if(EXISTS "${library}")
      set_source_files_properties("${library}" TARGET_DIRECTORY MillieFlashRuntime PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
      target_sources(MillieFlashRuntime PRIVATE "${library}")
    endif()
  endforeach()
endif()
set_source_files_properties(${ios_assets} PROPERTIES MACOSX_PACKAGE_LOCATION Resources/assets)
set_source_files_properties(${ios_ternary_assets} PROPERTIES MACOSX_PACKAGE_LOCATION Resources/assets-ternary)
set_source_files_properties(${tutorial_data} ${tutorial_profiles} ${tutorial_flash_resources} "${MILLIE_IOS_METALLIB}" models.json
  PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
add_executable(MillieTutorial MACOSX_BUNDLE App.mm Runtime.mm Legacy.mm Host.mm models.json
  ${apple_streaming_engine} ${ios_assets} ${ios_ternary_assets} ${tutorial_data} ${tutorial_profiles} ${tutorial_flash_resources}
  "${millie2}/../../common/jinja/lexer.cpp" "${millie2}/../../common/jinja/parser.cpp"
  "${millie2}/../../common/jinja/runtime.cpp" "${millie2}/../../common/jinja/value.cpp"
  "${millie2}/../../common/jinja/string.cpp" "${millie2}/../../common/unicode.cpp"
  "${MILLIE_IOS_METALLIB}")
set_target_properties(MillieTutorial PROPERTIES
  MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist"
  MACOSX_BUNDLE_GUI_IDENTIFIER "${tutorial_bundle_id}"
  XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "${tutorial_bundle_id}"
  XCODE_ATTRIBUTE_CLANG_ENABLE_OBJC_ARC YES
  XCODE_ATTRIBUTE_LD_RUNPATH_SEARCH_PATHS "@executable_path/Frameworks"
  XCODE_EMBED_FRAMEWORKS MillieFlashRuntime
  XCODE_EMBED_FRAMEWORKS_CODE_SIGN_ON_COPY YES
  CXX_STANDARD 17 OBJCXX_STANDARD 17)
if(MILLIE_IOS_INCREASED_MEMORY)
  set_target_properties(MillieTutorial PROPERTIES XCODE_ATTRIBUTE_CODE_SIGN_ENTITLEMENTS
    "${millie2}/apple/ios/IncreasedMemory.entitlements")
endif()
target_compile_definitions(MillieTutorial PRIVATE MILLIE_MAPPED_RESIDENCY_FIX=1)
option(MILLIE_IOS_TUTORIAL_SMOKE "Build the local tutorial UI smoke test" OFF)
if(MILLIE_IOS_TUTORIAL_SMOKE)
  target_compile_definitions(MillieTutorial PRIVATE MILLIE_IOS_TUTORIAL_SMOKE=1)
  target_sources(MillieTutorial PRIVATE DemoCapture.mm)
  target_link_libraries(MillieTutorial PRIVATE "-framework AVFoundation" "-framework CoreMedia" "-framework CoreVideo")
endif()
target_compile_options(MillieTutorial PRIVATE -march=armv8.2-a+fp16 "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
target_include_directories(MillieTutorial PRIVATE "${MILLIE_IOS_MLX_HEADERS}" "${millie2}/../../common" "${millie2}/../../vendor")
find_library(tutorial_type_identifiers UniformTypeIdentifiers REQUIRED)
target_link_libraries(MillieTutorial PRIVATE MillieFlashRuntime "${MILLIE_IOS_MLX_ARCHIVE}" "${tutorial_type_identifiers}" z
  "-framework UIKit" "-framework Foundation" "-framework Metal" "-framework Accelerate"
  "-framework QuartzCore" "-framework CoreGraphics")
