cmake_minimum_required(VERSION 3.20)
project(Millie2Runner VERSION 0.3.0 LANGUAGES CXX)

function(install_chat_assets)
    if(WIN32)
        set(launcher millie-chat.py)
    else()
        set(launcher millie-chat)
    endif()
    install(PROGRAMS chat.py DESTINATION bin RENAME ${launcher})
    install(FILES millie-models.json apple/export_tokenizer.py apple/release-sampling-policy.json
        apple/ternary-sampling-policy.json DESTINATION share/millie2)
    install(FILES README.md DESTINATION share/millie2 RENAME runtime-guide.md)
    install(FILES vulkan/README.md DESTINATION share/millie2/vulkan)
endfunction()

if(WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_subdirectory(vulkan)
    add_subdirectory(flash)
    if(TARGET millie-serve)
        install_chat_assets()
    endif()
    return()
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Android")
    set(MILLIE_ANDROID_GGML_INCLUDE "" CACHE PATH "Include directory for the Millie Hexagon ggml build")
    set(MILLIE_ANDROID_GGML_LIB "" CACHE PATH "Library directory for the Millie Hexagon ggml build")
    set(MILLIE_OPENCL_HEADERS "" CACHE PATH "Directory containing CL/cl.h")
    find_path(MILLIE_GGML_HEADERS ggml-backend.h PATHS "${MILLIE_ANDROID_GGML_INCLUDE}" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    find_path(MILLIE_CL_HEADERS CL/cl.h PATHS "${MILLIE_OPENCL_HEADERS}" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    find_library(MILLIE_GGML ggml PATHS "${MILLIE_ANDROID_GGML_LIB}" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    find_library(MILLIE_GGML_BASE ggml-base PATHS "${MILLIE_ANDROID_GGML_LIB}" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)

    add_executable(millie-run android/runner.cpp)
    add_executable(millie-run-ternary android/ternary.cpp)
    add_executable(millie-compact android/compact.cpp)
    target_compile_features(millie-compact PRIVATE cxx_std_17)
    target_include_directories(millie-compact PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../vendor")
    add_executable(millie-prepack-q3 android/prepack-q3.cpp)
    add_executable(millie-prepack-ternary android/prepack-ternary.cpp)
    target_compile_features(millie-prepack-q3 PRIVATE cxx_std_17)
    target_include_directories(millie-prepack-q3 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../vendor")
    foreach(runner IN ITEMS millie-run millie-run-ternary millie-prepack-ternary)
        target_compile_features(${runner} PRIVATE cxx_std_17)
        target_include_directories(${runner} PRIVATE
            "${MILLIE_GGML_HEADERS}"
            "${MILLIE_CL_HEADERS}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../vendor"
        )
        target_link_libraries(${runner} PRIVATE "${MILLIE_GGML}" "${MILLIE_GGML_BASE}" dl)
    endforeach()
    return()
endif()

set(apple_streaming_engine
    apple/ios/engine/NativeModel.cpp
    apple/ios/engine/NativePrefill.cpp
    apple/ios/engine/LayerPrefill.cpp
    apple/ios/engine/PooledMoe.cpp
)

if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    enable_language(OBJCXX)
    add_subdirectory(apple/flash)
    set(MILLIE_IOS_MLX_INCLUDE "" CACHE PATH "MLX source root containing mlx/mlx.h")
    set(MILLIE_IOS_MLX_ARCHIVE "" CACHE FILEPATH "iPhoneOS MLX archive with mapped allocator")
    set(MILLIE_IOS_METALLIB "" CACHE FILEPATH "iPhoneOS MLX Metal shader library")
    option(MILLIE_IOS_INCREASED_MEMORY "Enable the increased memory limit entitlement" OFF)
    set(MILLIE_IOS_BUNDLE_ID "org.llmsforall.millieruntime.smoke" CACHE STRING "iOS app bundle identifier")
    find_path(MILLIE_IOS_MLX_HEADERS mlx/mlx.h PATHS "${MILLIE_IOS_MLX_INCLUDE}"
        NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    foreach(required IN ITEMS MILLIE_IOS_MLX_ARCHIVE MILLIE_IOS_METALLIB)
        if(NOT EXISTS "${${required}}")
            message(FATAL_ERROR "Set ${required} to an iPhoneOS build artifact")
        endif()
    endforeach()

    set(ios_assets
        apple/assets/chunk-gdn-unit.json
        apple/assets/chunk-gdn-unit.f32
        apple/assets/kernels.json
        apple/assets/manifest.json
        apple/assets/smoke-prompt.json
        apple/assets/q4-tuning.json
        apple/assets/q4-tuning-v2.json
        apple/assets/q4-tuning-v3.json
    )
    set_source_files_properties(${ios_assets} PROPERTIES MACOSX_PACKAGE_LOCATION Resources/assets)
    set(ios_ternary_assets
        apple/assets-ternary/kernels.json
        apple/assets-ternary/manifest.json
        apple/assets-ternary/q4-tuning.json
        apple/assets-ternary/q4-tuning-v2.json
        apple/assets-ternary/q4-tuning-v3.json
    )
    set_source_files_properties(${ios_ternary_assets} PROPERTIES MACOSX_PACKAGE_LOCATION Resources/assets-ternary)
    set_source_files_properties(apple/phone-validated-profile.json apple/release-sampling-policy.json apple/ternary-sampling-policy.json "${MILLIE_IOS_METALLIB}"
        PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
    add_executable(MillieSmoke MACOSX_BUNDLE
        apple/ios/SmokeApp.mm
        apple/phone-validated-profile.json
        ${apple_streaming_engine}
        ${ios_assets}
        ${ios_ternary_assets}
        apple/release-sampling-policy.json
        apple/ternary-sampling-policy.json
        "${MILLIE_IOS_METALLIB}"
    )
    set_target_properties(MillieSmoke PROPERTIES
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/apple/ios/Info.plist"
        MACOSX_BUNDLE_GUI_IDENTIFIER "${MILLIE_IOS_BUNDLE_ID}"
        XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "${MILLIE_IOS_BUNDLE_ID}"
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED YES
        OBJCXX_STANDARD 17
        OBJCXX_STANDARD_REQUIRED YES
    )
    if(MILLIE_IOS_INCREASED_MEMORY)
        target_compile_definitions(MillieSmoke PRIVATE MILLIE_IOS_INCREASED_MEMORY=1)
        set_target_properties(MillieSmoke PROPERTIES XCODE_ATTRIBUTE_CODE_SIGN_ENTITLEMENTS
            "${CMAKE_CURRENT_SOURCE_DIR}/apple/ios/IncreasedMemory.entitlements")
    endif()
    target_include_directories(MillieSmoke PRIVATE
        "${MILLIE_IOS_MLX_HEADERS}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../vendor"
    )
    target_compile_definitions(MillieSmoke PRIVATE MILLIE_MAPPED_RESIDENCY_FIX=1)
    target_compile_options(MillieSmoke PRIVATE
        -march=armv8.2-a+fp16
        "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>"
    )
    target_link_libraries(MillieSmoke PRIVATE "${MILLIE_IOS_MLX_ARCHIVE}" z)
    foreach(framework IN ITEMS UIKit Foundation Metal Accelerate QuartzCore CoreGraphics UniformTypeIdentifiers)
        find_library(MILLIE_IOS_${framework} ${framework} REQUIRED)
        target_link_libraries(MillieSmoke PRIVATE "${MILLIE_IOS_${framework}}")
    endforeach()
    option(MILLIE_IOS_TUTORIAL "Build the Millie iPhone example" OFF)
    if(MILLIE_IOS_TUTORIAL)
        add_subdirectory(apple/tutorial)
    endif()
    return()
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    message(FATAL_ERROR "Unsupported target for the Millie 2 native runner.")
endif()
enable_language(OBJCXX)

add_subdirectory(apple/flash)
set(MILLIE_MLX_ROOT "" CACHE PATH "Directory containing MLX include and lib directories")
find_path(MILLIE_MLX_INCLUDE mlx/mlx.h PATHS "${MILLIE_MLX_ROOT}/include" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
find_library(MILLIE_MLX_LIBRARY mlx PATHS "${MILLIE_MLX_ROOT}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)

set(mac_engine
    apple/engine/NativeModel.cpp
    apple/engine/NativePrefill.cpp
    apple/engine/LayerPrefill.cpp
    apple/engine/PooledMoe.cpp
)
add_executable(millie-run apple/bench.mm apple/event_compat.mm ${mac_engine})
add_library(millie-mac-q3 SHARED apple/MacQ3.mm apple/event_compat.mm ${mac_engine})
target_compile_definitions(millie-mac-q3 PRIVATE MILLIE_MAC_CHAT=1)
set_target_properties(millie-mac-q3 PROPERTIES CXX_VISIBILITY_PRESET hidden
    OBJCXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
add_executable(millie-run-streaming apple/StreamRunner.mm apple/event_compat.mm ${apple_streaming_engine})
add_executable(millie-serve
    apple/ChatRunner.mm
    apple/event_compat.mm
    ${apple_streaming_engine}
    ../../common/jinja/lexer.cpp
    ../../common/jinja/parser.cpp
    ../../common/jinja/runtime.cpp
    ../../common/jinja/value.cpp
    ../../common/jinja/string.cpp
    ../../common/unicode.cpp
    ../../vendor/cpp-httplib/httplib.cpp
)
target_include_directories(millie-serve PRIVATE ../../common)
foreach(runner IN ITEMS millie-run-streaming millie-serve)
    target_link_libraries(${runner} PRIVATE millie-mac-q3)
endforeach()

foreach(runner IN ITEMS millie-run millie-run-streaming millie-serve millie-mac-q3)
    set_target_properties(${runner} PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED YES
        OBJCXX_STANDARD 17
        OBJCXX_STANDARD_REQUIRED YES
        INSTALL_RPATH "@loader_path/../lib"
    )
    target_include_directories(${runner} PRIVATE
        "${MILLIE_MLX_INCLUDE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../vendor"
    )
    target_compile_definitions(${runner} PRIVATE MILLIE_MAPPED_RESIDENCY_FIX=1)
    target_compile_options(${runner} PRIVATE
        -march=armv8.2-a+fp16
        "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>"
    )
    target_link_libraries(${runner} PRIVATE
        "${MILLIE_MLX_LIBRARY}"
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
        "${ACCELERATE_FRAMEWORK}"
    )
endforeach()


install(TARGETS millie-run millie-run-streaming millie-serve RUNTIME DESTINATION bin)
install(TARGETS millie-mac-q3 LIBRARY DESTINATION lib)
install_chat_assets()
install(DIRECTORY apple/assets apple/assets-ternary DESTINATION share/millie2)
install(FILES apple/mac-optimized-profile.json apple/phone-validated-profile.json DESTINATION share/millie2)
install(FILES "${MILLIE_MLX_LIBRARY}" "${MILLIE_MLX_ROOT}/lib/mlx.metallib" DESTINATION lib)
