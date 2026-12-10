cmake_minimum_required(VERSION 3.20)
project(MillieFlash LANGUAGES CXX OBJCXX)
get_filename_component(runtime "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
add_subdirectory(backend EXCLUDE_FROM_ALL)

if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(target MillieFlashRuntime)
    add_library(${target} SHARED Session.mm Session.h metal-profile.json)
    set_source_files_properties(metal-profile.json PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
    set_target_properties(${target} PROPERTIES FRAMEWORK TRUE PUBLIC_HEADER Session.h
        XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER com.llmsforall.MillieFlashRuntime
        MACOSX_FRAMEWORK_IDENTIFIER com.llmsforall.MillieFlashRuntime
        MACOSX_FRAMEWORK_SHORT_VERSION_STRING 1.0 MACOSX_FRAMEWORK_BUNDLE_VERSION 1
        INSTALL_NAME_DIR "@rpath" BUILD_WITH_INSTALL_NAME_DIR TRUE)
    target_link_options(${target} PRIVATE "LINKER:-exported_symbol,_OBJC_CLASS_$_MillieFlashSession"
        "LINKER:-exported_symbol,_OBJC_METACLASS_$_MillieFlashSession")
    install(TARGETS ${target} FRAMEWORK DESTINATION Frameworks)
else()
    set(target millie-serve-flash)
    add_executable(${target} ChatRunner.mm Session.mm "${runtime}/vendor/cpp-httplib/httplib.cpp")
    target_include_directories(${target} PRIVATE "${runtime}/common" "${runtime}/vendor")
    install(TARGETS ${target} RUNTIME DESTINATION bin)
    install(FILES metal-profile.json DESTINATION share/millie2/flash)
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        install(PROGRAMS "${runtime}/tools/millie2/chat.py" DESTINATION bin RENAME millie-chat)
        install(FILES "${runtime}/tools/millie2/millie-models.json" DESTINATION share/millie2)
    endif()
endif()
option(MILLIE_FLASH_BENCHMARK_REPLAY "Enable private Flash verification replay" OFF)
if(MILLIE_FLASH_BENCHMARK_REPLAY)
    target_compile_definitions(${target} PRIVATE MILLIE_FLASH_BENCHMARK_REPLAY=1)
endif()
target_compile_features(${target} PRIVATE cxx_std_17)
set_target_properties(${target} PROPERTIES OBJCXX_STANDARD 17)
target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>"
    "-ffile-prefix-map=${runtime}=millie-runtime" "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build")
target_link_libraries(${target} PRIVATE llama ggml ggml-cpu ggml-metal ggml-blas
    "-framework Foundation" "-framework Metal" "-framework Accelerate")
install(FILES backend/LICENSE DESTINATION share/millie2/flash)
