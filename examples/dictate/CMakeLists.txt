if (NOT APPLE)
    return()
endif()

set(TARGET whisper-dictate)

add_executable(${TARGET} MACOSX_BUNDLE
    dictate.mm
    DictationFormat.mm
    DictationFormat.h
    SmartRewrite.mm
    SmartRewrite.h
    WhisperEngine.mm
    WhisperEngine.h
)

# Compile the .mm sources with the C++ rule. Enabling the OBJCXX language from
# this subdirectory leaves CMAKE_OBJCXX_COMPILE_OBJECT unset on CMake 4.
set_source_files_properties(dictate.mm DictationFormat.mm SmartRewrite.mm WhisperEngine.mm PROPERTIES LANGUAGE CXX)

include(DefaultTargetOptions)

set_target_properties(${TARGET} PROPERTIES
    OUTPUT_NAME "Dictate"
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist"
    MACOSX_BUNDLE_BUNDLE_NAME "Dictate"
    MACOSX_BUNDLE_GUI_IDENTIFIER "org.ggml.whisper.dictate"
    MACOSX_BUNDLE_SHORT_VERSION_STRING "1.0"
    MACOSX_BUNDLE_BUNDLE_VERSION "1"
)

target_compile_options(${TARGET} PRIVATE -fobjc-arc)
target_link_libraries(${TARGET} PRIVATE
    whisper
    "-framework AppKit"
    "-framework AVFoundation"
    "-framework CoreGraphics"
    "-framework QuartzCore"
    "-framework ApplicationServices"
)

install(TARGETS ${TARGET} BUNDLE DESTINATION bin)
