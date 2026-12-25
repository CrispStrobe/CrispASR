# Open JTalk 1.11 text-analysis libraries (tsukumijima fork) exactly as vendored by pyopenjtalk-plus 0.4.1.post11
# (sdist sha256 030f774945f967ce8e15a7c014ecfb0d2ed0ed01c74777ae21721a03590dfbf1, lib/open_jtalk/src), used by the
# Pokka TTS Japanese frontend. Modified BSD licence: COPYING. Only text processing (MeCab, NJD, JPCommon labels) is
# built -- no HTS engine, no dictionary sources, no programs. CMakeLists.upstream.txt is the original build file;
# this wrapper keeps its checks and definitions but writes config.h into the build tree and scopes every flag to
# the target.
cmake_minimum_required(VERSION 3.14)
set(OPEN_JTALK_VERSION 1.11)
set(PACKAGE_BUGREPORT "https://github.com/tsukumijima/open_jtalk/")
set(PACKAGE_NAME "open_jtalk")
set(PACKAGE_VERSION ${OPEN_JTALK_VERSION})
set(PACKAGE_STRING "${PACKAGE_NAME} ${PACKAGE_VERSION}")
set(PACKAGE "open_jtalk")
set(OJT_DIRS jpcommon mecab2njd njd njd2jpcommon njd_set_accent_phrase njd_set_accent_type njd_set_digit
             njd_set_long_vowel njd_set_pronunciation njd_set_unvoiced_vowel text2mecab)
set(OJT_SOURCES)
foreach(d ${OJT_DIRS} mecab/src)
  aux_source_directory(${d} _src)
  list(APPEND OJT_SOURCES ${_src})
  set(_src)
endforeach()
include(CheckIncludeFiles)
include(CheckFunctionExists)
include(CheckLibraryExists)
include(CheckTypeSize)
foreach(h ctype.h dirent.h fcntl.h inttypes.h io.h memory.h stdint.h stdlib.h strings.h string.h sys/mman.h
          sys/stat.h sys/times.h sys/types.h unistd.h windows.h)
  string(TOUPPER "HAVE_${h}" _v)
  string(REGEX REPLACE "[/.]" "_" _v "${_v}")
  check_include_files(${h} ${_v})
endforeach()
check_function_exists(getenv HAVE_GETENV)
check_function_exists(getpagesize HAVE_GETPAGESIZE)
check_function_exists(mmap HAVE_MMAP)
check_function_exists(opendir HAVE_OPENDIR)
check_function_exists(setjmp HAVE_SETJMP)
check_function_exists(sqrt HAVE_SQRT)
check_function_exists(strstr HAVE_STRSTR)
check_library_exists(m sqrt "" HAVE_LIBM)
check_type_size(char SIZEOF_CHAR)
check_type_size(int SIZEOF_INT)
check_type_size(long SIZEOF_LONG)
check_type_size("long long" SIZEOF_LONG_LONG)
check_type_size(short SIZEOF_SHORT)
check_type_size(size_t SIZEOF_SIZE_T)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/mecab/config.h.in ${CMAKE_CURRENT_BINARY_DIR}/ojt_config/config.h)
add_library(openjtalk STATIC ${OJT_SOURCES})
set_target_properties(openjtalk PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 14)
target_include_directories(openjtalk PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/ojt_config)
target_include_directories(openjtalk PUBLIC jpcommon mecab/src mecab2njd njd njd2jpcommon njd_set_accent_phrase
                           njd_set_accent_type njd_set_digit njd_set_long_vowel njd_set_pronunciation
                           njd_set_unvoiced_vowel text2mecab)
target_compile_definitions(openjtalk PRIVATE HAVE_CONFIG_H DIC_VERSION=102 MECAB_DEFAULT_RC="dummy"
                           MECAB_WITHOUT_SHARE_DIC PACKAGE="open_jtalk" VERSION="${OPEN_JTALK_VERSION}"
                           CHARSET_UTF_8 MECAB_CHARSET=utf-8 MECAB_UTF8_USE_ONLY)
if(MSVC)
  # /utf-8 = source + execution charset UTF-8 (the project may pass /utf-8 too; it conflicts with /source-charset)
  target_compile_options(openjtalk PRIVATE /utf-8 /w)
else()
  target_compile_options(openjtalk PRIVATE -finput-charset=UTF-8 -fexec-charset=UTF-8 -w)
endif()
