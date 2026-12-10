cmake_minimum_required(VERSION 3.20)
project(Minerva LANGUAGES C CXX ASM)

set(CMAKE_C_STANDARD 11)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Default to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -flto -DNDEBUG")
set(CMAKE_C_FLAGS_RELEASE "-O3 -march=native -flto -DNDEBUG")

# All targets need the project root on the include path
include_directories(${CMAKE_SOURCE_DIR})

# ── Static libraries ──────────────────────────────────────────────────────────

add_library(core STATIC
    core/bitboard.cpp
    core/zobrist.cpp
)

add_library(movegen STATIC
    movegen/magic.cpp
    movegen/attacks.cpp
    movegen/movegen.cpp
)
target_link_libraries(movegen PUBLIC core)

add_library(board STATIC
    board/position.cpp
    board/fen.cpp
)
target_link_libraries(board PUBLIC movegen core)

add_library(eval STATIC
    eval/eval.cpp
)
target_link_libraries(eval PUBLIC board movegen core)

# The network is compiled into the binaries.  -DMINERVA_NET=<file> picks another.
set(MINERVA_NET "${CMAKE_SOURCE_DIR}/nnue/minerva.nnue" CACHE FILEPATH "Network to build in")
if(NOT EXISTS "${MINERVA_NET}")
    message(FATAL_ERROR "Network file not found: ${MINERVA_NET}")
endif()
configure_file(nnue/embedded_net.S.in "${CMAKE_BINARY_DIR}/embedded_net.S" @ONLY)
set_source_files_properties("${CMAKE_BINARY_DIR}/embedded_net.S"
    PROPERTIES OBJECT_DEPENDS "${MINERVA_NET}")

add_library(nnue STATIC
    nnue/nnue.cpp
    "${CMAKE_BINARY_DIR}/embedded_net.S"
)
target_link_libraries(nnue PUBLIC board core)

# eval depends on nnue (calls nnue_evaluate / nnue_loaded)
target_link_libraries(eval PUBLIC nnue)

# Syzygy tablebase probing (Fathom, MIT; see third_party/fathom/LICENSE)
add_library(fathom STATIC third_party/fathom/tbprobe.c)
target_include_directories(fathom PRIVATE third_party/fathom)
target_include_directories(fathom PUBLIC third_party/fathom)

add_library(search_lib STATIC
    search/book.cpp
    search/syzygy.cpp
    search/search.cpp
    search/personality.cpp
)
target_link_libraries(search_lib PUBLIC eval nnue board movegen core fathom)

# ── Executables ───────────────────────────────────────────────────────────────

add_executable(minerva uci/uci.cpp)
target_link_libraries(minerva PRIVATE search_lib eval nnue board movegen core)

add_executable(perft tools/perft.cpp)
target_link_libraries(perft PRIVATE board movegen core)

add_executable(explain tools/explain.cpp)
target_link_libraries(explain PRIVATE eval nnue board movegen core)

add_executable(datagen tools/datagen.cpp)
target_link_libraries(datagen PRIVATE search_lib eval nnue board movegen core)

# ── Test suite (Catch2 amalgamated) ───────────────────────────────────────────

add_executable(minerva_tests
    tests/test_main.cpp
    tests/test_bitboard.cpp
    tests/test_fen.cpp
    tests/test_perft.cpp
    tests/test_nnue.cpp
    tests/test_nnue_incremental.cpp
    tests/test_uci_moves.cpp
    tests/test_features.cpp
    tests/test_book_syzygy.cpp
)
target_link_libraries(minerva_tests PRIVATE search_lib eval nnue board movegen core)

enable_testing()
add_test(NAME minerva_tests COMMAND minerva_tests)
