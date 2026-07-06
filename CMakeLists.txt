cmake_minimum_required(VERSION 3.20)
project(Minerva LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Default to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -flto -DNDEBUG")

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

add_library(nnue STATIC
    nnue/nnue.cpp
)
target_link_libraries(nnue PUBLIC board core)

# eval depends on nnue (calls nnue_evaluate / nnue_loaded)
target_link_libraries(eval PUBLIC nnue)

add_library(search_lib STATIC
    search/search.cpp
    search/book.cpp
    search/syzygy.cpp
    search/personality.cpp
)
target_link_libraries(search_lib PUBLIC eval nnue board movegen core)

# ── Executables ───────────────────────────────────────────────────────────────

add_executable(minerva uci/uci.cpp)
target_link_libraries(minerva PRIVATE search_lib eval nnue board movegen core)

add_executable(perft tools/perft.cpp)
target_link_libraries(perft PRIVATE board movegen core)

add_executable(explain tools/explain.cpp)
target_link_libraries(explain PRIVATE eval nnue board movegen core)

# ── Test suite (Catch2 amalgamated) ───────────────────────────────────────────

add_executable(minerva_tests
    tests/test_main.cpp
    tests/test_bitboard.cpp
    tests/test_fen.cpp
    tests/test_perft.cpp
    tests/test_nnue.cpp
)
target_link_libraries(minerva_tests PRIVATE eval nnue board movegen core)

enable_testing()
add_test(NAME minerva_tests COMMAND minerva_tests)
