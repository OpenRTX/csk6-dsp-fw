# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 EA5JQP
cmake_minimum_required(VERSION 3.10)
include(${SDK_PATH}/cmake/sdk.cmake)

project(venus_cp)
add_binary_target(${PROJECT_NAME})

target_sources(${PROJECT_NAME} PRIVATE
    main.c
)

# LUNA: ListenAI's NPU ("LUNA"/MVA) library for venus_hifi4, prebuilt, from
# github.com/LISTENAI/thinker (executor/libs/venus/chip). See third_party/luna.
set(LUNA_DIR ${SDK_PATH}/third_party/luna)
target_include_directories(${PROJECT_NAME} PRIVATE ${LUNA_DIR}/include)

target_link_libraries(${PROJECT_NAME} PRIVATE
    ${LUNA_DIR}/lib/libluna.a
    bsp
    driver
)

set_link_script(${PROJECT_NAME} ${SDK_PATH}/boards/c62)
