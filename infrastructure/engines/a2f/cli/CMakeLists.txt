add_executable(a2f-cli)
target_sources(a2f-cli PRIVATE main.cpp)
target_link_libraries(a2f-cli PRIVATE audio2x CUDA::cudart)
set_target_properties(a2f-cli PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${A2F_BINARY_DIR}/bin)
