set(EDGE_TEST_DEPENDS
  FileCheck
  edge-opt
  edge-runner
)

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

add_lit_testsuite(check-edge "Running the edge compiler regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${EDGE_TEST_DEPENDS}
)
set_target_properties(check-edge PROPERTIES FOLDER "Tests")
