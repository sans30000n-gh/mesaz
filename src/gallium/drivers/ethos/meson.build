# Copyright 2019 Google, Inc
# SPDX-License-Identifier: MIT

ethos_registers = custom_target(
  'ethos_registers.h',
  input : ['gen_parser.py', 'gen_header.py', 'registers.xml'],
  output : 'ethos_registers.h',
  command : [prog_python, '@INPUT1@', '--rnn', '.', '--xml', '@INPUT2@', 'c-defines'],
  capture : true,
)

files_ethos = files(
  'ethos_cmd.c',
  'ethos_coefs.c',
  'ethos_device.c',
  'ethos_lower.c',
  'ethos_ml.c',
  'mlw_codec/mlw_encode.c',
)

libethos = static_library(
  'ethos',
  [files_ethos, ethos_registers],
  include_directories : [inc_gallium_aux, inc_gallium, inc_include, inc_src],
  gnu_symbol_visibility : 'hidden',
  dependencies : [idep_mesautil, dep_libdrm],
)

driver_ethos = declare_dependency(
  compile_args : '-DGALLIUM_ETHOS',
  link_with : [libethoswinsys, libethos]
)
