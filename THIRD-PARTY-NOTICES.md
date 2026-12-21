StyleTTS2-rs (amp_voicechanger_cloner) - third-party notices
===========================================================

This repository is licensed under GPL-3.0-or-later (see LICENSE).
It combines original Rust code with the third-party components below.
Each Rust crate is listed under the licence its package declares; full
licence texts ship with each crate on crates.io.

Bundled / derived components
----------------------------
- eSpeak NG 1.52.0 (engine statically linked via the espeak-rs / espeak-rs-sys
  crates; espeak-ng-data files embedded in the binary and extracted at runtime)
  License: GPL-3.0-or-later
  Copyright: eSpeak NG contributors (https://github.com/espeak-ng/espeak-ng)
  Source: https://github.com/espeak-ng/espeak-ng

- StyleTTS 2 model architecture, inference pipeline and weight conversion logic
  ported from https://github.com/yl4579/StyleTTS2
  License: MIT
  Copyright (c) StyleTTS 2 authors (Yinghao Aaron Li, Cong Han, Vinay S. Raghavan,
  Gavin Mischler, Nima Mesgarani)

- Whisper model implementation via candle-transformers (Hugging Face candle)
  and Whisper mel filter banks (melfilters.bytes / melfilters128.bytes from
  candle-examples, adapted from whisper.cpp).
  License: MIT OR Apache-2.0
  Copyright (c) Hugging Face, Inc.; OpenAI Whisper (MIT); ggml/whisper.cpp (MIT)

- Pre-trained models (downloaded separately, not part of this repository):
  * yl4579/StyleTTS2-LibriTTS (epochs_2nd_00020.pth) and its PL-BERT weights
    - subject to the StyleTTS 2 pre-trained model usage terms; see upstream
      https://github.com/yl4579/StyleTTS2 (listeners must be informed that
      speech is synthesized unless the voice's speaker granted permission).
  * openai/whisper-base.en - MIT License (OpenAI)

Build-time tools (not redistributed with the binary)
---------------------------------------------------
- Rust toolchain (MIT OR Apache-2.0), CMake (BSD-3-Clause), LLVM/libclang
  (Apache-2.0 WITH LLVM-exception), CUDA Toolkit / nvcc (NVIDIA CUDA Toolkit
  EULA), Microsoft Visual C++ build tools.

Rust dependencies
-----------------

-------------------------------------------------------------------------------
License: MIT OR Apache-2.0
-------------------------------------------------------------------------------
  ahash 0.8.17
  allocator-api2 0.2.22
  android_system_properties 0.1.7
  anstream 1.0.1
  anstyle 1.0.15
  anstyle-parse 1.0.1
  anstyle-query 1.1.6
  anstyle-wincon 3.0.12
  anyhow 1.0.105
  arrayvec 0.7.9
  base64 0.22.1
  bitflags 2.13.2
  block-buffer 0.10.4
  bumpalo 3.20.4
  candle-core 0.11.1
  candle-kernels 0.11.1
  candle-nn 0.11.1
  candle-transformers 0.11.1
  cc 1.15.0
  cfg-if 1.0.5
  chacha20 0.10.2
  chunked_transfer 1.5.0
  clap 4.6.10
  clap_builder 4.6.10
  clap_derive 4.6.9
  clap_lex 1.1.2
  cmake 0.1.58
  colorchoice 1.0.6
  cpufeatures 0.2.17
  cpufeatures 0.3.2
  crc32fast 1.5.6
  crossbeam-deque 0.8.8
  crossbeam-epoch 0.9.21
  crossbeam-utils 0.8.23
  crypto-common 0.1.7
  cudaforge 0.1.7
  cudarc 0.19.10
  daachorse 3.0.3
  dary_heap 0.3.9
  dasp_sample 0.11.0
  derive_builder 0.20.2
  derive_builder_core 0.20.2
  derive_builder_macro 0.20.2
  digest 0.10.7
  displaydoc 0.2.7
  either 1.19.0
  env_home 0.1.0
  errno 0.3.15
  find-msvc-tools 0.1.18
  flate2 1.1.11
  form_urlencoded 1.2.3
  futures-core 0.3.34
  futures-task 0.3.34
  futures-util 0.3.34
  getrandom 0.2.17
  getrandom 0.3.4
  getrandom 0.4.4
  glob 0.3.4
  half 2.7.1
  hashbrown 0.16.1
  hashbrown 0.17.2
  heck 0.5.0
  hermit-abi 0.5.3
  home 0.5.12
  httpdate 1.0.4
  idna 1.1.0
  is_terminal_polyfill 1.70.2
  itertools 0.12.1
  itertools 0.14.0
  itoa 1.0.19
  jni 0.22.5
  jni-macros 0.22.5
  jni-sys 0.3.1
  jni-sys 0.4.1
  jni-sys-macros 0.4.1
  js-sys 0.3.107
  lazy_static 1.5.1
  libc 0.2.192
  lock_api 0.4.14
  log 0.4.35
  memmap2 0.9.12
  monostate 0.1.18
  monostate-impl 0.1.18
  ndk 0.9.0
  ndk-context 0.1.1
  ndk-sys 0.6.0+11769913
  num-bigint 0.4.8
  num-complex 0.4.6
  num-derive 0.4.2
  num-integer 0.1.47
  num-rational 0.4.2
  num-traits 0.2.19
  num_cpus 1.17.0
  once_cell 1.21.4
  once_cell_polyfill 1.70.2
  parking_lot 0.12.5
  parking_lot_core 0.9.12
  paste 1.0.15
  pastey 0.2.3
  percent-encoding 2.3.2
  pkg-config 0.3.34
  ppv-lite86 0.2.21
  prettyplease 0.2.37
  primal-check 0.3.4
  proc-macro-crate 3.5.0
  proc-macro2 1.0.107
  quote 1.0.47
  rand 0.10.5
  rand 0.8.8
  rand 0.9.5
  rand_chacha 0.3.1
  rand_chacha 0.9.0
  rand_core 0.10.1
  rand_core 0.6.4
  rand_core 0.9.5
  rand_distr 0.5.1
  rand_distr 0.6.0
  rayon 1.12.0
  rayon-core 1.13.0
  regex 1.13.2
  regex-automata 0.4.19
  regex-syntax 0.8.12
  rodio 0.23.0
  rtrb 0.3.6
  rustc_version 0.4.1
  rustfft 6.4.1
  rustls-pki-types 1.16.0
  rustversion 1.0.23
  scopeguard 1.2.0
  semver 1.0.28
  seq-macro 0.3.6
  serde 1.0.230
  serde_core 1.0.230
  serde_derive 1.0.230
  serde_json 1.0.157
  sha2 0.10.9
  shlex 1.3.0
  shlex 2.0.1
  simdutf8 0.1.5
  smallvec 1.16.7
  stable_deref_trait 1.2.1
  static_assertions 1.1.0
  strength_reduce 0.2.4
  syn 2.0.119
  syn 3.0.10
  tempfile 3.27.0
  thiserror 1.0.69
  thiserror 2.0.21
  thiserror-impl 1.0.69
  thiserror-impl 2.0.21
  tiny_http 0.12.0
  toml_datetime 1.1.3+spec-1.1.0
  toml_edit 0.25.22+spec-1.1.0
  toml_parser 1.1.7+spec-1.1.0
  transpose 0.2.3
  typed-path 0.13.0
  typenum 1.20.1
  unicode-segmentation 1.14.0
  unicode-width 0.2.3
  unicode_categories 0.1.1
  ureq 2.12.1
  url 2.5.9
  wasm-bindgen 0.2.130
  wasm-bindgen-macro 0.2.130
  wasm-bindgen-macro-support 0.2.130
  wasm-bindgen-shared 0.2.130
  web-sys 0.3.107
  web-time 1.1.0
  windows 0.62.2
  windows-collections 0.3.2
  windows-core 0.62.2
  windows-future 0.3.2
  windows-implement 0.60.2
  windows-interface 0.59.3
  windows-link 0.100.0
  windows-link 0.101.0
  windows-link 0.2.1
  windows-numerics 0.3.1
  windows-result 0.4.1
  windows-strings 0.5.1
  windows-sys 0.101.0
  windows-sys 0.52.0
  windows-sys 0.59.0
  windows-sys 0.61.2
  windows-targets 0.52.6
  windows-threading 0.2.1
  windows_aarch64_gnullvm 0.52.6
  windows_aarch64_msvc 0.52.6
  windows_i686_gnu 0.52.6
  windows_i686_gnullvm 0.52.6
  windows_i686_msvc 0.52.6
  windows_x86_64_gnu 0.52.6
  windows_x86_64_gnullvm 0.52.6
  windows_x86_64_msvc 0.52.6

-------------------------------------------------------------------------------
License: MIT
-------------------------------------------------------------------------------
  alsa-sys 0.4.0
  block2 0.6.2
  castaway 0.2.4
  cfg_aliases 0.2.2
  compact_str 0.9.1
  console 0.16.8
  crunchy 0.2.4
  darling 0.20.11
  darling_core 0.20.11
  darling_macro 0.20.11
  dyn-stack 0.13.2
  dyn-stack-macros 0.1.3
  espeak-rs 0.2.0
  espeak-rs-sys 0.2.0
  extended 0.1.0
  fancy-regex 0.17.0
  fancy-regex 0.19.2
  float8 0.7.0
  gemm 0.19.0
  gemm-c32 0.19.0
  gemm-c64 0.19.0
  gemm-common 0.19.0
  gemm-f16 0.19.0
  gemm-f32 0.19.0
  gemm-f64 0.19.0
  generic-array 0.14.7
  include_dir 0.7.4
  include_dir_macros 0.7.4
  indicatif 0.18.6
  libm 0.2.16
  nix 0.32.0
  nom 7.1.3
  objc2 0.6.5
  objc2-encode 4.1.0
  objc2-foundation 0.3.2
  onig 6.5.3
  onig_sys 69.9.3
  pulp 0.22.3
  pulp-wasm-simd-flag 0.1.1
  raw-cpuid 11.6.0
  realfft 3.5.1
  reborrow 0.5.5
  redox_syscall 0.5.18
  rubato 0.16.2
  simd-adler32 0.3.10
  slab 0.4.12
  strsim 0.11.1
  synstructure 0.14.0
  sysctl 0.6.0
  tracing 0.1.44
  tracing-attributes 0.1.31
  tracing-core 0.1.37
  unit-prefix 0.5.2
  which 4.4.2
  which 7.0.3
  winnow 1.0.5
  winsafe 0.0.19
  zip 9.10.0
  zmij 1.0.23

-------------------------------------------------------------------------------
License: Apache-2.0 OR MIT
-------------------------------------------------------------------------------
  ascii 1.1.0
  autocfg 1.5.2
  bit-set 0.8.0
  bit-vec 0.8.0
  encode_unicode 1.0.0
  equivalent 1.0.3
  fastrand 2.5.0
  idna_adapter 1.2.2
  indexmap 2.15.0
  multiversion_no_op 1.0.0
  pin-project-lite 0.2.19
  portable-atomic 1.15.0
  simd_cesu8 1.2.1
  utf8_iter 1.1.0
  utf8parse 0.2.2
  utf_types 1.0.0
  zeroize 1.9.2
  zeroize_derive 1.5.0

-------------------------------------------------------------------------------
License: Unicode-3.0
-------------------------------------------------------------------------------
  icu_collections 2.4.0
  icu_locale_core 2.4.0
  icu_normalizer 2.4.0
  icu_normalizer_data 2.4.0
  icu_properties 2.4.0
  icu_properties_data 2.4.0
  icu_provider 2.4.0
  litemap 0.8.3
  potential_utf 0.1.6
  tinystr 0.8.5
  writeable 0.6.4
  yoke 0.8.4
  yoke-derive 0.8.4
  zerofrom 0.1.8
  zerofrom-derive 0.1.8
  zerotrie 0.2.5
  zerovec 0.11.9
  zerovec-derive 0.11.7

-------------------------------------------------------------------------------
License: MIT/Apache-2.0
-------------------------------------------------------------------------------
  base64 0.13.1
  bitflags 1.3.2
  core_detect 1.0.0
  coreaudio-rs 0.14.2
  enum-as-inner 0.6.1
  fs2 0.4.3
  ident_case 1.0.1
  lazycell 1.3.0
  minimal-lexical 0.2.1
  serde_plain 1.0.2
  unicode-normalization-alignments 0.1.12
  version_check 0.9.5
  winapi 0.3.9
  winapi-i686-pc-windows-gnu 0.4.0
  winapi-x86_64-pc-windows-gnu 0.4.0

-------------------------------------------------------------------------------
License: MPL-2.0
-------------------------------------------------------------------------------
  symphonia 0.5.5
  symphonia-bundle-flac 0.5.5
  symphonia-bundle-mp3 0.5.5
  symphonia-codec-aac 0.5.5
  symphonia-codec-pcm 0.5.5
  symphonia-codec-vorbis 0.5.5
  symphonia-core 0.5.5
  symphonia-format-isomp4 0.5.5
  symphonia-format-ogg 0.5.5
  symphonia-format-riff 0.5.5
  symphonia-metadata 0.5.5
  symphonia-utils-xiph 0.5.5

-------------------------------------------------------------------------------
License: Zlib OR Apache-2.0 OR MIT
-------------------------------------------------------------------------------
  bytemuck 1.25.2
  bytemuck_derive 1.12.1
  dispatch2 0.3.1
  objc2-audio-toolbox 0.3.2
  objc2-avf-audio 0.3.2
  objc2-core-audio 0.3.2
  objc2-core-audio-types 0.3.2
  objc2-core-foundation 0.3.2

-------------------------------------------------------------------------------
License: Apache-2.0
-------------------------------------------------------------------------------
  clang-sys 1.9.1
  cpal 0.18.2
  esaxx-rs 0.1.10
  hound 3.5.1
  safetensors 0.8.0
  spm_precompiled 0.1.4
  tokenizers 0.23.2

-------------------------------------------------------------------------------
License: Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT
-------------------------------------------------------------------------------
  linux-raw-sys 0.12.1
  linux-raw-sys 0.4.15
  rustix 0.38.44
  rustix 1.1.6
  wasi 0.11.1+wasi-snapshot-preview1
  wasip2 1.0.4+wasi-0.2.12
  wit-bindgen 0.57.1

-------------------------------------------------------------------------------
License: Apache-2.0/MIT
-------------------------------------------------------------------------------
  alsa 0.11.0
  cexpr 0.6.0
  rayon-cond 0.4.0
  rustc-hash 1.1.0

-------------------------------------------------------------------------------
License: ISC
-------------------------------------------------------------------------------
  libloading 0.8.9
  libloading 0.9.1
  rustls-webpki 0.103.17
  untrusted 0.9.0

-------------------------------------------------------------------------------
License: Unlicense OR MIT
-------------------------------------------------------------------------------
  aho-corasick 1.1.5
  byteorder 1.5.1
  memchr 2.8.4
  winapi-util 0.1.11

-------------------------------------------------------------------------------
License: Apache-2.0 OR MIT OR Zlib
-------------------------------------------------------------------------------
  macro_rules_attribute 0.2.3
  macro_rules_attribute-proc_macro 0.2.3

-------------------------------------------------------------------------------
License: BSD-2-Clause OR Apache-2.0 OR MIT
-------------------------------------------------------------------------------
  zerocopy 0.8.66
  zerocopy-derive 0.8.66

-------------------------------------------------------------------------------
License: BSD-3-Clause
-------------------------------------------------------------------------------
  bindgen 0.69.5
  subtle 2.6.1

-------------------------------------------------------------------------------
License: BSD-3-Clause OR MIT OR Apache-2.0
-------------------------------------------------------------------------------
  num_enum 0.7.6
  num_enum_derive 0.7.6

-------------------------------------------------------------------------------
License: CDLA-Permissive-2.0
-------------------------------------------------------------------------------
  webpki-roots 0.26.11
  webpki-roots 1.0.12

-------------------------------------------------------------------------------
License: MIT OR Apache-2.0 OR LGPL-2.1-or-later
-------------------------------------------------------------------------------
  r-efi 5.3.0
  r-efi 7.2.0

-------------------------------------------------------------------------------
License: Unlicense/MIT
-------------------------------------------------------------------------------
  same-file 1.0.6
  walkdir 2.5.1

-------------------------------------------------------------------------------
License: Zlib
-------------------------------------------------------------------------------
  foldhash 0.2.0
  zlib-rs 0.6.10

-------------------------------------------------------------------------------
License: (Apache-2.0 OR MIT) AND BSD-3-Clause
-------------------------------------------------------------------------------
  encoding_rs 0.8.44

-------------------------------------------------------------------------------
License: (MIT OR Apache-2.0) AND Unicode-3.0
-------------------------------------------------------------------------------
  unicode-ident 1.0.27

-------------------------------------------------------------------------------
License: 0BSD OR MIT OR Apache-2.0
-------------------------------------------------------------------------------
  adler2 2.0.1

-------------------------------------------------------------------------------
License: Apache-2.0 / MIT
-------------------------------------------------------------------------------
  fnv 1.0.7

-------------------------------------------------------------------------------
License: Apache-2.0 AND ISC
-------------------------------------------------------------------------------
  ring 0.17.14

-------------------------------------------------------------------------------
License: Apache-2.0 OR BSL-1.0
-------------------------------------------------------------------------------
  ryu 1.0.23

-------------------------------------------------------------------------------
License: Apache-2.0 OR ISC OR MIT
-------------------------------------------------------------------------------
  rustls 0.23.49

-------------------------------------------------------------------------------
License: BSD-2-Clause OR MIT OR Apache-2.0
-------------------------------------------------------------------------------
  mach2 0.6.0

-------------------------------------------------------------------------------
License: CC0-1.0 OR MIT-0 OR Apache-2.0
-------------------------------------------------------------------------------
  constant_time_eq 0.6.2

-------------------------------------------------------------------------------
License: MIT OR Zlib OR Apache-2.0
-------------------------------------------------------------------------------
  miniz_oxide 0.9.1

-------------------------------------------------------------------------------
Workspace crates (first-party, GPL-3.0-or-later)
-------------------------------------------------------------------------------
  styletts2
  styletts2-cli
  styletts2-phonemize
  whisper-local
