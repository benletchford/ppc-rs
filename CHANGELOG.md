# Changelog

## [0.10.0](https://github.com/benletchford/ppc-rs/compare/ppc-v0.9.3...ppc-v0.10.0) (2026-12-21)


### Features

* **jit-wasm:** add opt-in WebAssembly region JIT backend with shared region builder ([#133](https://github.com/benletchford/ppc-rs/issues/133)) ([0ee0ee5](https://github.com/benletchford/ppc-rs/commit/0ee0ee53caa43e8b2ea55865edf9b228e6eee9ed))


### Performance Improvements

* **jit-wasm:** lower PowerPC floating-point and multiple-word instructions to WebAssembly ([4470c17](https://github.com/benletchford/ppc-rs/commit/4470c1760407d2d20eecee328847345ee2522665))
* **jit:** add direct-TLB FP load/store, inline FP moves, and keep GPRs across FP ops ([#132](https://github.com/benletchford/ppc-rs/issues/132)) ([bf17300](https://github.com/benletchford/ppc-rs/commit/bf17300e78ae62baeb5ba5528adfc2c693a38997))
* **jit:** inline hot floating-point operations and defer FPSCR updates ([#137](https://github.com/benletchford/ppc-rs/issues/137)) ([b279525](https://github.com/benletchford/ppc-rs/commit/b2795251c0e56d0faf74c4862a9dab3d5cb6cc5d))
* **jit:** lower hot integer, CR, string, and double-FP ops and grow direct TLB ([00e3e95](https://github.com/benletchford/ppc-rs/commit/00e3e95a54bec859d5ee56000138908c8d3961d9))
* **jit:** rotate JITModule and reuse Cranelift contexts ([#131](https://github.com/benletchford/ppc-rs/issues/131)) ([c2ed01a](https://github.com/benletchford/ppc-rs/commit/c2ed01aab2f763c8230030f680dd2270771b3a28))

## [0.9.3](https://github.com/benletchford/ppc-rs/compare/ppc-v0.9.2...ppc-v0.9.3) (2026-12-14)


### Bug Fixes

* **fpu:** round full precision operands once for single precision operations ([f1703d6](https://github.com/benletchford/ppc-rs/commit/f1703d611bbfc29eeefad6e2eff32301b14d88f0))
* **jit:** check floating-point availability before loads and stores ([0d4996c](https://github.com/benletchford/ppc-rs/commit/0d4996c29588557201f7c1739836ff2425fbe2a7))

## [0.9.2](https://github.com/benletchford/ppc-rs/compare/ppc-v0.9.1...ppc-v0.9.2) (2026-11-25)


### Performance Improvements

* cache validated CFM import stubs and JIT-compile word-copy blocks ([#117](https://github.com/benletchford/ppc-rs/issues/117)) ([8774126](https://github.com/benletchford/ppc-rs/commit/87741265441347a3fe8eca5183f81aced97583a0))

## [0.9.1](https://github.com/benletchford/ppc-rs/compare/ppc-v0.9.0...ppc-v0.9.1) (2026-11-20)


### Performance Improvements

* **jit:** read and write misaligned guest data directly when it fits in the page ([#115](https://github.com/benletchford/ppc-rs/issues/115)) ([38c24b5](https://github.com/benletchford/ppc-rs/commit/38c24b5ea8d2c50adddc9f5e082e9bbf4d42bc9c))

## [0.9.0](https://github.com/benletchford/ppc-rs/compare/ppc-v0.8.1...ppc-v0.9.0) (2026-11-18)


### Features

* **jit:** read and write plain guest pages directly from generated code ([#112](https://github.com/benletchford/ppc-rs/issues/112)) ([7f8701a](https://github.com/benletchford/ppc-rs/commit/7f8701a07261af6d3a8d782ac3d573e0ba8b4ef4))


### Performance Improvements

* **jit:** check the code epoch at a block end only after a helper ran ([2a87178](https://github.com/benletchford/ppc-rs/commit/2a87178184600fd3e3ce0bd954e20ca2813e3d0f))

## [0.8.1](https://github.com/benletchford/ppc-rs/compare/ppc-v0.8.0...ppc-v0.8.1) (2026-11-05)


### Bug Fixes

* **fpu:** apply enabled exponent adjustment to fres ([#103](https://github.com/benletchford/ppc-rs/issues/103)) ([52f435e](https://github.com/benletchford/ppc-rs/commit/52f435e6689bc283dcc2a12a1799824720e76e90))
* **fpu:** classify single-precision denormals in fprf ([#106](https://github.com/benletchford/ppc-rs/issues/106)) ([d793c84](https://github.com/benletchford/ppc-rs/commit/d793c844ca7c82da6a6b297d70e9f0b54b454800))
* **fpu:** detect disabled underflow before rounding ([#104](https://github.com/benletchford/ppc-rs/issues/104)) ([49c5d14](https://github.com/benletchford/ppc-rs/commit/49c5d142cb369717c49bb2505b0206fac33e43c2))
* **fpu:** report rounding status of adjusted results ([#105](https://github.com/benletchford/ppc-rs/issues/105)) ([31fbf12](https://github.com/benletchford/ppc-rs/commit/31fbf12ec4cf3166958fe83ef9deed92b05f99cd))


### Performance Improvements

* **fpu:** add guarded native single-precision arithmetic and fctiwz fast paths ([54796ab](https://github.com/benletchford/ppc-rs/commit/54796ab80582a01163ea8ee82674ef68743e65d7))

## [0.8.0](https://github.com/benletchford/ppc-rs/compare/ppc-v0.7.3...ppc-v0.8.0) (2026-11-03)


### Features

* **jit:** add Cranelift baseline JIT ([6456165](https://github.com/benletchford/ppc-rs/commit/645616522f251709a35a17a87ec7335a9f40546f))

## [0.7.3](https://github.com/benletchford/ppc-rs/compare/ppc-v0.7.2...ppc-v0.7.3) (2026-10-30)


### Performance Improvements

* **cpu:** reduce scalar rounding overhead in vector loops ([8769349](https://github.com/benletchford/ppc-rs/commit/8769349de242dbdb2bd602ac9a96bbe3ed67504d))
* **fpu:** repack exact single stores without software rounding ([5119236](https://github.com/benletchford/ppc-rs/commit/5119236bb109930ac341e5bac2c513b5b8110bec))

## [0.7.2](https://github.com/benletchford/ppc-rs/compare/ppc-v0.7.1...ppc-v0.7.2) (2026-10-08)


### Bug Fixes

* **fpu:** report overflow when rounding toward zero delivers the largest number ([670e1fe](https://github.com/benletchford/ppc-rs/commit/670e1feef3a725107511b72988ec7861d6ab638b))

## [0.7.1](https://github.com/benletchford/ppc-rs/compare/ppc-v0.7.0...ppc-v0.7.1) (2026-10-08)


### Bug Fixes

* **fpu:** round fsqrt, fsqrts and frsqrte square roots correctly in every mode ([ce4c218](https://github.com/benletchford/ppc-rs/commit/ce4c2181da48044f1058a261403f43cd25ceba20))
* **ppc:** defer traces until native callbacks return ([#78](https://github.com/benletchford/ppc-rs/issues/78)) ([ad4b726](https://github.com/benletchford/ppc-rs/commit/ad4b726c66744c82a4416b61862090f9ed44772e))


### Performance Improvements

* **fpu:** evaluate frsqrte natively with exact residual proofs ([4859b71](https://github.com/benletchford/ppc-rs/commit/4859b71028139b1a24d6c4b0204cfecc030d7b02))

## [0.7.0](https://github.com/benletchford/ppc-rs/compare/ppc-v0.6.6...ppc-v0.7.0) (2026-10-06)


### Features

* **memory:** expose guarded contiguous read spans ([#72](https://github.com/benletchford/ppc-rs/issues/72)) ([737d4fc](https://github.com/benletchford/ppc-rs/commit/737d4fc53644ce1422f41e5144747f55e1d8a8eb))
* **ppc:** allow guarded traces before cached blocks ([#74](https://github.com/benletchford/ppc-rs/issues/74)) ([8404b76](https://github.com/benletchford/ppc-rs/commit/8404b769124210701b12b132dbf6d08085013b81))
* **ppc:** compile guarded read-only traces to WebAssembly ([#76](https://github.com/benletchford/ppc-rs/issues/76)) ([028cd7b](https://github.com/benletchford/ppc-rs/commit/028cd7bac2837d71215cc7c5d6e3b5e450d774da))


### Performance Improvements

* avoid repeated PPC cached-block stop checks ([cae8f50](https://github.com/benletchford/ppc-rs/commit/cae8f5086616848f35328981e5ba779426a1a176))
* **ppc:** fuse cached word copy pairs ([#61](https://github.com/benletchford/ppc-rs/issues/61)) ([cdfc991](https://github.com/benletchford/ppc-rs/commit/cdfc991b759bd4d6497bb09c9114db3bcc8cb398))
* **ppc:** remove redundant cached block PC checks ([#62](https://github.com/benletchford/ppc-rs/issues/62)) ([929068d](https://github.com/benletchford/ppc-rs/commit/929068d07261e517ad8d7050c90a97a0baefb8a6))
* **ppc:** reuse global instruction mapping token on cached block hits ([#69](https://github.com/benletchford/ppc-rs/issues/69)) ([763be03](https://github.com/benletchford/ppc-rs/commit/763be033a418f90d441d8559fba350b415482cfb))
* skip redundant cached block end checks ([64e9428](https://github.com/benletchford/ppc-rs/commit/64e94283b1499720cfde8d89493d4eca5f7cc990))

## [0.6.6](https://github.com/benletchford/ppc-rs/compare/ppc-v0.6.5...ppc-v0.6.6) (2026-09-26)


### Performance Improvements

* **memory:** read words within visible overlay spans ([#48](https://github.com/benletchford/ppc-rs/issues/48)) ([cd147ae](https://github.com/benletchford/ppc-rs/commit/cd147aecf75279529448e433b54ec26fa96dcfff))
* **memory:** restore direct nonoverlap word reads ([#51](https://github.com/benletchford/ppc-rs/issues/51)) ([7227769](https://github.com/benletchford/ppc-rs/commit/7227769e4c5f0a7be23c54aa2587c19dba28b06c))
* skip unused visibility scans for writable instruction fetches ([1c77db9](https://github.com/benletchford/ppc-rs/commit/1c77db91b4bacfc796a970f3581f39eabebba2b1))

## [0.6.5](https://github.com/benletchford/ppc-rs/compare/ppc-v0.6.4...ppc-v0.6.5) (2026-09-25)


### Performance Improvements

* copy visible PPC memory spans in bulk ([#45](https://github.com/benletchford/ppc-rs/issues/45)) ([d5e477f](https://github.com/benletchford/ppc-rs/commit/d5e477f99ee76651589f72f638e69be9639b2cb6))

## [0.6.4](https://github.com/benletchford/ppc-rs/compare/ppc-v0.6.3...ppc-v0.6.4) (2026-09-21)


### Bug Fixes

* **cache:** revalidate blocks after guest stores ([#42](https://github.com/benletchford/ppc-rs/issues/42)) ([26b584c](https://github.com/benletchford/ppc-rs/commit/26b584c5f91f23b7d3a63dc112a95441c4064f62))

## [0.6.3](https://github.com/benletchford/ppc-rs/compare/ppc-v0.6.2...ppc-v0.6.3) (2026-09-20)


### Performance Improvements

* cache decoded instructions in immutable blocks ([#36](https://github.com/benletchford/ppc-rs/issues/36)) ([f636963](https://github.com/benletchford/ppc-rs/commit/f6369639bcc3b46a8afcab77984e7e27ebafe477))
* classify cached fast instructions ([#39](https://github.com/benletchford/ppc-rs/issues/39)) ([19ba796](https://github.com/benletchford/ppc-rs/commit/19ba796274daf1d151f696eaea9731a61c6e7a8a))

## [0.6.2](https://github.com/benletchford/ppc-rs/compare/ppc-v0.6.1...ppc-v0.6.2) (2026-09-16)


### Performance Improvements

* **exec:** accelerate section memory access and expand interpreter fast-path opcodes ([#33](https://github.com/benletchford/ppc-rs/issues/33)) ([8e5af9a](https://github.com/benletchford/ppc-rs/commit/8e5af9a63155de8dc92a7c826245075dc114c5fa))

## [0.6.1](https://github.com/benletchford/ppc-rs/compare/ppc-v0.6.0...ppc-v0.6.1) (2026-09-08)


### Bug Fixes

* **ppc:** respect CFM import cycle budgets ([cf1d9ae](https://github.com/benletchford/ppc-rs/commit/cf1d9ae10bab1346c7864fb60072fc76eb137156))

## [0.6.0](https://github.com/benletchford/ppc-rs/compare/ppc-v0.5.0...ppc-v0.6.0) (2026-09-06)


### Features

* separate suspendable PPC execution contexts from engine state ([f76dcc4](https://github.com/benletchford/ppc-rs/commit/f76dcc42f2e0e36e7dffdadf8613f8cb536c098b))


### Bug Fixes

* distinguish immutable instruction mappings across memories ([3b1bb99](https://github.com/benletchford/ppc-rs/commit/3b1bb99d6c0d54142cb1972f59f19e41c597fdac))
* revalidate CFM import stubs through instruction fetches ([765e668](https://github.com/benletchford/ppc-rs/commit/765e6687b4ab532ad3621447a9512344888b23d4))

## [0.5.0](https://github.com/benletchford/ppc-rs/compare/ppc-v0.4.1...ppc-v0.5.0) (2026-08-29)


### Features

* **import:** continue from handler-arranged CPU state ([#20](https://github.com/benletchford/ppc-rs/issues/20)) ([4743cda](https://github.com/benletchford/ppc-rs/commit/4743cdafbef4f964ff52fc63550e4c64b9f46763))

## [0.4.1](https://github.com/benletchford/ppc-rs/compare/ppc-v0.4.0...ppc-v0.4.1) (2026-08-28)


### Bug Fixes

* enforce 32-bit PowerPC architectural semantics ([#17](https://github.com/benletchford/ppc-rs/issues/17)) ([681f83b](https://github.com/benletchford/ppc-rs/commit/681f83b9e92ab8643c96a9986b5254db05f79b8e))

## [0.4.0](https://github.com/benletchford/ppc-rs/compare/ppc-v0.3.1...ppc-v0.4.0) (2026-08-17)


### Features

* implement PowerPC time-base reads ([#14](https://github.com/benletchford/ppc-rs/issues/14)) ([f2b115f](https://github.com/benletchford/ppc-rs/commit/f2b115f477155ed4f81a7e6c8e01920f99773839))

## [0.3.1](https://github.com/benletchford/ppc-rs/compare/ppc-v0.3.0...ppc-v0.3.1) (2026-08-16)


### Performance Improvements

* cache immutable PowerPC basic blocks ([#8](https://github.com/benletchford/ppc-rs/issues/8)) ([9bb9bdb](https://github.com/benletchford/ppc-rs/commit/9bb9bdbbe8c0accedcfffb9444fa94c1cd8fd079))

## [0.3.0](https://github.com/benletchford/ppc-rs/compare/ppc-v0.2.0...ppc-v0.3.0) (2026-08-16)


### Features

* complete remaining 32-bit user instruction coverage ([#5](https://github.com/benletchford/ppc-rs/issues/5)) ([9ada49f](https://github.com/benletchford/ppc-rs/commit/9ada49f4f7318b536dce38707ca8b4fc7ba2cbc3))

## [0.2.0](https://github.com/benletchford/ppc-rs/releases/tag/ppc-v0.2.0) (2026-08-16)


### Features

* add standalone PowerPC interpreter ([c721e59](https://github.com/benletchford/ppc-rs/commit/c721e59d2f17e24ba358e098d3132b900e3905ad))
